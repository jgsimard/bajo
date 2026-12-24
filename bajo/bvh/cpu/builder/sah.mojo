from max.algorithm import parallelize
from std.math import clamp, iota
from std.memory import bitcast
from std.sys import simd_width_of
from std.sys.info import size_of
from std.sys.intrinsics import masked_load, masked_store

from bajo.core import AABB, Frame, Vec3
from bajo.core.utils import fmin, fmax
from bajo.bvh.constants import f32_max
from .types import BoundsItem, BoundsBvhNode


@fieldwise_init
struct BoundsSplitResult[frame: Frame]:
    var axis: Int
    var bin: Int
    var pos: Float32
    var cost: Float32
    var bin_min: Float32
    var bin_scale: Float32
    var left_bounds: AABB[Self.frame]
    var right_bounds: AABB[Self.frame]

    def __init__(out self):
        self.axis = -1
        self.bin = -1
        self.pos = 0.0
        self.cost = f32_max
        self.bin_min = 0.0
        self.bin_scale = 0.0
        self.left_bounds = AABB[Self.frame].invalid()
        self.right_bounds = AABB[Self.frame].invalid()

    def valid(self) -> Bool:
        return self.axis >= 0 and self.bin >= 0


@fieldwise_init
struct BoundsPartitionResult[frame: Frame]:
    var split_idx: Int
    var left_bounds: AABB[Self.frame]
    var right_bounds: AABB[Self.frame]
    var left_centroid_bounds: AABB[Self.frame]
    var right_centroid_bounds: AABB[Self.frame]

    def __init__(out self, split_idx: Int):
        self.split_idx = split_idx
        self.left_bounds = AABB[Self.frame].invalid()
        self.right_bounds = AABB[Self.frame].invalid()
        self.left_centroid_bounds = AABB[Self.frame].invalid()
        self.right_centroid_bounds = AABB[Self.frame].invalid()


@fieldwise_init
struct BoundsBin[frame: Frame](TrivialRegisterPassable):
    var bounds: AABB[Self.frame]
    var item_count: UInt32

    def __init__(out self):
        self.bounds = AABB[Self.frame].invalid()
        self.item_count = 0


def _choose_sah_split[
    frame: Frame, BVH_BINS: Int
](
    bins: Array[BoundsBin[frame], 3 * BVH_BINS],
    centroid_bounds: AABB[frame],
    bin_scale: Vec3[.float32, frame],
) -> BoundsSplitResult[frame]:
    var best = BoundsSplitResult[frame]()
    var bin_min = centroid_bounds._min
    var centroid_extent = centroid_bounds.extent()
    # Prefix/suffix evaluation is constant-sized and performs no primitive
    # range scans.
    comptime for axis in range(3):
        if centroid_extent[axis] == 0.0:
            continue

        var axis_base = axis * BVH_BINS
        var left_prefix = Array[BoundsBin[frame], BVH_BINS](
            fill=BoundsBin[frame]()
        )
        var left_box = AABB[frame].invalid()
        var left_count = UInt32(0)

        for i in range(BVH_BINS - 1):
            ref bin = bins[axis_base + i]
            left_count += bin.item_count
            left_box.grow(bin.bounds)
            left_prefix[i].item_count = left_count
            left_prefix[i].bounds = left_box

        var right_box = AABB[frame].invalid()
        var right_count = UInt32(0)

        for i in range(BVH_BINS - 1, 0, -1):
            ref bin = bins[axis_base + i]
            right_count += bin.item_count
            right_box.grow(bin.bounds)

            var split_bin = i - 1
            var left = left_prefix[split_bin]

            if left.item_count == 0 or right_count == 0:
                continue

            var left_cost = left.bounds.surface_area()[0] * Float32(
                left.item_count
            )
            var right_cost = right_box.surface_area()[0] * Float32(right_count)
            var cost = left_cost + right_cost

            if cost < best.cost:
                best.axis = axis
                best.bin = split_bin
                best.cost = cost
                best.pos = (
                    bin_min[axis] + Float32(split_bin + 1) / bin_scale[axis]
                )
                best.bin_min = bin_min[axis]
                best.bin_scale = bin_scale[axis]
                best.left_bounds = left.bounds
                best.right_bounds = right_box

    return best^


def _find_sah_split[
    frame: Frame, BVH_BINS: Int
](
    node: BoundsBvhNode,
    centroid_bounds: AABB[frame],
    indices: ImmSpan[UInt32, _],
    items: ImmSpan[BoundsItem[frame], _],
) -> BoundsSplitResult[frame]:
    var first = Int(node.first_item())
    var count = Int(node.item_count)
    debug_assert["safe", _use_compiler_assume=True](
        first >= 0
        and count > 0
        and first <= len(indices)
        and count <= len(indices) - first,
        "SAH node range is outside item indices",
    )
    debug_assert["safe", _use_compiler_assume=True](
        len(indices) == len(items),
        "BVH item indices and items have different lengths",
    )

    var bin_min = centroid_bounds._min
    var centroid_extent = centroid_bounds.extent()
    var bin_scale = centroid_extent
    comptime for axis in range(3):
        if centroid_extent[axis] > 0.0:
            bin_scale.set_axis[axis](Float32(BVH_BINS) / centroid_extent[axis])
        else:
            bin_scale.set_axis[axis](0.0)
    var bins = Array[BoundsBin[frame], 3 * BVH_BINS](fill=BoundsBin[frame]())

    # Bin all three axes in one primitive-range pass.
    var node_indices = indices[first : first + count]
    for item_idx_u32 in node_indices:
        var item_idx = Int(item_idx_u32)
        ref item = items.unsafe_get(item_idx)
        var centroid = item.centroid

        comptime for axis in range(3):
            if centroid_extent[axis] > 0.0:
                var b_idx = _centroid_bin[BVH_BINS](
                    centroid[axis], bin_min[axis], bin_scale[axis]
                )
                var flat_idx = axis * BVH_BINS + b_idx
                bins[flat_idx].item_count += 1
                item.grow_into(bins[flat_idx].bounds)

    return _choose_sah_split[frame, BVH_BINS](bins, centroid_bounds, bin_scale)


def _find_sah_split_parallel[
    frame: Frame, BVH_BINS: Int
](
    node: BoundsBvhNode,
    centroid_bounds: AABB[frame],
    indices: ImmSpan[UInt32, _],
    items: ImmSpan[BoundsItem[frame], _],
    worker_count: Int,
) -> BoundsSplitResult[frame]:
    """Build a root SAH histogram in parallel, then reduce it deterministically.
    """
    var first = Int(node.first_item())
    var count = Int(node.item_count)
    var bin_min = centroid_bounds._min
    var centroid_extent = centroid_bounds.extent()
    var bin_scale = centroid_extent
    comptime for axis in range(3):
        if centroid_extent[axis] > 0.0:
            bin_scale.set_axis[axis](Float32(BVH_BINS) / centroid_extent[axis])
        else:
            bin_scale.set_axis[axis](0.0)

    comptime bins_per_worker = 3 * BVH_BINS
    var partial_bins = List[BoundsBin[frame]](
        length=worker_count * bins_per_worker,
        fill=BoundsBin[frame](),
    )

    def worker(task_idx: Int) {imm, mut partial_bins}:
        var chunk_first = count * task_idx // worker_count
        var chunk_end = count * (task_idx + 1) // worker_count
        var worker_base = task_idx * bins_per_worker
        for offset in range(chunk_first, chunk_end):
            var item_idx = Int(indices.unsafe_get(first + offset))
            ref item = items.unsafe_get(item_idx)
            var centroid = item.centroid
            comptime for axis in range(3):
                if centroid_extent[axis] > 0.0:
                    var b_idx = _centroid_bin[BVH_BINS](
                        centroid[axis], bin_min[axis], bin_scale[axis]
                    )
                    ref bin = partial_bins[
                        worker_base + axis * BVH_BINS + b_idx
                    ]
                    bin.item_count += 1
                    item.grow_into(bin.bounds)

    parallelize(worker, worker_count, worker_count)

    var bins = Array[BoundsBin[frame], bins_per_worker](fill=BoundsBin[frame]())
    # A bin is six bounds coordinates followed by its UInt32 count. Merge
    # contiguous words with masks instead of expanding every bin's fields.
    comptime words_per_bin = 7
    comptime assert (
        size_of[BoundsBin[frame]]() == words_per_bin * size_of[UInt32]()
    )
    comptime assert (
        reflect[BoundsBin[frame]].field_offset[name="item_count"]()
        == 6 * size_of[UInt32]()
    )
    comptime width = simd_width_of[UInt32]()
    comptime words = bins_per_worker * words_per_bin
    var destination = bins.unsafe_ptr().unsafe_bitcast[UInt32]()
    var partials = partial_bins.unsafe_ptr().unsafe_bitcast[UInt32]()
    var zero = SIMD[.uint32, width](0)
    for worker_idx in range(worker_count):
        var source = partials.unsafe_offset(worker_idx * words)
        for first in range(0, words, Int(width)):
            var positions = iota[.int, width]() + first
            var active = positions.lt(words)
            var component = positions % words_per_bin
            var counts = component.eq(6)
            var upper = component.ge(3) & component.lt(6)
            var left = masked_load(
                destination.unsafe_offset(first), active, zero
            )
            var right = masked_load(source.unsafe_offset(first), active, zero)
            # Count bits are integers, not floating-point values. Exclude them
            # before comparisons, including counts whose bits encode a NaN.
            var a = counts.select(Float32(0.0), bitcast[.float32](left))
            var b = counts.select(Float32(0.0), bitcast[.float32](right))
            var bounds = upper.select(fmax(a, b), fmin(a, b))
            var merged = counts.select(left + right, bitcast[.uint32](bounds))
            masked_store(merged, destination.unsafe_offset(first), active)

    return _choose_sah_split[frame, BVH_BINS](bins, centroid_bounds, bin_scale)


def _centroid_bin[
    BVH_BINS: Int
](centroid: Float32, bin_min: Float32, bin_scale: Float32) -> Int:
    var b_idx = Int((centroid - bin_min) * bin_scale)
    return clamp(b_idx, 0, BVH_BINS - 1)


def _grow_partition_side[
    frame: Frame
](
    item: BoundsItem[frame],
    mut bounds: AABB[frame],
    mut centroid_bounds: AABB[frame],
):
    item.grow_into(bounds)
    centroid_bounds.grow(item.centroid)


def _partition_items_by_bin[
    frame: Frame, BVH_BINS: Int, use_precomputed_bounds: Bool = False
](
    indices: MutSpan[UInt32, _],
    items: ImmSpan[BoundsItem[frame], _],
    first: Int,
    count: Int,
    axis: Int,
    split_bin: Int,
    bin_min: Float32,
    bin_scale: Float32,
    left_bounds: AABB[frame] = AABB[frame].invalid(),
    right_bounds: AABB[frame] = AABB[frame].invalid(),
) -> BoundsPartitionResult[frame]:
    debug_assert["safe", _use_compiler_assume=True](
        first >= 0
        and count > 0
        and first <= len(indices)
        and count <= len(indices) - first,
        "SAH partition range is outside item indices",
    )
    debug_assert["safe", _use_compiler_assume=True](
        len(indices) == len(items),
        "BVH item indices and items have different lengths",
    )
    debug_assert["safe", _use_compiler_assume=True](
        axis >= 0 and axis < 3,
        "SAH partition axis is outside [0, 3)",
    )
    debug_assert["safe", _use_compiler_assume=True](
        split_bin >= 0 and split_bin < BVH_BINS,
        "SAH split bin is outside the bin array",
    )

    var out = BoundsPartitionResult[frame](first)
    var node_indices = indices[first : first + count]
    var i = 0
    var j = len(node_indices) - 1

    # Each primitive is classified once. Bounds are accumulated before a
    # right-side item is swapped out of the unclassified range.
    while i <= j:
        var item_idx = Int(node_indices.unsafe_get(i))
        ref item = items.unsafe_get(item_idx)
        var centroid = item.centroid
        var goes_left = (centroid[axis] - bin_min) * bin_scale < Float32(
            split_bin + 1
        )

        if goes_left:
            comptime if use_precomputed_bounds:
                out.left_centroid_bounds.grow(item.centroid)
            else:
                _grow_partition_side(
                    item,
                    out.left_bounds,
                    out.left_centroid_bounds,
                )
            i += 1
        else:
            comptime if use_precomputed_bounds:
                out.right_centroid_bounds.grow(item.centroid)
            else:
                _grow_partition_side(
                    item,
                    out.right_bounds,
                    out.right_centroid_bounds,
                )
            node_indices.unsafe_swap_elements(i, j)
            j -= 1

    out.split_idx = first + i
    comptime if use_precomputed_bounds:
        out.left_bounds = left_bounds
        out.right_bounds = right_bounds
    return out^


def _partition_items_by_bin_parallel[
    frame: Frame, BVH_BINS: Int, use_precomputed_bounds: Bool = False
](
    indices: MutSpan[UInt32, _],
    items: ImmSpan[BoundsItem[frame], _],
    first: Int,
    count: Int,
    axis: Int,
    split_bin: Int,
    bin_min: Float32,
    bin_scale: Float32,
    worker_count: Int,
    left_bounds: AABB[frame] = AABB[frame].invalid(),
    right_bounds: AABB[frame] = AABB[frame].invalid(),
) -> BoundsPartitionResult[frame]:
    """Parallel out-of-place partition for a large top-level SAH range."""
    # Each worker fills its disjoint chunk from both ends. Reverse the right
    # reads during scatter to retain the original stable partition order.
    var scratch = List[UInt32](unsafe_uninit_length=count)
    var left_counts = [Int(0) for _ in range(worker_count)]
    var right_counts = [Int(0) for _ in range(worker_count)]
    var partials = [
        BoundsPartitionResult[frame](0) for _ in range(worker_count)
    ]

    def classify_worker(
        task_idx: Int,
    ) {imm, mut scratch, mut left_counts, mut right_counts, mut partials,}:
        var chunk_first = count * task_idx // worker_count
        var chunk_end = count * (task_idx + 1) // worker_count
        var left_count = 0
        var right_count = 0
        var partial = BoundsPartitionResult[frame](0)
        for offset in range(chunk_first, chunk_end):
            var item_idx_u32 = indices.unsafe_get(first + offset)
            var item_idx = Int(item_idx_u32)
            ref item = items.unsafe_get(item_idx)
            var goes_left = (
                item.centroid[axis] - bin_min
            ) * bin_scale < Float32(split_bin + 1)
            if goes_left:
                scratch[chunk_first + left_count] = item_idx_u32
                left_count += 1
                comptime if use_precomputed_bounds:
                    partial.left_centroid_bounds.grow(item.centroid)
                else:
                    _grow_partition_side(
                        item,
                        partial.left_bounds,
                        partial.left_centroid_bounds,
                    )
            else:
                scratch[chunk_end - 1 - right_count] = item_idx_u32
                right_count += 1
                comptime if use_precomputed_bounds:
                    partial.right_centroid_bounds.grow(item.centroid)
                else:
                    _grow_partition_side(
                        item,
                        partial.right_bounds,
                        partial.right_centroid_bounds,
                    )
        left_counts[task_idx] = left_count
        right_counts[task_idx] = right_count
        partials[task_idx] = partial^

    parallelize(classify_worker, worker_count, worker_count)

    var left_offsets = [Int(0) for _ in range(worker_count)]
    var right_offsets = [Int(0) for _ in range(worker_count)]
    var total_left = 0
    var total_right = 0
    var out = BoundsPartitionResult[frame](first)
    for worker_idx in range(worker_count):
        left_offsets[worker_idx] = total_left
        right_offsets[worker_idx] = total_right
        total_left += left_counts[worker_idx]
        total_right += right_counts[worker_idx]
        comptime if use_precomputed_bounds:
            out.left_centroid_bounds.grow(
                partials[worker_idx].left_centroid_bounds
            )
            out.right_centroid_bounds.grow(
                partials[worker_idx].right_centroid_bounds
            )
        else:
            out.left_bounds.grow(partials[worker_idx].left_bounds)
            out.right_bounds.grow(partials[worker_idx].right_bounds)
            out.left_centroid_bounds.grow(
                partials[worker_idx].left_centroid_bounds
            )
            out.right_centroid_bounds.grow(
                partials[worker_idx].right_centroid_bounds
            )

    var indices_ptr = indices.unsafe_ptr()

    def copy_worker(task_idx: Int) {imm}:
        var chunk_first = count * task_idx // worker_count
        var chunk_end = count * (task_idx + 1) // worker_count
        var left_out = first + left_offsets[task_idx]
        var right_out = first + total_left + right_offsets[task_idx]
        for i in range(left_counts[task_idx]):
            indices_ptr.unsafe_offset(left_out + i)[] = scratch[chunk_first + i]
        for i in range(right_counts[task_idx]):
            indices_ptr.unsafe_offset(right_out + i)[] = scratch[
                chunk_end - 1 - i
            ]

    parallelize(copy_worker, worker_count, worker_count)
    debug_assert["safe", _use_compiler_assume=True](
        total_left + total_right == count,
        "parallel SAH partition lost items",
    )
    out.split_idx = first + total_left
    comptime if use_precomputed_bounds:
        out.left_bounds = left_bounds
        out.right_bounds = right_bounds
    return out^


def _calculate_partition_bounds[
    frame: Frame
](
    indices: ImmSpan[UInt32, _],
    items: ImmSpan[BoundsItem[frame], _],
    first: Int,
    count: Int,
    split_idx: Int,
) -> BoundsPartitionResult[frame]:
    var out = BoundsPartitionResult[frame](split_idx)

    for offset in range(count):
        var item_idx = Int(indices.unsafe_get(first + offset))
        ref item = items.unsafe_get(item_idx)

        if first + offset < split_idx:
            _grow_partition_side(
                item,
                out.left_bounds,
                out.left_centroid_bounds,
            )
        else:
            _grow_partition_side(
                item,
                out.right_bounds,
                out.right_centroid_bounds,
            )

    return out^
