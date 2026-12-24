from max.algorithm import parallelize
from std.atomic import Atomic, Ordering
from std.sys import num_logical_cores, simd_width_of, size_of
from std.math import min, max, ceildiv, iota

from bajo.core import AABB, Frame
from bajo.bvh.cpu.build_method import CpuBvhBuildMethod
from bajo.bvh.constants import (
    MORTON_REFINEMENT_TILE_SIZE,
    MORTON_REFINEMENT_MIN_RUN,
)
from bajo.core.morton import morton3, morton_common_prefix
from ..parallel import _worker_count
from .builder import BinaryBoundsBvh
from .types import BoundsItem


comptime PARALLEL_LBVH_MIN_ITEMS = UInt32(4096)
comptime RADIX_LBVH_MIN_ITEMS = UInt32(16384)
comptime PARALLEL_RADIX_LBVH_MIN_ITEMS = UInt32(32768)
comptime INLINE_RADIX_SCRATCH_MIN_ITEMS = UInt32(131072)
comptime PARALLEL_RADIX_LBVH_MIN_LOGICAL_CORES = 16
comptime PARALLEL_LBVH_TASKS_PER_WORKER = 8
comptime PARALLEL_LBVH_MIN_TASK_ITEMS = 1024


@fieldwise_init
struct MortonItem(Comparable, TrivialRegisterPassable):
    var code: UInt32
    var item_idx: UInt32

    def __lt__(self, rhs: Self) -> Bool:
        return self.code < rhs.code


@fieldwise_init
struct LbvhFrontierTask(TrivialRegisterPassable):
    var node_idx: UInt32
    var first: Int
    var count: Int


def _radix_sort_morton_pass[
    shift: Int
](src: ImmSpan[MortonItem, _], dst: MutSpan[MortonItem, _]):
    var counts = Array[UInt32, 256](fill=0)
    for item in src:
        var bucket = Int((item.code >> UInt32(shift)) & UInt32(0xFF))
        counts[bucket] += 1

    var offsets = Array[Int, 256](fill=0)
    var offset = 0
    for bucket in range(256):
        offsets[bucket] = offset
        offset += Int(counts[bucket])

    for item in src:
        var bucket = Int((item.code >> UInt32(shift)) & UInt32(0xFF))
        dst[offsets[bucket]] = item
        offsets[bucket] += 1


def _radix_sort_morton_pairs(pairs: MutSpan[MortonItem, _]):
    var scratch = List[MortonItem](unsafe_uninit_length=len(pairs))
    _radix_sort_morton_pass[0](pairs, scratch)
    _radix_sort_morton_pass[8](scratch, pairs)
    _radix_sort_morton_pass[16](pairs, scratch)
    _radix_sort_morton_pass[24](scratch, pairs)


def _radix_sort_morton_pass_parallel[
    shift: Int
](
    src: ImmSpan[MortonItem, _],
    dst: MutSpan[MortonItem, _],
    counts: MutSpan[UInt32, _],
    offsets: MutSpan[Int, _],
    worker_count: Int,
):
    def histogram_worker(task_idx: Int) {imm}:
        var counts_base = task_idx * 256
        counts[counts_base : counts_base + 256].fill(0)

        var first = len(src) * task_idx // worker_count
        var end = len(src) * (task_idx + 1) // worker_count
        for i in range(first, end):
            var bucket = Int(
                (src.unsafe_get(i).code >> UInt32(shift)) & UInt32(0xFF)
            )
            counts[counts_base + bucket] += 1

    parallelize(histogram_worker, worker_count, worker_count)

    # Workers own contiguous input chunks. Assign each bucket's destinations
    # in worker order to retain the serial radix pass's stable ordering.
    var output_offset = 0
    for bucket in range(256):
        for worker_idx in range(worker_count):
            var count_idx = worker_idx * 256 + bucket
            offsets[count_idx] = output_offset
            output_offset += Int(counts[count_idx])

    def scatter_worker(task_idx: Int) {imm}:
        var offsets_base = task_idx * 256
        var worker_offsets = Array[Int, 256](
            fill_with=lambda (bucket: Int) -> Int: offsets[
                offsets_base + bucket
            ]
        )

        var first = len(src) * task_idx // worker_count
        var end = len(src) * (task_idx + 1) // worker_count
        for i in range(first, end):
            var item = src.unsafe_get(i)
            var bucket = Int((item.code >> UInt32(shift)) & UInt32(0xFF))
            dst[worker_offsets[bucket]] = item
            worker_offsets[bucket] += 1

    parallelize(scatter_worker, worker_count, worker_count)


def _radix_sort_morton_pairs_parallel(
    pairs: MutSpan[MortonItem, _], worker_count: Int
):
    var scratch = List[MortonItem](unsafe_uninit_length=len(pairs))
    var counts = [UInt32(0) for _ in range(worker_count * 256)]
    var offsets = [Int(0) for _ in range(worker_count * 256)]
    _radix_sort_morton_pass_parallel[0](
        pairs, scratch, counts, offsets, worker_count
    )
    _radix_sort_morton_pass_parallel[8](
        scratch, pairs, counts, offsets, worker_count
    )
    _radix_sort_morton_pass_parallel[16](
        pairs, scratch, counts, offsets, worker_count
    )
    _radix_sort_morton_pass_parallel[24](
        scratch, pairs, counts, offsets, worker_count
    )


def _radix_sort_morton_storage_pass[
    shift: Int
](
    mut storage: List[MortonItem],
    count: Int,
    src_base: Int,
    dst_base: Int,
    mut counts: List[UInt32],
    mut offsets: List[Int],
    worker_count: Int,
):
    def histogram_worker(task_idx: Int) {imm, mut counts}:
        var counts_base = task_idx * 256
        counts[counts_base : counts_base + 256].fill(0)
        var first = count * task_idx // worker_count
        var end = count * (task_idx + 1) // worker_count
        for i in range(first, end):
            var bucket = Int(
                (storage.unsafe_get(src_base + i).code >> UInt32(shift))
                & UInt32(0xFF)
            )
            counts.unsafe_get(counts_base + bucket) += 1

    parallelize(histogram_worker, worker_count, worker_count)
    var output_offset = 0
    for bucket in range(256):
        for worker_idx in range(worker_count):
            var idx = worker_idx * 256 + bucket
            offsets.unsafe_get(idx) = output_offset
            output_offset += Int(counts.unsafe_get(idx))

    def scatter_worker(task_idx: Int) {imm, mut storage}:
        var offsets_base = task_idx * 256
        var worker_offsets = Array[Int, 256](
            fill_with=lambda (bucket: Int) -> Int: offsets.unsafe_get(
                offsets_base + bucket
            )
        )
        var first = count * task_idx // worker_count
        var end = count * (task_idx + 1) // worker_count
        for i in range(first, end):
            var item = storage.unsafe_get(src_base + i)
            var bucket = Int((item.code >> UInt32(shift)) & UInt32(0xFF))
            storage.unsafe_get(dst_base + worker_offsets[bucket]) = item
            worker_offsets[bucket] += 1

    parallelize(scatter_worker, worker_count, worker_count)


def _radix_sort_morton_pairs_inline_scratch(
    mut storage: List[MortonItem], count: Int, worker_count: Int
):
    var counts = [UInt32(0) for _ in range(worker_count * 256)]
    var offsets = [Int(0) for _ in range(worker_count * 256)]
    _radix_sort_morton_storage_pass[0](
        storage, count, 0, count, counts, offsets, worker_count
    )
    _radix_sort_morton_storage_pass[8](
        storage, count, count, 0, counts, offsets, worker_count
    )
    _radix_sort_morton_storage_pass[16](
        storage, count, 0, count, counts, offsets, worker_count
    )
    _radix_sort_morton_storage_pass[24](
        storage, count, count, 0, counts, offsets, worker_count
    )
    storage.shrink(count)


def _common_prefix(pairs: ImmSpan[MortonItem, _], i: Int, j: Int) -> Int:
    if j < 0 or j >= len(pairs):
        return -1
    var a = pairs.unsafe_get(i).code
    var b = pairs.unsafe_get(j).code
    return morton_common_prefix(a, UInt32(i), b, UInt32(j))


def _lbvh_find_split(
    pairs: ImmSpan[MortonItem, _],
    first: Int,
    last: Int,
) -> Int:
    debug_assert["safe", _use_compiler_assume=True](
        0 <= first <= last < len(pairs),
        "LBVH split range is invalid",
    )
    var node_prefix = _common_prefix(pairs, first, last)
    var split = first
    var step = last - first
    while step > 1:
        step = (step + 1) >> 1
        var new_split = split + step
        if new_split < last:
            var split_prefix = _common_prefix(pairs, first, new_split)
            if split_prefix > node_prefix:
                split = new_split
    return split


@inline(.always)
def _has_refinable_morton_run(pairs: ImmSpan[MortonItem, _]) -> Bool:
    """Sorted endpoints identify eight equal codes without per-tile scheduling.
    """
    comptime assert size_of[MortonItem]() == 2 * size_of[UInt32]()
    comptime width = max(2, simd_width_of[DType.uint32]())
    comptime items_per_vector = width // 2
    comptime even = (iota[.uint32, width]() & UInt32(1)).eq(0)
    var words = pairs.unsafe_ptr().unsafe_bitcast[UInt32]()
    comptime run_gap = MORTON_REFINEMENT_MIN_RUN - 1
    var i = run_gap
    while i + items_per_vector <= len(pairs):
        var current = words.unsafe_load[width=width](i * 2)
        var previous = words.unsafe_load[width=width]((i - run_gap) * 2)
        if (current.eq(previous) & even).reduce_or():
            return True
        i += items_per_vector
    while i < len(pairs):
        if pairs.unsafe_get(i).code == pairs.unsafe_get(i - run_gap).code:
            return True
        i += 1
    return False


def refine_morton_pairs[
    tile_size: Int, frame: Frame
](mut pairs: List[MortonItem], items: ImmSpan[BoundsItem[frame], _]):
    """Reorder equal-code runs by local centroid Morton order in bounded tiles.

    Coarse codes and stable equal-centroid ties are preserved. Tiles are disjoint
    and workers need only fixed stack scratch; no per-run heap allocation.
    """
    comptime assert tile_size == 128 or tile_size == 256
    if not _has_refinable_morton_run(pairs):
        return

    def refine_tile(task: Int) {imm, mut pairs}:
        var first = task * tile_size
        var end = min(first + tile_size, len(pairs))
        var head = first
        comptime assert tile_size > 0
        var keys = Array[UInt64, tile_size](uninitialized=True)
        var saved = Array[MortonItem, tile_size](uninitialized=True)
        while head < end:
            var last = head + 1
            var code = pairs.unsafe_get(head).code
            while last < end and pairs.unsafe_get(last).code == code:
                last += 1
            if last - head >= MORTON_REFINEMENT_MIN_RUN:
                var bounds = AABB[frame].invalid()
                for i in range(head, last):
                    bounds.grow(
                        items.unsafe_get(
                            Int(pairs.unsafe_get(i).item_idx)
                        ).centroid
                    )
                var inverse = bounds.extent().safe_inv()
                for i in range(head, last):
                    var pair = pairs.unsafe_get(i)
                    var c = (
                        items.unsafe_get(Int(pair.item_idx)).centroid
                        - bounds._min
                    ) * inverse
                    keys[i - head] = (
                        UInt64(morton3(c.x, c.y, c.z)) << 8
                    ) | UInt64(i - head)
                    saved[i - head] = pair
                sort(Span(unsafe_ptr=keys.ptr(), length=last - head))
                for i in range(last - head):
                    pairs.unsafe_get(head + i) = saved[
                        Int(keys[i] & UInt64(255))
                    ]
            head = last

    var tiles = ceildiv(len(pairs), tile_size)
    if len(pairs) >= Int(PARALLEL_LBVH_MIN_ITEMS):
        parallelize(refine_tile, tiles, _worker_count(len(pairs)))
    else:
        for tile in range(tiles):
            refine_tile(tile)


def _sorted_morton_pairs[
    frame: Frame,
    leaf_size: Int,
    method: CpuBvhBuildMethod,
    hploc_microleaf_size: Int,
](
    builder: BinaryBoundsBvh[frame, leaf_size, method, hploc_microleaf_size],
    precomputed_centroid_bounds: AABB[frame],
) -> List[MortonItem]:
    """Generate stable sorted Morton/item pairs for linear CPU builders."""
    debug_assert["safe", _use_compiler_assume=True](builder.item_count > 0)
    var item_count = Int(builder.item_count)
    var centroid_bounds = precomputed_centroid_bounds
    if centroid_bounds._min.x[0] > centroid_bounds._max.x[0]:
        for item in builder.items:
            centroid_bounds.grow(item.centroid)

    var extent = centroid_bounds.extent()
    var inv = extent.safe_inv()
    var use_inline_scratch = (
        UInt32(item_count) >= INLINE_RADIX_SCRATCH_MIN_ITEMS
        and num_logical_cores() >= PARALLEL_RADIX_LBVH_MIN_LOGICAL_CORES
    )
    var storage_count = item_count * (2 if use_inline_scratch else 1)
    var pairs: List[MortonItem]
    var use_parallel_build = builder.item_count >= PARALLEL_LBVH_MIN_ITEMS
    if use_parallel_build:
        pairs = List[MortonItem](unsafe_uninit_length=storage_count)
        var worker_count = _worker_count(item_count)

        def morton_worker(task_idx: Int) {imm, mut pairs}:
            var first = item_count * task_idx // worker_count
            var end = item_count * (task_idx + 1) // worker_count
            for i in range(first, end):
                ref item = builder.items[i]
                var centroid = item.centroid
                var c = (centroid - centroid_bounds._min) * inv
                pairs[i] = MortonItem(morton3(c.x, c.y, c.z), UInt32(i))

        parallelize(morton_worker, worker_count, worker_count)
    else:
        pairs = List[MortonItem](capacity=storage_count)
        for i, item in enumerate(builder.items):
            var centroid = item.centroid
            var c = (centroid - centroid_bounds._min) * inv
            pairs.append(MortonItem(morton3(c.x, c.y, c.z), UInt32(i)))
    if builder.item_count >= RADIX_LBVH_MIN_ITEMS:
        var radix_worker_count = _worker_count(item_count)
        if (
            builder.item_count >= PARALLEL_RADIX_LBVH_MIN_ITEMS
            and num_logical_cores() >= PARALLEL_RADIX_LBVH_MIN_LOGICAL_CORES
        ):
            if use_inline_scratch:
                _radix_sort_morton_pairs_inline_scratch(
                    pairs, item_count, radix_worker_count
                )
            else:
                _radix_sort_morton_pairs_parallel(pairs, radix_worker_count)
        else:
            _radix_sort_morton_pairs(pairs)
    else:
        sort(pairs)
    refine_morton_pairs[MORTON_REFINEMENT_TILE_SIZE](pairs, builder.items)
    return pairs^


def _build_lbvh[
    frame: Frame,
    leaf_size: Int,
    method: CpuBvhBuildMethod,
    hploc_microleaf_size: Int,
](
    mut builder: BinaryBoundsBvh[
        frame, leaf_size, method, hploc_microleaf_size
    ],
    precomputed_centroid_bounds: AABB[frame],
):
    """Build a binary LBVH using sorted Morton codes over item centers."""
    var pairs = _sorted_morton_pairs[
        frame,
        leaf_size,
        method,
        hploc_microleaf_size,
    ](builder, precomputed_centroid_bounds)
    var item_count = len(pairs)
    var use_parallel_build = builder.item_count >= PARALLEL_LBVH_MIN_ITEMS
    if not use_parallel_build:
        for i, pair in enumerate(pairs):
            builder.item_indices[i] = pair.item_idx

    debug_assert["safe", _use_compiler_assume=True](
        len(pairs) == item_count,
        "LBVH Morton pair count does not match item count",
    )
    debug_assert["safe", _use_compiler_assume=True](
        len(builder.item_indices) == item_count
        and len(builder.items) == item_count,
        "LBVH builder arrays have inconsistent lengths",
    )
    if use_parallel_build:
        _build_lbvh_parallel(builder, pairs)
    else:
        _ = _build_lbvh_recursive[
            frame, leaf_size, method, hploc_microleaf_size
        ](builder, pairs, 0, 0, item_count)


@inline(.always)
def _build_lbvh_leaf[
    frame: Frame,
    leaf_size: Int,
    method: CpuBvhBuildMethod,
    hploc_microleaf_size: Int,
](
    mut builder: BinaryBoundsBvh[
        frame, leaf_size, method, hploc_microleaf_size
    ],
    node_idx: UInt32,
    first: Int,
    count: Int,
) -> AABB[frame]:
    ref leaf = builder.nodes[Int(node_idx)]
    leaf.set_leaf(UInt32(first), UInt32(count))
    leaf.aabb = AABB[frame].invalid()
    for i in range(count):
        var item_idx = Int(builder.item_indices[first + i])
        builder.items[item_idx].grow_into(leaf.aabb)
    return leaf.aabb


def _build_lbvh_recursive[
    frame: Frame,
    leaf_size: Int,
    method: CpuBvhBuildMethod,
    hploc_microleaf_size: Int,
](
    mut builder: BinaryBoundsBvh[
        frame, leaf_size, method, hploc_microleaf_size
    ],
    pairs: ImmSpan[MortonItem, _],
    node_idx: UInt32,
    first: Int,
    count: Int,
) -> AABB[frame]:
    debug_assert["safe", _use_compiler_assume=True](
        first >= 0
        and count > 0
        and first <= len(pairs)
        and count <= len(pairs) - first,
        "LBVH recursive range is outside Morton pairs",
    )
    debug_assert["safe", _use_compiler_assume=True](
        Int(node_idx) < len(builder.nodes),
        "LBVH node index is outside builder nodes",
    )
    if count <= leaf_size:
        return _build_lbvh_leaf(builder, node_idx, first, count)

    var last = first + count - 1
    var split = _lbvh_find_split(pairs, first, last)
    var left_count = split - first + 1
    var right_count = count - left_count
    var left_child_idx = builder.allocate_children()
    var left_bounds = _build_lbvh_recursive(
        builder,
        pairs,
        left_child_idx,
        first,
        left_count,
    )
    var right_bounds = _build_lbvh_recursive(
        builder,
        pairs,
        left_child_idx + 1,
        split + 1,
        right_count,
    )
    ref node = builder.nodes[Int(node_idx)]
    node.set_internal(left_child_idx)
    node.aabb = AABB.merge(left_bounds, right_bounds)
    return node.aabb


def _build_lbvh_parallel[
    frame: Frame,
    leaf_size: Int,
    method: CpuBvhBuildMethod,
    hploc_microleaf_size: Int,
](
    mut builder: BinaryBoundsBvh[
        frame, leaf_size, method, hploc_microleaf_size
    ],
    pairs: ImmSpan[MortonItem, _],
):
    var max_nodes = Int(builder.item_count * 2 - 1)
    builder.nodes.resize(unsafe_uninit_length=max_nodes)
    var worker_count = _worker_count(Int(builder.item_count))
    var target_tasks = worker_count * PARALLEL_LBVH_TASKS_PER_WORKER
    var max_task_items = max(
        leaf_size,
        max(
            PARALLEL_LBVH_MIN_TASK_ITEMS,
            ceildiv(Int(builder.item_count), target_tasks),
        ),
    )
    var frontier = List[LbvhFrontierTask](capacity=target_tasks)
    _collect_lbvh_frontier(
        builder,
        pairs,
        0,
        0,
        len(pairs),
        max_task_items,
        frontier,
    )

    # All frontier roots and their ancestors precede nodes allocated by workers.
    var frontier_node_limit = builder.nodes_used
    var next_node = [builder.nodes_used]

    def worker(task_idx: Int) {imm, mut builder, mut next_node}:
        var task = frontier[task_idx]
        for i in range(task.first, task.first + task.count):
            builder.item_indices[i] = pairs[i].item_idx
        _ = _build_lbvh_recursive_parallel(
            builder,
            pairs,
            task.node_idx,
            task.first,
            task.count,
            next_node.ptr(),
        )

    var task_count = len(frontier)
    if task_count > 0:
        parallelize(worker, task_count, _worker_count(task_count))

    builder.nodes_used = next_node[0]
    _ = _refit_lbvh_frontier(builder, 0, frontier_node_limit)
    builder.nodes.shrink(Int(builder.nodes_used))


def _collect_lbvh_frontier[
    frame: Frame,
    leaf_size: Int,
    method: CpuBvhBuildMethod,
    hploc_microleaf_size: Int,
](
    mut builder: BinaryBoundsBvh[
        frame, leaf_size, method, hploc_microleaf_size
    ],
    pairs: ImmSpan[MortonItem, _],
    node_idx: UInt32,
    first: Int,
    count: Int,
    max_task_items: Int,
    mut frontier: List[LbvhFrontierTask],
):
    # Morton prefixes can have very different populations at the same depth.
    # Bound each task's item count instead of stopping at a fixed tree depth.
    if count <= max_task_items:
        frontier.append(LbvhFrontierTask(node_idx, first, count))
        return

    var last = first + count - 1
    var split = _lbvh_find_split(pairs, first, last)
    var left_count = split - first + 1
    var left_child_idx = builder.allocate_children()
    builder.nodes[Int(node_idx)].set_internal(left_child_idx)
    _collect_lbvh_frontier(
        builder,
        pairs,
        left_child_idx,
        first,
        left_count,
        max_task_items,
        frontier,
    )
    _collect_lbvh_frontier(
        builder,
        pairs,
        left_child_idx + 1,
        split + 1,
        count - left_count,
        max_task_items,
        frontier,
    )


def _build_lbvh_recursive_parallel[
    frame: Frame,
    leaf_size: Int,
    method: CpuBvhBuildMethod,
    hploc_microleaf_size: Int,
](
    mut builder: BinaryBoundsBvh[
        frame, leaf_size, method, hploc_microleaf_size
    ],
    pairs: ImmSpan[MortonItem, _],
    node_idx: UInt32,
    first: Int,
    count: Int,
    next_node: MutPointer[UInt32, _],
) -> AABB[frame]:
    if count <= leaf_size:
        return _build_lbvh_leaf(builder, node_idx, first, count)

    var last = first + count - 1
    var split = _lbvh_find_split(pairs, first, last)
    var left_count = split - first + 1
    var left_child_idx = Atomic.fetch_add[ordering=Ordering.relaxed](
        next_node, UInt32(2)
    )
    var left_bounds = _build_lbvh_recursive_parallel(
        builder, pairs, left_child_idx, first, left_count, next_node
    )
    var right_bounds = _build_lbvh_recursive_parallel(
        builder,
        pairs,
        left_child_idx + 1,
        split + 1,
        count - left_count,
        next_node,
    )
    ref node = builder.nodes[Int(node_idx)]
    node.set_internal(left_child_idx)
    node.aabb = AABB.merge(left_bounds, right_bounds)
    return node.aabb


def _refit_lbvh_frontier[
    frame: Frame,
    leaf_size: Int,
    method: CpuBvhBuildMethod,
    hploc_microleaf_size: Int,
](
    mut builder: BinaryBoundsBvh[
        frame, leaf_size, method, hploc_microleaf_size
    ],
    node_idx: UInt32,
    frontier_node_limit: UInt32,
) -> AABB[frame]:
    var source_node = builder.nodes[Int(node_idx)]
    if source_node.is_leaf():
        return source_node.aabb
    # Worker-built subtrees already have valid bounds. Only refit the ancestors
    # created while splitting the frontier, whose children predate this limit.
    if source_node.left_child() >= frontier_node_limit:
        return source_node.aabb
    var left_idx = source_node.left_child()
    var left_bounds = _refit_lbvh_frontier(
        builder, left_idx, frontier_node_limit
    )
    var right_bounds = _refit_lbvh_frontier(
        builder, left_idx + 1, frontier_node_limit
    )
    ref node = builder.nodes[Int(node_idx)]
    node.aabb = AABB.merge(left_bounds, right_bounds)
    return node.aabb
