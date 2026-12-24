"""Allocation-free device-input updates for the preorder spatial forest.

Small updates use one block; larger bounds and mesh updates validate and refit
across blocks. Larger rebuilds sort tiles and merge their exact orders
across blocks before refitting. Updates retain
every published address, need no host geometry transfer and support capture. Rebuild sorts leaf IDs by X centroid within each independent
root, then refits the retained balanced skeleton. Group membership stays fixed.
"""

from layout import TileTensor, Coord, Idx, row_major
from max.gpu.host import DeviceContext, DeviceBuffer
from bajo.gpu.buffers import _device_span
from max.gpu import global_idx, thread_idx, block_idx, block_dim, grid_dim
from max.gpu.primitives import block
from max.gpu.sync import barrier
from max.gpu.memory import AddressSpace
from std.memory import stack_allocation, bitcast
from std.atomic import Atomic, Ordering
from std.bit import log2_floor, pop_count
from std.sys.info import is_nvidia_gpu
from std.math import min, max, ceildiv, iota
from std.sys.intrinsics import masked_load, masked_store
from std.utils.numerics import isfinite
from bajo.bvh.constants import EMPTY_LANE

comptime UPDATE_BLOCK_SIZE = 256


@inline(.always)
def _merge_bounds_records(
    bounds: MutSpan[Float32, _], node: Int, left: Int, right: Int
):
    var ptr = bounds.unsafe_ptr()
    var a = ptr.unsafe_load[width=4, alignment=4](left * 6)
    var b = ptr.unsafe_load[width=4, alignment=4](right * 6)
    var low = SIMD[.bool, 4](True, True, True, False).select(
        min(a, b), max(a, b)
    )
    var high = max(
        ptr.unsafe_load[width=2](left * 6 + 4),
        ptr.unsafe_load[width=2](right * 6 + 4),
    )
    ptr.unsafe_store[width=4, alignment=4](node * 6, low)
    ptr.unsafe_store[width=2](node * 6 + 4, high)


@inline(.never)
def refit_forest[
    block_size: Int
](
    items: ImmSpan[Float32, _],
    bounds: MutSpan[Float32, _],
    nodes: ImmSpan[UInt32, _],
):
    var node_fields = TileTensor(nodes, row_major(len(nodes) // 2, 2))
    var node_bounds = TileTensor(
        bounds, row_major(Coord(len(bounds) // 6, Idx[6]))
    )
    var lane = Int(thread_idx.x)
    var count = len(nodes) // 2
    for node in range(lane, count, block_size):
        var item = node_fields[node, 1]
        if item != EMPTY_LANE:
            var item_bounds = TileTensor(
                ptr=items.unsafe_ptr(),
                layout=row_major(Coord(Int(item) + 1, Idx[6])),
            )
            var output = node_bounds[node, :]
            output.copy_from(item_bounds[Int(item), :])
    barrier()
    # Each lane first merges complete subtrees in its contiguous node slice.
    # Reverse preorder makes children ready before their parent. No lane reads
    # another slice until the barrier; only slice-crossing ancestors remain.
    var chunk = ceildiv(count, block_size)
    # Tiny slices do not amortize the extra merge pass and barrier.
    var sliced = count > block_size * 4
    var begin = min(lane * chunk, count) if sliced else lane
    var end = min(begin + chunk, count) if sliced else count
    var step = 1 if sliced else block_size
    if sliced:
        for node in range(end - 1, begin - 1, -1):
            if (
                node_fields[node, 1] == EMPTY_LANE
                and Int(node_fields[node, 0]) <= end
            ):
                var left = node + 1
                var right = Int(node_fields[left, 0])
                _merge_bounds_records(bounds, node, left, right)
        barrier()
    # The retained median skeleton has ceil(log2(leaf_count)) height. Its
    # preorder span is 2*leaf_count-1, so span ranges identify ready levels
    # without scratch allocation or a host dependency. Rebuild retains it.
    var previous = UInt64(1)
    var limit = UInt64(3)
    while previous < UInt64(count):
        var node = begin
        while node < end:
            var escape = Int(node_fields[node, 0])
            if sliced and escape <= end:
                # This entire subtree was already merged by this lane.
                node = escape
                continue
            var span = UInt64(node_fields[node, 0]) - UInt64(node)
            if span > previous and span <= limit:
                var left = node + 1
                var right = Int(node_fields[left, 0])
                _merge_bounds_records(bounds, node, left, right)
            node += step
        barrier()
        previous = limit
        limit = limit * 2 + 1


def centroid_order_key(lo: Float32, hi: Float32) -> UInt64:
    """Encode the exact finite endpoint sum, with both zeros comparing equal."""
    var center = Float64(lo) + Float64(hi)
    var bits = bitcast[.uint64](center)
    if center == 0.0:
        bits = 0
    comptime sign = UInt64(0x8000000000000000)
    return ~bits if (bits & sign) != 0 else bits ^ sign


def _rebuild_key[
    cached_keys: Bool
](items: ImmSpan[Float32, _], item: UInt32) -> UInt64:
    if item == EMPTY_LANE:
        return UInt64.max
    comptime if cached_keys:
        return (
            items.unsafe_ptr()
            .unsafe_bitcast[UInt64]()
            .unsafe_load(len(items) // 8 * 3 + Int(item))
        )
    else:
        var item_bounds = TileTensor(
            ptr=items.unsafe_ptr(), layout=row_major(Int(item) + 1, 6)
        )
        return centroid_order_key(
            item_bounds[Int(item), 0], item_bounds[Int(item), 3]
        )


def _item_less[
    cached_keys: Bool = False
](items: ImmSpan[Float32, _], a: UInt32, b: UInt32) -> Bool:
    var ka = _rebuild_key[cached_keys](items, a)
    var kb = _rebuild_key[cached_keys](items, b)
    return ka < kb or (ka == kb and a < b)


@inline(.never)
def reorder_forest[
    block_size: Int, cached_keys: Bool = False
](
    items: ImmSpan[Float32, _],
    nodes: MutSpan[UInt32, _],
    order: MutSpan[UInt32, _],
):
    var node_fields = TileTensor(nodes, row_major(len(nodes) // 2, 2))
    var lane = Int(thread_idx.x)
    var root = 0
    while root < len(nodes) // 2:
        var end = Int(node_fields[root, 0])
        var count = (end - root + 1) // 2
        var padded = 1
        while padded < count:
            padded *= 2
        # A full binary subtree has 2*count-1 nodes, enough retained scratch
        # for next-power-of-two padding, including singleton group roots.
        var leaf_base = UInt32(0)
        var perfect = (count & (count - 1)) == 0
        var height = Int(log2_floor(UInt32(count)))
        if perfect:
            # Preorder leaf i is 2*i + height - popcount(i) from the root.
            for i in range(lane, count, block_size):
                var node = root + 2 * i + height - Int(pop_count(UInt32(i)))
                order[root + i] = node_fields[node, 1]
        else:
            for begin in range(root, end, block_size):
                var node = begin + lane
                var item = EMPTY_LANE
                if node < end:
                    item = node_fields[node, 1]
                var valid = UInt32(item != EMPTY_LANE)
                var rank = block.prefix_sum[
                    block_size=block_size, exclusive=True
                ](valid)
                if valid != 0:
                    order[root + Int(leaf_base + rank)] = item
                leaf_base += block.sum[block_size=block_size, broadcast=True](
                    valid
                )
        for i in range(count + lane, padded, block_size):
            order[root + i] = EMPTY_LANE
        barrier()
        # Retained rebuilds often preserve centroid order. Check current inputs,
        # including ID tie breaking, before paying for the sorting network.
        var inverted = False
        for i in range(lane + 1, count, block_size):
            inverted |= _item_less[cached_keys](
                items, order[root + i], order[root + i - 1]
            )
        if (
            block.sum[block_size=block_size, broadcast=True](UInt32(inverted))
            == 0
        ):
            root = end
            continue
        var size = 2
        while size <= padded:
            var stride = size // 2
            while stride > 0:
                for i in range(lane, padded, block_size):
                    var partner = i ^ stride
                    if partner > i:
                        var a = order[root + i]
                        var b = order[root + partner]
                        var ascending = (i & size) == 0
                        if _item_less[cached_keys](
                            items, b, a
                        ) if ascending else _item_less[cached_keys](
                            items, a, b
                        ):
                            order[root + i] = b
                            order[root + partner] = a
                barrier()
                stride //= 2
            size *= 2
        leaf_base = 0
        if perfect:
            for i in range(lane, count, block_size):
                var node = root + 2 * i + height - Int(pop_count(UInt32(i)))
                node_fields[node, 1] = order[root + i]
        else:
            for begin in range(root, end, block_size):
                var node = begin + lane
                var valid = UInt32(0)
                if node < end:
                    valid = UInt32(node_fields[node, 1] != EMPTY_LANE)
                var rank = block.prefix_sum[
                    block_size=block_size, exclusive=True
                ](valid)
                if valid != 0:
                    node_fields[node, 1] = order[root + Int(leaf_base + rank)]
                leaf_base += block.sum[block_size=block_size, broadcast=True](
                    valid
                )
        barrier()
        root = end


def reorder_mesh_kernel[
    block_size: Int
](
    items: ImmSpan[Float32, ImmUnsafeUntrackedOrigin],
    nodes: MutSpan[UInt32, MutUnsafeUntrackedOrigin],
    order: MutSpan[UInt32, MutUnsafeUntrackedOrigin],
    status: ImmSpan[UInt32, ImmUnsafeUntrackedOrigin],
):
    # Prior validation covers all geometry before any published leaf ID changes.
    if status[0] == 0:
        reorder_forest[block_size, True](items, nodes, order)
    # Reordering shares scratch with parent-arrival counters. Clear it before
    # the following multi-block merge; preserve rejected-input status.
    var lane = Int(thread_idx.x)
    for i in range(lane, len(order), block_size):
        order[i] = 0


def reorder_bounds_kernel[
    block_size: Int
](
    items: ImmSpan[Float32, ImmUnsafeUntrackedOrigin],
    nodes: MutSpan[UInt32, MutUnsafeUntrackedOrigin],
    order: MutSpan[UInt32, MutUnsafeUntrackedOrigin],
    status: ImmSpan[UInt32, ImmUnsafeUntrackedOrigin],
):
    if status[0] == 0:
        reorder_forest[block_size](items, nodes, order)
    # Sorting shares scratch with parent-arrival counters. Reset every word
    # before the following multi-block publication, even after rejection.
    for i in range(Int(thread_idx.x), len(order), block_size):
        order[i] = 0


def _begin_single_block_update[
    block_size: Int
](status: MutSpan[UInt32, _]) -> Bool:
    """Reject malformed launches before mutation and mark updates pending."""
    comptime assert (
        block_size >= 32
        and block_size <= 1024
        and (block_size & (block_size - 1)) == 0
    )
    if (
        Int(block_dim.x) != block_size
        or Int(block_dim.y) != 1
        or Int(block_dim.z) != 1
        or Int(grid_dim.x) != 1
        or Int(grid_dim.y) != 1
        or Int(grid_dim.z) != 1
    ):
        if global_idx.x == 0 and global_idx.y == 0 and global_idx.z == 0:
            status[0] = 1
        return False
    var lane = Int(thread_idx.x)
    if lane == 0:
        status[0] = 1
    return True


@inline(.always)
def _bounds_record_valid(
    lo: SIMD[.float32, 4], tail: SIMD[.float32, 2]
) -> Bool:
    # The six-word record needs no padding or read beyond its final endpoint.
    var hi = lo.shuffle[3, 4, 5, 6](tail.join(SIMD[.float32, 2](0)))
    var valid = isfinite(lo) & isfinite(hi) & lo.le(hi)
    return (valid | SIMD[.bool, 4](False, False, False, True)).reduce_and()


def bounds_update_kernel[
    rebuild: Bool, block_size: Int = UPDATE_BLOCK_SIZE
](
    input: ImmSpan[Float32, ImmUnsafeUntrackedOrigin],
    items: MutSpan[Float32, MutUnsafeUntrackedOrigin],
    bounds: MutSpan[Float32, MutUnsafeUntrackedOrigin],
    nodes: MutSpan[UInt32, MutUnsafeUntrackedOrigin],
    order: MutSpan[UInt32, MutUnsafeUntrackedOrigin],
    status: MutSpan[UInt32, MutUnsafeUntrackedOrigin],
):
    var input_bounds = TileTensor(input, row_major(len(input) // 6, 6))
    if not _begin_single_block_update[block_size](status):
        return
    var lane = Int(thread_idx.x)
    var invalid = False
    for item in range(lane, len(input) // 6, block_size):
        invalid |= not _bounds_record_valid(
            input_bounds.load[width=4, alignment=4](Coord(item, 0)),
            input_bounds.load[width=2](Coord(item, 4)),
        )
    if block.sum[block_size=block_size, broadcast=True](UInt32(invalid)) != 0:
        return
    # Validation completes before any geometry or topology buffer is mutated.
    for i in range(lane, len(input), block_size):
        items[i] = input[i]
    barrier()
    comptime if rebuild:
        reorder_forest[block_size](items, nodes, order)
    refit_forest[block_size](items, bounds, nodes)
    if lane == 0:
        status[0] = 0


def mesh_update_kernel[
    rebuild: Bool, block_size: Int = UPDATE_BLOCK_SIZE
](
    input: ImmSpan[Float32, ImmUnsafeUntrackedOrigin],
    points: MutSpan[Float32, MutUnsafeUntrackedOrigin],
    indices: ImmSpan[UInt32, ImmUnsafeUntrackedOrigin],
    items: MutSpan[Float32, MutUnsafeUntrackedOrigin],
    bounds: MutSpan[Float32, MutUnsafeUntrackedOrigin],
    nodes: MutSpan[UInt32, MutUnsafeUntrackedOrigin],
    order: MutSpan[UInt32, MutUnsafeUntrackedOrigin],
    status: MutSpan[UInt32, MutUnsafeUntrackedOrigin],
):
    var vertices = TileTensor(input, row_major(len(input) // 3, 3))
    var triangles = TileTensor(indices, row_major(len(indices) // 3, 3))
    var item_bounds = TileTensor(items, row_major(len(indices) // 3, 6))
    if not _begin_single_block_update[block_size](status):
        return
    var lane = Int(thread_idx.x)
    var invalid = False
    for i in range(lane, len(input), block_size):
        invalid |= not isfinite(input[i])
    if block.sum[block_size=block_size, broadcast=True](UInt32(invalid)) != 0:
        return
    for face in range(lane, len(indices) // 3, block_size):
        comptime for axis in range(3):
            var lo = vertices[Int(triangles[face, 0]), axis]
            var hi = lo
            comptime for corner in range(1, 3):
                var value = vertices[Int(triangles[face, corner]), axis]
                lo = min(lo, value)
                hi = max(hi, value)
            item_bounds[face, axis] = lo
            item_bounds[face, axis + 3] = hi
    for i in range(lane, len(input), block_size):
        points[i] = input[i]
    barrier()
    comptime if rebuild:
        reorder_forest[block_size](items, nodes, order)
    refit_forest[block_size](items, bounds, nodes)
    if lane == 0:
        status[0] = 0


def velocity_update_kernel[
    checked: Bool, block_size: Int = UPDATE_BLOCK_SIZE
](
    input: ImmSpan[Float32, ImmUnsafeUntrackedOrigin],
    velocities: MutSpan[Float32, MutUnsafeUntrackedOrigin],
    status: MutSpan[UInt32, MutUnsafeUntrackedOrigin],
):
    if not _begin_single_block_update[block_size](status):
        return
    var lane = Int(thread_idx.x)
    var invalid = False
    for i in range(lane, len(input), block_size):
        invalid |= not isfinite(input.unsafe_ptr().unsafe_load(i))
    if block.sum[block_size=block_size, broadcast=True](UInt32(invalid)) != 0:
        return
    for i in range(lane, len(velocities), block_size):
        velocities.unsafe_ptr().unsafe_store(
            i,
            input.unsafe_ptr().unsafe_load(i) if len(input) > 0 else 0.0,
        )
    barrier()
    if lane == 0:
        status[0] = 0


def validate_velocity_blocks[
    block_size: Int, width: SIMDLength = 1
](
    input: ImmSpan[Float32, ImmUnsafeUntrackedOrigin],
    counters: MutSpan[UInt32, MutUnsafeUntrackedOrigin],
    status: MutSpan[UInt32, MutUnsafeUntrackedOrigin],
):
    """Validate width adjacent components per lane, then publish one status.

    For width>1, input must be aligned to width*4 bytes. Every tail component
    is checked separately. Only the last arrival publishes status; no block spins.
    """
    comptime assert width <= 8
    comptime AtomicU32 = Atomic[
        UInt32, scope="device" if is_nvidia_gpu() else ""
    ]
    var i = Int(global_idx.x) * width
    var invalid: Bool
    if i + width <= len(input):
        var values = input.unsafe_ptr().unsafe_load[
            width=width, alignment=width * 4
        ](i)
        invalid = not isfinite(values).reduce_and()
    else:
        var valid = (iota[.int, width]() + i).lt(len(input))
        var values = masked_load(
            input.unsafe_ptr().unsafe_offset(i), valid, SIMD[.float32, width](0)
        )
        invalid = not isfinite(values).reduce_and()
    var rejected = block.sum[block_size=block_size, broadcast=True](
        UInt32(invalid)
    )
    if thread_idx.x == 0:
        var arrivals = counters.unsafe_ptr()
        var rejection = counters.unsafe_ptr().unsafe_offset(1)
        if rejected != 0:
            AtomicU32.store[ordering=Ordering.relaxed](rejection, UInt32(1))
        var previous = AtomicU32.fetch_add[ordering=Ordering.acquire_release](
            arrivals, UInt32(1)
        )
        if previous == UInt32(grid_dim.x) - 1:
            # The acquire/release arrival chain observes every rejection store.
            # Only the last block publishes status; the next launch copies.
            # Reset counters after all arrivals for the next serialized update.
            status[0] = AtomicU32.load[ordering=Ordering.relaxed](rejection)
            AtomicU32.store[ordering=Ordering.relaxed](rejection, UInt32(0))
            AtomicU32.store[ordering=Ordering.release](arrivals, UInt32(0))


def publish_velocity_blocks[
    block_size: Int, width: SIMDLength = 1
](
    input: ImmSpan[Float32, ImmUnsafeUntrackedOrigin],
    velocities: MutSpan[Float32, MutUnsafeUntrackedOrigin],
    status: ImmSpan[UInt32, ImmUnsafeUntrackedOrigin],
):
    """Guarded copy after validation; both spans need width*4-byte alignment."""
    comptime assert width <= 8
    if status.unsafe_ptr().unsafe_load(0) != 0:
        return
    var i = Int(global_idx.x) * width
    if i + width <= len(velocities):
        velocities.unsafe_ptr().unsafe_store[width=width, alignment=width * 4](
            i,
            input.unsafe_ptr().unsafe_load[width=width, alignment=width * 4](i),
        )
    else:
        var valid = (iota[.int, width]() + i).lt(len(velocities))
        var values = masked_load(
            input.unsafe_ptr().unsafe_offset(i), valid, SIMD[.float32, width](0)
        )
        masked_store(values, velocities.unsafe_ptr().unsafe_offset(i), valid)


def clear_velocity_kernel(
    velocities: MutSpan[Float32, MutUnsafeUntrackedOrigin],
    status: MutSpan[UInt32, MutUnsafeUntrackedOrigin],
):
    var i = Int(global_idx.x)
    if i < len(velocities):
        velocities.unsafe_ptr().unsafe_store(i, 0.0)
    if i == 0:
        status[0] = 0


def _rebuild_leaf(
    nodes: ImmSpan[UInt32, _], root: Int, count: Int, ordinal: Int
) -> Int:
    var node_fields = TileTensor(nodes, row_major(len(nodes) // 2, 2))
    if (count & (count - 1)) == 0:
        return (
            root
            + 2 * ordinal
            + Int(log2_floor(UInt32(count)))
            - Int(pop_count(UInt32(ordinal)))
        )
    var node = root
    var rank = ordinal
    while node_fields[node, 1] == EMPTY_LANE:
        var left = node + 1
        var right = Int(node_fields[left, 0])
        var left_count = (right - left + 1) // 2
        if rank < left_count:
            node = left
        else:
            rank -= left_count
            node = right
    return node


def rebuild_tile_sort_kernel[
    cached_keys: Bool = True
](
    items: ImmSpan[Float32, ImmUnsafeUntrackedOrigin],
    nodes: ImmSpan[UInt32, ImmUnsafeUntrackedOrigin],
    tiles: ImmSpan[UInt32, ImmUnsafeUntrackedOrigin],
    output: MutSpan[UInt32, MutUnsafeUntrackedOrigin],
    status: ImmSpan[UInt32, ImmUnsafeUntrackedOrigin],
):
    var descriptors = TileTensor(tiles, row_major(len(tiles) // 3, 3))
    var node_fields = TileTensor(nodes, row_major(len(nodes) // 2, 2))
    if status[0] != 0:
        return
    # Each descriptor names one independent 256-leaf tile in a retained root.
    var tile = Int(block_idx.x)
    var root = Int(descriptors[tile, 0])
    var count = Int(descriptors[tile, 1])
    var begin = Int(descriptors[tile, 2])
    var lane = Int(thread_idx.x)
    var ids = stack_allocation[256, UInt32, address_space=.shared]()
    var keys = stack_allocation[256, UInt64, address_space=.shared]()
    var item = EMPTY_LANE
    var key = UInt64.max
    if begin + lane < count:
        item = node_fields[_rebuild_leaf(nodes, root, count, begin + lane), 1]
        key = _rebuild_key[cached_keys](items, item)
    ids.unsafe_offset(lane)[] = item
    keys.unsafe_offset(lane)[] = key
    barrier()
    var size = 2
    while size <= 256:
        var stride = size // 2
        while stride > 0:
            var partner = lane ^ stride
            if partner > lane:
                var a = ids.unsafe_offset(lane)[]
                var b = ids.unsafe_offset(partner)[]
                var ka = keys.unsafe_offset(lane)[]
                var kb = keys.unsafe_offset(partner)[]
                var ascending = (lane & size) == 0
                var swap = (kb < ka or (kb == ka and b < a)) if ascending else (
                    ka < kb or (ka == kb and a < b)
                )
                if swap:
                    ids.unsafe_offset(lane)[] = b
                    ids.unsafe_offset(partner)[] = a
                    keys.unsafe_offset(lane)[] = kb
                    keys.unsafe_offset(partner)[] = ka
            barrier()
            stride //= 2
        size *= 2
    if begin + lane < count:
        output[root + begin + lane] = ids.unsafe_offset(lane)[]


def rebuild_merge_order_kernel[
    cached_keys: Bool = True
](
    items: ImmSpan[Float32, ImmUnsafeUntrackedOrigin],
    tiles: ImmSpan[UInt32, ImmUnsafeUntrackedOrigin],
    source: ImmSpan[UInt32, ImmUnsafeUntrackedOrigin],
    output: MutSpan[UInt32, MutUnsafeUntrackedOrigin],
    status: ImmSpan[UInt32, ImmUnsafeUntrackedOrigin],
    merge_width: UInt32,
):
    var descriptors = TileTensor(tiles, row_major(len(tiles) // 3, 3))
    if status[0] != 0:
        return
    var tile = Int(block_idx.x)
    var root = Int(descriptors[tile, 0])
    var count = Int(descriptors[tile, 1])
    var i = Int(descriptors[tile, 2]) + Int(thread_idx.x)
    if i >= count:
        return
    var width = Int(merge_width)
    # A leaf ranks itself in the other sorted half. Original-ID ties make
    # the order strict, so every destination is unique without atomics.
    var pair = i // (2 * width) * (2 * width)
    var half = i // width * width
    var other = pair + width if half == pair else pair
    var end = min(other + width, count)
    var lo = min(other, count)
    var hi = end
    var item = source[root + i]
    while lo < hi:
        var mid = (lo + hi) // 2
        if _item_less[cached_keys](items, source[root + mid], item):
            lo = mid + 1
        else:
            hi = mid
    output[root + pair + (i - half) + (lo - min(other, count))] = item


def publish_rebuild_order_kernel(
    tiles: ImmSpan[UInt32, ImmUnsafeUntrackedOrigin],
    source: ImmSpan[UInt32, ImmUnsafeUntrackedOrigin],
    nodes: MutSpan[UInt32, MutUnsafeUntrackedOrigin],
    status: ImmSpan[UInt32, ImmUnsafeUntrackedOrigin],
):
    var descriptors = TileTensor(tiles, row_major(len(tiles) // 3, 3))
    var node_fields = TileTensor(nodes, row_major(len(nodes) // 2, 2))
    if status[0] != 0:
        return
    var tile = Int(block_idx.x)
    var root = Int(descriptors[tile, 0])
    var count = Int(descriptors[tile, 1])
    var i = Int(descriptors[tile, 2]) + Int(thread_idx.x)
    if i < count:
        var node = _rebuild_leaf(nodes, root, count, i)
        node_fields[node, 1] = source[root + i]


def clear_rebuild_order_kernel(
    order: MutSpan[UInt32, MutUnsafeUntrackedOrigin]
):
    var i = Int(block_idx.x) * 256 + Int(thread_idx.x)
    if i < len(order):
        order[i] = 0


def forest_rebuild_tiles(nodes: ImmSpan[UInt32, _]) -> List[UInt32]:
    """Retained root/count/start descriptors shared by bounds and mesh sorting.
    """
    var node_fields = TileTensor(nodes, row_major(len(nodes) // 2, 2))
    var tiles = List[UInt32]()
    var root = 0
    while root < len(nodes) // 2:
        var end = Int(node_fields[root, 0])
        var count = (end - root + 1) // 2
        for begin in range(0, count, 256):
            tiles.extend([UInt32(root), UInt32(count), UInt32(begin)])
        root = end
    return tiles^


def enqueue_forest_rebuild[
    cached_keys: Bool
](
    ctx: DeviceContext,
    items: DeviceBuffer[.float32],
    nodes: DeviceBuffer[.uint32],
    tiles: DeviceBuffer[.uint32],
    scratch: DeviceBuffer[.uint32],
    order: DeviceBuffer[.uint32],
    status: DeviceBuffer[.uint32],
    item_count: Int,
) raises:
    """Sort independent roots and publish only after complete validation."""
    var blocks = len(tiles) // 3
    ctx.enqueue_function[rebuild_tile_sort_kernel[cached_keys]](
        _device_span[mut=False](items),
        _device_span[mut=False](nodes),
        _device_span[mut=False](tiles),
        _device_span[mut=True](scratch),
        _device_span[mut=False](status),
        grid_dim=blocks,
        block_dim=256,
    )
    var in_scratch = True
    var width = 256

    def merge(
        source: DeviceBuffer[.uint32], destination: DeviceBuffer[.uint32]
    ) raises {imm}:
        ctx.enqueue_function[rebuild_merge_order_kernel[cached_keys]](
            _device_span[mut=False](items),
            _device_span[mut=False](tiles),
            _device_span[mut=False](source),
            _device_span[mut=True](destination),
            _device_span[mut=False](status),
            UInt32(width),
            grid_dim=blocks,
            block_dim=256,
        )

    while width < item_count:
        # Choose the allocation pair before borrowing: merging the two span
        # origins would make the input and output appear to alias.
        if in_scratch:
            merge(scratch, order)
        else:
            merge(order, scratch)
        in_scratch = not in_scratch
        width *= 2
    ctx.enqueue_function[publish_rebuild_order_kernel](
        _device_span[mut=False](tiles),
        _device_span[mut=False](scratch) if in_scratch else _device_span[
            mut=False
        ](order),
        _device_span[mut=True](nodes),
        _device_span[mut=False](status),
        grid_dim=blocks,
        block_dim=256,
    )
    ctx.enqueue_function[clear_rebuild_order_kernel](
        _device_span[mut=True](order),
        grid_dim=(len(order) + 255) // 256,
        block_dim=256,
    )
