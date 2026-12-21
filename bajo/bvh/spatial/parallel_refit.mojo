"""Validated refit across GPU blocks with retained parent links and counters.

Separate validation and publication launches keep rejected input transactional.
Each mesh block merges a complete subtree in shared memory. A following kernel
publishes subtree roots through acquire/release child-arrival counters. The
validation launch precedes all publication, preserving rejected input.
"""
from layout import TileTensor, Coord, Idx, row_major, stack_allocation
from std.atomic import Atomic, Ordering
from std.math import min, max
from std.sys.info import is_nvidia_gpu
from std.utils.numerics import isfinite
from max.gpu import global_idx, thread_idx, block_idx
from max.gpu.sync import barrier
from bajo.bvh.constants import EMPTY_LANE
from .device_update import (
    centroid_order_key,
    _bounds_record_valid,
    _merge_bounds_records,
)


def forest_parents(nodes: ImmSpan[UInt32, _]) -> List[UInt32]:
    var node_records = TileTensor(
        nodes, row_major(Coord(len(nodes) // 2, Idx[2]))
    )
    var parents = List[UInt32](length=len(nodes) // 2, fill=EMPTY_LANE)
    for node in range(len(parents)):
        if node_records[node, 1] == EMPTY_LANE:
            var left = node + 1
            var right = Int(node_records[left, 0])
            parents[left] = UInt32(node)
            parents[right] = UInt32(node)
    return parents^


def forest_parents_kernel(
    nodes: ImmSpan[UInt32, ImmUnsafeUntrackedOrigin],
    parents: MutSpan[UInt32, MutUnsafeUntrackedOrigin],
):
    var node_records = TileTensor(
        nodes, row_major(Coord(len(nodes) // 2, Idx[2]))
    )
    # Each non-root has exactly one parent, so child writes are disjoint.
    # Thread zero follows forest escapes to initialize the independent roots.
    var node = Int(global_idx.x)
    if node < len(parents) and node_records[node, 1] == EMPTY_LANE:
        var left = node + 1
        var right = Int(node_records[left, 0])
        parents.unsafe_get(left) = UInt32(node)
        parents.unsafe_get(right) = UInt32(node)
    if node == 0:
        var root = 0
        while root < len(parents):
            parents.unsafe_get(root) = EMPTY_LANE
            root = Int(node_records[root, 0])


def forest_chunks(nodes: ImmSpan[UInt32, _]) -> List[UInt32]:
    """Disjoint complete subtrees with at most 64 leaves."""
    var node_records = TileTensor(
        nodes, row_major(Coord(len(nodes) // 2, Idx[2]))
    )
    var roots = List[UInt32]()
    var node = 0
    while node < len(nodes) // 2:
        var end = Int(node_records[node, 0])
        if end - node <= 127:
            roots.append(UInt32(node))
            node = end
        else:
            node += 1
    return roots^


def clear_refit_kernel(
    counters: MutSpan[UInt32, MutUnsafeUntrackedOrigin],
    status: MutSpan[UInt32, MutUnsafeUntrackedOrigin],
):
    var i = Int(global_idx.x)
    if i < len(counters):
        counters.unsafe_get(i) = 0
    if i == 0:
        status.unsafe_get(0) = 0


def _reject(status: MutSpan[UInt32, _]):
    comptime AtomicU32 = Atomic[
        UInt32, scope="device" if is_nvidia_gpu() else ""
    ]
    AtomicU32.store[ordering=Ordering.relaxed](status.unsafe_ptr(), UInt32(1))


def validate_mesh_refit_kernel[
    cache_keys: Bool = False
](
    input: ImmSpan[Float32, ImmUnsafeUntrackedOrigin],
    indices: ImmSpan[UInt32, ImmUnsafeUntrackedOrigin],
    items: MutSpan[Float32, MutUnsafeUntrackedOrigin],
    status: MutSpan[UInt32, MutUnsafeUntrackedOrigin],
):
    var triangles = TileTensor(
        indices, row_major(Coord(len(indices) // 3, Idx[3]))
    )
    var input_records = TileTensor(
        input, row_major(Coord(len(input) // 3, Idx[3]))
    )
    var item_records = TileTensor(
        items, row_major(Coord(len(indices) // 3, Idx[6]))
    )
    var i = Int(global_idx.x)
    if i < len(input) and not isfinite(input.unsafe_get(i)):
        _reject(status)
    if i < len(indices) // 3:
        comptime for axis in range(3):
            var lo = input_records[Int(triangles[i, 0]), axis]
            var hi = lo
            comptime for corner in range(1, 3):
                var value = input_records[Int(triangles[i, corner]), axis]
                lo = min(lo, value)
                hi = max(hi, value)
            item_records[i, axis] = lo
            item_records[i, axis + 3] = hi
        comptime if cache_keys:
            # Finite Float32 endpoints have finite Float64 sums. Preserve the
            # original sum exactly, then encode its numeric ordering as UInt64.
            var key = centroid_order_key(item_records[i, 0], item_records[i, 3])
            items.unsafe_ptr().unsafe_bitcast[UInt64]().unsafe_store(
                len(indices) + i, key
            )


def validate_bounds_refit_kernel(
    input: ImmSpan[Float32, ImmUnsafeUntrackedOrigin],
    items: MutSpan[Float32, MutUnsafeUntrackedOrigin],
    status: MutSpan[UInt32, MutUnsafeUntrackedOrigin],
):
    var input_records = TileTensor(
        input, row_major(Coord(len(input) // 6, Idx[6]))
    )
    var item_records = TileTensor(
        items, row_major(Coord(len(items) // 6, Idx[6]))
    )
    var i = Int(global_idx.x)
    if i < len(input) // 6:
        var lo = input_records.load[width=4, alignment=4](Coord(i, 0))
        var tail = input_records.load[width=2](Coord(i, 4))
        if not _bounds_record_valid(lo, tail):
            _reject(status)
        item_records.store[width=4, alignment=4](Coord(i, 0), lo)
        item_records.store[width=2](Coord(i, 4), tail)


def _publish_leaf(
    node: Int,
    items: ImmSpan[Float32, _],
    bounds: MutSpan[Float32, _],
    nodes: ImmSpan[UInt32, _],
    parents: ImmSpan[UInt32, _],
    counters: MutSpan[UInt32, _],
):
    var node_records = TileTensor(
        nodes, row_major(Coord(len(nodes) // 2, Idx[2]))
    )
    var bound_records = TileTensor(
        bounds, row_major(Coord(len(bounds) // 6, Idx[6]))
    )
    var item = node_records[node, 1]
    if item == EMPTY_LANE:
        return
    var item_records = TileTensor(
        ptr=items.unsafe_ptr(), layout=row_major(Coord(Int(item) + 1, Idx[6]))
    )
    var output = bound_records[node, :]
    output.copy_from(item_records[Int(item), :])
    _publish_parent(node, bounds, nodes, parents, counters)


def _publish_parent(
    node: Int,
    bounds: MutSpan[Float32, _],
    nodes: ImmSpan[UInt32, _],
    parents: ImmSpan[UInt32, _],
    counters: MutSpan[UInt32, _],
):
    var node_records = TileTensor(
        nodes, row_major(Coord(len(nodes) // 2, Idx[2]))
    )
    comptime AtomicU32 = Atomic[
        UInt32, scope="device" if is_nvidia_gpu() else ""
    ]
    var parent = parents.unsafe_get(node)
    while parent != EMPTY_LANE:
        var previous = AtomicU32.fetch_add[ordering=Ordering.acquire_release](
            counters.unsafe_ptr().unsafe_offset(Int(parent)), UInt32(1)
        )
        if previous == 0:
            return
        var left = Int(parent) + 1
        var right = Int(node_records[left, 0])
        _merge_bounds_records(bounds, Int(parent), left, right)
        parent = parents.unsafe_get(Int(parent))


def publish_bounds_refit_kernel(
    items: ImmSpan[Float32, ImmUnsafeUntrackedOrigin],
    bounds: MutSpan[Float32, MutUnsafeUntrackedOrigin],
    nodes: ImmSpan[UInt32, ImmUnsafeUntrackedOrigin],
    parents: ImmSpan[UInt32, ImmUnsafeUntrackedOrigin],
    counters: MutSpan[UInt32, MutUnsafeUntrackedOrigin],
    status: ImmSpan[UInt32, ImmUnsafeUntrackedOrigin],
):
    if status.unsafe_get(0) != 0:
        return
    var i = Int(global_idx.x)
    if i < len(parents):
        _publish_leaf(i, items, bounds, nodes, parents, counters)


def refit_mesh_chunks_kernel[
    block_size: Int
](
    input: ImmSpan[Float32, ImmUnsafeUntrackedOrigin],
    points: MutSpan[Float32, MutUnsafeUntrackedOrigin],
    items: ImmSpan[Float32, ImmUnsafeUntrackedOrigin],
    bounds: MutSpan[Float32, MutUnsafeUntrackedOrigin],
    nodes: ImmSpan[UInt32, ImmUnsafeUntrackedOrigin],
    status: ImmSpan[UInt32, ImmUnsafeUntrackedOrigin],
    chunks: ImmSpan[UInt32, ImmUnsafeUntrackedOrigin],
):
    var node_records = TileTensor(
        nodes, row_major(Coord(len(nodes) // 2, Idx[2]))
    )
    var bound_records = TileTensor(
        bounds, row_major(Coord(len(bounds) // 6, Idx[6]))
    )
    var scratch = stack_allocation[.float32, address_space=.shared](
        row_major[6, 128]()
    )
    var valid = status.unsafe_get(0) == 0
    var lane = Int(thread_idx.x)
    var root = Int(chunks.unsafe_get(Int(block_idx.x)))
    var end = Int(node_records[root, 0])
    var i = Int(global_idx.x)
    while i < len(input):
        if valid:
            points.unsafe_get(i) = input.unsafe_get(i)
        i += len(chunks) * block_size
    for node in range(root + lane, end, block_size):
        var item = node_records[node, 1]
        if valid and item != EMPTY_LANE:
            var item_records = TileTensor(
                ptr=items.unsafe_ptr(),
                layout=row_major(Coord(Int(item) + 1, Idx[6])),
            )
            comptime for axis in range(6):
                scratch[axis, node - root] = item_records[Int(item), axis]
    barrier()
    comptime for level in range(6):
        comptime previous = (1 << (level + 1)) - 1
        comptime limit = (1 << (level + 2)) - 1
        for node in range(root + lane, end, block_size):
            var span = Int(node_records[node, 0]) - node
            if valid and span > previous and span <= limit:
                var left = node + 1
                var right = Int(node_records[left, 0])
                comptime for axis in range(3):
                    scratch[axis, node - root] = min(
                        scratch[axis, left - root],
                        scratch[axis, right - root],
                    )
                    scratch[axis + 3, node - root] = max(
                        scratch[axis + 3, left - root],
                        scratch[axis + 3, right - root],
                    )
        barrier()

    if valid:
        for node in range(root + lane, end, block_size):
            comptime for axis in range(6):
                bound_records[node, axis] = scratch[axis, node - root]


def publish_mesh_chunk_parents_kernel(
    bounds: MutSpan[Float32, MutUnsafeUntrackedOrigin],
    nodes: ImmSpan[UInt32, ImmUnsafeUntrackedOrigin],
    parents: ImmSpan[UInt32, ImmUnsafeUntrackedOrigin],
    counters: MutSpan[UInt32, MutUnsafeUntrackedOrigin],
    status: ImmSpan[UInt32, ImmUnsafeUntrackedOrigin],
    chunks: ImmSpan[UInt32, ImmUnsafeUntrackedOrigin],
):
    var i = Int(global_idx.x)
    if status.unsafe_get(0) == 0 and i < len(chunks):
        _publish_parent(
            Int(chunks.unsafe_get(i)), bounds, nodes, parents, counters
        )
