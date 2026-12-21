"""Cooperative mesh-query kernel shared by traversal tests."""

from max.gpu import thread_idx, block_idx
from max.gpu.sync import barrier
from bajo.core import AABB, Point3f32, Vec3f32, Rayf32
from bajo.bvh.constants import EMPTY_LANE
from bajo.bvh.spatial import BoundsQueryView
from bajo.bvh.spatial.block_query import BlockBoundsQuery


def _block_kernel[
    block_size: Int, kind: Int
](
    bounds: ImmSpan[Float32, ImmUnsafeUntrackedOrigin],
    nodes: ImmSpan[UInt32, ImmUnsafeUntrackedOrigin],
    output: MutSpan[UInt32, MutUnsafeUntrackedOrigin],
    stats: MutSpan[UInt32, MutUnsafeUntrackedOrigin],
    group_root: UInt32,
    item_count: Int32,
):
    var lane = Int(thread_idx.x)
    var block = Int(block_idx.x)
    var root = UInt32(0)
    if block == 1:
        root = group_root
    elif block == 2:
        root = EMPTY_LANE
    var view = BoundsQueryView[ImmUnsafeUntrackedOrigin, .world](bounds, nodes)
    var ray = Rayf32[.world](
        Point3f32[.world](0.5, 0.5, -1.0), Vec3f32[.world](0.0, 0.0, 1.0)
    )
    var query = view.query_aabb(
        AABB(Point3f32[.world](0.0), Point3f32[.world](1.0)), root
    )
    comptime if kind == 1:
        query = view.query_ray(ray, root)
    elif kind == 2:
        query = view.query_sphere(Point3f32[.world](1.0), 0.4, root)
    elif kind == 3:
        query = view.query_capsule(
            Point3f32[.world](0.5, 0.5, -1.0),
            Vec3f32[.world](0.0, 0.0, 4.0),
            0.25,
            root,
        )
    if block == 3:
        query = view.query_sphere(Point3f32[.world](0.0), -1.0)
    var batch = BlockBoundsQuery[ImmUnsafeUntrackedOrigin, .world, block_size](
        query^
    )
    for i in range(lane, Int(item_count), block_size):
        output[block * Int(item_count) + i] = 0
    stats[block * block_size + lane] = 0
    barrier()
    while True:
        var item = UInt32(999)
        var valid = batch.next(item)
        if not batch.batch_valid:
            if item != 999 or valid:
                stats[block * block_size + lane] |= 1
            break
        if valid:
            output[block * Int(item_count) + Int(item)] += 1
        elif item != 999:
            stats[block * block_size + lane] |= 2
        # Partial batches must retain uniform batch_valid even in empty lanes.
        if not valid:
            stats[block * block_size + lane] |= 4
    var item = UInt32(777)
    var valid = batch.next(item)
    if valid or batch.batch_valid or item != 777:
        stats[block * block_size + lane] |= 8
