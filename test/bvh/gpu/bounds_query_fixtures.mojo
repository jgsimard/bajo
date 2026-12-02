"""Device bounds-query kernel shared by query and update tests."""

from max.gpu import global_idx
from bajo.core import AABB, Point3f32, Vec3f32, Rayf32
from bajo.bvh.spatial import BoundsQueryView


def _query_kernel[
    query_count: Int
](
    bounds: ImmSpan[Float32, ImmUntrackedOrigin],
    nodes: ImmSpan[UInt32, ImmUntrackedOrigin],
    output: MutSpan[UInt32, MutUntrackedOrigin],
    root: UInt32,
    count: Int32,
):
    var lane = global_idx.x
    if lane >= query_count:
        return
    var view = BoundsQueryView[ImmUntrackedOrigin, .WORLD](bounds, nodes)
    var box = AABB(Point3f32[.WORLD](0.0), Point3f32[.WORLD](1.0))
    var ray = Rayf32[.WORLD](
        Point3f32[.WORLD](0.5, 0.5, -1.0), Vec3f32[.WORLD](0.0, 0.0, 1.0)
    )
    var query = view.query_aabb(box, root)
    if lane == 1:
        query = view.query_ray(ray, root)
    elif lane == 2:
        query = view.query_sphere(Point3f32[.WORLD](1.0), 0.25, root)
    elif lane == 3:
        query = view.query_capsule(
            Point3f32[.WORLD](0.5, 0.5, -1.0),
            Vec3f32[.WORLD](0.0, 0.0, 4.0),
            0.25,
            root,
        )
    for i in range(Int(count)):
        output[lane * Int(count) + i] = 0
    var index = UInt32(0)
    while query.next(index):
        output[lane * Int(count) + Int(index)] += 1
