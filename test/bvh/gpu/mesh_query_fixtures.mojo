"""Device mesh-query kernel shared by query and update tests."""

from max.gpu import global_idx
from bajo.core import AABB, Point3f32, Vec3f32, Rayf32
from bajo.bvh.spatial.mesh_query import MeshQueryView
from bajo.bvh.spatial.query import BoundsQueryView


def _mesh_kernel[
    _device: Bool = True
](
    count_arg: Int32,
    points: ImmSpan[Float32, ImmUnsafeUntrackedOrigin],
    indices: ImmSpan[UInt32, ImmUnsafeUntrackedOrigin],
    velocities: ImmSpan[Float32, ImmUnsafeUntrackedOrigin],
    bounds: ImmSpan[Float32, ImmUnsafeUntrackedOrigin],
    nodes: ImmSpan[UInt32, ImmUnsafeUntrackedOrigin],
    output: MutSpan[Float64, MutUnsafeUntrackedOrigin],
    root: UInt32,
    adjacency: ImmSpan[UInt32, ImmUnsafeUntrackedOrigin],
):
    var count = Int(count_arg)
    var lane = global_idx.x
    if lane >= count:
        return
    var view = MeshQueryView[ImmUnsafeUntrackedOrigin, .world](
        points,
        indices,
        velocities,
        BoundsQueryView[ImmUnsafeUntrackedOrigin, .world](bounds, nodes),
    )
    view.adjacency = adjacency
    var p = Point3f32[.world](
        Float32(lane % 7) * 0.19 - 0.1,
        Float32(lane % 5) * 0.23 + 0.017,
        Float32(lane % 3) * 0.37 + 0.043,
    )
    var closest = view.query_point_no_sign(p, root=root)
    var furthest = view.query_furthest_point_no_sign(p, root=root)
    var ray = Rayf32[.world](p, Vec3f32[.world](0.13, -0.27, 1.0))
    var hit = view.query_ray(ray, root)
    var base = lane * 17
    output[base] = Float64(closest.result)
    output[base + 1] = Float64(closest.face)
    output[base + 2] = closest.distance
    output[base + 3] = Float64(closest.u)
    output[base + 4] = Float64(closest.v)
    output[base + 5] = Float64(furthest.face)
    output[base + 6] = furthest.distance
    output[base + 7] = Float64(view.query_point_sign_normal(p, root=root).sign)
    output[base + 8] = Float64(view.query_point_sign_parity(p, root=root).sign)
    output[base + 9] = Float64(
        view.query_point_sign_winding_number(p, root=root).sign
    )
    output[base + 10] = Float64(hit.result)
    output[base + 11] = hit.t
    output[base + 12] = Float64(view.query_ray_count_intersections(ray, root))
    output[base + 13] = Float64(view.query_ray_anyhit(ray, root))
    var sphere = view.query_sphere(p, 0.2, root)
    var face = UInt32(0)
    var mask = UInt32(0)
    while sphere.next(face):
        mask |= UInt32(1) << face
    output[base + 14] = Float64(mask)
    output[base + 15] = (
        Float64(view.eval_velocity(0, 0.5, 0.25).x) if len(indices) > 0 else 0.0
    )

    var aabb = view.query_aabb(
        AABB(Point3f32[.world](0.0), Point3f32[.world](1.0)), root
    )
    mask = 0
    while aabb.next(face):
        mask |= UInt32(1) << face
    output[base + 16] = Float64(mask)
