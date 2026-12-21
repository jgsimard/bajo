"""Shared fixtures and device launch plumbing for mesh point precision tests."""

from std.testing import assert_equal, assert_almost_equal
from std.math import ceildiv
from std.sys.info import CompilationTarget
from max.gpu import global_idx
from max.gpu.host import DeviceContext
from bajo.core import Point3f32, Vec3f32
from bajo.bvh.spatial import SpatialMesh, MeshQueryView, BoundsQueryView
from bajo.bvh.spatial.mesh_query import MeshPointResult
from bajo.bvh.gpu.utils import upload_list, _device_span


def point_query_kernel[
    furthest: Bool, _device: Bool = True
](
    count_arg: Int32,
    points: ImmSpan[Float32, ImmUnsafeUntrackedOrigin],
    indices: ImmSpan[UInt32, ImmUnsafeUntrackedOrigin],
    velocities: ImmSpan[Float32, ImmUnsafeUntrackedOrigin],
    bounds: ImmSpan[Float32, ImmUnsafeUntrackedOrigin],
    nodes: ImmSpan[UInt32, ImmUnsafeUntrackedOrigin],
    params: ImmSpan[Float32, ImmUnsafeUntrackedOrigin],
    roots: ImmSpan[UInt32, ImmUnsafeUntrackedOrigin],
    output: MutSpan[Float64, MutUnsafeUntrackedOrigin],
):
    var count = Int(count_arg)
    var lane = Int(global_idx.x)
    if lane >= count:
        return
    var view = MeshQueryView[ImmUnsafeUntrackedOrigin, .world](
        points,
        indices,
        velocities,
        BoundsQueryView[ImmUnsafeUntrackedOrigin, .world](bounds, nodes),
    )
    var p = Point3f32[.world](
        params[lane * 4], params[lane * 4 + 1], params[lane * 4 + 2]
    )
    var hit: MeshPointResult[.world]
    comptime if furthest:
        hit = view.query_furthest_point_no_sign(
            p, params[lane * 4 + 3], roots[lane]
        )
    else:
        hit = view.query_point_no_sign(p, params[lane * 4 + 3], roots[lane])
    output[lane * 8] = Float64(hit.result)
    output[lane * 8 + 1] = Float64(hit.face)
    output[lane * 8 + 2] = Float64(hit.u)
    output[lane * 8 + 3] = Float64(hit.v)
    output[lane * 8 + 4] = hit.distance
    for axis in range(3):
        output[lane * 8 + 5 + axis] = Float64(hit.point[axis])


def run_point_queries[
    furthest: Bool, target: CompilationTarget
](
    mut ctx: DeviceContext[target],
    gpu: SpatialMesh[.world, 8, target],
    params: List[Float32],
    roots: List[UInt32],
    block_size: Int = 32,
) raises -> List[Float64]:
    var count = len(roots)
    var dp = upload_list(ctx, params)
    var dr = upload_list(ctx, roots)
    var output = ctx.enqueue_create_buffer[.float64](count * 8)
    ctx.enqueue_function[point_query_kernel[furthest, True]](
        Int32(count),
        _device_span[mut=False](gpu.points),
        _device_span[mut=False](gpu.indices),
        _device_span[mut=False](gpu.velocities),
        _device_span[mut=False](gpu.bounds),
        _device_span[mut=False](gpu.nodes),
        _device_span[mut=False](dp),
        _device_span[mut=False](dr),
        _device_span[mut=True](output),
        grid_dim=ceildiv(count, block_size),
        block_dim=block_size,
    )
    ctx.synchronize()
    with output.map_to_host() as actual:
        return List[Float64](actual.as_span())


def point_precision_scales() -> List[Float32]:
    return [
        Float32(1e-22),
        Float32(1e-15),
        Float32(1e-12),
        Float32(1),
        Float32(1e12),
        Float32(1e18),
        Float32(1e20),
    ]


def make_point_precision_mesh(
    scale: Float32, shift: Vec3f32[.world], degenerate: Bool
) raises -> SpatialMesh[.world]:
    return make_point_precision_mesh(
        DeviceContext.cpu(), scale, shift, degenerate
    )


def make_point_precision_mesh[
    target: CompilationTarget
](
    ctx: DeviceContext[target],
    scale: Float32,
    shift: Vec3f32[.world],
    degenerate: Bool,
) raises -> SpatialMesh[.world, 8, target]:
    var points = List[Point3f32[.world]]()
    var indices = List[UInt32]()
    var groups = List[UInt32]()
    for face in range(258):
        # Repeated geometry exercises exact face and corner ties.
        var seed = face % 129
        var p = Point3f32[.world](
            Float32(seed % 17 - 8) * scale * 0.125,
            Float32((seed * 7) % 19 - 9) * scale * 0.125,
            Float32(seed % 5 - 2) * scale * 0.125,
        )
        var base = UInt32(len(points))
        points.extend(
            [
                p + shift,
                p
                + shift
                + Vec3f32[.world](
                    scale * 0.2 if not degenerate
                    or seed % 17 else Float32(0.0),
                    0.0,
                    0.0,
                ),
                p
                + shift
                + Vec3f32[.world](
                    0.0,
                    scale * 0.2 if not degenerate
                    or seed % 13 else Float32(0.0),
                    0.0,
                ),
            ]
        )
        indices.extend([base, base + 1, base + 2])
        groups.append(UInt32(face % 3))
    return SpatialMesh(ctx, points, indices, ImmSpan(groups))


def assert_point_result(
    actual: List[Float64], lane: Int, expected: MeshPointResult[.world]
) raises:
    assert_equal(actual[lane * 8], Float64(expected.result))
    assert_equal(actual[lane * 8 + 1], Float64(expected.face))
    assert_equal(actual[lane * 8 + 2], Float64(expected.u))
    assert_equal(actual[lane * 8 + 3], Float64(expected.v))
    assert_almost_equal(
        actual[lane * 8 + 4], expected.distance, atol=0.0, rtol=1e-14
    )
    for axis in range(3):
        assert_equal(actual[lane * 8 + 5 + axis], Float64(expected.point[axis]))
