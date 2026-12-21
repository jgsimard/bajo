"""Analytic indexed meshes with outward orientation and shared vertices."""
from max.gpu.host import DeviceContext
from std.sys.info import CompilationTarget
from bajo.core import Point3f32
from bajo.bvh.spatial.mesh import SpatialMesh


def tetrahedron() raises -> SpatialMesh[.world]:
    return tetrahedron(DeviceContext.cpu())


def tetrahedron[
    target: CompilationTarget
](ctx: DeviceContext[target]) raises -> SpatialMesh[.world, 8, target]:
    var points: List[Point3f32[.world]] = [
        Point3f32[.world](0.0),
        Point3f32[.world](1.0, 0.0, 0.0),
        Point3f32[.world](0.0, 1.0, 0.0),
        Point3f32[.world](0.0, 0.0, 1.0),
    ]
    var indices: List[UInt32] = [0, 2, 1, 0, 1, 3, 0, 3, 2, 1, 2, 3]
    var groups: List[UInt32] = [7, 7, 8, 8]
    return SpatialMesh(ctx, points, indices, ImmSpan(groups))
