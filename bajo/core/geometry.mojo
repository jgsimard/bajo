"""Geometry values, triangle attributes, surface orientation and bounds."""

from layout import TileTensor
from std.math import abs, sqrt, pi
from std.utils.numerics import isfinite
from .aabb import AxisAlignedBoundingBox
from .frame import Frame
from .vec import Point3, Vec3, cross, dot, length2, normalize, orthonormal_basis
from .tensor_gather import gather_record_field


@inline(.always)
def triangle_uv_tangent[
    frame: Frame
](
    p0: Point3[.float32, frame],
    p1: Point3[.float32, frame],
    p2: Point3[.float32, frame],
    uv: TileTensor[.float32, _, _],
) -> Vec3[.float32, frame]:
    """Position derivative from [corner,uv]; zero marks degenerate UVs."""
    var du1 = uv[1, 0] - uv[0, 0]
    var dv1 = uv[1, 1] - uv[0, 1]
    var du2 = uv[2, 0] - uv[0, 0]
    var dv2 = uv[2, 1] - uv[0, 1]
    var determinant = du1 * dv2 - dv1 * du2
    if determinant == 0.0:
        return Vec3[.float32, frame](0.0)
    return ((p1 - p0) * dv2 - (p2 - p0) * dv1) / determinant


def triangle_uv_derivatives[
    frame: Frame
](
    p0: Point3[.float32, frame],
    p1: Point3[.float32, frame],
    p2: Point3[.float32, frame],
    uv: TileTensor[.float32, _, _],
) -> Tuple[Vec3[.float32, frame], Vec3[.float32, frame]]:
    """Both position derivatives of a triangle's authored UV chart."""
    var du1 = uv[1, 0] - uv[0, 0]
    var dv1 = uv[1, 1] - uv[0, 1]
    var du2 = uv[2, 0] - uv[0, 0]
    var dv2 = uv[2, 1] - uv[0, 1]
    var determinant = du1 * dv2 - dv1 * du2
    if determinant == 0:
        return (Vec3[.float32, frame](0), Vec3[.float32, frame](0))
    return (
        ((p1 - p0) * dv2 - (p2 - p0) * dv1) / determinant,
        ((p2 - p0) * du1 - (p1 - p0) * du2) / determinant,
    )


def triangle_barycentric_gradients[
    frame: Frame
](
    p0: Point3[.float32, frame],
    p1: Point3[.float32, frame],
    p2: Point3[.float32, frame],
) -> Tuple[Vec3[.float32, frame], Vec3[.float32, frame]]:
    var e1 = p1 - p0
    var e2 = p2 - p0
    var n = cross(e1, e2)
    var squared = dot(n, n)
    if squared == 0:
        return (Vec3[.float32, frame](0), Vec3[.float32, frame](0))
    return (cross(e2, n) / squared, cross(n, e1) / squared)


def triangle_uv_gradients[
    frame: Frame
](
    p0: Point3[.float32, frame],
    p1: Point3[.float32, frame],
    p2: Point3[.float32, frame],
    uv: TileTensor[.float32, _, _],
) -> Tuple[Vec3[.float32, frame], Vec3[.float32, frame]]:
    """UV gradients remain defined for constant and rank-one texture mappings.
    """
    var b1, b2 = triangle_barycentric_gradients(p0, p1, p2)
    return (
        b1 * (uv[1, 0] - uv[0, 0]) + b2 * (uv[2, 0] - uv[0, 0]),
        b1 * (uv[1, 1] - uv[0, 1]) + b2 * (uv[2, 1] - uv[0, 1]),
    )


def sphere_uv_derivatives[
    width: SIMDLength
](
    normal: Vec3[.float32, .WORLD, width], radius: SIMD[.float32, width]
) -> Tuple[Vec3[.float32, .WORLD, width], Vec3[.float32, .WORLD, width]]:
    """Derivatives for u=atan2(y,x)/(2pi), v=acos(z)/pi, including signed radii.
    """
    var sin_theta = sqrt(max(1 - normal.z * normal.z, 0))
    var denominator = sin_theta.gt(0).select(sin_theta, 1)
    var dpdu = (
        Vec3[.float32, .WORLD, width](-normal.y, normal.x, 0)
        * (2 * pi)
        * radius
    )
    var dpdv = (
        Vec3[.float32, .WORLD, width](
            normal.z * normal.x / denominator,
            normal.z * normal.y / denominator,
            -sin_theta,
        )
        * pi
        * radius
    )
    return (dpdu, dpdv)


@fieldwise_init
struct Sphere[frame: Frame = .WORLD](TrivialRegisterPassable):
    comptime STRIDE = 4
    var center: Point3[.float32, Self.frame]
    var radius: Float32

    def physical_radius(self) -> Float32:
        return abs(self.radius)

    def for_acceleration(self) -> Self:
        """Return acceleration geometry without the shading-orientation sign."""
        return Self(self.center, self.physical_radius())

    def bounds(self) -> AxisAlignedBoundingBox[.float32, Self.frame]:
        var r = Vec3[.float32, Self.frame](self.physical_radius())
        return AxisAlignedBoundingBox[.float32, Self.frame](
            self.center - r, self.center + r
        )


def sphere_bounds[
    frame: Frame
](spheres: ImmSpan[Sphere[frame], _]) -> AxisAlignedBoundingBox[
    .float32, frame
]:
    var bounds = AxisAlignedBoundingBox[.float32, frame].invalid()
    for s in spheres:
        bounds.grow(s.bounds())
    return bounds


@inline(.always)
def interpolate_triangle_attribute[
    components: Int,
    component: Int,
    index_dtype: DType,
    length: SIMDLength,
](
    attributes: TileTensor[.float32, _, _],
    triangles: SIMD[index_dtype, length],
    u: SIMD[.float32, length],
    v: SIMD[.float32, length],
) -> SIMD[.float32, length]:
    """Interpolate one attribute component from triangle-ordered records."""
    return (
        (1.0 - u - v) * gather_record_field[component](attributes, triangles)
        + u * gather_record_field[components + component](attributes, triangles)
        + v
        * gather_record_field[2 * components + component](attributes, triangles)
    )


@fieldwise_init
struct OrientedSurfaceNormal[frame: Frame, length: SIMDLength = 1](
    TrivialRegisterPassable
):
    """An outward normal oriented against the incident ray direction."""

    var normal: Vec3[.float32, Self.frame, Self.length]
    var front_face: SIMD[.bool, Self.length]


@inline(.always)
def orient_surface_normal[
    frame: Frame, length: SIMDLength
](
    ray_direction: Vec3[.float32, frame, length],
    outward_normal: Vec3[.float32, frame, length],
) -> OrientedSurfaceNormal[frame, length]:
    """Return the consistently oriented normal and front-face classification."""
    var front_face = dot(ray_direction, outward_normal).lt(0.0)
    return OrientedSurfaceNormal[frame, length](
        Vec3.select(front_face, outward_normal, -outward_normal), front_face
    )


@inline(.always)
def triangle_is_valid[
    frame: Frame
](
    v0: Point3[.float32, frame],
    v1: Point3[.float32, frame],
    v2: Point3[.float32, frame],
) -> Bool:
    if not (v0.is_finite()[0] and v1.is_finite()[0] and v2.is_finite()[0]):
        return False
    var twice_area_squared = length2(cross(v1 - v0, v2 - v0))[0]
    return isfinite(twice_area_squared) and twice_area_squared > 0.0


@inline(.always)
def triangle_area[
    frame: Frame
](
    v0: Point3[.float32, frame],
    v1: Point3[.float32, frame],
    v2: Point3[.float32, frame],
) -> Float32:
    return 0.5 * sqrt(length2(cross(v1 - v0, v2 - v0)))


@inline(.always)
def normal_from_slopes[
    dtype: DType, frame: Frame, length: SIMDLength = 1
](
    normal: Vec3[dtype, frame, length],
    slope_u: SIMD[dtype, length],
    slope_v: SIMD[dtype, length],
) -> Vec3[dtype, frame, length]:
    """Perturb a unit normal using slopes in its orthonormal tangent frame."""
    var tangent, bitangent = orthonormal_basis(normal)
    return normalize(normal - tangent * slope_u - bitangent * slope_v)


@fieldwise_init
struct SurfaceSample[frame: Frame, length: SIMDLength = 1](
    TrivialRegisterPassable
):
    """Surface position and unit normal with per-lane geometric validity."""

    var valid: SIMD[.bool, Self.length]
    var point: Point3[.float32, Self.frame, Self.length]
    var normal: Vec3[.float32, Self.frame, Self.length]


@inline(.always)
def sample_triangle_surface[
    frame: Frame, length: SIMDLength = 1
](
    p0: Point3[.float32, frame, length],
    p1: Point3[.float32, frame, length],
    p2: Point3[.float32, frame, length],
    random_u: SIMD[.float32, length],
    random_v: SIMD[.float32, length],
) -> SurfaceSample[frame, length]:
    """Uniformly sample a triangle using two variates in [0, 1]."""
    var edge1 = p1 - p0
    var edge2 = p2 - p0
    var area_vector = cross(edge1, edge2)
    var twice_area_squared = length2(area_vector)
    var valid = twice_area_squared.gt(0.0)
    var root_u = sqrt(random_u)
    var barycentric1 = root_u * (1.0 - random_v)
    var barycentric2 = root_u - barycentric1
    return SurfaceSample[frame, length](
        valid,
        p0 + barycentric1 * edge1 + barycentric2 * edge2,
        Vec3.select(
            valid,
            area_vector / sqrt(valid.select(twice_area_squared, 1.0)),
            Vec3[.float32, frame, length](0.0, 1.0, 0.0),
        ),
    )


@inline(.always)
def sample_sphere_surface[
    frame: Frame, length: SIMDLength = 1
](
    center: Point3[.float32, frame, length],
    radius: SIMD[.float32, length],
    normal: Vec3[.float32, frame, length],
) -> SurfaceSample[frame, length]:
    """Map a supplied unit sphere normal to the corresponding surface point."""
    return SurfaceSample[frame, length](
        SIMD[.bool, length](fill=True), center + radius * normal, normal
    )
