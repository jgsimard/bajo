"""Ray differentials and surface UV footprints shared by host and device.

The tangent-plane construction and camera fallback follow PBRT v4, section
10.1: https://pbr-book.org/4ed/Textures_and_Materials/Texture_Sampling_and_Antialiasing
Deltas avoid subtracting large world-space positions when estimating dp/dxy.
"""

from std.math import abs, sqrt
from std.memory import bitcast
from std.utils.numerics import isfinite
from bajo.core import Point3, Ray, Vec3, dot, cross, normalize, length
from bajo.core.camera import Camera
from bajo.core.texture_filter import TextureFootprint


@fieldwise_init
struct ShadingDifferentials[width: SIMDLength = 1](TrivialRegisterPassable):
    var normal_dx: Vec3[.float32, .world, Self.width]
    var normal_dy: Vec3[.float32, .world, Self.width]
    var tangent_dx: Vec3[.float32, .world, Self.width]
    var tangent_dy: Vec3[.float32, .world, Self.width]

    def __init__(out self):
        self.normal_dx = Vec3[.float32, .world, Self.width](0)
        self.normal_dy = Vec3[.float32, .world, Self.width](0)
        self.tangent_dx = Vec3[.float32, .world, Self.width](0)
        self.tangent_dy = Vec3[.float32, .world, Self.width](0)

    def get(self, lane: Int) -> ShadingDifferentials[1]:
        return ShadingDifferentials[1](
            Vec3[.float32, .world](
                self.normal_dx.x[lane],
                self.normal_dx.y[lane],
                self.normal_dx.z[lane],
            ),
            Vec3[.float32, .world](
                self.normal_dy.x[lane],
                self.normal_dy.y[lane],
                self.normal_dy.z[lane],
            ),
            Vec3[.float32, .world](
                self.tangent_dx.x[lane],
                self.tangent_dx.y[lane],
                self.tangent_dx.z[lane],
            ),
            Vec3[.float32, .world](
                self.tangent_dy.x[lane],
                self.tangent_dy.y[lane],
                self.tangent_dy.z[lane],
            ),
        )

    def set(mut self, lane: Int, value: ShadingDifferentials[1]):
        comptime for channel in range(3):
            self.normal_dx[channel][lane] = value.normal_dx[channel]
            self.normal_dy[channel][lane] = value.normal_dy[channel]
            self.tangent_dx[channel][lane] = value.tangent_dx[channel]
            self.tangent_dy[channel][lane] = value.tangent_dy[channel]

    @staticmethod
    def select(mask: SIMD[.bool, Self.width], a: Self, b: Self) -> Self:
        return Self(
            Vec3.select(mask, a.normal_dx, b.normal_dx),
            Vec3.select(mask, a.normal_dy, b.normal_dy),
            Vec3.select(mask, a.tangent_dx, b.tangent_dx),
            Vec3.select(mask, a.tangent_dy, b.tangent_dy),
        )


def normalized_derivative[
    width: SIMDLength
](
    value: Vec3[.float32, .world, width],
    derivative: Vec3[.float32, .world, width],
) -> Vec3[.float32, .world, width]:
    var magnitude = length(value)
    var inverse = 1 / magnitude.gt(0).select(magnitude, 1)
    var unit = value * inverse
    return (derivative - unit * dot(unit, derivative)) * inverse


struct SurfaceDifferentials[width: SIMDLength = 1](TrivialRegisterPassable):
    var footprint: TextureFootprint[Self.width]
    var position_dx: Vec3[.float32, .world, Self.width]
    var position_dy: Vec3[.float32, .world, Self.width]
    var valid: SIMD[.bool, Self.width]

    def __init__(
        out self,
        footprint: TextureFootprint[Self.width],
        position_dx: Vec3[.float32, .world, Self.width],
        position_dy: Vec3[.float32, .world, Self.width],
        valid: SIMD[.bool, Self.width] = SIMD[.bool, Self.width](fill=True),
    ):
        self.footprint = footprint
        self.position_dx = position_dx
        self.position_dy = position_dy
        self.valid = valid

    def __init__(out self):
        self.footprint = TextureFootprint[Self.width].point()
        self.position_dx = Vec3[.float32, .world, Self.width](0)
        self.position_dy = Vec3[.float32, .world, Self.width](0)
        self.valid = SIMD[.bool, Self.width](fill=False)

    def mapped(
        self,
        u_gradient: Vec3[.float32, .world, Self.width],
        v_gradient: Vec3[.float32, .world, Self.width],
    ) -> Self:
        var finite_plane = isfinite(self.footprint.dudx)
        var fp = TextureFootprint[Self.width](
            dot(u_gradient, self.position_dx),
            dot(v_gradient, self.position_dx),
            dot(u_gradient, self.position_dy),
            dot(v_gradient, self.position_dy),
        )
        fp = TextureFootprint[Self.width].select(
            finite_plane, fp, self.footprint
        )
        # A constant coordinate stays constant even when an auxiliary ray is
        # parallel to the tangent plane; its footprint is known exactly.
        var varying_u = (
            u_gradient.x.ne(0) | u_gradient.y.ne(0) | u_gradient.z.ne(0)
        )
        var varying_v = (
            v_gradient.x.ne(0) | v_gradient.y.ne(0) | v_gradient.z.ne(0)
        )
        fp.dudx = varying_u.select(fp.dudx, 0)
        fp.dudy = varying_u.select(fp.dudy, 0)
        fp.dvdx = varying_v.select(fp.dvdx, 0)
        fp.dvdy = varying_v.select(fp.dvdy, 0)
        return Self(fp, self.position_dx, self.position_dy, self.valid)


@fieldwise_init
struct RayDifferentials[width: SIMDLength = 1](TrivialRegisterPassable):
    var origin_dx: Vec3[.float32, .world, Self.width]
    var origin_dy: Vec3[.float32, .world, Self.width]
    var direction_dx: Vec3[.float32, .world, Self.width]
    var direction_dy: Vec3[.float32, .world, Self.width]
    var valid: SIMD[.bool, Self.width]

    def __init__(out self):
        self.origin_dx = Vec3[.float32, .world, Self.width](0)
        self.origin_dy = Vec3[.float32, .world, Self.width](0)
        self.direction_dx = Vec3[.float32, .world, Self.width](0)
        self.direction_dy = Vec3[.float32, .world, Self.width](0)
        self.valid = SIMD[.bool, Self.width](fill=False)

    @staticmethod
    def from_neighbors(
        ray: Ray[.float32, .world, Self.width],
        x_ray: Ray[.float32, .world, Self.width],
        y_ray: Ray[.float32, .world, Self.width],
        spacing: Float32,
    ) -> Self:
        var result = Self(
            (x_ray.o - ray.o) * spacing,
            (y_ray.o - ray.o) * spacing,
            (x_ray.d - ray.d) * spacing,
            (y_ray.d - ray.d) * spacing,
            ray.d.is_finite() & x_ray.d.is_finite() & y_ray.d.is_finite(),
        )
        result.valid &= (
            result.origin_dx.is_finite() & result.origin_dy.is_finite()
        )
        return result

    def specular(
        self,
        incident: Vec3[.float32, .world, Self.width],
        outgoing: Vec3[.float32, .world, Self.width],
        normal: Vec3[.float32, .world, Self.width],
        normal_dx: Vec3[.float32, .world, Self.width],
        normal_dy: Vec3[.float32, .world, Self.width],
        position_dx: Vec3[.float32, .world, Self.width],
        position_dy: Vec3[.float32, .world, Self.width],
        relative_eta: SIMD[.float32, Self.width],
        delta: SIMD[.bool, Self.width],
    ) -> Self:
        """Differentiate reflection or Snell transmission on the sampled branch.

        Normals face the incident medium; relative_eta is eta_i / eta_t.
        At a critical angle the transmission derivative is unbounded, so the
        caller's camera estimate supplies subsequent texture footprints.
        """
        var transmitted = dot(outgoing, normal).lt(0)
        var cosine = -dot(incident, normal)
        var transmitted_cosine = -dot(outgoing, normal)
        var safe_cosine = transmitted_cosine.gt(1e-6).select(
            transmitted_cosine, 1
        )
        var valid = (
            self.valid
            & delta
            & incident.is_finite()
            & outgoing.is_finite()
            & normal.is_finite()
            & (
                ~transmitted
                | (transmitted_cosine.gt(1e-6) & relative_eta.gt(0))
            )
        )
        var dx = self.direction_dx
        var dy = self.direction_dy
        var dcx = -(dot(dx, normal) + dot(incident, normal_dx))
        var dcy = -(dot(dy, normal) + dot(incident, normal_dy))
        var reflected_dx = dx + 2 * (normal * dcx + normal_dx * cosine)
        var reflected_dy = dy + 2 * (normal * dcy + normal_dy * cosine)
        var mu = relative_eta * cosine - transmitted_cosine
        var dmu = (
            relative_eta - relative_eta * relative_eta * cosine / safe_cosine
        )
        var refracted_dx = (
            dx * relative_eta + normal * (dmu * dcx) + normal_dx * mu
        )
        var refracted_dy = (
            dy * relative_eta + normal * (dmu * dcy) + normal_dy * mu
        )
        dx = Vec3.select(transmitted, refracted_dx, reflected_dx)
        dy = Vec3.select(transmitted, refracted_dy, reflected_dy)
        valid &= (
            dx.is_finite()
            & dy.is_finite()
            & position_dx.is_finite()
            & position_dy.is_finite()
        )
        return Self(position_dx, position_dy, dx, dy, valid)

    def get(self, lane: Int) -> RayDifferentials[1]:
        return RayDifferentials[1](
            Vec3[.float32, .world](
                self.origin_dx.x[lane],
                self.origin_dx.y[lane],
                self.origin_dx.z[lane],
            ),
            Vec3[.float32, .world](
                self.origin_dy.x[lane],
                self.origin_dy.y[lane],
                self.origin_dy.z[lane],
            ),
            Vec3[.float32, .world](
                self.direction_dx.x[lane],
                self.direction_dx.y[lane],
                self.direction_dx.z[lane],
            ),
            Vec3[.float32, .world](
                self.direction_dy.x[lane],
                self.direction_dy.y[lane],
                self.direction_dy.z[lane],
            ),
            self.valid[lane],
        )

    def surface(
        self,
        ray: Ray[.float32, .world, Self.width],
        t: SIMD[.float32, Self.width],
        normal: Vec3[.float32, .world, Self.width],
        dpdu: Vec3[.float32, .world, Self.width],
        dpdv: Vec3[.float32, .world, Self.width],
    ) -> SurfaceDifferentials[Self.width]:
        if not self.valid.reduce_or():
            return SurfaceDifferentials[Self.width]()
        var dx = self.origin_dx + self.direction_dx * t
        var dy = self.origin_dy + self.direction_dy * t
        var rx = ray.d + self.direction_dx
        var ry = ray.d + self.direction_dy
        var denom_x = dot(normal, rx)
        var denom_y = dot(normal, ry)
        var usable = self.valid & denom_x.ne(0) & denom_y.ne(0)
        dx = dx - rx * (dot(normal, dx) / usable.select(denom_x, 1))
        dy = dy - ry * (dot(normal, dy) / usable.select(denom_y, 1))
        usable &= dx.is_finite() & dy.is_finite()
        var plane_usable = usable
        # Normalize the chart before solving its Gram system, keeping tiny or
        # very large but well-conditioned UV scales representable in Float32.
        var magnitude = max(
            max(abs(dpdu.x), max(abs(dpdu.y), abs(dpdu.z))),
            max(abs(dpdv.x), max(abs(dpdv.y), abs(dpdv.z))),
        )
        var scale = 1 / magnitude.gt(0).select(magnitude, 1)
        var u = dpdu * scale
        var v = dpdv * scale
        var xx = dx * scale
        var yy = dy * scale
        var uu = dot(u, u)
        var uv = dot(u, v)
        var vv = dot(v, v)
        var determinant = uu * vv - uv * uv
        usable &= determinant.ne(0) & isfinite(determinant)
        var inverse = 1 / usable.select(determinant, 1)
        var dudx = (vv * dot(u, xx) - uv * dot(v, xx)) * inverse
        var dvdx = (uu * dot(v, xx) - uv * dot(u, xx)) * inverse
        var dudy = (vv * dot(u, yy) - uv * dot(v, yy)) * inverse
        var dvdy = (uu * dot(v, yy) - uv * dot(u, yy)) * inverse
        usable &= (
            isfinite(dudx) & isfinite(dvdx) & isfinite(dudy) & isfinite(dvdy)
        )
        # Constant/degenerate UV mappings have no invertible chart. Their
        # gradients can still be supplied through mapped(); retain dp/dxy.
        var fallback = (self.valid & ~plane_usable).select(
            bitcast[.float32](UInt32(0x7F800000)), 0
        )
        var zero = Vec3[.float32, .world, Self.width](0)
        return SurfaceDifferentials[Self.width](
            TextureFootprint[Self.width](
                usable.select(dudx, fallback),
                usable.select(dvdx, fallback),
                usable.select(dudy, fallback),
                usable.select(dvdy, fallback),
            ),
            Vec3.select(plane_usable, dx, zero),
            Vec3.select(plane_usable, dy, zero),
            plane_usable,
        )


def differential_sample_spacing(sequence_length: UInt32) -> Float32:
    """Use the full sample sequence so progressive batching cannot change LOD.
    """
    return max(1 / sqrt(Float32(max(sequence_length, 1))), 0.125)


struct TextureRayContext[width: SIMDLength, camera_origin: ImmOrigin](
    Copyable, ImplicitlyCopyable
):
    var rays: RayDifferentials[Self.width]
    var camera: Optional[ImmPointer[Camera, Self.camera_origin]]
    var angular_step: Float32

    def __init__(
        out self: TextureRayContext[Self.width, type_of(camera.value()).origin],
        rays: RayDifferentials[Self.width],
        camera: Optional[ImmPointer[Camera, _]],
        angular_step: Float32 = 0,
    ):
        self.rays = rays
        self.camera = camera
        self.angular_step = angular_step

    def __init__(out self: TextureRayContext[Self.width, ImmStaticOrigin]):
        self.rays = {}
        self.camera = None
        self.angular_step = 0

    def __init__(
        out self: TextureRayContext[Self.width, ImmStaticOrigin],
        rays: RayDifferentials[Self.width],
    ):
        self.rays = rays
        self.camera = None
        self.angular_step = 0

    def __init__(
        out self: TextureRayContext[Self.width, type_of(camera.value()).origin],
        camera: Optional[ImmPointer[Camera, _]],
        angular_step: Float32 = 0,
    ):
        self.rays = {}
        self.camera = camera
        self.angular_step = angular_step

    def get(self, lane: Int) -> TextureRayContext[1, Self.camera_origin]:
        return TextureRayContext[1, Self.camera_origin](
            self.rays.get(lane), self.camera, self.angular_step
        )

    def surface(
        self,
        ray: Ray[.float32, .world, Self.width],
        t: SIMD[.float32, Self.width],
        normal: Vec3[.float32, .world, Self.width],
        dpdu: Vec3[.float32, .world, Self.width],
        dpdv: Vec3[.float32, .world, Self.width],
    ) -> SurfaceDifferentials[Self.width]:
        var result = self.rays.surface(ray, t, normal, dpdu, dpdv)
        var need_fallback = (
            ~self.rays.valid
            | dot(normal, ray.d + self.rays.direction_dx).eq(0)
            | dot(normal, ray.d + self.rays.direction_dy).eq(0)
        )
        if not need_fallback.reduce_or() or not self.camera:
            return result
        ref camera = self.camera.value()[]
        var point = ray.at(t)
        var offset = point - camera.origin.broadcast[Self.width]()
        var distance = length(offset)
        var direction = offset / max(distance, 1e-20)
        var forward = camera.forward.broadcast[Self.width]()
        var axis = cross(forward, direction)
        var cosine = dot(forward, direction)
        var right = camera.right.broadcast[Self.width]()
        var up = camera.up.broadcast[Self.width]()
        var denominator = max(cosine + 1, 1e-6)
        var x = (
            right
            + cross(axis, right)
            + cross(axis, cross(axis, right)) / denominator
        )
        var y = (
            up + cross(axis, up) + cross(axis, cross(axis, up)) / denominator
        )
        # The antipodal rotation is ambiguous; a half turn about camera up is
        # a stable extension outside the camera's visible hemisphere.
        x = Vec3.select(cosine.lt(-0.9999), -right, x)
        y = Vec3.select(cosine.lt(-0.9999), up, y)
        var zero = Vec3[.float32, .world, Self.width](0)
        var approximate = RayDifferentials[Self.width](
            zero,
            zero,
            x * self.angular_step,
            y * self.angular_step,
            distance.gt(0),
        )
        var camera_ray = Ray[.float32, .world, Self.width](
            camera.origin.broadcast[Self.width](), direction
        )
        var fallback = approximate.surface(
            camera_ray, distance, normal, dpdu, dpdv
        )
        result.position_dx = Vec3.select(
            need_fallback, fallback.position_dx, result.position_dx
        )
        result.position_dy = Vec3.select(
            need_fallback, fallback.position_dy, result.position_dy
        )
        result.footprint = TextureFootprint[Self.width](
            need_fallback.select(
                fallback.footprint.dudx, result.footprint.dudx
            ),
            need_fallback.select(
                fallback.footprint.dvdx, result.footprint.dvdx
            ),
            need_fallback.select(
                fallback.footprint.dudy, result.footprint.dudy
            ),
            need_fallback.select(
                fallback.footprint.dvdy, result.footprint.dvdy
            ),
        )
        result.valid = need_fallback.select(fallback.valid, result.valid)
        return result


def filter_sphere_pole[
    width: SIMDLength
](
    footprint: TextureFootprint[width],
    dpdu: Vec3[.float32, .world, width],
    active: SIMD[.bool, width],
) -> TextureFootprint[width]:
    """At a spherical UV pole the azimuth spans the entire texture domain."""
    var pole = active & dot(dpdu, dpdu).eq(0)
    var infinity = SIMD[.float32, width](bitcast[.float32](UInt32(0x7F800000)))
    return TextureFootprint[width].select(
        pole,
        TextureFootprint[width](infinity, infinity, infinity, infinity),
        footprint,
    )
