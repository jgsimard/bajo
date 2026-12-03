"""Geometry-owned opacity and deterministic stochastic hit acceptance."""

from std.memory import bitcast
from std.utils.numerics import isfinite
from bajo.core import Ray, Rayf32, Point3f32, Point3, Vec3
from std.math import acos, atan2, pi
from bajo.core.texture_filter import TextureFootprint
from bajo.core.random import _mix32, _u32_to_unit_float
from bajo.rt.material_types import NO_TEXTURE, SurfaceStore


@fieldwise_init
struct Opacity(Copyable, Writable):
    var scale: Float32
    var texture_index: UInt32
    var u_scale: Float32
    var v_scale: Float32

    def validate(self, image_count: Int) raises:
        if (
            not isfinite(self.scale)
            or self.scale < 0.0
            or not isfinite(self.u_scale)
            or not isfinite(self.v_scale)
        ):
            raise Error(
                "opacity parameters must be finite and scale non-negative"
            )
        if self.texture_index != NO_TEXTURE and self.texture_index >= UInt32(
            image_count
        ):
            raise Error("opacity image index is out of range")

    def evaluate[
        length: SIMDLength = 1
    ](
        self,
        surfaces: SurfaceStore,
        u: SIMD[.float32, length],
        v: SIMD[.float32, length],
        footprint: TextureFootprint[length] = TextureFootprint[length].point(),
    ) -> SIMD[.float32, length]:
        var value = SIMD[.float32, length](self.scale)
        if self.texture_index != NO_TEXTURE:
            value *= surfaces.image_textures[
                Int(self.texture_index)
            ].sample_scalar_filtered(
                u * self.u_scale,
                v * self.v_scale,
                footprint.scale(self.u_scale, self.v_scale),
            )
        return value.clamp(0.0, 1.0)


struct SceneOpacity(Defaultable):
    var records: Dict[UInt32, Opacity]


def opacity_ray_sample[
    length: SIMDLength = 1
](ray: Ray[.float32, .WORLD, length]) -> SIMD[.float32, length]:
    """A deterministic primary/shadow decision independent of BVH order."""
    var seed = SIMD[.uint32, length](UInt32(0xA511E9B3))
    for value in [ray.o.x, ray.o.y, ray.o.z, ray.d.x, ray.d.y, ray.d.z]:
        seed = _mix32(seed ^ bitcast[.uint32](value))
    return _u32_to_unit_float(seed)


def opacity_point_sample[
    length: SIMDLength = 1
](point: Point3[.float32, .WORLD, length]) -> SIMD[.float32, length]:
    """Position-stable coverage for area-light emission, independent of RNG."""
    var seed = SIMD[.uint32, length](UInt32(0x728E5B29))
    for value in [point.x, point.y, point.z]:
        seed = _mix32(seed ^ bitcast[.uint32](value))
    return _u32_to_unit_float(seed)


def opacity_sphere_uv[
    length: SIMDLength = 1
](normal: Vec3[.float32, .WORLD, length]) -> Tuple[
    SIMD[.float32, length], SIMD[.float32, length]
]:
    var phi = atan2(normal.y, normal.x)
    phi = phi.lt(0.0).select(phi + (2.0 * pi), phi)
    return (
        phi / (2.0 * pi),
        acos(normal.z.clamp(-1.0, 1.0)) / pi,
    )


def opacity_accepts[
    length: SIMDLength = 1
](alpha: SIMD[.float32, length], sample: SIMD[.float32, length]) -> SIMD[
    .bool, length
]:
    return alpha.ge(1) | (alpha.gt(0) & sample.le(alpha))
