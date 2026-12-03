"""Host/device-safe light selection, surface sampling, PDFs, and weighting."""

from bajo.core.sampling import power_heuristic
from bajo.core.mappings import equal_area_square_to_sphere
from std.utils.numerics import max_finite, isfinite
from std.math import abs, sqrt
from bajo.core.geometry import sample_triangle_surface, sample_sphere_surface
from bajo.core import Point3, Vec3, dot, length2, normalize
from bajo.rt.rays import RT_RAY_T_MIN, RT_SHADOW_END_OFFSET
from bajo.rt.material_types import Integrator
from bajo.rt.lighting_types import _light_importance
from bajo.rt.opacity import opacity_sphere_uv
from bajo.rt.delta_lights import LightKind


struct DirectLightCandidate[length: SIMDLength = 1](TrivialRegisterPassable):
    """Light candidate before visibility, BSDF evaluation and MIS weighting.

    Finite light IDs index the prepared distribution; environment IDs equal
    its finite light count. Primitive IDs retain geometry ownership, with
    UInt32.max for environments and delta lights; is_environment distinguishes
    them. Authored spectra use radiance_scale for geometric attenuation.
    """

    var valid: SIMD[.bool, Self.length]
    var direction: Vec3[.float32, .WORLD, Self.length]
    var emission: Vec3[.float32, .WORLD, Self.length]
    var surface_cosine: SIMD[.float32, Self.length]
    var light_pdf: SIMD[.float32, Self.length]
    var shadow_t_max: SIMD[.float32, Self.length]
    var spectrum_ids: SIMD[.uint32, Self.length]
    var is_environment: SIMD[.bool, Self.length]

    var light_id: SIMD[.uint32, Self.length]
    var primitive: SIMD[.uint32, Self.length]
    var is_delta: SIMD[.bool, Self.length]
    var radiance_scale: SIMD[.float32, Self.length]

    def __init__(
        out self,
        valid: SIMD[.bool, Self.length],
        direction: Vec3[.float32, .WORLD, Self.length],
        emission: Vec3[.float32, .WORLD, Self.length],
        surface_cosine: SIMD[.float32, Self.length],
        light_pdf: SIMD[.float32, Self.length],
        shadow_t_max: SIMD[.float32, Self.length],
        spectrum_ids: SIMD[.uint32, Self.length] = UInt32.max,
        is_environment: SIMD[.bool, Self.length] = SIMD[.bool, Self.length](
            fill=False
        ),
        light_id: SIMD[.uint32, Self.length] = UInt32.max,
        primitive: SIMD[.uint32, Self.length] = UInt32.max,
        is_delta: SIMD[.bool, Self.length] = SIMD[.bool, Self.length](
            fill=False
        ),
        radiance_scale: SIMD[.float32, Self.length] = 1,
    ):
        self.valid = valid
        self.direction = direction
        self.emission = emission
        self.surface_cosine = surface_cosine
        self.light_pdf = light_pdf
        self.shadow_t_max = shadow_t_max
        self.spectrum_ids = spectrum_ids
        self.is_environment = is_environment
        self.light_id = light_id
        self.primitive = primitive
        self.is_delta = is_delta
        self.radiance_scale = radiance_scale

    @staticmethod
    def make_empty() -> Self:
        return Self(
            SIMD[.bool, Self.length](fill=False),
            Vec3[.float32, .WORLD, Self.length](0.0),
            Vec3[.float32, .WORLD, Self.length](0.0),
            0.0,
            0.0,
            0.0,
            UInt32.max,
            SIMD[.bool, Self.length](fill=False),
        )


@fieldwise_init
struct _DeltaLightParameters[length: SIMDLength](TrivialRegisterPassable):
    var kind: SIMD[.uint32, Self.length]
    var position: Point3[.float32, .WORLD, Self.length]
    var axis: Vec3[.float32, .WORLD, Self.length]
    var cos_outer: SIMD[.float32, Self.length]
    var cos_inner: SIMD[.float32, Self.length]
    var spot_x: Vec3[.float32, .WORLD, Self.length]
    var spot_y: Vec3[.float32, .WORLD, Self.length]
    var spot_z: Vec3[.float32, .WORLD, Self.length]
    var intensity: Vec3[.float32, .WORLD, Self.length]
    var selection_pdf: SIMD[.float32, Self.length]
    var spectrum: SIMD[.uint32, Self.length]
    var light_id: SIMD[.uint32, Self.length]


def sample_delta_light[
    length: SIMDLength
](
    light: _DeltaLightParameters[length],
    point: Point3[.float32, .WORLD, length],
    normal: Vec3[.float32, .WORLD, length],
    allow_transmission: SIMD[.bool, length],
) -> DirectLightCandidate[length]:
    var distant = light.kind.eq(LightKind.distant.value())
    var spot = light.kind.eq(LightKind.spot.value())
    var offset = light.position - point
    var distance_squared = length2(offset)
    var distance = sqrt(max(distance_squared, 0))
    var finite = distance_squared.gt(0) & isfinite(distance_squared)
    var direction = Vec3.select(
        distant, normalize(light.axis), offset / finite.select(distance, 1)
    )
    var cosine = dot(normal, direction)
    var surface_cosine = allow_transmission.select(abs(cosine), max(cosine, 0))
    var local = Vec3[.float32, .WORLD, length](
        dot(light.spot_x, -direction),
        dot(light.spot_y, -direction),
        dot(light.spot_z, -direction),
    )
    var local_length = sqrt(length2(local))
    var local_cosine = local.z / local_length.gt(0).select(local_length, 1)
    var span = light.cos_inner - light.cos_outer
    var t = (
        (local_cosine - light.cos_outer) / span.gt(0).select(span, 1)
    ).clamp(0, 1)
    var falloff = span.gt(0).select(
        t * t * (3 - 2 * t),
        local_cosine.gt(light.cos_outer).select(SIMD[.float32, length](1), 0),
    )
    var scale = distant.select(
        SIMD[.float32, length](1), 1 / finite.select(distance_squared, 1)
    )
    scale *= spot.select(falloff, 1)
    var shadow_max = distant.select(
        max_finite[.float32](), distance - RT_SHADOW_END_OFFSET
    )
    var valid = (
        (distant | finite)
        & surface_cosine.gt(0)
        & shadow_max.gt(RT_RAY_T_MIN)
        & light.selection_pdf.gt(0)
        & scale.gt(0)
        & direction.is_finite()
    )
    return DirectLightCandidate[length](
        valid,
        direction,
        light.intensity * scale,
        surface_cosine,
        light.selection_pdf,
        shadow_max,
        light.spectrum,
        light_id=light.light_id,
        is_delta=SIMD[.bool, length](fill=True),
        radiance_scale=scale,
    )


@fieldwise_init
struct _LightSurfaceSample[length: SIMDLength = 1](TrivialRegisterPassable):
    var valid: SIMD[.bool, Self.length]
    var point: Point3[.float32, .WORLD, Self.length]
    var normal: Vec3[.float32, .WORLD, Self.length]
    var u: SIMD[.float32, Self.length]
    var v: SIMD[.float32, Self.length]


def _sample_triangle_light_surface[
    length: SIMDLength = 1
](
    p0: Point3[.float32, .WORLD, length],
    p1: Point3[.float32, .WORLD, length],
    p2: Point3[.float32, .WORLD, length],
    random_u: SIMD[.float32, length],
    random_v: SIMD[.float32, length],
) -> _LightSurfaceSample[length]:
    var sample = sample_triangle_surface(p0, p1, p2, random_u, random_v)
    var root_u = sqrt(random_u)
    var barycentric1 = root_u * (1.0 - random_v)
    var barycentric2 = root_u - barycentric1
    return _LightSurfaceSample[length](
        sample.valid, sample.point, sample.normal, barycentric1, barycentric2
    )


def _sample_sphere_light_surface[
    length: SIMDLength = 1
](
    center: Point3[.float32, .WORLD, length],
    radius: SIMD[.float32, length],
    normal: Vec3[.float32, .WORLD, length],
) -> _LightSurfaceSample[length]:
    var sample = sample_sphere_surface(center, radius, normal)
    var uv = opacity_sphere_uv(sample.normal)
    return _LightSurfaceSample[length](
        sample.valid,
        sample.point,
        sample.normal,
        uv[0],
        uv[1],
    )


def light_sample_uv[
    length: SIMDLength = 1
](
    u0: SIMD[.float32, length],
    v0: SIMD[.float32, length],
    u1: SIMD[.float32, length],
    v1: SIMD[.float32, length],
    u2: SIMD[.float32, length],
    v2: SIMD[.float32, length],
    b1: SIMD[.float32, length],
    b2: SIMD[.float32, length],
) -> Tuple[SIMD[.float32, length], SIMD[.float32, length]]:
    var b0 = 1.0 - b1 - b2
    return (b0 * u0 + b1 * u1 + b2 * u2, b0 * v0 + b1 * v1 + b2 * v2)


@fieldwise_init
struct _DirectLightGeometrySample[length: SIMDLength = 1](
    TrivialRegisterPassable
):
    var valid: SIMD[.bool, Self.length]
    var direction: Vec3[.float32, .WORLD, Self.length]
    var surface_cosine: SIMD[.float32, Self.length]
    var light_pdf: SIMD[.float32, Self.length]
    var shadow_t_max: SIMD[.float32, Self.length]


def environment_pixel_direction[
    length: SIMDLength
](
    pixel: SIMD[.int64, length],
    width: Int,
    height: Int,
    jitter_u: SIMD[.float32, length],
    jitter_v: SIMD[.float32, length],
) -> Vec3[.float32, .LOCAL, length]:
    var x = pixel % SIMD[.int64, length](width)
    var y = pixel / SIMD[.int64, length](width)
    var u = (x.cast[.float32]() + jitter_u) / Float32(width)
    var v = (y.cast[.float32]() + jitter_v) / Float32(height)
    return equal_area_square_to_sphere[.LOCAL, length](u, v)


def finite_light_sample[
    length: SIMDLength
](selection: SIMD[.float32, length], environment_probability: Float32) -> SIMD[
    .float32, length
]:
    var finite_probability = 1 - environment_probability
    var u = (
        selection - environment_probability
    ) / finite_probability if finite_probability > 0 else SIMD[
        .float32, length
    ](
        0
    )
    return u.clamp(0, 0.99999994)


def finish_environment_light_geometry[
    length: SIMDLength
](
    normal: Vec3[.float32, .WORLD, length],
    direction: Vec3[.float32, .WORLD, length],
    pdf: SIMD[.float32, length],
    allow_transmission: SIMD[.bool, length],
) -> _DirectLightGeometrySample[length]:
    var cosine = dot(normal, direction)
    var surface_cosine = allow_transmission.select(abs(cosine), max(cosine, 0))
    return _DirectLightGeometrySample[length](
        surface_cosine.gt(0) & pdf.gt(0),
        direction,
        surface_cosine,
        pdf,
        max_finite[.float32](),
    )


def _empty_direct_light_geometry[
    length: SIMDLength = 1
]() -> _DirectLightGeometrySample[length]:
    return _DirectLightGeometrySample[length](
        SIMD[.bool, length](fill=False),
        Vec3[.float32, .WORLD, length](0.0),
        0.0,
        0.0,
        0.0,
    )


def _solid_angle_light_pdf[
    length: SIMDLength = 1
](
    distance_squared: SIMD[.float32, length],
    light_cosine: SIMD[.float32, length],
    emission: Vec3[.float32, .WORLD, length],
    total_light_weight: Float32,
) -> SIMD[.float32, length]:
    if total_light_weight <= 0.0:
        return 0.0
    var valid = light_cosine.gt(0.0)
    return valid.select(
        distance_squared
        * _light_importance(emission)
        / (valid.select(light_cosine, 1.0) * total_light_weight),
        0.0,
    )


def _finish_direct_light_geometry[
    length: SIMDLength = 1
](
    point: Point3[.float32, .WORLD, length],
    normal: Vec3[.float32, .WORLD, length],
    light: _LightSurfaceSample[length],
    emission: Vec3[.float32, .WORLD, length],
    total_light_weight: Float32,
    allow_transmission: SIMD[.bool, length] = SIMD[.bool, length](fill=False),
    two_sided: SIMD[.bool, length] = SIMD[.bool, length](fill=False),
) -> _DirectLightGeometrySample[length]:
    if total_light_weight <= 0.0:
        return _empty_direct_light_geometry[length]()
    var to_light = light.point - point
    var distance_squared = length2(to_light)
    var valid = light.valid & distance_squared.gt(1.0e-8)
    var distance = sqrt(valid.select(distance_squared, 1.0))
    var direction = to_light / distance
    var cosine = dot(normal, direction)
    var surface_cosine = allow_transmission.select(
        abs(cosine), max(cosine, 0.0)
    )
    var cosine_at_light = dot(light.normal, -direction)
    var light_cosine = two_sided.select(
        abs(cosine_at_light), max(cosine_at_light, 0.0)
    )
    var shadow_t_max = distance - RT_SHADOW_END_OFFSET
    valid &= (
        surface_cosine.gt(0.0)
        & light_cosine.gt(0.0)
        & shadow_t_max.gt(RT_RAY_T_MIN)
    )
    return _DirectLightGeometrySample[length](
        valid,
        Vec3.select(valid, direction, Vec3[.float32, .WORLD, length](0.0)),
        valid.select(surface_cosine, 0.0),
        valid.select(
            _solid_angle_light_pdf(
                distance_squared, light_cosine, emission, total_light_weight
            )
            * two_sided.select(Float32(2.0), 1.0),
            0.0,
        ),
        valid.select(shadow_t_max, 0.0),
    )


def _emissive_hit_light_pdf[
    length: SIMDLength = 1
](
    ray_direction: Vec3[.float32, .WORLD, length],
    hit_t: SIMD[.float32, length],
    normal: Vec3[.float32, .WORLD, length],
    emission: Vec3[.float32, .WORLD, length],
    total_light_weight: Float32,
    two_sided: SIMD[.bool, length] = SIMD[.bool, length](fill=False),
) -> SIMD[.float32, length]:
    """Evaluate emissive-hit light PDFs at any width, including one."""
    var cosine = dot(normal, -normalize(ray_direction))
    var light_cosine = two_sided.select(abs(cosine), max(cosine, 0.0))
    return _solid_angle_light_pdf(
        hit_t * hit_t * length2(ray_direction),
        light_cosine,
        emission,
        total_light_weight,
    ) * two_sided.select(Float32(2.0), 1.0)


def _emissive_hit_weight_from_pdf[
    integrator: Integrator,
    length: SIMDLength = 1,
](
    bounce: UInt32,
    previous_delta: SIMD[.bool, length],
    previous_bsdf_pdf: SIMD[.float32, length],
    light_pdf: SIMD[.float32, length],
) -> SIMD[.float32, length]:
    return _emissive_hit_weight_from_pdf[length](
        integrator, bounce, previous_delta, previous_bsdf_pdf, light_pdf
    )


def _emissive_hit_weight_from_pdf[
    length: SIMDLength = 1,
](
    integrator: Integrator,
    bounce: UInt32,
    previous_delta: SIMD[.bool, length],
    previous_bsdf_pdf: SIMD[.float32, length],
    light_pdf: SIMD[.float32, length],
) -> SIMD[.float32, length]:
    """Apply one NEE/MIS policy to scalar and packet emission."""
    if bounce > 0:
        match integrator:
            case .NEE:
                return previous_delta.select(Float32(1.0), 0.0)
            case .MIS:
                return previous_delta.select(
                    Float32(1.0), power_heuristic(previous_bsdf_pdf, light_pdf)
                )
            case .PATH | .AO | .NORMALS:
                pass
    return 1.0


def _direct_light_scale[
    integrator: Integrator, length: SIMDLength
](
    surface_cosine: SIMD[.float32, length],
    light_pdf: SIMD[.float32, length],
    bsdf_pdf: SIMD[.float32, length],
    valid: SIMD[.bool, length],
    is_delta: SIMD[.bool, length] = SIMD[.bool, length](fill=False),
) -> SIMD[.float32, length]:
    comptime assert Integrator.uses_direct_lighting[integrator]
    return _direct_light_scale[length](
        integrator, surface_cosine, light_pdf, bsdf_pdf, valid, is_delta
    )


def _direct_light_scale[
    length: SIMDLength,
](
    integrator: Integrator,
    surface_cosine: SIMD[.float32, length],
    light_pdf: SIMD[.float32, length],
    bsdf_pdf: SIMD[.float32, length],
    valid: SIMD[.bool, length],
    is_delta: SIMD[.bool, length] = SIMD[.bool, length](fill=False),
) -> SIMD[.float32, length]:
    """Weight a direct-light sample using the selected NEE/MIS estimator."""
    var ok = valid & light_pdf.gt(0.0) & bsdf_pdf.gt(0.0)
    var safe_light_pdf = ok.select(light_pdf, 1.0)
    var estimator_weight = SIMD[.float32, length](1.0)
    if integrator == .MIS:
        estimator_weight = is_delta.select(
            SIMD[.float32, length](1), power_heuristic(light_pdf, bsdf_pdf)
        )
    return ok.select(surface_cosine * estimator_weight / safe_light_pdf, 0.0)
