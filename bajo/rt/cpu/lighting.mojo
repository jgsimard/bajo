"""Emission and next-event estimation for CPU path integrators."""

from std.utils.numerics import max_finite
from std.math import abs

from std.memory import Pointer
from std.sys.info import size_of
from bajo.rt.lighting_types import LightRecord
from bajo.core import Point3, Ray, Vec3, dot, normalize
from bajo.core import Point3f32
from .opacity import point_opacity_visibility
from bajo.core.random import Rng, unit_vector_from_samples
from bajo.bvh.constants import PrimitiveKind
from bajo.rt.common import (
    environment_light_pdf,
    environment_pdf_from_radiance,
    environment_radiance,
)
from bajo.core.mappings import (
    equal_area_square_to_sphere,
    equal_area_sphere_to_square,
)
from bajo.core.sampling import draw_alias_column, resolve_alias_draw
from bajo.rt.lighting import (
    _emissive_hit_light_pdf,
    _emissive_hit_weight_from_pdf,
    _finish_direct_light_geometry,
    _sample_sphere_light_surface,
    _sample_triangle_light_surface,
    light_sample_uv,
)

from bajo.rt.material_types import (
    Integrator,
    MaterialKind,
    PRIMITIVE_INDEX_BITS,
    SURFACE_INDEX_BITS,
)
from bajo.rt.shading_types import ShadingPoint, SurfaceHit
from .scene import CpuScene
from bajo.rt.spectral_light_distribution import SpectralLightDistributionView


@fieldwise_init
struct _DirectLightSample[length: SIMDLength = 1](Copyable):
    """Visible light sample before applying the surface BSDF."""

    var valid: SIMD[.bool, Self.length]
    var direction: Vec3[.float32, .WORLD, Self.length]
    var emission: Vec3[.float32, .WORLD, Self.length]
    var surface_cosine: SIMD[.float32, Self.length]
    var light_pdf: SIMD[.float32, Self.length]
    var shadow_t_max: SIMD[.float32, Self.length]
    var spectrum_ids: SIMD[.uint32, Self.length]
    var is_environment: SIMD[.bool, Self.length]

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


def _emissive_hit_weight[
    integrator: Integrator,
    world_bvh_width: SIMDLength,
    instance_bvh_width: SIMDLength,
    length: SIMDLength = 1,
](
    world: CpuScene[world_bvh_width, instance_bvh_width],
    ray: Ray[.float32, .WORLD, length],
    hit: SurfaceHit[length],
    emission: Vec3[.float32, .WORLD, length],
    bounce: Int,
    previous_bsdf_pdf: SIMD[.float32, length],
    previous_delta: SIMD[.bool, length],
    active: SIMD[.bool, length] = SIMD[.bool, length](fill=True),
) -> SIMD[.float32, length]:
    return _emissive_hit_weight(
        integrator,
        world,
        ray,
        hit,
        emission,
        bounce,
        previous_bsdf_pdf,
        previous_delta,
        active,
    )


def _emissive_hit_weight[
    world_bvh_width: SIMDLength,
    instance_bvh_width: SIMDLength,
    length: SIMDLength = 1,
](
    integrator: Integrator,
    world: CpuScene[world_bvh_width, instance_bvh_width],
    ray: Ray[.float32, .WORLD, length],
    hit: SurfaceHit[length],
    emission: Vec3[.float32, .WORLD, length],
    bounce: Int,
    previous_bsdf_pdf: SIMD[.float32, length],
    previous_delta: SIMD[.bool, length],
    active: SIMD[.bool, length] = SIMD[.bool, length](fill=True),
) -> SIMD[.float32, length]:
    var light_pdf = SIMD[.float32, length](0.0)
    if integrator == .MIS:
        if bounce > 0 and (active & ~previous_delta).reduce_or():
            light_pdf = _emissive_hit_light_pdf(
                ray.d,
                hit.t,
                hit.geometric_normal,
                emission,
                world.scene_data().total_light_weight(),
                hit.emission_two_sided,
            )
    return _emissive_hit_weight_from_pdf[length](
        integrator, UInt32(bounce), previous_delta, previous_bsdf_pdf, light_pdf
    )


def light_pdf_for_emissive_hit[
    world_bvh_width: SIMDLength,
    instance_bvh_width: SIMDLength,
    length: SIMDLength = 1,
](
    world: CpuScene[world_bvh_width, instance_bvh_width],
    ray: Ray[.float32, .WORLD, length],
    hit: SurfaceHit[length],
    active: SIMD[.bool, length] = SIMD[.bool, length](fill=True),
) -> SIMD[.float32, length]:
    ref data = world.scene_data()
    var radiance = hit.emission
    var legacy = (hit.surface.value >> SURFACE_INDEX_BITS).eq(
        MaterialKind.EMISSIVE.value()
    )
    if (legacy & active).reduce_or():
        radiance = Vec3.select(
            legacy,
            data.surfaces().emitted_radiance(
                hit.surface, hit.front_face, legacy & active
            ),
            radiance,
        )
    var emitting = (
        active
        & hit.hit
        & hit.emission_visible
        & radiance.max_component().gt(0.0)
    )
    if not emitting.reduce_or():
        return 0.0
    return emitting.select(
        _emissive_hit_light_pdf(
            ray.d,
            hit.t,
            hit.geometric_normal,
            radiance,
            data.total_light_weight(),
            hit.emission_two_sided,
        ),
        0.0,
    )


def environment_pdf_for_miss[
    world_bvh_width: SIMDLength,
    instance_bvh_width: SIMDLength,
](
    world: CpuScene[world_bvh_width, instance_bvh_width],
    direction: Vec3[.float32, .WORLD, 1],
) -> Float32:
    ref data = world.scene_data()
    return environment_light_pdf(
        data.environment(),
        data.surfaces(),
        data.environment_weight(),
        data.total_light_weight(),
        direction,
    )[0]


def _environment_miss_weight[
    integrator: Integrator,
    world_bvh_width: SIMDLength,
    instance_bvh_width: SIMDLength,
    length: SIMDLength = 1,
](
    world: CpuScene[world_bvh_width, instance_bvh_width],
    emission: Vec3[.float32, .WORLD, length],
    bounce: Int,
    previous_bsdf_pdf: SIMD[.float32, length],
    previous_delta: SIMD[.bool, length],
) -> SIMD[.float32, length]:
    return _environment_miss_weight(
        integrator, world, emission, bounce, previous_bsdf_pdf, previous_delta
    )


def _environment_miss_weight[
    world_bvh_width: SIMDLength,
    instance_bvh_width: SIMDLength,
    length: SIMDLength = 1,
](
    integrator: Integrator,
    world: CpuScene[world_bvh_width, instance_bvh_width],
    emission: Vec3[.float32, .WORLD, length],
    bounce: Int,
    previous_bsdf_pdf: SIMD[.float32, length],
    previous_delta: SIMD[.bool, length],
) -> SIMD[.float32, length]:
    var light_pdf = SIMD[.float32, length](0.0)
    if integrator == .MIS:
        if bounce > 0 and (~previous_delta).reduce_or():
            ref data = world.scene_data()
            light_pdf = environment_pdf_from_radiance(
                data.environment(),
                data.environment_weight(),
                data.total_light_weight(),
                emission,
            )
    return _emissive_hit_weight_from_pdf[length](
        integrator, UInt32(bounce), previous_delta, previous_bsdf_pdf, light_pdf
    )


def _sample_environment_candidate[
    world_bvh_width: SIMDLength,
    instance_bvh_width: SIMDLength,
    length: SIMDLength = 1,
](
    world: CpuScene[world_bvh_width, instance_bvh_width],
    point: ShadingPoint[length],
    random_u: SIMD[.float32, length],
    random_v: SIMD[.float32, length],
    jitter_v: SIMD[.float32, length],
    allow_transmission: SIMD[.bool, length] = SIMD[.bool, length](fill=False),
    lighting: Optional[SpectralLightDistributionView[_]] = Optional[
        SpectralLightDistributionView[]
    ](),
) -> _DirectLightSample[length]:
    ref data = world.scene_data()
    var alias_count = len(data.environment_alias_probabilities())
    if case .some(ref spectral) = lighting:
        alias_count = Int(spectral.environment_count)
    var local_direction: Vec3[.float32, .LOCAL, length]
    if alias_count > 0:
        var draw = draw_alias_column(random_u, alias_count)
        var probability: SIMD[.float32, length]
        var alias_index: SIMD[.uint32, length]
        if case .some(ref spectral) = lighting:
            probability = spectral.environment_probabilities.unsafe_gather(
                draw.column
            )
            alias_index = spectral.environment_aliases.unsafe_gather(
                draw.column
            )
        else:
            probability = (
                data.environment_alias_probabilities()
                .unsafe_ptr()
                .unsafe_gather(draw.column)
            )
            alias_index = (
                data.environment_alias_indices()
                .unsafe_ptr()
                .unsafe_gather(draw.column)
            )
        var pixel_idx = resolve_alias_draw(draw, probability, alias_index)
        ref texture = data.surfaces().image_textures[
            Int(data.environment().texture_index)
        ]
        var pixel_x = pixel_idx % SIMD[.int64, length](texture.width)
        var pixel_y = pixel_idx / SIMD[.int64, length](texture.width)
        var u = (pixel_x.cast[.float32]() + random_v) / Float32(texture.width)
        var v = (pixel_y.cast[.float32]() + jitter_v) / Float32(texture.height)
        local_direction = equal_area_square_to_sphere[.LOCAL, length](u, v)
    else:
        local_direction = unit_vector_from_samples[.LOCAL, length](
            random_u, random_v
        )
    ref transform = data.environment().light_to_world
    var direction = normalize(
        Vec3[.float32, .WORLD, length](
            transform.m00 * local_direction.x
            + transform.m01 * local_direction.y
            + transform.m02 * local_direction.z,
            transform.m10 * local_direction.x
            + transform.m11 * local_direction.y
            + transform.m12 * local_direction.z,
            transform.m20 * local_direction.x
            + transform.m21 * local_direction.y
            + transform.m22 * local_direction.z,
        )
    )
    var cosine = dot(point.normal, direction)
    var surface_cosine = allow_transmission.select(
        abs(cosine), max(cosine, 0.0)
    )
    var emission = environment_radiance(
        data.environment(), data.surfaces(), direction
    )
    var light_pdf = environment_pdf_from_radiance(
        data.environment(),
        data.environment_weight(),
        data.total_light_weight(),
        emission,
    )
    if case .some(ref spectral) = lighting:
        if data.environment().kind == .IMAGE:
            var uv = equal_area_sphere_to_square(local_direction)
            emission = (
                data.surfaces()
                .image_textures[Int(data.environment().texture_index)]
                .sample_environment(uv.u, uv.v)
            )
        light_pdf = spectral.environment_pdf(data.environment().kind, emission)
    return _DirectLightSample[length](
        surface_cosine.gt(0.0) & light_pdf.gt(0.0),
        direction,
        emission,
        surface_cosine,
        light_pdf,
        max_finite[.float32](),
        UInt32.max,
        SIMD[.bool, length](fill=True),
    )


def _sample_direct_light_candidate[
    world_bvh_width: SIMDLength,
    instance_bvh_width: SIMDLength,
    length: SIMDLength = 1,
](
    world: CpuScene[world_bvh_width, instance_bvh_width],
    point: ShadingPoint[length],
    mut rng: Rng[length],
    active: SIMD[.bool, length] = SIMD[.bool, length](fill=True),
    allow_transmission: SIMD[.bool, length] = SIMD[.bool, length](fill=False),
    lighting: Optional[SpectralLightDistributionView[_]] = Optional[
        SpectralLightDistributionView[]
    ](),
) -> _DirectLightSample[length]:
    """Select and sample emitters across a packet; scalar is width one."""
    ref data = world.scene_data()
    ref lights = data.lights()
    var total_weight = data.total_light_weight()
    var environment_weight = data.environment_weight()
    var environment_count = len(data.environment_alias_probabilities())
    if case .some(ref spectral) = lighting:
        total_weight = spectral.total_weight
        environment_weight = spectral.environment_weight
        environment_count = Int(spectral.environment_count)
    if total_weight <= 0.0 or not active.reduce_or():
        return _DirectLightSample[length].make_empty()
    var selection_u = rng.f32()
    var environment_probability = environment_weight / total_weight
    var environment_lanes = active & selection_u.lt(environment_probability)
    var result = _DirectLightSample[length].make_empty()
    var u = rng.f32()
    var v = rng.f32()
    var jitter_v = SIMD[.float32, length](0.0)
    if environment_lanes.reduce_or():
        if environment_count > 0:
            jitter_v = rng.f32()
        result = _sample_environment_candidate(
            world, point, u, v, jitter_v, allow_transmission, lighting
        )
        result.valid &= environment_lanes
    var finite_lanes = active & ~environment_lanes
    if len(lights.records) == 0 or not finite_lanes.reduce_or():
        return result^
    var finite_probability = 1.0 - environment_probability
    var finite_u = (
        selection_u - environment_probability
    ) / finite_probability if finite_probability > 0.0 else SIMD[
        .float32, length
    ](
        0.0
    )
    var draw = draw_alias_column(
        finite_lanes.select(finite_u.clamp(0.0, 0.99999994), 0.0),
        len(lights.records),
    )
    var probability: SIMD[.float32, length]
    var alias_index: SIMD[.uint32, length]
    if case .some(ref spectral) = lighting:
        probability = spectral.probabilities.unsafe_gather(draw.column)
        alias_index = spectral.aliases.unsafe_gather(draw.column)
    else:
        probability = lights.alias_probabilities.unsafe_ptr().unsafe_gather(
            draw.column
        )
        alias_index = lights.alias_indices.unsafe_ptr().unsafe_gather(
            draw.column
        )
    var selected = resolve_alias_draw(draw, probability, alias_index)
    # Read each field across records, using the field's actual address and
    # the ABI record stride. Inactive lanes always reference record zero.
    comptime stride = size_of[LightRecord]() // size_of[Float32]()
    var offsets = finite_lanes.select(selected, 0).cast[.int64]() * SIMD[
        .int64, length
    ](stride)
    var p0_fields = Pointer(to=lights.records[0].p0.x)
    var p1_fields = Pointer(to=lights.records[0].p1.x)
    var p2_fields = Pointer(to=lights.records[0].p2.x)
    var p0 = Point3[.float32, .WORLD, length](
        p0_fields.unsafe_gather(offsets),
        p0_fields.unsafe_gather(offsets + 1),
        p0_fields.unsafe_gather(offsets + 2),
    )
    var p1 = Point3[.float32, .WORLD, length](
        p1_fields.unsafe_gather(offsets),
        p1_fields.unsafe_gather(offsets + 1),
        p1_fields.unsafe_gather(offsets + 2),
    )
    var p2 = Point3[.float32, .WORLD, length](
        p2_fields.unsafe_gather(offsets),
        p2_fields.unsafe_gather(offsets + 1),
        p2_fields.unsafe_gather(offsets + 2),
    )
    var radius = Pointer(to=lights.records[0].radius).unsafe_gather(offsets)
    var primitives = Pointer(
        to=lights.records[0].primitive.value
    ).unsafe_gather(offsets)
    var spheres = (primitives >> PRIMITIVE_INDEX_BITS).eq(
        PrimitiveKind.SPHERE.value()
    ) & finite_lanes
    var radiance = Pointer(to=lights.records[0].radiance.x)
    var emission = Vec3[.float32, .WORLD, length](
        radiance.unsafe_gather(offsets),
        radiance.unsafe_gather(offsets + 1),
        radiance.unsafe_gather(offsets + 2),
    )
    var two_sided = (
        Pointer(to=lights.records[0].flags).unsafe_gather(offsets).ne(0)
    )
    # Finite emitters and uniform environments share the two draws; image
    # environments use u for alias selection, v and jitter_v for pixel jitter.
    var surface_sample = _sample_triangle_light_surface(p0, p1, p2, u, v)
    if spheres.reduce_or():
        var normal = unit_vector_from_samples[.WORLD, length](u, v)
        var sphere = _sample_sphere_light_surface(p0, radius, normal)
        surface_sample.point = Point3.select(
            spheres, sphere.point, surface_sample.point
        )
        surface_sample.normal = Vec3.select(
            spheres, sphere.normal, surface_sample.normal
        )
        surface_sample.u = spheres.select(sphere.u, surface_sample.u)
        surface_sample.v = spheres.select(sphere.v, surface_sample.v)
        surface_sample.valid |= spheres
    if len(data.opacity().records):
        var uv_fields = Pointer(to=lights.records[0].uv0_u)
        var uv = light_sample_uv(
            uv_fields.unsafe_gather(offsets),
            uv_fields.unsafe_gather(offsets + 1),
            uv_fields.unsafe_gather(offsets + 2),
            uv_fields.unsafe_gather(offsets + 3),
            uv_fields.unsafe_gather(offsets + 4),
            uv_fields.unsafe_gather(offsets + 5),
            surface_sample.u,
            surface_sample.v,
        )
        var texture_u = spheres.select(surface_sample.u, uv[0])
        var texture_v = spheres.select(surface_sample.v, uv[1])
        surface_sample.valid &= point_opacity_visibility(
            data,
            primitives,
            texture_u,
            texture_v,
            surface_sample.point,
            finite_lanes,
        )
    var sampling_emission = emission
    if case .some(ref spectral) = lighting:
        var importance = spectral.weights.unsafe_gather(selected)
        sampling_emission = Vec3[.float32, .WORLD, length](
            importance, importance, importance
        )
    var geometry = _finish_direct_light_geometry(
        point.p,
        point.normal,
        surface_sample,
        sampling_emission,
        total_weight,
        allow_transmission,
        two_sided,
    )
    result.spectrum_ids = lights.spectrum_ids.unsafe_ptr().unsafe_gather(
        selected, finite_lanes, result.spectrum_ids
    )
    result.is_environment = environment_lanes
    result.valid |= finite_lanes & geometry.valid
    result.direction = Vec3.select(
        finite_lanes, geometry.direction, result.direction
    )
    result.emission = Vec3.select(finite_lanes, emission, result.emission)
    result.surface_cosine = finite_lanes.select(
        geometry.surface_cosine, result.surface_cosine
    )
    result.light_pdf = finite_lanes.select(geometry.light_pdf, result.light_pdf)
    result.shadow_t_max = finite_lanes.select(
        geometry.shadow_t_max, result.shadow_t_max
    )
    return result^
