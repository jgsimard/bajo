"""Emission and next-event estimation for CPU path integrators."""

from bajo.rt.scene_data import SceneData
from std.memory import Pointer
from std.sys.info import size_of
from bajo.rt.lighting_types import LightRecord
from bajo.core import Point3, Ray, Vec3, normalize
from .opacity import point_opacity_visibility
from bajo.core.random import Rng, unit_vector_from_samples
from bajo.bvh.constants import PrimitiveKind
from bajo.rt.environment_collection import (
    scene_environment_pdf,
    scene_environment_radiance,
)

from bajo.rt.texture_footprint import TextureRayContext
from bajo.core.sampling import draw_alias_column, resolve_alias_draw
from bajo.rt.lighting import (
    DirectLightCandidate,
    _DeltaLightParameters,
    sample_delta_light,
    environment_pixel_direction,
    finite_light_sample,
    finish_environment_light_geometry,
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


def _emissive_hit_weight[
    integrator: Integrator,
    world_bvh_width: SIMDLength,
    instance_bvh_width: SIMDLength,
    length: SIMDLength = 1,
](
    world: CpuScene[world_bvh_width, instance_bvh_width],
    ray: Ray[.float32, .world, length],
    hit: SurfaceHit[length],
    emission: Vec3[.float32, .world, length],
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
    ray: Ray[.float32, .world, length],
    hit: SurfaceHit[length],
    emission: Vec3[.float32, .world, length],
    bounce: Int,
    previous_bsdf_pdf: SIMD[.float32, length],
    previous_delta: SIMD[.bool, length],
    active: SIMD[.bool, length] = SIMD[.bool, length](fill=True),
) -> SIMD[.float32, length]:
    var light_pdf = SIMD[.float32, length](0.0)
    if integrator == .mis:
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
    ray: Ray[.float32, .world, length],
    hit: SurfaceHit[length],
    active: SIMD[.bool, length] = SIMD[.bool, length](fill=True),
) -> SIMD[.float32, length]:
    ref data = world.scene_data()
    var radiance = hit.emission
    var legacy = (hit.surface.value >> SURFACE_INDEX_BITS).eq(
        MaterialKind.emissive.value()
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
    direction: Vec3[.float32, .world, 1],
) -> Float32:
    ref data = world.scene_data()
    return scene_environment_pdf(data, direction)[0]


def _environment_miss_weight[
    integrator: Integrator,
    world_bvh_width: SIMDLength,
    instance_bvh_width: SIMDLength,
    length: SIMDLength = 1,
](
    world: CpuScene[world_bvh_width, instance_bvh_width],
    direction: Vec3[.float32, .world, length],
    bounce: Int,
    previous_bsdf_pdf: SIMD[.float32, length],
    previous_delta: SIMD[.bool, length],
) -> SIMD[.float32, length]:
    return _environment_miss_weight(
        integrator, world, direction, bounce, previous_bsdf_pdf, previous_delta
    )


def _environment_miss_weight[
    world_bvh_width: SIMDLength,
    instance_bvh_width: SIMDLength,
    length: SIMDLength = 1,
](
    integrator: Integrator,
    world: CpuScene[world_bvh_width, instance_bvh_width],
    direction: Vec3[.float32, .world, length],
    bounce: Int,
    previous_bsdf_pdf: SIMD[.float32, length],
    previous_delta: SIMD[.bool, length],
) -> SIMD[.float32, length]:
    var light_pdf = SIMD[.float32, length](0.0)
    if integrator == .mis:
        if bounce > 0 and (~previous_delta).reduce_or():
            ref data = world.scene_data()
            light_pdf = scene_environment_pdf(data, direction)
    return _emissive_hit_weight_from_pdf[length](
        integrator, UInt32(bounce), previous_delta, previous_bsdf_pdf, light_pdf
    )


def _environment_component_direction[
    length: SIMDLength
](
    data: SceneData,
    component: Int,
    random_u: SIMD[.float32, length],
    random_v: SIMD[.float32, length],
    jitter_v: SIMD[.float32, length],
    lighting: Optional[SpectralLightDistributionView[_]],
) -> Vec3[.float32, .world, length]:
    var alias_count = len(data.environment_alias_probabilities(component))
    if case .some(ref spectral) = lighting:
        alias_count = Int(
            spectral.environment_counts.unsafe_offset(component)[]
        )
    var alias_offset = 0
    if case .some(ref spectral) = lighting:
        alias_offset = Int(
            spectral.environment_offsets.unsafe_offset(component)[]
        )
    var local_direction: Vec3[.float32, .local, length]
    if alias_count > 0:
        var draw = draw_alias_column(min(2 * random_u, 0.99999994), alias_count)
        var probability: SIMD[.float32, length]
        var alias_index: SIMD[.uint32, length]
        if case .some(ref spectral) = lighting:
            probability = spectral.environment_probabilities.unsafe_gather(
                draw.column + Int64(alias_offset)
            )
            alias_index = spectral.environment_aliases.unsafe_gather(
                draw.column + Int64(alias_offset)
            )
        else:
            probability = (
                data.environment_alias_probabilities(component)
                .unsafe_ptr()
                .unsafe_gather(draw.column)
            )
            alias_index = (
                data.environment_alias_indices(component)
                .unsafe_ptr()
                .unsafe_gather(draw.column)
            )
        var pixel_idx = resolve_alias_draw(draw, probability, alias_index)
        var uniform_pixel = min(
            (max(2 * random_u - 1, 0) * Float32(alias_count)).cast[.int64](),
            Int64(alias_count - 1),
        )
        pixel_idx = random_u.lt(0.5).select(pixel_idx, uniform_pixel)
        ref texture = data.surfaces().image_textures[
            Int(data.environment(component).texture_index)
        ]
        local_direction = environment_pixel_direction(
            pixel_idx.cast[.int64](),
            texture.width,
            texture.height,
            random_v,
            jitter_v,
        )
    else:
        local_direction = unit_vector_from_samples[.local, length](
            random_u, random_v
        )
    ref transform = data.environment(component).light_to_world
    var direction = normalize(
        Vec3[.float32, .world, length](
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
    return direction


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
    *,
    environment_context: TextureRayContext[length, _],
    component_u: SIMD[.float32, length] = SIMD[.float32, length](0),
) -> DirectLightCandidate[length]:
    ref data = world.scene_data()
    var total = data.environment_weight()
    if case .some(ref spectral) = lighting:
        total = spectral.environment_weight
    var selector = component_u * total
    var selected = SIMD[.int, length](0)
    var cumulative = Float32(0)
    for index in range(data.environment_count()):
        var weight = data.environment_component_weight(index)
        if case .some(ref spectral) = lighting:
            weight = spectral.environment_weights.unsafe_offset(index)[]
        if weight > 0:
            selected = selector.ge(cumulative).select(index, selected)
            cumulative += weight
    var direction = Vec3[.float32, .world, length](0, 1, 0)
    for index in range(data.environment_count()):
        var lanes = selected.eq(index)
        if lanes.reduce_or():
            direction = Vec3.select(
                lanes,
                _environment_component_direction(
                    data, index, random_u, random_v, jitter_v, lighting
                ),
                direction,
            )
    var emission = scene_environment_radiance(
        data, direction, context=environment_context
    )
    var light_pdf = scene_environment_pdf(data, direction, lighting)
    var geometry = finish_environment_light_geometry(
        point.normal, direction, light_pdf, allow_transmission
    )
    return DirectLightCandidate[length](
        geometry.valid,
        direction,
        emission,
        geometry.surface_cosine,
        light_pdf,
        geometry.shadow_t_max,
        UInt32.max,
        SIMD[.bool, length](fill=True),
        light_id=UInt32(len(data.lights().records)),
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
    *,
    environment_context: TextureRayContext[length, _],
) -> DirectLightCandidate[length]:
    """Select and sample emitters across a packet; scalar is width one."""
    ref data = world.scene_data()
    ref lights = data.lights()
    var total_weight = data.total_light_weight()
    var environment_weight = data.environment_weight()
    var image_environment = data.has_image_environment()
    if case .some(ref spectral) = lighting:
        total_weight = spectral.total_weight
        environment_weight = spectral.environment_weight
    if total_weight <= 0.0 or not active.reduce_or():
        return DirectLightCandidate[length].make_empty()
    var selection_u = rng.f32()
    var environment_probability = environment_weight / total_weight
    var environment_lanes = active & selection_u.lt(environment_probability)
    var result = DirectLightCandidate[length].make_empty()
    var u = rng.f32()
    var v = rng.f32()
    var jitter_v = SIMD[.float32, length](0.0)
    if environment_lanes.reduce_or():
        if image_environment:
            jitter_v = rng.f32()
        result = _sample_environment_candidate(
            world,
            point,
            u,
            v,
            jitter_v,
            allow_transmission,
            lighting,
            environment_context=environment_context,
            component_u=selection_u / environment_probability,
        )
        result.valid &= environment_lanes
    var finite_lanes = active & ~environment_lanes
    if len(lights.records) == 0 or not finite_lanes.reduce_or():
        return result
    var finite_u = finite_light_sample(selection_u, environment_probability)
    var draw = draw_alias_column(
        finite_lanes.select(finite_u, 0), len(lights.records)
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
    var p0 = Point3[.float32, .world, length](
        p0_fields.unsafe_gather(offsets),
        p0_fields.unsafe_gather(offsets + 1),
        p0_fields.unsafe_gather(offsets + 2),
    )
    var p1 = Point3[.float32, .world, length](
        p1_fields.unsafe_gather(offsets),
        p1_fields.unsafe_gather(offsets + 1),
        p1_fields.unsafe_gather(offsets + 2),
    )
    var p2 = Point3[.float32, .world, length](
        p2_fields.unsafe_gather(offsets),
        p2_fields.unsafe_gather(offsets + 1),
        p2_fields.unsafe_gather(offsets + 2),
    )
    var radius = Pointer(to=lights.records[0].radius).unsafe_gather(offsets)
    var primitives = Pointer(
        to=lights.records[0].primitive.value
    ).unsafe_gather(offsets)
    var spheres = (primitives >> PRIMITIVE_INDEX_BITS).eq(
        PrimitiveKind.sphere.value()
    ) & finite_lanes
    var radiance = Pointer(to=lights.records[0].radiance.x)
    var emission = Vec3[.float32, .world, length](
        radiance.unsafe_gather(offsets),
        radiance.unsafe_gather(offsets + 1),
        radiance.unsafe_gather(offsets + 2),
    )
    var flags = Pointer(to=lights.records[0].flags).unsafe_gather(offsets)
    var two_sided = (flags & UInt32(1)).ne(0)
    var analytic = finite_lanes & (flags >> UInt32(1)).ne(0)
    # Finite emitters and uniform environments share the two draws; image
    # environments use u for alias selection, v and jitter_v for pixel jitter.
    var surface_sample = _sample_triangle_light_surface(p0, p1, p2, u, v)
    if spheres.reduce_or():
        var normal = unit_vector_from_samples[.world, length](u, v)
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
            finite_lanes & ~analytic,
        )
    var sampling_emission = emission
    if case .some(ref spectral) = lighting:
        var importance = spectral.weights.unsafe_gather(selected)
        sampling_emission = Vec3[.float32, .world, length](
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
    result.light_id = finite_lanes.select(
        selected.cast[.uint32](), result.light_id
    )
    result.primitive = finite_lanes.select(primitives, result.primitive)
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
    if analytic.reduce_or():
        var weight = Pointer(to=lights.records[0].weight).unsafe_gather(offsets)
        if case .some(ref spectral) = lighting:
            weight = spectral.weights.unsafe_gather(selected) * radius
        var matrix = Pointer(to=lights.records[0].spot_inverse.m00)
        var delta = sample_delta_light(
            _DeltaLightParameters[length](
                flags >> UInt32(1),
                p0,
                Vec3[.float32, .world, length](p1.x, p1.y, p1.z),
                p2.x,
                p2.y,
                Vec3[.float32, .world, length](
                    matrix.unsafe_gather(offsets),
                    matrix.unsafe_gather(offsets + 1),
                    matrix.unsafe_gather(offsets + 2),
                ),
                Vec3[.float32, .world, length](
                    matrix.unsafe_gather(offsets + 4),
                    matrix.unsafe_gather(offsets + 5),
                    matrix.unsafe_gather(offsets + 6),
                ),
                Vec3[.float32, .world, length](
                    matrix.unsafe_gather(offsets + 8),
                    matrix.unsafe_gather(offsets + 9),
                    matrix.unsafe_gather(offsets + 10),
                ),
                emission,
                weight / total_weight,
                result.spectrum_ids,
                selected.cast[.uint32](),
            ),
            point.p,
            point.normal,
            allow_transmission,
        )
        result.valid = analytic.select(delta.valid, result.valid)
        result.direction = Vec3.select(
            analytic, delta.direction, result.direction
        )
        result.emission = Vec3.select(analytic, delta.emission, result.emission)
        result.surface_cosine = analytic.select(
            delta.surface_cosine, result.surface_cosine
        )
        result.light_pdf = analytic.select(delta.light_pdf, result.light_pdf)
        result.shadow_t_max = analytic.select(
            delta.shadow_t_max, result.shadow_t_max
        )
        result.is_delta = analytic
        result.radiance_scale = analytic.select(delta.radiance_scale, 1)
    return result
