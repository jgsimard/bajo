"""GPU light candidates for RGB and spectral transport, before BSDF weighting."""

from layout import TileTensor, Coord, Idx, row_major
from std.memory import bitcast
from bajo.bvh.constants import PrimitiveKind
from bajo.core import Point3f32, Rayf32, Vec3f32, normalize
from bajo.core.random import random_unit_vector, unit_vector_from_samples
from bajo.rt.common import path_stage_rng
from bajo.rt.lighting import (
    DirectLightCandidate,
    _DeltaLightParameters,
    sample_delta_light,
    environment_pixel_direction,
    finite_light_sample,
    finish_environment_light_geometry,
    _finish_direct_light_geometry,
    _DirectLightGeometrySample,
    _LightSurfaceSample,
    _sample_sphere_light_surface,
    _sample_triangle_light_surface,
    light_sample_uv,
)
from bajo.core.sampling import draw_alias_column, resolve_alias_draw
from bajo.core.color import Color
from bajo.rt.render_types import SamplingConfig
from bajo.rt.material_types import SurfaceId
from bajo.rt.wavefront_contract import DeviceWavePath, wavefront_rng_light_stage
from bajo.rt.gpu.views import GpuRtSceneView
from bajo.rt.gpu.opacity import gpu_opacity_value
from bajo.rt.opacity import opacity_accepts, opacity_point_sample
from bajo.rt.gpu.material_layout import GpuTextureDescLayout
from bajo.rt.gpu.light_layout import GPU_RT_LIGHT
from bajo.rt.gpu.environment import (
    _gpu_environment_radiance,
    _gpu_environment_pdf,
    _gpu_environment_component,
)


@inline(.always)
def sample_gpu_light[
    spectral: Bool,
    light_kind: PrimitiveKind = .unknown,
](
    path: DeviceWavePath,
    incoming_ray: Rayf32[.world],
    hit_t: Float32,
    normal: Vec3f32[.world],
    surface_value: UInt32,
    scene: GpuRtSceneView,
    sampling: SamplingConfig[_, _, _],
    bounce: UInt32,
) -> DirectLightCandidate[1]:
    comptime assert light_kind in (
        PrimitiveKind.unknown,
        PrimitiveKind.sphere,
        PrimitiveKind.triangle,
    )
    var total_weight = scene.total_light_weight
    var environment_weight = scene.environment_weight
    comptime if spectral:
        var lighting = scene.spectral.value().lighting
        total_weight = lighting.total_weight
        environment_weight = lighting.environment_weight
    if total_weight <= 0:
        return DirectLightCandidate[1].make_empty()
    var surface_kind = SurfaceId.kind_from_raw(surface_value)
    var rng = path_stage_rng(
        sampling, path.path_id, wavefront_rng_light_stage(bounce)
    )
    var selection_u = rng.f32()
    var environment_probability = environment_weight / total_weight
    var light_id = UInt32(scene.light_count)
    var emission: Color
    var primitive = UInt32.max
    var spectrum = UInt32.max
    var environment_sample = selection_u < environment_probability
    var geometry: _DirectLightGeometrySample[1]
    if environment_sample:
        var selected = 0
        var selector = selection_u * total_weight
        var cumulative = Float32(0)
        for index in range(scene.environments.count):
            var component = _gpu_environment_component(scene, index)
            var weight = component.weight
            comptime if spectral:
                weight = scene.spectral.value().lighting.environment_weights.unsafe_offset(
                    index
                )[]
            if weight > 0:
                if selector >= cumulative:
                    selected = index
                cumulative += weight
        var environment = _gpu_environment_component(scene, selected)
        var environment_count = environment.alias_count
        var alias_first = environment.alias_first
        var environment_probabilities = scene.environment_alias_probabilities
        var environment_aliases = scene.environment_alias_indices
        comptime if spectral:
            var lighting = scene.spectral.value().lighting
            environment_count = Int(
                lighting.environment_counts.unsafe_offset(selected)[]
            )
            alias_first = Int(
                lighting.environment_offsets.unsafe_offset(selected)[]
            )
            environment_probabilities = lighting.environment_probabilities
            environment_aliases = lighting.environment_aliases
        var environment_u = rng.f32()
        var environment_v = rng.f32()
        var jitter_v = Float32(0)
        if scene.environments.has_images:
            jitter_v = rng.f32()
        var local_direction: Vec3f32[.local]
        if environment_count > 0:
            var draw = draw_alias_column(
                min(2 * environment_u, 0.99999994), environment_count
            )
            var selected_pixel = Int(
                resolve_alias_draw(
                    draw,
                    environment_probabilities.unsafe_offset(
                        alias_first + Int(draw.column)
                    )[],
                    environment_aliases.unsafe_offset(
                        alias_first + Int(draw.column)
                    )[],
                )
            )
            if environment_u >= 0.5:
                selected_pixel = min(
                    Int((2 * environment_u - 1) * Float32(environment_count)),
                    environment_count - 1,
                )
            var texture_index = Int(environment.texture)
            var descriptors = TileTensor(
                ptr=scene.texture_descs,
                layout=row_major(
                    Coord(texture_index + 1, Idx[GpuTextureDescLayout.STRIDE])
                ),
            )
            var width = Int(
                descriptors.load[invariant=False](
                    Coord(texture_index, GpuTextureDescLayout.WIDTH)
                )
            )
            var height = Int(
                descriptors.load[invariant=False](
                    Coord(texture_index, GpuTextureDescLayout.HEIGHT)
                )
            )
            local_direction = environment_pixel_direction(
                SIMD[.int64, 1](selected_pixel),
                width,
                height,
                environment_v,
                jitter_v,
            )
        else:
            local_direction = unit_vector_from_samples[.local, 1](
                environment_u, environment_v
            )
        var direction = normalize(
            environment.light_to_world.vector(local_direction)
        )
        var light_pdf = _gpu_environment_pdf[spectral](scene, direction)
        emission = _gpu_environment_radiance(
            scene,
            scene.texture_descs,
            scene.texture_pixels,
            direction,
            context=sampling.textures.environment_context(),
        )
        geometry = finish_environment_light_geometry(
            normal,
            direction,
            SIMD[.float32, 1](light_pdf),
            SIMD[.bool, 1](surface_kind == .dielectric),
        )
    else:
        if Int(scene.light_count) <= 0:
            return DirectLightCandidate[1].make_empty()
        var finite_u = finite_light_sample(
            SIMD[.float32, 1](selection_u), environment_probability
        )
        var draw = draw_alias_column(finite_u[0], Int(scene.light_count))
        var alias_probability: Float32
        var alias_index: UInt32
        comptime if spectral:
            var lighting = scene.spectral.value().lighting
            alias_probability = lighting.probabilities.unsafe_offset(
                draw.column
            )[]
            alias_index = lighting.aliases.unsafe_offset(draw.column)[]
        else:
            alias_probability = scene.light_fields.unsafe_offset(draw.column)[]
            alias_index = scene.light_kinds.unsafe_offset(
                draw.column
            )[] >> UInt32(4)
        var selected_idx = resolve_alias_draw(
            draw, alias_probability, alias_index
        )
        light_id = UInt32(selected_idx)
        var lights = TileTensor(
            ptr=scene.light_fields.unsafe_offset(Int(scene.light_count)),
            layout=row_major(
                Coord(Int(scene.light_count), Idx[GPU_RT_LIGHT.STRIDE])
            ),
        )
        var record = lights[Int(selected_idx), :]
        var p0 = Point3f32[.world](
            record.ptr_at_offset(Coord(GPU_RT_LIGHT.P0_X))
        )
        var flags = bitcast[.uint32](
            record.load[invariant=False](Coord(GPU_RT_LIGHT.FLAGS))
        )
        spectrum = bitcast[.uint32](
            record.load[invariant=False](Coord(GPU_RT_LIGHT.spectrum))
        )
        if flags >> UInt32(1) != 0:
            var selection_weight = record.load[invariant=False](
                Coord(GPU_RT_LIGHT.selection_weight)
            )
            comptime if spectral:
                selection_weight = (
                    scene.spectral.value().lighting.weights.unsafe_offset(
                        Int(light_id)
                    )[]
                    * record.load[invariant=False](Coord(GPU_RT_LIGHT.RADIUS))
                )
            return sample_delta_light(
                _DeltaLightParameters[1](
                    flags >> UInt32(1),
                    p0,
                    Vec3f32[.world](
                        record.ptr_at_offset(Coord(GPU_RT_LIGHT.P1_X))
                    ),
                    record.load[invariant=False](Coord(GPU_RT_LIGHT.P2_X)),
                    record.load[invariant=False](Coord(GPU_RT_LIGHT.P2_Y)),
                    Vec3f32[.world](
                        record.ptr_at_offset(Coord(GPU_RT_LIGHT.spot_inverse))
                    ),
                    Vec3f32[.world](
                        record.ptr_at_offset(
                            Coord(GPU_RT_LIGHT.spot_inverse + 3)
                        )
                    ),
                    Vec3f32[.world](
                        record.ptr_at_offset(
                            Coord(GPU_RT_LIGHT.spot_inverse + 6)
                        )
                    ),
                    Color(record.ptr_at_offset(Coord(GPU_RT_LIGHT.E_X))),
                    selection_weight / total_weight,
                    spectrum,
                    light_id,
                ),
                incoming_ray.at(hit_t),
                normal,
                SIMD[.bool, 1](surface_kind == .dielectric),
            )
        var surface_sample: _LightSurfaceSample[1]
        comptime match light_kind:
            case .sphere:
                var radius = record.load[invariant=False](
                    Coord(GPU_RT_LIGHT.RADIUS)
                )
                surface_sample = _sample_sphere_light_surface(
                    p0, radius, random_unit_vector[.world](rng)
                )
            case .triangle:
                var p1 = Point3f32[.world](
                    record.ptr_at_offset(Coord(GPU_RT_LIGHT.P1_X))
                )
                var p2 = Point3f32[.world](
                    record.ptr_at_offset(Coord(GPU_RT_LIGHT.P2_X))
                )
                surface_sample = _sample_triangle_light_surface(
                    p0, p1, p2, rng.f32(), rng.f32()
                )
            case _:
                var kind = PrimitiveKind(
                    scene.light_kinds.unsafe_offset(selected_idx)[]
                    & UInt32(0xF)
                )
                if kind == PrimitiveKind.sphere:
                    var radius = record.load[invariant=False](
                        Coord(GPU_RT_LIGHT.RADIUS)
                    )
                    surface_sample = _sample_sphere_light_surface(
                        p0, radius, random_unit_vector[.world](rng)
                    )
                else:
                    var p1 = Point3f32[.world](
                        record.ptr_at_offset(Coord(GPU_RT_LIGHT.P1_X))
                    )
                    var p2 = Point3f32[.world](
                        record.ptr_at_offset(Coord(GPU_RT_LIGHT.P2_X))
                    )
                    surface_sample = _sample_triangle_light_surface(
                        p0, p1, p2, rng.f32(), rng.f32()
                    )
        emission = Color(record.ptr_at_offset(Coord(GPU_RT_LIGHT.E_X)))
        if scene.opacity.count > 0:
            var texture_u = surface_sample.u
            var texture_v = surface_sample.v
            var kind = PrimitiveKind(
                scene.light_kinds.unsafe_offset(selected_idx)[] & UInt32(0xF)
            )
            if kind != PrimitiveKind.sphere:
                var uv = light_sample_uv(
                    record.load[invariant=False](Coord(GPU_RT_LIGHT.UV0)),
                    record.load[invariant=False](Coord(GPU_RT_LIGHT.UV0 + 1)),
                    record.load[invariant=False](Coord(GPU_RT_LIGHT.UV0 + 2)),
                    record.load[invariant=False](Coord(GPU_RT_LIGHT.UV0 + 3)),
                    record.load[invariant=False](Coord(GPU_RT_LIGHT.UV0 + 4)),
                    record.load[invariant=False](Coord(GPU_RT_LIGHT.UV0 + 5)),
                    surface_sample.u,
                    surface_sample.v,
                )
                texture_u = uv[0]
                texture_v = uv[1]
            var opacity_primitive = bitcast[.uint32](
                record.load[invariant=False](Coord(GPU_RT_LIGHT.PRIMITIVE))
            )
            surface_sample.valid &= opacity_accepts(
                gpu_opacity_value(
                    scene.opacity, opacity_primitive, texture_u, texture_v
                ),
                opacity_point_sample(surface_sample.point),
            )
        var sampling_emission = emission
        comptime if spectral:
            sampling_emission = Color(
                scene.spectral.value().lighting.weights.unsafe_offset(
                    Int(light_id)
                )[]
            )
        geometry = _finish_direct_light_geometry(
            incoming_ray.at(hit_t),
            normal,
            surface_sample,
            sampling_emission,
            total_weight,
            surface_kind == .dielectric,
            (flags & UInt32(1)) != 0,
        )
        primitive = bitcast[.uint32](
            record.load[invariant=False](Coord(GPU_RT_LIGHT.PRIMITIVE))
        )
    return DirectLightCandidate[1](
        geometry.valid,
        geometry.direction,
        emission,
        geometry.surface_cosine,
        geometry.light_pdf,
        geometry.shadow_t_max,
        spectrum_ids=spectrum,
        is_environment=environment_sample,
        light_id=light_id,
        primitive=primitive,
    )
