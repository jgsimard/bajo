"""GPU light candidates for RGB and spectral transport, before BSDF weighting."""

from layout import TileTensor, Coord, Idx, row_major
from std.math import pi
from std.memory import bitcast
from bajo.bvh.constants import PrimitiveKind
from bajo.core import Point3f32, Rayf32, Vec3f32, normalize
from bajo.core.random import random_unit_vector
from bajo.rt.common import path_stage_rng, sky_color
from bajo.rt.lighting import (
    DirectLightCandidate,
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
from bajo.rt.lighting_types import _light_importance
from bajo.rt.wavefront_contract import DeviceWavePath, wavefront_rng_light_stage
from bajo.rt.gpu.views import GpuRtSceneView
from bajo.rt.gpu.opacity import gpu_opacity_value
from bajo.rt.opacity import opacity_accepts, opacity_point_sample
from bajo.rt.gpu.material_layout import GpuTextureDescLayout
from bajo.rt.gpu.textures import _GpuImageTextureView
from bajo.rt.gpu.light_layout import GPU_RT_LIGHT


@inline(.always)
def sample_gpu_light[
    spectral: Bool,
    light_kind: PrimitiveKind = .UNKNOWN,
](
    path: DeviceWavePath,
    incoming_ray: Rayf32[.WORLD],
    hit_t: Float32,
    normal: Vec3f32[.WORLD],
    surface_value: UInt32,
    scene: GpuRtSceneView,
    sampling: SamplingConfig,
    bounce: UInt32,
) -> DirectLightCandidate[1]:
    comptime assert light_kind in (
        PrimitiveKind.UNKNOWN,
        PrimitiveKind.SPHERE,
        PrimitiveKind.TRIANGLE,
    )
    var total_weight = scene.total_light_weight
    var environment_weight = scene.environment_weight
    var environment_count = Int(scene.environment_alias_count)
    var environment_probabilities = scene.environment_alias_probabilities
    var environment_aliases = scene.environment_alias_indices
    comptime if spectral:
        var lighting = scene.spectral.value().lighting
        total_weight = lighting.total_weight
        environment_weight = lighting.environment_weight
        environment_count = Int(lighting.environment_count)
        environment_probabilities = lighting.environment_probabilities
        environment_aliases = lighting.environment_aliases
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
    var geometry: _DirectLightGeometrySample[1]
    if selection_u < environment_probability:
        var selected_pixel = 0
        var local_direction: Vec3f32[.LOCAL]
        if environment_count > 0:
            var draw = draw_alias_column(rng.f32(), environment_count)
            selected_pixel = Int(
                resolve_alias_draw(
                    draw,
                    environment_probabilities[unsafe_offset=draw.column],
                    environment_aliases[unsafe_offset=draw.column],
                )
            )
            var texture_index = Int(scene.environment_texture_index)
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
                rng.f32(),
                rng.f32(),
            )
        else:
            local_direction = random_unit_vector[.LOCAL](rng)
        var direction = normalize(
            scene.environment_light_to_world.vector(local_direction)
        )
        match scene.environment_kind:
            case .IMAGE:
                emission = Color(
                    scene.environment_scale_x,
                    scene.environment_scale_y,
                    scene.environment_scale_z,
                ) * _GpuImageTextureView.load(
                    scene.environment_texture_index,
                    scene.texture_descs,
                    scene.texture_pixels,
                ).environment_texel(
                    selected_pixel
                )
            case .PROCEDURAL:
                emission = sky_color(direction)
            case .BLACK | .UNIFORM:
                emission = Color(
                    scene.environment_scale_x,
                    scene.environment_scale_y,
                    scene.environment_scale_z,
                )
        var light_pdf = environment_weight / (4.0 * pi * total_weight)
        match scene.environment_kind:
            case .IMAGE:
                comptime if spectral:
                    var texel = _GpuImageTextureView.load(
                        scene.environment_texture_index,
                        scene.texture_descs,
                        scene.texture_pixels,
                    ).environment_texel(selected_pixel)
                    light_pdf = scene.spectral.value().lighting.environment_pdf(
                        .IMAGE, texel
                    )
                else:
                    light_pdf = _light_importance(emission) / total_weight
            case .BLACK | .PROCEDURAL | .UNIFORM:
                pass
        geometry = finish_environment_light_geometry(
            normal,
            direction,
            SIMD[.float32, 1](light_pdf),
            SIMD[.bool, 1](surface_kind == .DIELECTRIC),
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
            alias_probability = lighting.probabilities[
                unsafe_offset=draw.column
            ]
            alias_index = lighting.aliases[unsafe_offset=draw.column]
        else:
            alias_probability = scene.light_fields[unsafe_offset=draw.column]
            alias_index = scene.light_kinds[
                unsafe_offset=draw.column
            ] >> UInt32(4)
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
        var p0 = Point3f32[.WORLD](
            record.ptr_at_offset(Coord(GPU_RT_LIGHT.P0_X))
        )
        var surface_sample: _LightSurfaceSample[1]
        comptime match light_kind:
            case .SPHERE:
                var radius = record.load[invariant=False](
                    Coord(GPU_RT_LIGHT.RADIUS)
                )
                surface_sample = _sample_sphere_light_surface(
                    p0, radius, random_unit_vector[.WORLD](rng)
                )
            case .TRIANGLE:
                var p1 = Point3f32[.WORLD](
                    record.ptr_at_offset(Coord(GPU_RT_LIGHT.P1_X))
                )
                var p2 = Point3f32[.WORLD](
                    record.ptr_at_offset(Coord(GPU_RT_LIGHT.P2_X))
                )
                surface_sample = _sample_triangle_light_surface(
                    p0, p1, p2, rng.f32(), rng.f32()
                )
            case _:
                var kind = PrimitiveKind(
                    scene.light_kinds[unsafe_offset=selected_idx] & UInt32(0xF)
                )
                if kind == PrimitiveKind.SPHERE:
                    var radius = record.load[invariant=False](
                        Coord(GPU_RT_LIGHT.RADIUS)
                    )
                    surface_sample = _sample_sphere_light_surface(
                        p0, radius, random_unit_vector[.WORLD](rng)
                    )
                else:
                    var p1 = Point3f32[.WORLD](
                        record.ptr_at_offset(Coord(GPU_RT_LIGHT.P1_X))
                    )
                    var p2 = Point3f32[.WORLD](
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
                scene.light_kinds[unsafe_offset=selected_idx] & UInt32(0xF)
            )
            if kind != PrimitiveKind.SPHERE:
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
                scene.spectral.value().lighting.weights[
                    unsafe_offset=Int(light_id)
                ]
            )
        geometry = _finish_direct_light_geometry(
            incoming_ray.at(hit_t),
            normal,
            surface_sample,
            sampling_emission,
            total_weight,
            surface_kind == .DIELECTRIC,
            bitcast[.uint32](
                record.load[invariant=False](Coord(GPU_RT_LIGHT.FLAGS))
            )
            != 0,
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
        is_environment=primitive == UInt32.max,
        light_id=light_id,
        primitive=primitive,
    )
