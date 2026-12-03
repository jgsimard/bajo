"""Four-wavelength GPU wavefront transport and complete-sample film reduction."""

from layout import TileTensor, Coord, Idx, row_major
from bajo.rt.denoise_guides import denoise_component
from max.gpu import global_idx, block_dim, grid_dim
from bajo.core import Point3f32, Vec3f32, Rayf32, length
from bajo.core.color import Color
from bajo.core.sampled_spectrum import (
    SampledSpectrum,
    SampledWavelengths,
    CIE_Y_INTEGRAL,
)
from bajo.core.rgb_spectrum import RgbSpectrumView
from bajo.core.mappings import equal_area_sphere_to_square
from bajo.rt.common import path_stage_rng, path_stage_seed
from bajo.rt.continuation import continuation_medium
from bajo.rt.spectral_continuation import finish_spectral_continuation
from bajo.rt.spectral_material import sample_bound_spectrum
from bajo.rt.spectral_radiometry import (
    spectral_environment_radiance,
    spectral_medium_transmittance,
)
from bajo.rt.path_values import PathContinuation
from bajo.rt.material_types import MaterialKind, Integrator
from bajo.rt.spectrum_sources import NO_SPECTRUM
from bajo.rt.shading_types import SurfaceHit
from bajo.rt.film import FilmResponse
from bajo.rt.render_types import SamplingConfig
from bajo.rt.lighting import (
    _direct_light_scale,
    _emissive_hit_light_pdf,
    _emissive_hit_weight_from_pdf,
)
from bajo.rt.opacity import opacity_accepts, opacity_point_sample
from bajo.rt.wavefront_contract import (
    DeviceWavePath,
    WAVE_COUNTER,
    WAVE_STATUS,
    wavefront_rng_stage,
)
from bajo.rt.gpu.views import GpuRtSceneView, GpuRtTraceQueueView
from bajo.rt.gpu.config import _GpuRtKernelFormats, GpuRtSceneKind
from bajo.rt.gpu.spectral_state import GpuSpectralStateView
from bajo.rt.gpu.surface_query import gpu_trace_surface
from bajo.rt.gpu.spectral_bsdf import load_spectral_material
from bajo.rt.gpu.light_sampling import sample_gpu_light
from bajo.rt.gpu.sampling import GpuRtSamplingConfig
from bajo.rt.gpu.scene_trace import _trace_scene_any
from bajo.rt.gpu.environment import (
    _gpu_environment_radiance,
    _gpu_environment_component,
    _gpu_environment_component_radiance,
    _gpu_environment_pdf,
)
from bajo.rt.environment_footprint import environment_texture_coordinates
from bajo.rt.texture_footprint import TextureRayContext
from bajo.rt.gpu.emission import gpu_emitter
from bajo.rt.gpu.opacity import gpu_opacity_value
from bajo.rt.gpu.textures import _GpuImageTextureView
from bajo.rt.gpu.wavefront_contract import (
    load_gpu_rt_path,
    store_gpu_rt_path_values,
    _reserve_slot,
    _mark_status,
)
from bajo.rt.rays import spawn_surface_ray


def _emitter_source(scene: GpuRtSceneView, primitive: UInt32) -> UInt32:
    var begin = 0
    var records = TileTensor(
        ptr=scene.emission.keys_and_flags,
        layout=row_major(Int(scene.emission.count), 2),
    )
    var end = Int(scene.emission.count)
    while begin < end:
        var middle = (begin + end) // 2
        if records[middle, 0] < primitive:
            begin = middle + 1
        else:
            end = middle
    if begin < Int(scene.emission.count) and records[begin, 0] == primitive:
        return scene.spectral.value().emitters[unsafe_offset=begin]
    return NO_SPECTRUM


def _environment(
    scene: GpuRtSceneView,
    direction: Vec3f32[.WORLD],
    wavelengths: SampledWavelengths[1],
    context: TextureRayContext[1] = {},
) -> SampledSpectrum[1]:
    var spectral = scene.spectral.value()
    var result = SampledSpectrum[1]()
    for index in range(scene.environments.count):
        var environment = _gpu_environment_component(scene, index)
        if environment.kind == .BLACK:
            continue
        var rgb = environment.scale
        if environment.spectrum == NO_SPECTRUM and environment.kind != .IMAGE:
            rgb = _gpu_environment_component_radiance(
                scene,
                scene.texture_descs,
                scene.texture_pixels,
                direction,
                environment,
                context,
            )
        var texel = Color(1)
        if environment.kind == .IMAGE:
            var uv, footprint = environment_texture_coordinates(
                environment.world_to_light, direction, context
            )
            texel = _GpuImageTextureView.load(
                environment.texture, scene.texture_descs, scene.texture_pixels
            ).sample_environment_filtered(uv.u, uv.v, footprint)
        result += spectral_environment_radiance(
            environment.kind,
            environment.spectrum,
            spectral.sources,
            rgb,
            texel,
            wavelengths,
        )
    return result


def _absorption(
    scene: GpuRtSceneView,
    medium: UInt32,
    distance: Float32,
    wavelengths: SampledWavelengths[1],
) -> SampledSpectrum[1]:
    if medium == 0:
        return SampledSpectrum[1](1)
    var spectral = scene.spectral.value()
    var absorption = TileTensor(
        ptr=scene.medium_absorption, layout=row_major(Int(medium) + 1, 3)
    )
    var source = spectral.media[unsafe_offset=Int(medium)]
    var sigma = sample_bound_spectrum(
        spectral.sources,
        SIMD[.uint32, 1](source),
        Color(absorption.ptr_at_offset((Int(medium), 0))),
        wavelengths,
        RgbSpectrumView.UNBOUNDED,
    )
    return spectral_medium_transmittance(sigma, SIMD[.float32, 1](distance))


def _shade[
    kind: MaterialKind,
    integrator: Integrator,
    scene_kind: GpuRtSceneKind,
    Formats: _GpuRtKernelFormats,
](
    scene: GpuRtSceneView,
    queues: GpuRtTraceQueueView,
    state: GpuSpectralStateView,
    sampling: SamplingConfig,
    path: DeviceWavePath,
    ray: Rayf32[.WORLD],
    hit: SurfaceHit[1],
    beta: SampledSpectrum[1],
    mut wavelengths: SampledWavelengths[1],
    bounce: UInt32,
):
    var index = Int(path.path_id - state.sample_base)
    var material = load_spectral_material[kind](
        scene,
        Int(hit.surface.index()),
        hit.uv_u,
        hit.uv_v,
        wavelengths,
        hit.footprint,
    )
    var throughput = beta
    comptime for channel in range(4):
        throughput[channel] = (
            wavelengths.pdf[channel].gt(0).select(throughput[channel], 0)
        )
    var stage = wavefront_rng_stage(bounce)
    var seed = path_stage_seed(sampling, path.path_id, stage)
    comptime if Integrator.uses_direct_lighting[integrator]:
        var light = sample_gpu_light[spectral=True](
            path,
            ray,
            hit.t,
            hit.normal,
            hit.surface.value,
            scene,
            sampling,
            bounce,
        )
        if light.valid:
            var shadow = spawn_surface_ray(
                ray.at(hit.t), light.direction, light.shadow_t_max
            )
            if not _trace_scene_any[
                scene_kind,
                Formats,
            ](
                scene,
                shadow,
                False,
                sampling.textures.shadow_context(
                    path.path_id, shadow.d, shadow.t_max, SIMD[.bool, 1](True)
                ),
            ):
                var emission: SampledSpectrum[1]
                if light.is_environment:
                    emission = _environment(
                        scene,
                        light.direction,
                        wavelengths,
                        sampling.textures.environment_context(),
                    )
                else:
                    var source = light.spectrum_ids[0]
                    if source != NO_SPECTRUM:
                        emission = (
                            scene.spectral.value().sources.emission(
                                source, wavelengths
                            )
                            * light.radiance_scale
                        )
                    else:
                        emission = (
                            scene.spectral.value().sources.rgb.sample(
                                light.emission,
                                wavelengths,
                                RgbSpectrumView.ILLUMINANT,
                            )
                            / CIE_Y_INTEGRAL
                        )
                var evaluated = material.evaluate[kind](
                    ray.d,
                    hit.normal,
                    light.direction,
                    seed,
                    True,
                    hit.front_face,
                )
                var scale = _direct_light_scale[integrator, 1](
                    light.surface_cosine,
                    light.light_pdf,
                    evaluated.pdf,
                    True,
                    light.is_delta,
                )
                var medium = continuation_medium(
                    SIMD[.uint32, 1](path.medium_id),
                    hit.medium_boundary,
                    hit.front_face,
                    light.direction,
                    hit.geometric_normal,
                )
                state.accumulate(
                    index,
                    throughput
                    * evaluated.value
                    * emission
                    * _absorption(
                        scene, medium, light.shadow_t_max, wavelengths
                    )
                    * scale,
                )
    var rng = path_stage_rng(sampling, path.path_id, bounce + 1)
    var sampled = material.sample[kind](
        ray.d,
        hit.normal,
        hit.front_face,
        rng,
        path_stage_seed(sampling, path.path_id, bounce + 1),
        True,
    )
    state.store(4, index, wavelengths.pdf)
    if not sampled.ok:
        return
    var fields = TileTensor(
        ptr=state.fields,
        layout=row_major(
            Coord(Idx[GpuSpectralStateView.PLANES], Int(state.capacity))
        ),
    )
    var eta_scale = fields[16, index]
    var finished = finish_spectral_continuation[kind, 1](
        sampling,
        SIMD[.uint32, 1](path.path_id),
        bounce + 1,
        throughput,
        wavelengths,
        sampled,
        eta_scale,
        material.parameter,
        hit.front_face,
        hit.geometric_normal,
        ray.d,
        True,
    )
    fields[16, index] = finished.eta_scale
    if not finished.active:
        return
    var continued = finished.throughput
    state.store(8, index, continued)
    var medium = continuation_medium(
        SIMD[.uint32, 1](path.medium_id),
        hit.medium_boundary,
        hit.front_face,
        sampled.direction,
        hit.geometric_normal,
    )
    var counters = queues.counters
    var slot = _reserve_slot(counters, WAVE_COUNTER.NEXT)
    if slot >= Int(state.capacity):
        _mark_status(counters, WAVE_STATUS.PATH_OVERFLOW)
        return
    store_gpu_rt_path_values[integrator](
        PathContinuation[1](
            path.path_id,
            ray.at(hit.t),
            sampled.direction,
            Color(1),
            sampled.pdf,
            sampled.delta,
            medium,
        ),
        queues.dst_path_ids,
        queues.dst_path_fields,
        Int(state.capacity),
        slot,
    )


def spectral_initialize_kernel(
    state: GpuSpectralStateView, sampling_arg: GpuRtSamplingConfig, count: Int32
):
    var index = global_idx.x
    if index >= Int(count):
        return
    var rng = path_stage_rng(
        sampling_arg.load(), state.sample_base + UInt32(index), UInt32(0)
    )
    _ = rng.f32()
    _ = rng.f32()
    _ = rng.f32()
    _ = rng.f32()
    var wavelengths = SampledWavelengths[1].visible(rng.f32())
    state.store(0, index, wavelengths.lambda_nm)
    state.store(4, index, wavelengths.pdf)
    state.store(8, index, SampledSpectrum[1](1))
    state.store(12, index, SampledSpectrum[1]())
    var fields = TileTensor(
        ptr=state.fields,
        layout=row_major(
            Coord(Idx[GpuSpectralStateView.PLANES], Int(state.capacity))
        ),
    )
    fields[16, index] = 1


def spectral_bounce_kernel[
    integrator: Integrator,
    scene_kind: GpuRtSceneKind,
    Formats: _GpuRtKernelFormats,
](
    scene: GpuRtSceneView,
    queues: GpuRtTraceQueueView,
    state: GpuSpectralStateView,
    sampling_arg: GpuRtSamplingConfig,
    bounce: UInt32,
    max_depth: UInt32,
):
    var count = Int(queues.counters[unsafe_offset=WAVE_COUNTER.ACTIVE])
    var slot = global_idx.x
    var sampling = sampling_arg.load()
    while slot < count:
        var path = load_gpu_rt_path[integrator](
            queues.src_path_ids,
            queues.src_path_fields,
            Int(state.capacity),
            slot,
        )
        var index = Int(path.path_id - state.sample_base)
        var wavelengths = state.wavelengths(index)
        var ray = Rayf32[.WORLD](
            Point3f32[.WORLD](path.ox, path.oy, path.oz),
            Vec3f32[.WORLD](path.dx, path.dy, path.dz),
            path.t_min,
            path.t_max,
        )
        var hit, primitive = gpu_trace_surface[
            integrator,
            scene_kind,
            Formats,
        ](scene, ray, sampling, path.path_id, bounce, Int(state.capacity))
        var beta = state.load(8, index) * _absorption(
            scene, path.medium_id, hit.t * length(ray.d), wavelengths
        )
        if not hit.hit:
            var light_pdf = _gpu_environment_pdf[True](scene, ray.d)
            var weight = _emissive_hit_weight_from_pdf[integrator](
                bounce, path.delta, path.bsdf_pdf, light_pdf
            )
            state.accumulate(
                index,
                beta
                * _environment(
                    scene,
                    ray.d,
                    wavelengths,
                    sampling.textures.context(
                        path.path_id, SIMD[.bool, 1](True)
                    ),
                )
                * weight,
            )
        else:
            var emitter = gpu_emitter(scene, primitive, hit.surface.value)
            var source = _emitter_source(scene, primitive)
            if bounce == 0 and Int(queues.denoise_components) != 0:
                Pointer[UInt32, MutUntrackedOrigin](
                    unsafe_from_address=queues.denoise_components
                )[unsafe_offset=Int(path.path_id)] = denoise_component(
                    hit.surface.kind(),
                    emitter.radiance.max_component() > 0
                    or source != NO_SPECTRUM,
                ).value()
            if (hit.front_face or emitter.two_sided) and opacity_accepts(
                gpu_opacity_value(
                    scene.opacity, primitive, hit.uv_u, hit.uv_v, hit.footprint
                ),
                opacity_point_sample(ray.at(hit.t)),
            ):
                var emission = (
                    scene.spectral.value().sources.rgb.sample(
                        emitter.radiance,
                        wavelengths,
                        RgbSpectrumView.ILLUMINANT,
                    )
                    / CIE_Y_INTEGRAL
                )
                if source != NO_SPECTRUM:
                    emission = scene.spectral.value().sources.emission(
                        source, wavelengths
                    )
                var importance = scene.spectral.value().lighting.emission(
                    source, emitter.radiance
                )
                var light_pdf = _emissive_hit_light_pdf(
                    ray.d,
                    hit.t,
                    hit.geometric_normal,
                    Color(importance),
                    scene.spectral.value().lighting.total_weight,
                    SIMD[.bool, 1](emitter.two_sided),
                )
                var weight = _emissive_hit_weight_from_pdf[integrator](
                    bounce, path.delta, path.bsdf_pdf, light_pdf
                )
                state.accumulate(index, beta * emission * weight)
            if bounce < max_depth:
                match hit.surface.kind():
                    case .LAMBERTIAN:
                        _shade[
                            .LAMBERTIAN,
                            integrator,
                            scene_kind,
                            Formats,
                        ](
                            scene,
                            queues,
                            state,
                            sampling,
                            path,
                            ray,
                            hit,
                            beta,
                            wavelengths,
                            bounce,
                        )
                    case .METAL:
                        _shade[
                            .METAL,
                            integrator,
                            scene_kind,
                            Formats,
                        ](
                            scene,
                            queues,
                            state,
                            sampling,
                            path,
                            ray,
                            hit,
                            beta,
                            wavelengths,
                            bounce,
                        )
                    case .DIELECTRIC:
                        _shade[
                            .DIELECTRIC,
                            integrator,
                            scene_kind,
                            Formats,
                        ](
                            scene,
                            queues,
                            state,
                            sampling,
                            path,
                            ray,
                            hit,
                            beta,
                            wavelengths,
                            bounce,
                        )
                    case .COATED_DIFFUSE:
                        _shade[
                            .COATED_DIFFUSE,
                            integrator,
                            scene_kind,
                            Formats,
                        ](
                            scene,
                            queues,
                            state,
                            sampling,
                            path,
                            ray,
                            hit,
                            beta,
                            wavelengths,
                            bounce,
                        )
                    case .EMISSIVE | .MIX:
                        pass
        slot += Int(grid_dim.x * block_dim.x)


def spectral_resolve_kernel(
    state: GpuSpectralStateView,
    weights: ImmPointer[Float32, ImmUntrackedOrigin],
    pixels: Pointer[Float32, MutUntrackedOrigin],
    spp_arg: Int32,
    count_arg: Int32,
    film: FilmResponse,
):
    var spp = Int(spp_arg)
    var count = Int(count_arg)
    var pixel = global_idx.x
    if pixel >= count // spp:
        return
    var radiance = TileTensor(
        ptr=weights, layout=row_major(4, Int(state.capacity))
    )
    var total = Color(0)
    var weight = Float32(0)
    for sample in range(spp):
        var index = pixel * spp + sample
        var w = radiance[3, index]
        total += (
            film.apply_spectral_sample(
                state.load(12, index), state.wavelengths(index)
            )
            * w
        )
        weight += w
    total = total / weight if weight != 0 else Color(0)
    var output = Int(state.sample_base) // spp + pixel
    var resolved = TileTensor(
        ptr=pixels, layout=row_major((Int(state.sample_base) + count) // spp, 3)
    )
    comptime for channel in range(3):
        resolved[output, channel] = total[channel]


def spectral_capture_samples_kernel(
    state: GpuSpectralStateView,
    weights: ImmPointer[Float32, ImmUntrackedOrigin],
    colors: Pointer[Float32, MutUntrackedOrigin],
    output_weights: Pointer[Float32, MutUntrackedOrigin],
    count: Int32,
    film: FilmResponse,
):
    var i = global_idx.x
    if i >= Int(count):
        return
    var color = film.apply_spectral_sample(
        state.load(12, i), state.wavelengths(i)
    )
    var id = Int(state.sample_base) + i
    var captured = TileTensor(
        ptr=colors, layout=row_major(Int(state.sample_base) + Int(count), 3)
    )
    comptime for c in range(3):
        captured[id, c] = color[c]
    var radiance = TileTensor(
        ptr=weights, layout=row_major(4, Int(state.capacity))
    )
    output_weights[unsafe_offset=id] = radiance[3, i]
