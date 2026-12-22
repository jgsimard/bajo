"""Spectral continuation math; backends own state storage and queue writes."""

from bajo.core import Vec3, dot
from bajo.core.sampled_spectrum import SampledSpectrum, SampledWavelengths
from bajo.rt.common import (
    path_stage_rng,
    RUSSIAN_ROULETTE_START_DEPTH,
    RUSSIAN_ROULETTE_MIN_SURVIVAL,
    RUSSIAN_ROULETTE_MAX_SURVIVAL,
)
from bajo.rt.material_types import MaterialKind
from bajo.rt.render_types import SamplingConfig
from bajo.rt.spectral_shading_types import SpectralBsdfSample
from bajo.rt.wavefront_contract import wavefront_rng_roulette_stage


@fieldwise_init
struct SpectralContinuation[width: SIMDLength](TrivialRegisterPassable):
    var throughput: SampledSpectrum[Self.width]
    var eta_scale: SIMD[.float32, Self.width]
    var active: SIMD[.bool, Self.width]


def finish_spectral_continuation[
    kind: MaterialKind, width: SIMDLength
](
    sampling: SamplingConfig[_, _, _],
    path_ids: SIMD[.uint32, width],
    depth: UInt32,
    throughput: SampledSpectrum[width],
    wavelengths: SampledWavelengths[width],
    sampled: SpectralBsdfSample[width],
    var eta_scale: SIMD[.float32, width],
    eta: SIMD[.float32, width],
    front_face: SIMD[.bool, width],
    geometric_normal: Vec3[.float32, .world, width],
    incident: Vec3[.float32, .world, width],
    active: SIMD[.bool, width],
) -> SpectralContinuation[width]:
    var continued = throughput * sampled.weight
    var survived = active & sampled.ok
    comptime if kind == .dielectric:
        var transmitted = active & dot(sampled.direction, geometric_normal).lt(
            0
        )
        var eta2 = eta * eta
        eta_scale *= transmitted.select(front_face.select(eta2, 1 / eta2), 1)
    if depth >= RUSSIAN_ROULETTE_START_DEPTH:
        var importance = wavelengths.pdf.s0.gt(0).select(continued.s0, 0)
        comptime for channel in range(1, 4):
            importance = max(
                importance,
                wavelengths.pdf[channel].gt(0).select(continued[channel], 0),
            )
        importance *= eta_scale
        var probability = importance.clamp(
            RUSSIAN_ROULETTE_MIN_SURVIVAL, RUSSIAN_ROULETTE_MAX_SURVIVAL
        )
        var roulette = path_stage_rng(
            sampling, path_ids, wavefront_rng_roulette_stage(depth - UInt32(1))
        )
        survived &= importance.gt(0) & roulette.f32().lt(probability)
        continued = continued / survived.select(probability, 1)
    sampling.textures.continue_specular(
        path_ids,
        incident,
        sampled.direction,
        sampled.relative_eta,
        sampled.delta,
        survived,
    )
    return SpectralContinuation[width](continued, eta_scale, survived)
