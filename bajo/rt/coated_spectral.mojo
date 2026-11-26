"""Spectral adapters for the shared coating estimator."""

from bajo.core import Vec3
from bajo.core.sampled_spectrum import SampledSpectrum
from bajo.rt.spectral_shading_types import (
    SpectralCoatedParameters as CoatedParameters,
    SpectralBsdfSample as BsdfSample,
    SpectralBsdfEvaluation as BsdfEvaluation,
)
from bajo.rt.radiometry import CoatingSpectrum, spectral_coating_parameters
from bajo.rt.coating import (
    _evaluate_coated_diffuse as _shared_evaluate_coated_diffuse,
    _sample_coated_diffuse as _shared_sample_coated_diffuse,
)


@inline(.always)
def _evaluate_coated_diffuse[
    length: SIMDLength
](
    ray_direction: Vec3[.float32, .WORLD, length],
    normal: Vec3[.float32, .WORLD, length],
    albedo: SampledSpectrum[length],
    coated: CoatedParameters[length],
    out_direction: Vec3[.float32, .WORLD, length],
    active: SIMD[.bool, length] = SIMD[.bool, length](fill=True),
    estimator_seed: SIMD[.uint32, length] = 0,
) -> BsdfEvaluation[length]:
    return _shared_evaluate_coated_diffuse(
        ray_direction,
        normal,
        CoatingSpectrum[length, 4](albedo),
        spectral_coating_parameters(coated),
        out_direction,
        active,
        estimator_seed,
    ).spectral()


@inline(.always)
def _sample_coated_diffuse[
    length: SIMDLength
](
    ray_direction: Vec3[.float32, .WORLD, length],
    normal: Vec3[.float32, .WORLD, length],
    albedo: SampledSpectrum[length],
    coated: CoatedParameters[length],
    random_u: SIMD[.float32, length],
    random_v: SIMD[.float32, length],
    active: SIMD[.bool, length] = SIMD[.bool, length](fill=True),
    estimator_seed: SIMD[.uint32, length] = 0,
) -> BsdfSample[length]:
    return _shared_sample_coated_diffuse(
        ray_direction,
        normal,
        CoatingSpectrum[length, 4](albedo),
        spectral_coating_parameters(coated),
        random_u,
        random_v,
        active,
        estimator_seed,
    ).spectral()
