"""RGB adapters for the shared coating estimator."""

from bajo.core import Vec3
from bajo.rt.material_parameters import CoatedParameters
from bajo.rt.shading_types import BsdfSample, BsdfEvaluation
from bajo.rt.radiometry import CoatingSpectrum, rgb_coating_parameters
from bajo.rt.coating import (
    _random,
    _sample_seed,
    _ggx_lambda,
    _ggx_d,
    _ggx_g,
    _ggx_visible_pdf,
    _sample_ggx_visible_normal,
    _dielectric_geometry,
    _dielectric_f,
    _dielectric_pdf,
    _sample_dielectric,
    _transmittance,
    _phase_hg,
    _sample_phase_hg,
    _to_local,
    _from_local,
    _substrate_f as _shared_substrate_f,
    _substrate_pdf as _shared_substrate_pdf,
    _sample_substrate as _shared_sample_substrate,
    _layered_pdf as _shared_layered_pdf,
    _evaluate_coated_diffuse as _shared_evaluate_coated_diffuse,
    _sample_coated_diffuse as _shared_sample_coated_diffuse,
)


@inline(.always)
def _substrate_f[
    length: SIMDLength
](
    wo: Vec3[.float32, .WORLD, length],
    wi: Vec3[.float32, .WORLD, length],
    albedo: Vec3[.float32, .WORLD, length],
    p: CoatedParameters[length],
) -> Vec3[.float32, .WORLD, length]:
    return _shared_substrate_f(
        wo, wi, CoatingSpectrum[length, 3](albedo), rgb_coating_parameters(p)
    ).rgb()


@inline(.always)
def _substrate_pdf[
    length: SIMDLength
](
    wo: Vec3[.float32, .WORLD, length],
    wi: Vec3[.float32, .WORLD, length],
    p: CoatedParameters[length],
) -> SIMD[.float32, length]:
    return _shared_substrate_pdf(wo, wi, rgb_coating_parameters(p))


@inline(.always)
def _sample_substrate[
    length: SIMDLength
](
    wo: Vec3[.float32, .WORLD, length],
    albedo: Vec3[.float32, .WORLD, length],
    p: CoatedParameters[length],
    u: SIMD[.float32, length],
    v: SIMD[.float32, length],
) -> BsdfSample[length]:
    return _shared_sample_substrate(
        wo, CoatingSpectrum[length, 3](albedo), rgb_coating_parameters(p), u, v
    ).rgb()


@inline(.always)
def _layered_pdf[
    length: SIMDLength
](
    wo: Vec3[.float32, .WORLD, length],
    wi: Vec3[.float32, .WORLD, length],
    p: CoatedParameters[length],
    seed: SIMD[.uint32, length],
    active: SIMD[.bool, length],
) -> SIMD[.float32, length]:
    return _shared_layered_pdf(wo, wi, rgb_coating_parameters(p), seed, active)


@inline(.always)
def _evaluate_coated_diffuse[
    length: SIMDLength
](
    ray_direction: Vec3[.float32, .WORLD, length],
    normal: Vec3[.float32, .WORLD, length],
    albedo: Vec3[.float32, .WORLD, length],
    coated: CoatedParameters[length],
    out_direction: Vec3[.float32, .WORLD, length],
    active: SIMD[.bool, length] = SIMD[.bool, length](fill=True),
    estimator_seed: SIMD[.uint32, length] = 0,
) -> BsdfEvaluation[length]:
    return _shared_evaluate_coated_diffuse(
        ray_direction,
        normal,
        CoatingSpectrum[length, 3](albedo),
        rgb_coating_parameters(coated),
        out_direction,
        active,
        estimator_seed,
    ).rgb()


@inline(.always)
def _sample_coated_diffuse[
    length: SIMDLength
](
    ray_direction: Vec3[.float32, .WORLD, length],
    normal: Vec3[.float32, .WORLD, length],
    albedo: Vec3[.float32, .WORLD, length],
    coated: CoatedParameters[length],
    random_u: SIMD[.float32, length],
    random_v: SIMD[.float32, length],
    active: SIMD[.bool, length] = SIMD[.bool, length](fill=True),
    estimator_seed: SIMD[.uint32, length] = 0,
) -> BsdfSample[length]:
    return _shared_sample_coated_diffuse(
        ray_direction,
        normal,
        CoatingSpectrum[length, 3](albedo),
        rgb_coating_parameters(coated),
        random_u,
        random_v,
        active,
        estimator_seed,
    ).rgb()
