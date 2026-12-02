"""Backend-neutral spectral material registers and BSDF operations."""

from bajo.core import Vec3
from bajo.rt.bsdf_sampling import draw_bsdf_samples
from bajo.core.sampled_spectrum import SampledSpectrum, SampledWavelengths
from bajo.core.rgb_spectrum import RgbSpectrumView
from bajo.core.random import Rng
from bajo.rt.material_types import MaterialKind
from bajo.rt.spectral_shading import (
    sample_spectral_material,
    evaluate_spectral_material,
)
from bajo.rt.spectral_shading_types import (
    SpectralCoatedParameters,
    SpectralBsdfSample,
    SpectralBsdfEvaluation,
)
from bajo.rt.coated_spectral import (
    _sample_coated_diffuse,
    _evaluate_coated_diffuse,
)
from std.math import sqrt
from bajo.rt.material_parameters import CoatedParameters
from bajo.rt.spectrum_sources import SpectrumSourcesView, NO_SPECTRUM


struct SpectralMaterialParameters[width: SIMDLength]:
    var albedo: SampledSpectrum[Self.width]
    var parameter: SIMD[.float32, Self.width]
    var roughness: SIMD[.float32, Self.width]
    var coated: SpectralCoatedParameters[Self.width]

    def __init__(out self):
        self.albedo = {}
        self.parameter = 1
        self.roughness = 0
        self.coated = {}

    def sample[
        kind: MaterialKind
    ](
        self,
        incident: Vec3[.float32, .WORLD, Self.width],
        normal: Vec3[.float32, .WORLD, Self.width],
        front_face: SIMD[.bool, Self.width],
        mut rng: Rng[Self.width],
        estimator_seed: SIMD[.uint32, Self.width],
        active: SIMD[.bool, Self.width],
    ) -> SpectralBsdfSample[Self.width]:
        var draws = draw_bsdf_samples[kind, Self.width](
            incident,
            normal,
            self.parameter,
            self.roughness,
            front_face,
            rng,
            active,
        )
        var sampled: SpectralBsdfSample[Self.width]
        comptime if kind == .COATED_DIFFUSE:
            sampled = _sample_coated_diffuse(
                incident,
                normal,
                self.albedo,
                self.coated,
                draws.u,
                draws.v,
                active,
                estimator_seed,
            )
        else:
            sampled = sample_spectral_material[kind, Self.width](
                incident,
                normal,
                self.albedo,
                self.parameter,
                front_face,
                draws.u,
                draws.v,
                self.roughness,
                draws.w,
            )
        sampled.ok &= active
        return sampled^

    def evaluate[
        kind: MaterialKind
    ](
        self,
        incident: Vec3[.float32, .WORLD, Self.width],
        normal: Vec3[.float32, .WORLD, Self.width],
        outgoing: Vec3[.float32, .WORLD, Self.width],
        estimator_seed: SIMD[.uint32, Self.width],
        active: SIMD[.bool, Self.width],
        front_face: SIMD[.bool, Self.width],
    ) -> SpectralBsdfEvaluation[Self.width]:
        comptime if kind == .COATED_DIFFUSE:
            return _evaluate_coated_diffuse(
                incident,
                normal,
                self.albedo,
                self.coated,
                outgoing,
                active,
                estimator_seed,
            )
        else:
            return evaluate_spectral_material[kind, Self.width](
                incident,
                normal,
                self.albedo,
                self.parameter,
                outgoing,
                self.roughness,
                front_face,
            )


def sample_bound_spectrum[
    width: SIMDLength
](
    spectra: SpectrumSourcesView[_],
    source_ids: SIMD[.uint32, width],
    rgb: Vec3[.float32, .WORLD, width],
    wavelengths: SampledWavelengths[width],
    role: UInt32,
    active: SIMD[.bool, width] = SIMD[.bool, width](fill=True),
) -> SampledSpectrum[width]:
    """Reconstruct RGB fallback or an authored source, preserving source order.
    """
    comptime if width == 1:
        if active[0] and source_ids[0] != NO_SPECTRUM:
            return spectra.sample(source_ids[0], wavelengths, role)
    var fallback = spectra.rgb.sample(rgb, wavelengths, role)
    return spectra.sample_packet(
        source_ids, wavelengths, role, active, fallback
    )


def modulate_spectral_albedo[
    width: SIMDLength
](
    albedo: SampledSpectrum[width],
    texel: Vec3[.float32, .WORLD, width],
    rgb: RgbSpectrumView[_],
    wavelengths: SampledWavelengths[width],
    textured: SIMD[.bool, width] = SIMD[.bool, width](fill=True),
) -> SampledSpectrum[width]:
    return SampledSpectrum.select(
        textured,
        albedo
        * rgb.sample(texel.clamp(0, 1), wavelengths, RgbSpectrumView.ALBEDO),
        albedo,
    )


def _sample_conductor_channel[
    width: SIMDLength
](
    spectra: SpectrumSourcesView[_],
    color: Vec3[.float32, .WORLD, width],
    curves: SIMD[.uint32, width],
    eta: SIMD[.float32, width],
    wavelengths: SampledWavelengths[width],
) -> SampledSpectrum[width]:
    var fallback = spectra.rgb.sample(
        color, wavelengths, RgbSpectrumView.UNBOUNDED
    )
    if not curves.ne(NO_SPECTRUM).reduce_or():
        return fallback
    return SampledSpectrum.select(
        curves.ne(NO_SPECTRUM),
        spectra.curves.sample(curves, wavelengths) / eta,
        fallback,
    )


def reconstruct_spectral_coating[
    width: SIMDLength
](
    base: CoatedParameters[width],
    spectra: SpectrumSourcesView[_],
    layer_ids: SIMD[.uint32, width],
    eta_curves: SIMD[.uint32, width],
    k_curves: SIMD[.uint32, width],
    reflectance: SIMD[.bool, width],
    albedo: SampledSpectrum[width],
    wavelengths: SampledWavelengths[width],
    active: SIMD[.bool, width] = SIMD[.bool, width](fill=True),
) -> SpectralCoatedParameters[width]:
    var result = SpectralCoatedParameters[width]()
    result.roughness = base.roughness
    result.eta = base.eta
    result.thickness = base.thickness
    result.g = base.g
    result.max_depth = base.max_depth
    result.n_samples = base.n_samples
    result.conductor_roughness = base.conductor_roughness
    var layer = sample_bound_spectrum(
        spectra,
        layer_ids,
        base.layer_albedo,
        wavelengths,
        RgbSpectrumView.ALBEDO,
        active,
    )
    var n = _sample_conductor_channel(
        spectra, base.conductor_eta, eta_curves, base.eta, wavelengths
    )
    var k = _sample_conductor_channel(
        spectra, base.conductor_k, k_curves, base.eta, wavelengths
    )
    if reflectance.reduce_or():
        var r = albedo.packed().clamp(0, 0.9999)
        var eta4 = base.eta.join(base.eta).join(base.eta.join(base.eta))
        n = SampledSpectrum.select(
            reflectance, SampledSpectrum[width](1 / base.eta), n
        )
        k = SampledSpectrum.select(
            reflectance,
            SampledSpectrum[width].from_packed(2 * sqrt(r / (1 - r)) / eta4),
            k,
        )
    result.layer_albedo = SampledSpectrum.select(
        active, layer.clamp(0, 1), result.layer_albedo
    )
    result.conductor_eta = SampledSpectrum.select(
        active, n, result.conductor_eta
    )
    result.conductor_k = SampledSpectrum.select(active, k, result.conductor_k)
    return result
