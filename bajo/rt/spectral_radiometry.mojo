"""Host/device spectral environment composition and medium attenuation."""

from std.math import exp
from bajo.core import Vec3
from bajo.core.rgb_spectrum import RgbSpectrumView
from bajo.core.sampled_spectrum import (
    SampledSpectrum,
    SampledWavelengths,
    CIE_Y_INTEGRAL,
)
from bajo.rt.material_types import EnvironmentKind
from bajo.rt.spectrum_sources import SpectrumSourcesView, NO_SPECTRUM


def spectral_environment_radiance[
    width: SIMDLength
](
    kind: EnvironmentKind,
    source: UInt32,
    spectra: SpectrumSourcesView[_],
    base: Vec3[.float32, .WORLD, width],
    texel: Vec3[.float32, .WORLD, width],
    wavelengths: SampledWavelengths[width],
) -> SampledSpectrum[width]:
    if kind == .BLACK:
        return {}
    var result: SampledSpectrum[width]
    if source != NO_SPECTRUM:
        result = spectra.emission(source, wavelengths)
    else:
        result = (
            spectra.rgb.sample(base, wavelengths, RgbSpectrumView.ILLUMINANT)
            / CIE_Y_INTEGRAL
        )
    if kind == .IMAGE:
        # Reconstruct factors separately: RGB products do not commute with
        # spectral reconstruction. Environment texels use unbounded values.
        result = result * spectra.rgb.sample(
            texel, wavelengths, RgbSpectrumView.UNBOUNDED
        )
    return result


def spectral_medium_transmittance[
    width: SIMDLength
](
    sigma: SampledSpectrum[width],
    distance: SIMD[.float32, width],
    active: SIMD[.bool, width] = SIMD[.bool, width](fill=True),
) -> SampledSpectrum[width]:
    var sigma4 = sigma.packed()
    var active4 = active.join(active).join(active.join(active))
    var distance4 = distance.join(distance).join(distance.join(distance))
    var absorbing = active4 & sigma4.gt(0)
    # Mask before multiplying so a vacuum at infinite distance stays finite.
    var depth = absorbing.select(sigma4, 0) * absorbing.select(distance4, 0)
    return SampledSpectrum[width].from_packed(
        absorbing.select(depth.lt(80).select(exp(-min(depth, 80)), 0), 1)
    )
