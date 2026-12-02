"""Optical constants for the RGB conductor model used by PBRT ingestion."""

from .errors import PbrtError, PbrtSource
from bajo.core.color import Color, blackbody_rgb as _blackbody_rgb

from bajo.parser.pbrt.optical_data import named_optical_spectrum
from bajo.core.spectrum import PiecewiseLinearSpectrum


def _named_optical_constant(
    name: StringSpan, *, source: PbrtSource
) raises PbrtError -> Color:
    # Compatibility projection for the existing RGB renderer. The parser also
    # retains the original table in SurfaceStore.optical_spectra; spectral
    # transport must evaluate that table at each path's sampled wavelengths.
    var spectrum = _load_named_optical_spectrum(name, source=source)
    return Color(
        spectrum.evaluate(610.0),
        spectrum.evaluate(550.0),
        spectrum.evaluate(460.0),
    )


def _load_named_optical_spectrum(
    name: StringSpan, *, source: PbrtSource
) raises PbrtError -> PiecewiseLinearSpectrum:
    for supported in [
        String("metal-Al-eta"),
        "metal-Al-k",
        "metal-Au-eta",
        "metal-Au-k",
        "metal-Cu-eta",
        "metal-Cu-k",
        "metal-CuZn-eta",
        "metal-CuZn-k",
    ]:
        if name == supported:
            try:
                return named_optical_spectrum(name)
            except error:
                raise PbrtError.invalid_input(error, source=source)
    raise PbrtError.unsupported(
        t"unsupported PBRT optical spectrum: {name}", source=source
    )
