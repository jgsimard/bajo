"""Reference wavelengths and optical-material scene declarations."""

from bajo.core.sampled_spectrum import SampledSpectrum, SampledWavelengths
from bajo.parser.pbrt import parse_pbrt
from bajo.rt.scene_description import SceneDescription


def reference_wavelengths[width: SIMDLength = 1]() -> SampledWavelengths[width]:
    return SampledWavelengths[width](
        SampledSpectrum[width](360, 460.3, 550.7, 830),
        SampledSpectrum[width](0.1, 0.2, 0.3, 0.4),
    )


def optical_scene() raises -> SceneDescription:
    return parse_pbrt(
        """WorldBegin
Material "coatedconductor" "spectrum conductor.eta" "metal-CuZn-eta"
 "spectrum conductor.k" "metal-CuZn-k"
Shape "sphere"
Translate 3 0 0
Material "dielectric" "spectrum eta" [400 1.6 700 1.5]
Shape "sphere"
Translate 3 0 0
Material "dielectric" "float eta" 1.4
Shape "sphere"
"""
    )
