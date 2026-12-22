"""Summed environment radiance and the corresponding mixture density."""

from bajo.core import Vec3
from bajo.rt.common import (
    environment_radiance,
    filtered_environment_radiance,
    environment_light_pdf,
)
from bajo.rt.environment_footprint import environment_texture_coordinates
from bajo.rt.scene_data import SceneData
from bajo.rt.spectral_light_distribution import SpectralLightDistributionView
from bajo.rt.spectral_radiometry import spectral_environment_radiance
from bajo.rt.spectrum_sources import SpectrumSourcesView, NO_SPECTRUM
from bajo.core.sampled_spectrum import SampledSpectrum, SampledWavelengths
from bajo.rt.texture_footprint import TextureRayContext


def scene_environment_radiance[
    width: SIMDLength
](
    data: SceneData,
    direction: Vec3[.float32, .world, width],
    context: TextureRayContext[width, _],
) -> Vec3[.float32, .world, width]:
    var result = Vec3[.float32, .world, width](0)
    for index in range(data.environment_count()):
        result += filtered_environment_radiance(
            data.environment(index), data.surfaces(), direction, context=context
        )
    return result


def scene_environment_pdf[
    width: SIMDLength
](
    data: SceneData,
    direction: Vec3[.float32, .world, width],
    lighting: Optional[SpectralLightDistributionView[_]] = Optional[
        SpectralLightDistributionView[]
    ](),
) -> SIMD[.float32, width]:
    var result = SIMD[.float32, width](0)
    for index in range(data.environment_count()):
        ref environment = data.environment(index)
        if case .some(ref spectral) = lighting:
            var texel = Vec3[.float32, .world, width](1)
            if environment.kind == .image:
                var uv, _ = environment_texture_coordinates(
                    environment.world_to_light,
                    direction,
                    context=TextureRayContext[width, _](),
                )
                texel = (
                    data.surfaces()
                    .image_textures[Int(environment.texture_index)]
                    .sample_environment(uv.u, uv.v)
                )
            result += spectral.environment_pdf(environment.kind, texel, index)
        else:
            result += environment_light_pdf(
                environment,
                data.surfaces(),
                data.environment_component_weight(index),
                data.total_light_weight(),
                direction,
            )
    return result


def scene_spectral_environment[
    width: SIMDLength
](
    data: SceneData,
    spectra: SpectrumSourcesView[_],
    direction: Vec3[.float32, .world, width],
    wavelengths: SampledWavelengths[width],
    context: TextureRayContext[width, _],
) -> SampledSpectrum[width]:
    var result = SampledSpectrum[width]()
    for index in range(data.environment_count()):
        ref environment = data.environment(index)
        if environment.kind == .black:
            continue
        var rgb = environment.scale.broadcast[width]()
        if environment.spectrum == NO_SPECTRUM and environment.kind != .image:
            rgb = environment_radiance(environment, data.surfaces(), direction)
        var texel = Vec3[.float32, .world, width](1)
        if environment.kind == .image:
            var uv, footprint = environment_texture_coordinates(
                environment.world_to_light, direction, context=context
            )
            texel = (
                data.surfaces()
                .image_textures[Int(environment.texture_index)]
                .sample_environment_filtered(uv.u, uv.v, footprint)
            )
        result += spectral_environment_radiance(
            environment.kind,
            environment.spectrum,
            spectra,
            rgb,
            texel,
            wavelengths,
        )
    return result
