"""CPU storage access for shared spectral material registers."""


from bajo.core.sampled_spectrum import SampledSpectrum, SampledWavelengths
from bajo.core.texture_filter import TextureFootprint
from bajo.core.rgb_spectrum import RgbSpectrumView
from bajo.rt.material_types import (
    SurfaceStore,
    SurfaceId,
    MaterialKind,
    NO_TEXTURE,
)
from bajo.rt.spectrum_sources import SpectrumSourcesView, NO_SPECTRUM
from bajo.rt.spectral_material import (
    SpectralMaterialParameters,
    sample_bound_spectrum,
    modulate_spectral_albedo,
    reconstruct_spectral_coating,
)
from .bsdf import _MaterialParameters


def load_spectral_material[
    kind: MaterialKind, width: SIMDLength
](
    surfaces: SurfaceStore,
    spectra: SpectrumSourcesView[_],
    indices: SIMD[.uint32, width],
    u: SIMD[.float32, width],
    v: SIMD[.float32, width],
    active: SIMD[.bool, width],
    mut wavelengths: SampledWavelengths[width],
    fields: ImmSpan[Float32, _],
    footprint: TextureFootprint[width] = TextureFootprint[width].point(),
) -> SpectralMaterialParameters[width]:
    var result = SpectralMaterialParameters[width]()
    if not active.reduce_or():
        return result^
    var base = _MaterialParameters[width]()
    base.load[kind, False, False](
        surfaces, indices, u, v, active, ImmSpan(fields), footprint
    )
    result.parameter = base.parameter
    result.roughness = base.roughness
    var source_ids = SIMD[.uint32, width](NO_SPECTRUM)
    var curve_ids = SIMD[.uint32, width](NO_TEXTURE)
    var layer_ids = SIMD[.uint32, width](NO_SPECTRUM)
    var eta_curves = SIMD[.uint32, width](NO_TEXTURE)
    var k_curves = SIMD[.uint32, width](NO_TEXTURE)
    var dispersive = SIMD[.bool, width](fill=False)
    var reflectance = SIMD[.bool, width](fill=False)
    # Sparse authoring bindings remain scalar metadata; wavelength math,
    # texture reconstruction and expression evaluation run across packets.
    for lane in range(Int(width)):
        if not active[lane]:
            continue
        var surface = SurfaceId[1](kind, indices[lane])
        comptime if kind == .dielectric:
            source_ids[lane] = surfaces.dielectric_eta_sources.get(
                surface.value[0]
            ).or_else(NO_SPECTRUM)
            if source_ids[lane] != NO_SPECTRUM:
                var descriptor = spectra.sources.unsafe_offset(
                    Int(source_ids[lane])
                )[].copy()
                dispersive[lane] = descriptor.is_dispersive_eta()
            else:
                curve_ids[lane] = surfaces.dielectrics[
                    Int(indices[lane])
                ].eta_spectrum
                dispersive[lane] = curve_ids[lane] != NO_TEXTURE
        else:
            source_ids[lane] = surfaces.albedo_spectra.get(
                surface.value[0]
            ).or_else(NO_SPECTRUM)
        comptime if kind == .coated_diffuse:
            ref material = surfaces.coated_diffuses[Int(indices[lane])]
            layer_ids[lane] = surfaces.layer_albedo_spectra.get(
                surface.value[0]
            ).or_else(NO_SPECTRUM)
            eta_curves[lane] = material.conductor_eta_spectrum
            k_curves[lane] = material.conductor_k_spectrum
            reflectance[lane] = material.conductor_reflectance
    comptime if kind == .dielectric:
        result.parameter = spectra.sample_packet(
            source_ids,
            wavelengths,
            RgbSpectrumView.UNBOUNDED,
            active,
            SampledSpectrum[width](result.parameter),
        ).s0
        result.parameter = spectra.curves.sample(
            curve_ids, wavelengths, result.parameter
        ).s0
        wavelengths.terminate_secondary(dispersive)
    else:
        var metadata = surfaces._albedo_metadata(
            SurfaceId[width](SurfaceId.pack_raw(kind, 0) | indices),
            active,
        )
        var albedo = sample_bound_spectrum(
            spectra,
            source_ids,
            metadata[0].clamp(0, 1),
            wavelengths,
            RgbSpectrumView.ALBEDO,
            active,
        )
        var textured = active & metadata[1].ne(NO_TEXTURE)
        if textured.reduce_or():
            var texel = surfaces.sample_filtered_textures(
                metadata[1], u, v, footprint
            )
            albedo = modulate_spectral_albedo(
                albedo, texel, spectra.rgb, wavelengths, textured
            )
        var active4 = active.join(active).join(active.join(active))
        result.albedo = SampledSpectrum[width].from_packed(
            active4.select(albedo.packed().clamp(0, 1), result.albedo.packed())
        )
    comptime if kind == .coated_diffuse:
        result.coated = reconstruct_spectral_coating(
            base.coated,
            spectra,
            layer_ids,
            eta_curves,
            k_curves,
            reflectance,
            result.albedo,
            wavelengths,
            active,
        )
    return result^
