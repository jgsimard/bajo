"""GPU setup of the shared four-wavelength BSDF register values."""

from std.memory import bitcast
from layout import TileTensor, Coord, Idx, row_major
from bajo.core.color import Color
from bajo.core.sampled_spectrum import SampledWavelengths
from bajo.core.texture_filter import TextureFootprint
from bajo.core.rgb_spectrum import RgbSpectrumView
from bajo.rt.spectral_material import (
    SpectralMaterialParameters,
    sample_bound_spectrum,
    modulate_spectral_albedo,
    reconstruct_spectral_coating,
)
from bajo.rt.material_parameters import CoatedParameters
from bajo.rt.material_types import MaterialKind, NO_TEXTURE
from bajo.rt.spectrum_sources import NO_SPECTRUM
from bajo.rt.material_storage import (
    CoatedDiffuseLayout,
    MetalLayout,
    DielectricLayout,
)
from bajo.rt.gpu.views import GpuRtSceneView
from bajo.rt.gpu.textures import (
    _sample_gpu_coated_parameters,
    _sample_gpu_image_texture,
)


def load_spectral_material[
    kind: MaterialKind
](
    scene: GpuRtSceneView,
    index: Int,
    u: Float32,
    v: Float32,
    mut wavelengths: SampledWavelengths[1],
    footprint: TextureFootprint[1] = TextureFootprint[1].point(),
) -> SpectralMaterialParameters[1]:
    var result = SpectralMaterialParameters[1]()
    var spectral = scene.spectral.value()
    var spectra = spectral.sources
    var rgb: Color
    var texture: UInt32
    var source: UInt32
    var base = CoatedParameters[1]()
    var texture_descs = scene.texture_descs
    var texture_pixels = scene.texture_pixels
    comptime match kind:
        case .lambertian:
            var records = TileTensor(
                ptr=scene.lambertians,
                layout=row_major(Coord(index + 1, Idx[3])),
            )
            rgb = Color(records.ptr_at_offset((index, 0)))
            texture = scene.lambertian_texture_indices.unsafe_offset(index)[]
            source = spectral.lambertians.unsafe_offset(index)[]
        case .metal:
            var records = TileTensor(
                ptr=scene.metals,
                layout=row_major(Coord(index + 1, Idx[MetalLayout.STRIDE])),
            )
            rgb = Color(records.ptr_at_offset((index, MetalLayout.ALBEDO)))
            result.parameter = records.load[invariant=False](
                (index, MetalLayout.FUZZ)
            )
            texture = bitcast[.uint32](records[index, MetalLayout.texture])
            source = spectral.metals.unsafe_offset(index)[]
        case .dielectric:
            var records = TileTensor(
                ptr=scene.dielectrics,
                layout=row_major(
                    Coord(index + 1, Idx[DielectricLayout.STRIDE])
                ),
            )
            result.parameter = records.load[invariant=False](
                (index, DielectricLayout.ETA)
            )
            result.roughness = records.load[invariant=False](
                (index, DielectricLayout.ROUGHNESS)
            )
            var source = spectral.dielectrics.unsafe_offset(index)[]
            var eta = scene.spectra.dielectric_eta.unsafe_offset(index)[]
            if source != NO_SPECTRUM:
                result.parameter = spectra.sample(
                    source, wavelengths, RgbSpectrumView.UNBOUNDED
                ).s0
                if spectral.dielectric_dispersive.unsafe_offset(index)[] != 0:
                    wavelengths.terminate_secondary(True)
            elif eta != NO_SPECTRUM:
                result.parameter = spectra.curves.sample(
                    SIMD[.uint32, 1](eta), wavelengths
                ).s0
                wavelengths.terminate_secondary(True)
            return result^
        case .coated_diffuse:
            base = _sample_gpu_coated_parameters(
                scene.coated_diffuses,
                index,
                u,
                v,
                scene.coated_diffuse_texture_indices,
                texture_descs,
                texture_pixels,
                footprint,
            )
            var records = TileTensor(
                ptr=scene.coated_diffuses,
                layout=row_major(
                    Coord(index + 1, Idx[CoatedDiffuseLayout.STRIDE])
                ),
            )
            rgb = Color(
                records.ptr_at_offset((index, CoatedDiffuseLayout.ALBEDO))
            )
            var textures = TileTensor(
                ptr=scene.coated_diffuse_texture_indices,
                layout=row_major(Coord(index + 1, Idx[3])),
            )
            texture = textures.load[invariant=False]((index, 0))
            source = spectral.coated.unsafe_offset(index)[]
        case .emissive | .mix:
            comptime assert False, "unsupported GPU spectral material kind"
    result.albedo = sample_bound_spectrum(
        spectra,
        SIMD[.uint32, 1](source),
        rgb.clamp(0, 1),
        wavelengths,
        RgbSpectrumView.ALBEDO,
    )
    if texture != NO_TEXTURE:
        var texel = _sample_gpu_image_texture(
            texture, u, v, texture_descs, texture_pixels, footprint
        )
        result.albedo = modulate_spectral_albedo(
            result.albedo, texel, spectra.rgb, wavelengths
        )
    result.albedo = result.albedo.clamp(0, 1)
    comptime if kind == .coated_diffuse:
        var optics = TileTensor(
            ptr=scene.spectra.coated_eta_k,
            layout=row_major(Coord(index + 1, Idx[2])),
        )
        result.coated = reconstruct_spectral_coating(
            base,
            spectra,
            SIMD[.uint32, 1](spectral.layers.unsafe_offset(index)[]),
            SIMD[.uint32, 1](optics.load[invariant=False]((index, 0))),
            SIMD[.uint32, 1](optics.load[invariant=False]((index, 1))),
            SIMD[.bool, 1](spectral.reflectance.unsafe_offset(index)[] != 0),
            result.albedo,
            wavelengths,
        )
    return result^
