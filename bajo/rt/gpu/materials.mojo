"""Prepared GPU material and texture table ownership."""

from bajo.rt.gpu.spectral_resources import GpuSpectralResources

from layout import TileTensor, Coord, Idx, row_major
from std.memory import bitcast
from max.gpu.host import DeviceBuffer, DeviceContext
from bajo.rt.material_storage import pack_coated_materials
from bajo.rt.material_types import NO_TEXTURE
from bajo.rt.scene_data import SceneData
from bajo.rt.gpu.opacity_tables import GpuOpacityTables
from bajo.rt.gpu.emission import GpuEmissionTables
from bajo.rt.gpu.spectra import GpuMaterialSpectra
from bajo.rt.gpu.texture_storage import (
    plan_texture_upload,
    upload_texture_pixels,
)
from bajo.rt.gpu.upload import _upload_nonempty
from bajo.rt.gpu.material_layout import (
    GpuRgbMaterialLayout,
    GpuDielectricLayout,
    GpuMetalLayout,
    GpuCoatedDiffuseLayout,
)


def _flatten_lambertians(world: SceneData) -> List[Float32]:
    var out = List[Float32](
        capacity=len(world.surfaces().lambertians) * GpuRgbMaterialLayout.STRIDE
    )
    for material in world.surfaces().lambertians:
        out.extend([material.albedo.x, material.albedo.y, material.albedo.z])
    return out^


def _flatten_lambertian_texture_indices(world: SceneData) -> List[UInt32]:
    return [material.texture_index for material in world.surfaces().lambertians]


def _flatten_metals(world: SceneData) -> List[Float32]:
    var out = List[Float32](
        length=len(world.surfaces().metals) * GpuMetalLayout.STRIDE, fill=0.0
    )
    var records = TileTensor(
        out,
        row_major(
            Coord(len(world.surfaces().metals), Idx[GpuMetalLayout.STRIDE])
        ),
    )
    for material_idx in range(len(world.surfaces().metals)):
        ref material = world.surfaces().metals[material_idx]
        records[
            material_idx, GpuMetalLayout.ALBEDO + GpuRgbMaterialLayout.R
        ] = material.albedo.x
        records[
            material_idx, GpuMetalLayout.ALBEDO + GpuRgbMaterialLayout.G
        ] = material.albedo.y
        records[
            material_idx, GpuMetalLayout.ALBEDO + GpuRgbMaterialLayout.B
        ] = material.albedo.z
        records[material_idx, GpuMetalLayout.FUZZ] = material.fuzz
        records[material_idx, GpuMetalLayout.texture] = bitcast[.float32](
            material.texture_index
        )
    return out^


def _flatten_dielectrics(world: SceneData) -> List[Float32]:
    var out = List[Float32](
        capacity=len(world.surfaces().dielectrics) * GpuDielectricLayout.STRIDE
    )
    for material in world.surfaces().dielectrics:
        out.extend(
            [
                material.refraction_index,
                material.displacement_scale,
                material.displacement_u_scale,
                material.displacement_v_scale,
                bitcast[.float32](material.displacement_texture_index),
                material.roughness,
            ]
        )
    return out^


def _flatten_emissives(world: SceneData) -> List[Float32]:
    var out = List[Float32](
        capacity=len(world.surfaces().emissives) * GpuRgbMaterialLayout.STRIDE
    )
    for material in world.surfaces().emissives:
        out.extend(
            [material.radiance.x, material.radiance.y, material.radiance.z]
        )
    return out^


def _flatten_coated_diffuse_texture_indices(world: SceneData) -> List[UInt32]:
    var out = List[UInt32](
        length=len(world.surfaces().coated_diffuses)
        * GpuCoatedDiffuseLayout.TEXTURE_STRIDE,
        fill=NO_TEXTURE,
    )
    var records = TileTensor(
        out,
        row_major(
            Coord(
                len(world.surfaces().coated_diffuses),
                Idx[GpuCoatedDiffuseLayout.TEXTURE_STRIDE],
            )
        ),
    )
    for material_idx in range(len(world.surfaces().coated_diffuses)):
        ref material = world.surfaces().coated_diffuses[material_idx]
        records[
            material_idx, GpuCoatedDiffuseLayout.ALBEDO_TEXTURE
        ] = material.texture_index
        records[
            material_idx, GpuCoatedDiffuseLayout.DISPLACEMENT_TEXTURE
        ] = material.displacement_texture_index
        records[
            material_idx, GpuCoatedDiffuseLayout.ROUGHNESS_TEXTURE
        ] = material.roughness_texture_index
    return out^


@fieldwise_init
struct GpuRtShadeStages(ImplicitlyCopyable):
    """Runtime launch requirements for a fixed set of shading kernels."""

    var metal_dielectric: Bool
    var coated_diffuse: Bool

    def needs_source_paths(self) -> Bool:
        return self.metal_dielectric or self.coated_diffuse


struct GpuRtMaterials:
    """Flattened device material tables shared by all GPU geometry backends."""

    var lambertians: DeviceBuffer[.float32]
    var metals: DeviceBuffer[.float32]
    var dielectrics: DeviceBuffer[.float32]
    var emissives: DeviceBuffer[.float32]
    var coated_diffuses: DeviceBuffer[.float32]
    var lambertian_texture_indices: DeviceBuffer[.uint32]
    var coated_diffuse_texture_indices: DeviceBuffer[.uint32]
    var texture_descs: DeviceBuffer[.uint32]
    var texture_pixels: DeviceBuffer[.float32]
    var normal_maps: DeviceBuffer[.uint32]
    var normal_map_count: Int32
    var opacity: GpuOpacityTables
    var emission: GpuEmissionTables
    var spectra: GpuMaterialSpectra
    var spectral: GpuSpectralResources
    var mix_surfaces: DeviceBuffer[.uint32]
    var mix_amounts: DeviceBuffer[.float32]
    var mix_texture_indices: DeviceBuffer[.uint32]
    var mix_uv_scales: DeviceBuffer[.float32]
    var medium_absorption: DeviceBuffer[.float32]
    var sphere_media: DeviceBuffer[.uint32]
    var triangle_media: DeviceBuffer[.uint32]
    var instance_media: DeviceBuffer[.uint32]
    var sphere_media_count: Int32
    var triangle_media_count: Int32
    var instance_media_count: Int32
    var stages: GpuRtShadeStages

    def __init__(
        out self,
        mut ctx: DeviceContext,
        world: SceneData,
    ) raises:
        self.lambertians = _upload_nonempty(ctx, _flatten_lambertians(world))
        self.metals = _upload_nonempty(ctx, _flatten_metals(world))
        self.dielectrics = _upload_nonempty(ctx, _flatten_dielectrics(world))
        self.emissives = _upload_nonempty(ctx, _flatten_emissives(world))
        self.coated_diffuses = _upload_nonempty(
            ctx, pack_coated_materials[False](world.surfaces())
        )
        self.lambertian_texture_indices = _upload_nonempty(
            ctx, _flatten_lambertian_texture_indices(world)
        )
        self.coated_diffuse_texture_indices = _upload_nonempty(
            ctx, _flatten_coated_diffuse_texture_indices(world)
        )
        var textures = plan_texture_upload(world.surfaces())
        self.texture_descs = _upload_nonempty(ctx, textures.descriptors)
        self.texture_pixels = upload_texture_pixels(
            ctx, world.surfaces(), textures
        )
        var normal_keys = List[UInt32]()
        for entry in world.surfaces().normal_maps.items():
            normal_keys.append(entry.key)
        sort(normal_keys)
        var normal_maps = List[UInt32](capacity=2 * len(normal_keys))
        for key in normal_keys:
            normal_maps.append(key)
            normal_maps.append(world.surfaces().normal_maps[key])
        self.normal_maps = _upload_nonempty(ctx, normal_maps)
        self.normal_map_count = Int32(len(normal_keys))
        self.opacity = GpuOpacityTables(
            ctx,
            world,
            Optional(self.texture_descs.copy()),
            Optional(self.texture_pixels.copy()),
        )
        self.emission = GpuEmissionTables(ctx, world)
        self.spectra = GpuMaterialSpectra(ctx, world.surfaces())
        self.spectral = GpuSpectralResources(world)
        self.mix_surfaces = _upload_nonempty(ctx, world.surfaces().mix_surfaces)
        self.mix_amounts = _upload_nonempty(ctx, world.surfaces().mix_amounts)
        self.mix_texture_indices = _upload_nonempty(
            ctx, world.surfaces().mix_texture_indices
        )
        self.mix_uv_scales = _upload_nonempty(
            ctx, world.surfaces().mix_uv_scales
        )
        var absorption = List[Float32](
            capacity=3 * len(world.media().absorption)
        )
        for value in world.media().absorption:
            absorption.extend([value.x, value.y, value.z])
        self.medium_absorption = _upload_nonempty(ctx, absorption)
        self.sphere_media = _upload_nonempty(ctx, world.media().spheres)
        self.triangle_media = _upload_nonempty(ctx, world.media().triangles)
        self.instance_media = _upload_nonempty(ctx, world.media().instances)
        self.sphere_media_count = Int32(len(world.media().spheres))
        self.triangle_media_count = Int32(len(world.media().triangles))
        self.instance_media_count = Int32(len(world.media().instances))
        self.stages = GpuRtShadeStages(
            len(world.surfaces().metals) > 0
            or len(world.surfaces().dielectrics) > 0,
            len(world.surfaces().coated_diffuses) > 0,
        )
