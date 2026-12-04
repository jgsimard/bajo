"""Prepared GPU material and texture table ownership."""

from bajo.rt.gpu.spectral_resources import GpuSpectralResources

from max.gpu.host import DeviceBuffer, DeviceContext
from bajo.rt.material_storage import (
    pack_coated_materials,
    pack_material_records,
)
from bajo.rt.scene_data import SceneData
from bajo.rt.gpu.opacity_tables import GpuOpacityTables
from bajo.rt.gpu.emission import GpuEmissionTables
from bajo.rt.gpu.spectra import GpuMaterialSpectra
from bajo.rt.gpu.texture_storage import (
    plan_texture_upload,
    upload_texture_pixels,
)
from bajo.rt.gpu.upload import _upload_nonempty


def _flatten_lambertians(world: SceneData) -> List[Float32]:
    return pack_material_records[False, .float32, "albedo"](
        world.surfaces().lambertians
    )


def _flatten_lambertian_texture_indices(world: SceneData) -> List[UInt32]:
    return [material.texture_index for material in world.surfaces().lambertians]


def _flatten_metals(world: SceneData) -> List[Float32]:
    return pack_material_records[
        False, .float32, "albedo", "fuzz", "texture_index"
    ](world.surfaces().metals)


def _flatten_dielectrics(world: SceneData) -> List[Float32]:
    return pack_material_records[
        False,
        .float32,
        "refraction_index",
        "displacement_scale",
        "displacement_u_scale",
        "displacement_v_scale",
        "displacement_texture_index",
        "roughness",
    ](world.surfaces().dielectrics)


def _flatten_emissives(world: SceneData) -> List[Float32]:
    return pack_material_records[False, .float32, "radiance"](
        world.surfaces().emissives
    )


def _flatten_coated_diffuse_texture_indices(world: SceneData) -> List[UInt32]:
    return pack_material_records[
        False,
        .uint32,
        "texture_index",
        "displacement_texture_index",
        "roughness_texture_index",
    ](world.surfaces().coated_diffuses)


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
