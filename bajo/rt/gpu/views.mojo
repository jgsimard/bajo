"""Compact device-passable views for GPU RT scene and queue state."""

from std.builtin.device_passable import DevicePassable, DeviceTypeEncoder
from max.gpu.host import DeviceBuffer

from bajo.core import Affine3f32
from bajo.rt.material_types import EnvironmentKind
from bajo.rt.gpu.wavefront_contract import GpuWavefrontArena
from bajo.rt.gpu.spectra import GpuMaterialSpectraView
from bajo.rt.gpu.spectral_resources import GpuSpectralSceneView


def _immut[
    dtype: DType
](buffer: DeviceBuffer[dtype]) -> Pointer[Scalar[dtype], ImmUntrackedOrigin]:
    return buffer.unsafe_ptr().unsafe_origin_cast[ImmUntrackedOrigin]()


def _mut[
    dtype: DType
](buffer: DeviceBuffer[dtype]) -> Pointer[Scalar[dtype], MutUntrackedOrigin]:
    return (
        buffer.unsafe_ptr()
        .unsafe_mut_cast[True]()
        .unsafe_origin_cast[MutUntrackedOrigin]()
    )


@fieldwise_init
struct GpuRtSphereView(TrivialRegisterPassable):
    """Host-side inputs for the sphere portion of a flat scene view."""

    var nodes: Pointer[Float32, ImmUntrackedOrigin]
    var leaves: Pointer[Float32, ImmUntrackedOrigin]
    var root: UInt32
    var surfaces: Pointer[UInt32, ImmUntrackedOrigin]
    var signed_radii: Pointer[Float32, ImmUntrackedOrigin]


@fieldwise_init
struct GpuRtTriangleView(TrivialRegisterPassable):
    """Host-side inputs for the static-triangle portion of a scene view."""

    var nodes: Pointer[Float32, ImmUntrackedOrigin]
    var leaves: Pointer[Float32, ImmUntrackedOrigin]
    var root: UInt32
    var surfaces: Pointer[UInt32, ImmUntrackedOrigin]
    var charts: ImmPointer[Float32, ImmUntrackedOrigin]


@fieldwise_init
struct GpuRtInstanceView(TrivialRegisterPassable):
    """Host-side inputs for the triangle-instance portion of a scene view."""

    var tlas_nodes: Pointer[Float32, ImmUntrackedOrigin]
    var tlas_leaf_instances: Pointer[UInt32, ImmUntrackedOrigin]
    var inv_transforms: Pointer[Float32, ImmUntrackedOrigin]
    var blas_indices: Pointer[UInt32, ImmUntrackedOrigin]
    var blas_descs: Pointer[UInt32, ImmUntrackedOrigin]
    var blas_nodes: Pointer[Float32, ImmUntrackedOrigin]
    var blas_leaves: Pointer[Float32, ImmUntrackedOrigin]
    var normal_offsets: Pointer[UInt32, ImmUntrackedOrigin]
    var normals: Pointer[Float32, ImmUntrackedOrigin]
    var texcoord_offsets: Pointer[UInt32, ImmUntrackedOrigin]
    var texcoords: Pointer[Float32, ImmUntrackedOrigin]
    var charts: ImmPointer[Float32, ImmUntrackedOrigin]
    var chart_offsets: ImmPointer[UInt32, ImmUntrackedOrigin]
    var tlas_root: UInt32
    var count: Int32
    var blas_count: Int32
    var surfaces: Pointer[UInt32, ImmUntrackedOrigin]


struct GpuOpacityView(TrivialRegisterPassable):
    var keys: ImmPointer[UInt32, ImmUntrackedOrigin]
    var descriptors: ImmPointer[UInt32, ImmUntrackedOrigin]
    var parameters: ImmPointer[Float32, ImmUntrackedOrigin]
    var pixels: ImmPointer[Float32, ImmUntrackedOrigin]
    var count: Int32

    var shared: Bool
    var texture_descs: ImmPointer[UInt32, ImmUntrackedOrigin]

    def __init__(
        out self,
        keys: ImmPointer[UInt32, ImmUntrackedOrigin],
        descriptors: ImmPointer[UInt32, ImmUntrackedOrigin],
        parameters: ImmPointer[Float32, ImmUntrackedOrigin],
        pixels: ImmPointer[Float32, ImmUntrackedOrigin],
        count: Int32,
    ):
        self = Self(
            keys, descriptors, parameters, pixels, count, False, descriptors
        )

    def __init__(
        out self,
        keys: ImmPointer[UInt32, ImmUntrackedOrigin],
        descriptors: ImmPointer[UInt32, ImmUntrackedOrigin],
        parameters: ImmPointer[Float32, ImmUntrackedOrigin],
        pixels: ImmPointer[Float32, ImmUntrackedOrigin],
        count: Int32,
        shared: Bool,
        texture_descs: ImmPointer[UInt32, ImmUntrackedOrigin],
    ):
        self.keys = keys
        self.descriptors = descriptors
        self.parameters = parameters
        self.pixels = pixels
        self.count = count
        self.shared = shared
        self.texture_descs = texture_descs


@fieldwise_init
struct GpuEmissionView(TrivialRegisterPassable):
    var keys_and_flags: ImmPointer[UInt32, ImmUntrackedOrigin]
    var radiance: ImmPointer[Float32, ImmUntrackedOrigin]
    var count: Int32


@fieldwise_init
struct GpuEnvironmentView(TrivialRegisterPassable):
    var metadata: ImmPointer[UInt32, ImmUntrackedOrigin]
    var fields: ImmPointer[Float32, ImmUntrackedOrigin]
    var count: Int
    var has_images: Bool


@fieldwise_init
struct GpuRtSceneView(Copyable, DevicePassable):
    """Non-owning optional geometry views and shared shading data.

    Geometry-presence parameters on traversal functions erase accesses to
    absent components, allowing one source implementation to specialize to
    spheres, triangles, instances, or any combination.
    """

    var spheres: Optional[GpuRtSphereView]
    var triangles: Optional[GpuRtTriangleView]
    var instances: Optional[GpuRtInstanceView]
    var emissives: Pointer[Float32, ImmUntrackedOrigin]
    var lambertians: Pointer[Float32, ImmUntrackedOrigin]
    var metals: Pointer[Float32, ImmUntrackedOrigin]
    var dielectrics: Pointer[Float32, ImmUntrackedOrigin]
    var coated_diffuses: Pointer[Float32, ImmUntrackedOrigin]
    var lambertian_texture_indices: Pointer[UInt32, ImmUntrackedOrigin]
    var coated_diffuse_texture_indices: Pointer[UInt32, ImmUntrackedOrigin]
    var texture_descs: Pointer[UInt32, ImmUntrackedOrigin]
    var texture_pixels: Pointer[Float32, ImmUntrackedOrigin]
    var normal_maps: Pointer[UInt32, ImmUntrackedOrigin]
    var normal_map_count: Int32
    var opacity: GpuOpacityView
    var emission: GpuEmissionView
    var spectra: GpuMaterialSpectraView
    var mix_surfaces: Pointer[UInt32, ImmUntrackedOrigin]
    var mix_amounts: Pointer[Float32, ImmUntrackedOrigin]
    var mix_texture_indices: Pointer[UInt32, ImmUntrackedOrigin]
    var mix_uv_scales: Pointer[Float32, ImmUntrackedOrigin]
    var medium_absorption: Pointer[Float32, ImmUntrackedOrigin]
    var sphere_media: Pointer[UInt32, ImmUntrackedOrigin]
    var triangle_media: Pointer[UInt32, ImmUntrackedOrigin]
    var instance_media: Pointer[UInt32, ImmUntrackedOrigin]
    var sphere_media_count: Int32
    var triangle_media_count: Int32
    var instance_media_count: Int32
    var light_kinds: Pointer[UInt32, ImmUntrackedOrigin]
    var light_fields: Pointer[Float32, ImmUntrackedOrigin]
    var light_count: Int32
    var total_light_weight: Float32
    var environment_weight: Float32
    var environment_alias_probabilities: Pointer[Float32, ImmUntrackedOrigin]
    var environment_alias_indices: Pointer[UInt32, ImmUntrackedOrigin]
    var environment_alias_count: Int32
    var environment_kind: EnvironmentKind
    var environment_texture_index: UInt32
    var environment_scale_x: Float32
    var environment_scale_y: Float32
    var environment_scale_z: Float32
    var environment_world_to_light: Affine3f32[.WORLD, .LOCAL]
    var environment_light_to_world: Affine3f32[.LOCAL, .WORLD]
    var spectral: Optional[GpuSpectralSceneView]
    var has_textures: Bool
    var environments: GpuEnvironmentView

    comptime device_type: AnyType = Self

    def _to_device_type(
        self, mut encoder: Some[DeviceTypeEncoder], target: MutOpaquePointer[_]
    ):
        encoder.encode(self, target)

    @staticmethod
    def get_type_name() -> String:
        return "GpuRtSceneView"


@fieldwise_init
struct GpuRtTraceQueueView(DevicePassable, TrivialRegisterPassable):
    """Non-owning path input, shade outputs, counters, and radiance view."""

    var src_path_ids: Pointer[UInt32, ImmUntrackedOrigin]
    var src_path_fields: Pointer[Float32, ImmUntrackedOrigin]
    var dst_path_ids: Pointer[UInt32, MutUntrackedOrigin]
    var dst_path_fields: Pointer[Float32, MutUntrackedOrigin]
    var shade_path_refs: Pointer[UInt32, MutUntrackedOrigin]
    var shade_surfaces: Pointer[UInt32, MutUntrackedOrigin]
    var shade_fields: Pointer[Float32, MutUntrackedOrigin]
    var shadow_path_ids: Pointer[UInt32, MutUntrackedOrigin]
    var shadow_fields: Pointer[Float32, MutUntrackedOrigin]
    var counters: Pointer[UInt32, MutUntrackedOrigin]
    var sample_radiance: Pointer[Float32, MutUntrackedOrigin]
    var capacity: Int32
    var sample_base: UInt32
    var denoise_components: Int

    comptime device_type: AnyType = Self

    def _to_device_type(
        self, mut encoder: Some[DeviceTypeEncoder], target: MutOpaquePointer[_]
    ):
        encoder.encode(self, target)

    @staticmethod
    def get_type_name() -> String:
        return "GpuRtTraceQueueView"


def gpu_rt_trace_queue_view(
    arena: GpuWavefrontArena,
    src_path_ids: DeviceBuffer[.uint32],
    src_path_fields: DeviceBuffer[.float32],
    dst_path_ids: DeviceBuffer[.uint32],
    dst_path_fields: DeviceBuffer[.float32],
) -> GpuRtTraceQueueView:
    """Assemble the shared wavefront queues for one bounce submission."""
    var components = 0
    if arena.denoise_components:
        components = Int(_mut(arena.denoise_components.value()))
    return GpuRtTraceQueueView(
        _immut(src_path_ids),
        _immut(src_path_fields),
        _mut(dst_path_ids),
        _mut(dst_path_fields),
        _mut(arena.shade.path_refs),
        _mut(arena.shade.surface_values),
        _mut(arena.shade.fields),
        _mut(arena.shadow.path_ids),
        _mut(arena.shadow.fields),
        _mut(arena.counters),
        _mut(arena.sample_radiance),
        Int32(arena.capacity),
        arena.sample_base,
        components,
    )
