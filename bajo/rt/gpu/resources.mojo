"""Persistent render resources and asynchronous GPU RT submission helpers."""

from .launch import enqueue_rt_function


from bajo.rt.gpu.spectral_state import GpuSpectralState
from bajo.postprocess.gpu import GpuDenoiseSampleBatch

from std.math import ceildiv, min
from std.sys import size_of, align_of
from max.gpu.host import DeviceBuffer, DeviceContext, HostBuffer

from bajo.gpu.buffers import _mut, upload_list
from bajo.core.camera import Camera
from bajo.bvh.gpu.utils import upload_camera
from bajo.core.color import Color
from bajo.rt.film import FilmResponse
from bajo.rt.filter import FilterSampler
from bajo.rt.texture_path_state import TexturePathView, TexturePathLayout
from bajo.rt.texture_footprint import differential_sample_spacing
from bajo.rt.render_types import RenderSettings
from bajo.rt.gpu.sampling import GpuRtSamplingConfig
from bajo.rt.material_types import Integrator, SurfaceId
from bajo.rt.wavefront_contract import WAVE_PATH_ID_MASK
from bajo.rt.gpu.common_kernels import (
    GPU_RT_BLOCK_SIZE,
    gpu_rt_primary_kernel,
    gpu_rt_resolve_kernel,
    gpu_rt_resolve_film_kernel,
    gpu_rt_capture_samples_kernel,
)
from bajo.rt.gpu.wavefront_contract import (
    GpuWavefrontArena,
    WAVE_COUNTER,
    WAVE_STATUS,
    enqueue_wavefront_begin,
)


comptime _GPU_RT_DEFAULT_PATH_CAPACITY = 262144


def upload_surface_ids[
    width: SIMDLength,
](
    mut ctx: DeviceContext,
    surfaces: ImmSpan[SurfaceId[width], _],
) raises -> DeviceBuffer[.uint32]:
    """Upload the packed scalar surface sidecar shared by GPU geometries."""
    comptime assert width == 1
    return upload_list(ctx, [surface.value[0] for surface in surfaces])


struct GpuRtRenderTarget:
    """Reusable path queues, camera state, and device-resident pixel output.

    The caller owns the `DeviceContext`; keeping both the target and a GPU scene
    alive amortizes all buffer allocation, scene upload, and BVH construction.
    `pixels` remains device-resident after submission so downstream GPU work can
    consume it without a synchronization or host copy.
    """

    var image_width: Int
    var image_height: Int
    var samples_per_pixel: Int
    var pixel_count: Int
    var sample_count: Int
    var arena: GpuWavefrontArena
    var camera: DeviceBuffer[.float32]
    var pixels: DeviceBuffer[.float32]
    var filter: FilterSampler
    var spectral: Optional[GpuSpectralState]
    var denoise_samples: Optional[GpuDenoiseSampleBatch]
    var texture_state: Optional[DeviceBuffer[.float32]]

    def __init__(
        out self,
        mut ctx: DeviceContext,
        settings: RenderSettings,
        camera: Camera,
        path_capacity: Int = 0,
    ) raises:
        settings.validate()
        self.filter = FilterSampler(ctx, settings.filter)
        self.spectral = {}
        self.denoise_samples = {}
        self.texture_state = {}
        self.image_width = settings.image_width
        self.image_height = settings.image_height
        self.samples_per_pixel = settings.samples_per_pixel
        self.pixel_count = self.image_width * self.image_height
        self.sample_count = self.pixel_count * self.samples_per_pixel
        if UInt64(self.sample_count) > UInt64(WAVE_PATH_ID_MASK):
            raise Error(
                "GPU RT compact path IDs support at most 2^31-1 samples"
            )
        var requested_capacity = (
            path_capacity if path_capacity
            > 0 else _GPU_RT_DEFAULT_PATH_CAPACITY
        )
        var arena_capacity = min(requested_capacity, self.sample_count)
        arena_capacity = (
            arena_capacity / self.samples_per_pixel * self.samples_per_pixel
        )
        if arena_capacity == 0:
            arena_capacity = self.samples_per_pixel
        self.arena = GpuWavefrontArena(ctx, arena_capacity)
        self.camera = upload_camera(ctx, camera)
        self.pixels = ctx.enqueue_create_buffer[.float32](self.pixel_count * 3)

    def enable_denoising(mut self, ctx: DeviceContext) raises:
        if not self.denoise_samples:
            self.denoise_samples = GpuDenoiseSampleBatch(ctx, self.sample_count)
            self.arena.denoise_components = (
                self.denoise_samples.value().components.copy()
            )

    def ensure_textures(mut self, ctx: DeviceContext) raises:
        if not self.texture_state:
            self.texture_state = ctx.enqueue_create_buffer[.float32](
                self.arena.capacity * TexturePathLayout.planes
            )

    def texture_view(
        self, base: UInt32, settings: RenderSettings
    ) -> TexturePathView[
        origin_of(self.texture_state.value()).unsafe_mut_cast[True](),
        origin_of(self.camera),
    ]:
        var data = Optional[
            MutPointer[
                Float32,
                origin_of(self.texture_state.value()).unsafe_mut_cast[True](),
            ]
        ]()
        var camera = Optional[ImmPointer[Camera, origin_of(self.camera)]]()
        if not self.texture_state:
            return TexturePathView(data, 0, camera=camera)
        data = self.texture_state.value().unsafe_ptr().unsafe_mut_cast[True]()
        camera = self.camera.unsafe_ptr().unsafe_bitcast[Camera]().as_imm()
        return TexturePathView(
            data,
            self.arena.capacity,
            base,
            camera=camera,
            angular_step=Float32(2)
            / Float32(settings.image_height)
            * differential_sample_spacing(
                UInt32(settings.sample_sequence_length)
            ),
            scale_camera_fov=True,
        )

    def ensure_spectral(mut self, ctx: DeviceContext) raises:
        if not self.spectral:
            var context = ctx.copy()
            self.spectral = Optional(
                GpuSpectralState(context, self.arena.capacity)
            )

    def validate_compatible(self, settings: RenderSettings) raises:
        settings.validate()
        if (
            settings.image_width != self.image_width
            or settings.image_height != self.image_height
            or settings.samples_per_pixel != self.samples_per_pixel
        ):
            raise Error(
                "GPU RT settings must match the persistent render target"
            )


def update_gpu_camera(
    mut ctx: DeviceContext,
    mut target: GpuRtRenderTarget,
    camera: Camera,
) raises:
    """Queue a camera upload while retaining all render allocations."""
    var values = camera.flatten()
    debug_assert["safe", _use_compiler_assume=True](
        len(values) == len(target.camera)
    )
    var host_camera = ctx.enqueue_create_host_buffer[.float32](len(values))
    host_camera.enqueue_copy_from(values)
    host_camera.enqueue_copy_to(target.camera)


def _enqueue_gpu_primary[
    integrator: Integrator,
](
    ctx: DeviceContext,
    mut target: GpuRtRenderTarget,
    sampling: GpuRtSamplingConfig,
    sample_begin: Int = 0,
    chunk_sample_count: Int = -1,
) raises:
    """Reset queues and enqueue primary rays without synchronizing."""
    var active_count = chunk_sample_count
    if active_count < 0:
        active_count = min(target.arena.capacity, target.sample_count)
    debug_assert["safe", _use_compiler_assume=True](
        sample_begin >= 0
        and active_count > 0
        and active_count <= target.arena.capacity
        and sample_begin + active_count <= target.sample_count,
        "GPU RT primary chunk is outside the render sample range",
    )
    target.arena.sample_base = UInt32(sample_begin)
    enqueue_wavefront_begin(ctx, target.arena, active_count)
    enqueue_rt_function[gpu_rt_primary_kernel[integrator]](
        ctx,
        target.camera,
        target.arena.path_a.path_ids,
        target.arena.path_a.fields,
        target.arena.sample_radiance,
        Int32(target.arena.capacity),
        Int32(active_count),
        UInt32(sample_begin),
        Int32(target.image_width),
        Int32(target.image_height),
        Int32(target.samples_per_pixel),
        sampling,
        grid_dim=ceildiv(active_count, GPU_RT_BLOCK_SIZE),
        block_dim=GPU_RT_BLOCK_SIZE,
    )


def _enqueue_gpu_resolve(
    ctx: DeviceContext,
    target: GpuRtRenderTarget,
    sample_begin: Int = 0,
    chunk_sample_count: Int = -1,
    film: FilmResponse = {},
) raises:
    """Enqueue sample reduction into `target.pixels` without synchronizing."""
    var active_count = chunk_sample_count
    if active_count < 0:
        active_count = min(target.arena.capacity, target.sample_count)
    debug_assert["safe", _use_compiler_assume=True](
        sample_begin % target.samples_per_pixel == 0
        and active_count % target.samples_per_pixel == 0,
        "GPU RT chunks must contain complete pixels",
    )
    var pixel_begin = sample_begin / target.samples_per_pixel
    var chunk_pixel_count = active_count / target.samples_per_pixel
    if film.is_identity():
        enqueue_rt_function[gpu_rt_resolve_kernel](
            ctx,
            target.arena.sample_radiance,
            target.pixels,
            Int32(target.arena.capacity),
            Int32(pixel_begin),
            Int32(chunk_pixel_count),
            Int32(target.samples_per_pixel),
            grid_dim=ceildiv(chunk_pixel_count, GPU_RT_BLOCK_SIZE),
            block_dim=GPU_RT_BLOCK_SIZE,
        )
    else:
        enqueue_rt_function[gpu_rt_resolve_film_kernel](
            ctx,
            target.arena.sample_radiance,
            target.pixels,
            Int32(target.arena.capacity),
            Int32(pixel_begin),
            Int32(chunk_pixel_count),
            Int32(target.samples_per_pixel),
            film,
            grid_dim=ceildiv(chunk_pixel_count, GPU_RT_BLOCK_SIZE),
            block_dim=GPU_RT_BLOCK_SIZE,
        )

    if target.denoise_samples:
        enqueue_rt_function[gpu_rt_capture_samples_kernel](
            ctx,
            target.arena.sample_radiance,
            target.denoise_samples.value().colors,
            target.denoise_samples.value().weights,
            Int32(target.arena.capacity),
            Int32(sample_begin),
            Int32(active_count),
            film,
            grid_dim=ceildiv(active_count, 128),
            block_dim=128,
        )


struct _GpuRtReadback:
    var pixels: HostBuffer[.float32]
    var counters: HostBuffer[.uint32]
    var pixel_count: Int

    def __init__(out self, ctx: DeviceContext, pixel_count: Int) raises:
        self.pixel_count = pixel_count
        self.pixels = ctx.enqueue_create_host_buffer[.float32](pixel_count * 3)
        self.counters = ctx.enqueue_create_host_buffer[.uint32](
            WAVE_COUNTER.COUNT
        )

    def download(
        self, ctx: DeviceContext, target: GpuRtRenderTarget
    ) raises -> List[Color]:
        if target.pixel_count != self.pixel_count:
            raise Error("GPU readback requires matching dimensions")
        self.pixels.enqueue_copy_from(target.pixels)
        self.counters.enqueue_copy_from(target.arena.counters)
        ctx.synchronize()
        if self.counters.as_span()[WAVE_COUNTER.STATUS] != WAVE_STATUS.OK:
            raise Error("GPU RT wavefront queue overflow")
        comptime assert size_of[Color]() == 3 * size_of[Float32]()
        comptime assert align_of[Color]() >= align_of[Float32]()
        var pixels = List[Color](unsafe_uninit_length=self.pixel_count)
        var destination = MutSpan(
            unsafe_ptr=pixels.unsafe_ptr().unsafe_bitcast[Float32](),
            length=self.pixel_count * 3,
        )
        destination.copy_from(self.pixels.as_span())
        return pixels^


def download_gpu_pixels(
    ctx: DeviceContext, target: GpuRtRenderTarget
) raises -> List[Color]:
    """Validate queue status and download pixels without uploading them again.
    """
    var readback = _GpuRtReadback(ctx, target.pixel_count)
    return readback.download(ctx, target)
