"""Shared GPU render submission, chunking, and ping-pong queue selection."""

from max.gpu.host import DeviceBuffer, DeviceContext
from bajo.rt.render_types import RenderSettings, SamplingConfig
from bajo.rt.material_types import Integrator
from bajo.rt.film import FilmResponse
from bajo.rt.gpu.sampling import GpuRtSamplingConfig
from bajo.rt.gpu.resources import (
    GpuRtRenderTarget,
    _enqueue_gpu_primary,
    _enqueue_gpu_resolve,
)
from bajo.rt.gpu.wavefront_contract import (
    GpuWavefrontArena,
    GpuWavePathQueue,
    enqueue_wavefront_begin,
    enqueue_wavefront_advance,
)
from bajo.rt.gpu.views import GpuRtTraceQueueView, gpu_rt_trace_queue_view


def gpu_rt_source_queue(
    arena: GpuWavefrontArena, bounce: Int
) -> ref[arena.path_a, arena.path_b] GpuWavePathQueue:
    if bounce % 2 == 0:
        return arena.path_a
    return arena.path_b


def gpu_rt_destination_queue(
    arena: GpuWavefrontArena, bounce: Int
) -> ref[arena.path_a, arena.path_b] GpuWavePathQueue:
    return gpu_rt_source_queue(arena, bounce + 1)


def gpu_rt_bounce_queue_view(
    arena: GpuWavefrontArena, bounce: Int
) -> GpuRtTraceQueueView:
    ref source = gpu_rt_source_queue(arena, bounce)
    ref destination = gpu_rt_destination_queue(arena, bounce)
    return gpu_rt_trace_queue_view(
        arena,
        source.path_ids,
        source.fields,
        destination.path_ids,
        destination.fields,
    )


def enqueue_gpu_chunks[
    Scene: AnyType,
    //,
    chunk_fn: def(
        DeviceContext,
        mut GpuRtRenderTarget,
        Scene,
        RenderSettings,
        GpuRtSamplingConfig,
        FilmResponse,
        Int,
        Int,
    ) raises thin -> None,
    spectral: Bool = False,
](
    ctx: DeviceContext,
    mut target: GpuRtRenderTarget,
    scene: Scene,
    settings: RenderSettings,
    sample_offset: Optional[Pointer[UInt32, ImmUntrackedOrigin]] = {},
) raises:
    """Validate and submit complete-pixel chunks through one transport callback.
    """
    target.validate_compatible(settings)
    target.filter.update(ctx, settings.filter)
    var fixed_sampling = SamplingConfig.from_settings(settings)
    fixed_sampling.filter = target.filter.view()
    var sampling = GpuRtSamplingConfig(fixed_sampling, sample_offset)
    var film = settings.film.copy()
    comptime if spectral:
        film = film.prepared_spectral()
    for sample_begin in range(0, target.sample_count, target.arena.capacity):
        var count = min(
            target.arena.capacity, target.sample_count - sample_begin
        )
        chunk_fn(
            ctx, target, scene, settings, sampling, film, sample_begin, count
        )


def _enqueue_gpu_rgb_chunk[
    Scene: AnyType,
    //,
    integrator: Integrator,
    primary_bounce_fn: def(
        DeviceContext,
        GpuWavefrontArena,
        DeviceBuffer[.float32],
        Scene,
        DeviceBuffer[.uint32],
        DeviceBuffer[.float32],
        DeviceBuffer[.uint32],
        DeviceBuffer[.float32],
        Int,
        Int,
        Int,
        Int,
        GpuRtSamplingConfig,
    ) raises thin -> None,
    bounce_fn: def(
        DeviceContext,
        GpuWavefrontArena,
        Scene,
        DeviceBuffer[.uint32],
        DeviceBuffer[.float32],
        DeviceBuffer[.uint32],
        DeviceBuffer[.float32],
        GpuRtSamplingConfig,
        UInt32,
        Bool,
    ) raises thin -> None,
](
    ctx: DeviceContext,
    mut target: GpuRtRenderTarget,
    scene: Scene,
    settings: RenderSettings,
    sampling: GpuRtSamplingConfig,
    film: FilmResponse,
    sample_begin: Int,
    chunk_sample_count: Int,
) raises:
    comptime if integrator == Integrator.PATH:
        # The register-heavier fused primary traversal loses on PATH.
        # Keep its lean primary queue producer and start tracing at zero.
        _enqueue_gpu_primary[integrator](
            ctx, target, sampling, sample_begin, chunk_sample_count
        )
    else:
        if (
            Integrator.uses_direct_lighting[integrator]
            and settings.max_depth == 0
        ):
            _enqueue_gpu_primary[integrator](
                ctx, target, sampling, sample_begin, chunk_sample_count
            )
        else:
            target.arena.sample_base = UInt32(sample_begin)
            enqueue_wavefront_begin(ctx, target.arena, chunk_sample_count)
            primary_bounce_fn(
                ctx,
                target.arena,
                target.camera,
                scene,
                target.arena.path_a.path_ids,
                target.arena.path_a.fields,
                target.arena.path_b.path_ids,
                target.arena.path_b.fields,
                chunk_sample_count,
                target.image_width,
                target.image_height,
                target.samples_per_pixel,
                sampling,
            )
            enqueue_wavefront_advance(ctx, target.arena)
    comptime if Integrator.is_path_tracing[integrator]:
        var first_bounce = 0 if integrator == .PATH else 1
        if settings.max_depth == 0:
            first_bounce = 0
        for bounce in range(first_bounce, settings.max_depth + 1):
            ref source = gpu_rt_source_queue(target.arena, bounce)
            ref destination = gpu_rt_destination_queue(target.arena, bounce)
            bounce_fn(
                ctx,
                target.arena,
                scene,
                source.path_ids,
                source.fields,
                destination.path_ids,
                destination.fields,
                sampling,
                UInt32(bounce),
                bounce < settings.max_depth,
            )
            enqueue_wavefront_advance(ctx, target.arena)
    _enqueue_gpu_resolve(ctx, target, sample_begin, chunk_sample_count, film)
