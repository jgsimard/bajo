"""Shared GPU render submission, chunking, and ping-pong queue selection."""

from max.gpu.host import DeviceBuffer, DeviceContext
from std.sys.info import CompilationTarget
from bajo.rt.render_types import RenderSettings, SamplingConfig
from bajo.bvh.constants import PrimitiveKind
from bajo.rt.gpu.materials import GpuRtMaterials
from bajo.rt.gpu.views import GpuRtSceneView
from bajo.rt.film import FilmResponse
from bajo.rt.gpu.sampling import GpuRtSamplingConfig
from bajo.rt.gpu.resources import (
    GpuRtRenderTarget,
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


@fieldwise_init
struct _GpuRtSubmissionScene(Copyable):
    """Borrow geometry-independent host inputs during synchronous submission.

    Callbacks finish before submission returns. The caller retains the scene
    and its device allocations while the enqueued GPU work is in flight.
    """

    var view: GpuRtSceneView
    var materials: Pointer[GpuRtMaterials, ImmUnsafeUntrackedOrigin]
    var uniform_sampling_kind: PrimitiveKind


comptime _PrimaryQueueCallback[accelerator: CompilationTarget] = def(
    DeviceContext[accelerator],
    mut GpuRtRenderTarget,
    GpuRtSamplingConfig,
    Int,
    Int,
) raises thin -> None

comptime _PrimaryBounceCallback[accelerator: CompilationTarget] = def(
    DeviceContext[accelerator],
    GpuWavefrontArena,
    DeviceBuffer[.float32],
    _GpuRtSubmissionScene,
    DeviceBuffer[.uint32],
    DeviceBuffer[.float32],
    DeviceBuffer[.uint32],
    DeviceBuffer[.float32],
    Int,
    Int,
    Int,
    Int,
    GpuRtSamplingConfig,
) raises thin -> None

comptime _BounceCallback[accelerator: CompilationTarget] = def(
    DeviceContext[accelerator],
    GpuWavefrontArena,
    _GpuRtSubmissionScene,
    DeviceBuffer[.uint32],
    DeviceBuffer[.float32],
    DeviceBuffer[.uint32],
    DeviceBuffer[.float32],
    GpuRtSamplingConfig,
    UInt32,
    Bool,
) raises thin -> None


@fieldwise_init
struct _GpuRtSubmission[accelerator: CompilationTarget](Copyable):
    var scene: _GpuRtSubmissionScene
    var primary_queue: _PrimaryQueueCallback[Self.accelerator]
    var primary_bounce: _PrimaryBounceCallback[Self.accelerator]
    var bounce: _BounceCallback[Self.accelerator]
    var path_tracing: Bool
    var direct_lighting: Bool
    var lean_primary: Bool


comptime _ChunkCallback[accelerator: CompilationTarget] = def(
    DeviceContext[accelerator],
    mut GpuRtRenderTarget,
    _GpuRtSubmission[accelerator],
    RenderSettings,
    GpuRtSamplingConfig,
    FilmResponse,
    Int,
    Int,
) raises thin -> None


@inline(.never)
def enqueue_gpu_chunks[
    accelerator: CompilationTarget
](
    ctx: DeviceContext[accelerator],
    mut target: GpuRtRenderTarget,
    submission: _GpuRtSubmission[accelerator],
    settings: RenderSettings,
    chunk_callback: _ChunkCallback[accelerator],
    sample_offset: Optional[Pointer[UInt32, ImmUnsafeUntrackedOrigin]] = {},
    spectral: Bool = False,
) raises:
    """Validate and submit complete-pixel chunks through one transport callback.
    """
    target.validate_compatible(settings)
    target.filter.update(ctx, settings.filter)
    if len(submission.scene.materials[].texture_descs) > 1:
        target.ensure_textures(ctx)
    var fixed_sampling = SamplingConfig(settings)
    fixed_sampling.filter = target.filter.view()
    var sampling = GpuRtSamplingConfig(fixed_sampling, sample_offset)
    var film = settings.film.copy()
    if spectral:
        film = film.prepared_spectral()
    for sample_begin in range(0, target.sample_count, target.arena.capacity):
        var count = min(
            target.arena.capacity, target.sample_count - sample_begin
        )
        sampling.fixed.textures = target.texture_view(
            UInt32(sample_begin), settings
        ).unsafe_device_view()
        chunk_callback(
            ctx,
            target,
            submission,
            settings,
            sampling,
            film,
            sample_begin,
            count,
        )


@inline(.never)
def _enqueue_gpu_rgb_chunk[
    accelerator: CompilationTarget
](
    ctx: DeviceContext[accelerator],
    mut target: GpuRtRenderTarget,
    submission: _GpuRtSubmission[accelerator],
    settings: RenderSettings,
    sampling: GpuRtSamplingConfig,
    film: FilmResponse,
    sample_begin: Int,
    chunk_sample_count: Int,
) raises:
    if submission.lean_primary:
        # The register-heavier fused primary traversal loses on PATH.
        # Keep its lean primary queue producer and start tracing at zero.
        submission.primary_queue(
            ctx, target, sampling, sample_begin, chunk_sample_count
        )
    else:
        if submission.direct_lighting and settings.max_depth == 0:
            submission.primary_queue(
                ctx, target, sampling, sample_begin, chunk_sample_count
            )
        else:
            target.arena.sample_base = UInt32(sample_begin)
            enqueue_wavefront_begin(ctx, target.arena, chunk_sample_count)
            submission.primary_bounce(
                ctx,
                target.arena,
                target.camera,
                submission.scene,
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
    if submission.path_tracing:
        var first_bounce = 0 if submission.lean_primary else 1
        if settings.max_depth == 0:
            first_bounce = 0
        for bounce in range(first_bounce, settings.max_depth + 1):
            ref source = gpu_rt_source_queue(target.arena, bounce)
            ref destination = gpu_rt_destination_queue(target.arena, bounce)
            submission.bounce(
                ctx,
                target.arena,
                submission.scene,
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
