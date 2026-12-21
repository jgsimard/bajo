"""Unified prepared and synchronous GPU RT entry points."""

from bajo.gpu.buffers import _mut
from .launch import enqueue_rt_function

from bajo.rt.gpu.spectral_render import spectral_capture_samples_kernel

from std.time import perf_counter_ns
from std.sys.info import CompilationTarget
from std.math import ceildiv

from bajo.rt.gpu.spectral_render import (
    spectral_initialize_kernel,
    spectral_bounce_kernel,
    spectral_resolve_kernel,
)

from max.gpu.host import DeviceBuffer, DeviceContext

from bajo.core.camera import Camera
from bajo.bvh.gpu import GpuBvhBuildMethod
from bajo.rt.gpu.bounce import (
    enqueue_gpu_rt_bounce,
    enqueue_gpu_rt_primary_bounce,
)
from bajo.rt.gpu.common_kernels import GPU_RT_MAX_BLOCKS
from bajo.rt.gpu.config import (
    _gpu_rt_kernel_formats,
    GpuRtBvhFormat,
    GpuRtSceneKind,
    GPU_RT_BVH_CWBVH8,
    GPU_RT_BVH_TLAS4,
    GPU_RT_BVH_WIDE4,
)
from bajo.rt.gpu.resources import (
    GpuRtRenderTarget,
    download_gpu_pixels,
    _enqueue_gpu_primary,
)
from bajo.rt.gpu.scene import GpuRtScene, prepare_gpu_scene
from bajo.rt.gpu.wavefront_contract import (
    GpuWavefrontArena,
    enqueue_wavefront_advance,
)
from bajo.core.color import Color
from bajo.rt.render_types import RenderResult, RenderSettings, RenderTimings
from bajo.rt.gpu.sampling import GpuRtSamplingConfig
from bajo.rt.gpu.scheduler import (
    _enqueue_gpu_rgb_chunk,
    _GpuRtSubmissionScene,
    _GpuRtSubmission,
    _PrimaryQueueCallback,
    _PrimaryBounceCallback,
    _BounceCallback,
    enqueue_gpu_chunks,
    gpu_rt_bounce_queue_view,
)
from bajo.rt.material_types import Integrator
from bajo.rt.film import FilmResponse
from bajo.rt.scene_data import SceneData
from bajo.rt.gpu.dispatch import gpu_rt_scene_kind


def _validate_rgb_settings(settings: RenderSettings) raises:
    if settings.color_mode != .rgb:
        raise Error("RGB-only GPU rendering requires RGB color mode")


def _enqueue_primary_queue_callback[
    integrator: Integrator, accelerator: CompilationTarget
](
    ctx: DeviceContext[accelerator],
    mut target: GpuRtRenderTarget,
    sampling: GpuRtSamplingConfig,
    sample_begin: Int,
    count: Int,
) raises:
    _enqueue_gpu_primary[integrator](ctx, target, sampling, sample_begin, count)


def _enqueue_scene_bounce[
    integrator: Integrator,
    kind: GpuRtSceneKind,
    sphere_format: GpuRtBvhFormat,
    triangle_format: GpuRtBvhFormat,
    tlas_format: GpuRtBvhFormat,
    blas_format: GpuRtBvhFormat,
    MAX_BLOCKS: Int,
    SHADOW_MAX_BLOCKS: Int,
    accelerator: CompilationTarget,
](
    ctx: DeviceContext[accelerator],
    arena: GpuWavefrontArena,
    world: _GpuRtSubmissionScene,
    src_path_ids: DeviceBuffer[.uint32],
    src_path_fields: DeviceBuffer[.float32],
    dst_path_ids: DeviceBuffer[.uint32],
    dst_path_fields: DeviceBuffer[.float32],
    sampling: GpuRtSamplingConfig,
    bounce: UInt32,
    allow_scattering: Bool,
) raises:
    comptime Formats = _gpu_rt_kernel_formats[
        kind, sphere_format, triangle_format, tlas_format, blas_format
    ]
    enqueue_gpu_rt_bounce[
        integrator,
        kind,
        Formats,
        MAX_BLOCKS,
        SHADOW_MAX_BLOCKS,
    ](
        ctx,
        arena,
        world.view,
        world.materials[],
        world.uniform_sampling_kind,
        src_path_ids,
        src_path_fields,
        dst_path_ids,
        dst_path_fields,
        sampling,
        bounce,
        allow_scattering,
    )


def _enqueue_scene_primary_bounce[
    integrator: Integrator,
    kind: GpuRtSceneKind,
    sphere_format: GpuRtBvhFormat,
    triangle_format: GpuRtBvhFormat,
    tlas_format: GpuRtBvhFormat,
    blas_format: GpuRtBvhFormat,
    MAX_BLOCKS: Int,
    SHADOW_MAX_BLOCKS: Int,
    accelerator: CompilationTarget,
](
    ctx: DeviceContext[accelerator],
    arena: GpuWavefrontArena,
    camera: DeviceBuffer[.float32],
    world: _GpuRtSubmissionScene,
    src_path_ids: DeviceBuffer[.uint32],
    src_path_fields: DeviceBuffer[.float32],
    dst_path_ids: DeviceBuffer[.uint32],
    dst_path_fields: DeviceBuffer[.float32],
    active_count: Int,
    image_width: Int,
    image_height: Int,
    samples_per_pixel: Int,
    sampling: GpuRtSamplingConfig,
) raises:
    comptime Formats = _gpu_rt_kernel_formats[
        kind, sphere_format, triangle_format, tlas_format, blas_format
    ]
    enqueue_gpu_rt_primary_bounce[
        integrator,
        kind,
        Formats,
        MAX_BLOCKS,
        SHADOW_MAX_BLOCKS,
    ](
        ctx,
        arena,
        world.view,
        world.materials[],
        world.uniform_sampling_kind,
        camera,
        src_path_ids,
        src_path_fields,
        dst_path_ids,
        dst_path_fields,
        active_count,
        image_width,
        image_height,
        samples_per_pixel,
        sampling,
    )


def _enqueue_scene_spectral_chunk[
    integrator: Integrator,
    kind: GpuRtSceneKind,
    sphere_format: GpuRtBvhFormat,
    triangle_format: GpuRtBvhFormat,
    tlas_format: GpuRtBvhFormat,
    blas_format: GpuRtBvhFormat,
    accelerator: CompilationTarget,
](
    ctx: DeviceContext[accelerator],
    mut target: GpuRtRenderTarget,
    submission: _GpuRtSubmission[accelerator],
    settings: RenderSettings,
    sampling: GpuRtSamplingConfig,
    film: FilmResponse,
    sample_begin: Int,
    count: Int,
) raises:
    comptime Formats = _gpu_rt_kernel_formats[
        kind, sphere_format, triangle_format, tlas_format, blas_format
    ]
    _enqueue_gpu_primary[integrator](ctx, target, sampling, sample_begin, count)
    var state = target.spectral.value().view(UInt32(sample_begin))
    enqueue_rt_function[spectral_initialize_kernel](
        ctx,
        state,
        sampling,
        Int32(count),
        grid_dim=ceildiv(count, 128),
        block_dim=128,
    )
    for bounce in range(settings.max_depth + 1):
        var queues = gpu_rt_bounce_queue_view(target.arena, bounce)
        enqueue_rt_function[
            spectral_bounce_kernel[
                integrator,
                kind,
                Formats,
            ]
        ](
            ctx,
            submission.scene.view,
            queues,
            state,
            sampling,
            UInt32(bounce),
            UInt32(settings.max_depth),
            grid_dim=min(ceildiv(count, 128), 2048),
            block_dim=128,
        )
        enqueue_wavefront_advance(ctx, target.arena)
    enqueue_rt_function[spectral_resolve_kernel](
        ctx,
        state,
        target.arena.sample_radiance.unsafe_ptr()
        .unsafe_mut_cast[False]()
        .unsafe_origin_cast[ImmUnsafeUntrackedOrigin](),
        _mut(target.pixels),
        Int32(settings.samples_per_pixel),
        Int32(count),
        film,
        grid_dim=ceildiv(count // settings.samples_per_pixel, 128),
        block_dim=128,
    )
    if target.denoise_samples:
        enqueue_rt_function[spectral_capture_samples_kernel](
            ctx,
            state,
            target.arena.sample_radiance.unsafe_ptr()
            .unsafe_mut_cast[False]()
            .unsafe_origin_cast[ImmUnsafeUntrackedOrigin](),
            target.denoise_samples.value().colors,
            target.denoise_samples.value().weights,
            Int32(count),
            film,
            grid_dim=ceildiv(count, 128),
            block_dim=128,
        )


def _unused_primary_queue[
    accelerator: CompilationTarget
](
    _ctx: DeviceContext[accelerator],
    mut _target: GpuRtRenderTarget,
    _sampling: GpuRtSamplingConfig,
    _sample_begin: Int,
    _count: Int,
) raises:
    raise Error("GPU scheduler selected an unused primary queue stage")


def _unused_primary_bounce[
    accelerator: CompilationTarget
](
    _ctx: DeviceContext[accelerator],
    _arena: GpuWavefrontArena,
    _camera: DeviceBuffer[.float32],
    _world: _GpuRtSubmissionScene,
    _src_ids: DeviceBuffer[.uint32],
    _src_fields: DeviceBuffer[.float32],
    _dst_ids: DeviceBuffer[.uint32],
    _dst_fields: DeviceBuffer[.float32],
    _count: Int,
    _width: Int,
    _height: Int,
    _spp: Int,
    _sampling: GpuRtSamplingConfig,
) raises:
    raise Error("GPU scheduler selected an unused fused primary stage")


def _unused_bounce[
    accelerator: CompilationTarget
](
    _ctx: DeviceContext[accelerator],
    _arena: GpuWavefrontArena,
    _world: _GpuRtSubmissionScene,
    _src_ids: DeviceBuffer[.uint32],
    _src_fields: DeviceBuffer[.float32],
    _dst_ids: DeviceBuffer[.uint32],
    _dst_fields: DeviceBuffer[.float32],
    _sampling: GpuRtSamplingConfig,
    _bounce: UInt32,
    _scatter: Bool,
) raises:
    raise Error("GPU scheduler selected an unused secondary stage")


def _gpu_rt_submission[
    integrator: Integrator,
    kind: GpuRtSceneKind,
    sphere_format: GpuRtBvhFormat,
    triangle_format: GpuRtBvhFormat,
    tlas_format: GpuRtBvhFormat,
    blas_format: GpuRtBvhFormat,
    MAX_BLOCKS: Int,
    SHADOW_MAX_BLOCKS: Int,
    accelerator: CompilationTarget,
](
    world: GpuRtScene[
        kind, sphere_format, triangle_format, tlas_format, blas_format
    ],
) -> _GpuRtSubmission[accelerator]:
    var primary_queue: _PrimaryQueueCallback[
        accelerator
    ] = _unused_primary_queue[accelerator]
    comptime if integrator == .path or Integrator.uses_direct_lighting[
        integrator
    ]:
        primary_queue = _enqueue_primary_queue_callback[integrator, accelerator]
    var primary_bounce: _PrimaryBounceCallback[
        accelerator
    ] = _unused_primary_bounce[accelerator]
    comptime if integrator != .path:
        primary_bounce = _enqueue_scene_primary_bounce[
            integrator,
            kind,
            sphere_format,
            triangle_format,
            tlas_format,
            blas_format,
            MAX_BLOCKS,
            SHADOW_MAX_BLOCKS,
            accelerator=accelerator,
        ]
    var bounce: _BounceCallback[accelerator] = _unused_bounce[accelerator]
    comptime if Integrator.is_path_tracing[integrator]:
        bounce = _enqueue_scene_bounce[
            integrator,
            kind,
            sphere_format,
            triangle_format,
            tlas_format,
            blas_format,
            MAX_BLOCKS,
            SHADOW_MAX_BLOCKS,
            accelerator=accelerator,
        ]
    return _GpuRtSubmission[accelerator](
        _GpuRtSubmissionScene(
            world.view(),
            Pointer(to=world.materials).unsafe_origin_cast[
                ImmUnsafeUntrackedOrigin
            ](),
            world.lights.uniform_sampling_kind,
        ),
        primary_queue,
        primary_bounce,
        bounce,
        Integrator.is_path_tracing[integrator],
        Integrator.uses_direct_lighting[integrator],
        integrator == .path,
    )


def enqueue_render_gpu[
    integrator: Integrator = .path,
    kind: GpuRtSceneKind = .all,
    sphere_format: GpuRtBvhFormat = GPU_RT_BVH_WIDE4,
    triangle_format: GpuRtBvhFormat = GPU_RT_BVH_CWBVH8,
    tlas_format: GpuRtBvhFormat = GPU_RT_BVH_TLAS4,
    blas_format: GpuRtBvhFormat = GPU_RT_BVH_CWBVH8,
    MAX_BLOCKS: Int = GPU_RT_MAX_BLOCKS,
    SHADOW_MAX_BLOCKS: Int = MAX_BLOCKS,
](
    ctx: DeviceContext,
    mut target: GpuRtRenderTarget,
    world: GpuRtScene[
        kind, sphere_format, triangle_format, tlas_format, blas_format
    ],
    settings: RenderSettings,
    sample_offset: Optional[Pointer[UInt32, ImmUnsafeUntrackedOrigin]] = {},
) raises:
    """Submit any prepared scene through one compile-time-specialized path."""
    comptime if Integrator.is_path_tracing[integrator]:
        if settings.color_mode == .spectral:
            target.validate_compatible(settings)
            if not world.view().spectral:
                raise Error(
                    "spectral GPU rendering requires scene.enable_spectral(ctx)"
                )
            target.ensure_spectral(ctx)
            var submission = _gpu_rt_submission[
                integrator,
                kind,
                sphere_format,
                triangle_format,
                tlas_format,
                blas_format,
                MAX_BLOCKS,
                SHADOW_MAX_BLOCKS,
                accelerator=ctx.target,
            ](world)
            enqueue_gpu_chunks(
                ctx,
                target,
                submission,
                settings,
                _enqueue_scene_spectral_chunk[
                    integrator,
                    kind,
                    sphere_format,
                    triangle_format,
                    tlas_format,
                    blas_format,
                    accelerator=ctx.target,
                ],
                sample_offset,
                spectral=True,
            )
            return
    _enqueue_render_gpu_rgb[
        integrator,
        kind,
        sphere_format,
        triangle_format,
        tlas_format,
        blas_format,
        MAX_BLOCKS,
        SHADOW_MAX_BLOCKS,
    ](ctx, target, world, settings, sample_offset)


def _enqueue_render_gpu_rgb[
    integrator: Integrator = .path,
    kind: GpuRtSceneKind = .all,
    sphere_format: GpuRtBvhFormat = GPU_RT_BVH_WIDE4,
    triangle_format: GpuRtBvhFormat = GPU_RT_BVH_CWBVH8,
    tlas_format: GpuRtBvhFormat = GPU_RT_BVH_TLAS4,
    blas_format: GpuRtBvhFormat = GPU_RT_BVH_CWBVH8,
    MAX_BLOCKS: Int = GPU_RT_MAX_BLOCKS,
    SHADOW_MAX_BLOCKS: Int = MAX_BLOCKS,
](
    ctx: DeviceContext,
    mut target: GpuRtRenderTarget,
    world: GpuRtScene[
        kind, sphere_format, triangle_format, tlas_format, blas_format
    ],
    settings: RenderSettings,
    sample_offset: Optional[Pointer[UInt32, ImmUnsafeUntrackedOrigin]] = {},
) raises:
    """Shared RGB scheduler; mode-aware entry points also use this path."""
    var submission = _gpu_rt_submission[
        integrator,
        kind,
        sphere_format,
        triangle_format,
        tlas_format,
        blas_format,
        MAX_BLOCKS,
        SHADOW_MAX_BLOCKS,
        accelerator=ctx.target,
    ](world)
    enqueue_gpu_chunks(
        ctx,
        target,
        submission,
        settings,
        _enqueue_gpu_rgb_chunk[ctx.target],
        sample_offset,
    )


def render_gpu_configured[
    kind: GpuRtSceneKind,
    integrator: Integrator = .path,
    sphere_format: GpuRtBvhFormat = GPU_RT_BVH_WIDE4,
    triangle_format: GpuRtBvhFormat = GPU_RT_BVH_CWBVH8,
    tlas_format: GpuRtBvhFormat = GPU_RT_BVH_TLAS4,
    blas_format: GpuRtBvhFormat = GPU_RT_BVH_CWBVH8,
    triangle_build_method: GpuBvhBuildMethod = .hploc,
    tlas_build_method: GpuBvhBuildMethod = .hploc,
    blas_build_method: GpuBvhBuildMethod = .hploc,
    _rgb_only: Bool = False,
](
    settings: RenderSettings,
    camera: Camera,
    world: SceneData,
) raises -> RenderResult:
    """Render one explicitly selected scene shape, format, and builder set."""
    comptime if _rgb_only:
        _validate_rgb_settings(settings)
    var total_t0 = perf_counter_ns()
    var pixel_count = settings.image_width * settings.image_height
    var sample_count = pixel_count * settings.samples_per_pixel
    var pixels: List[Color]
    var init_ns: Int
    var render_ns: Int

    with DeviceContext() as ctx:
        var init_t0 = perf_counter_ns()
        var gpu_world = prepare_gpu_scene[
            kind,
            sphere_format,
            triangle_format,
            tlas_format,
            blas_format,
            triangle_build_method,
            tlas_build_method,
            blas_build_method,
        ](ctx, world)
        comptime if not _rgb_only and Integrator.is_path_tracing[integrator]:
            if settings.color_mode == .spectral:
                gpu_world.enable_spectral(ctx)
        var target = gpu_world.make_render_target(ctx, settings, camera)
        init_ns = Int(perf_counter_ns() - init_t0)

        var render_t0 = perf_counter_ns()
        comptime if _rgb_only:
            _enqueue_render_gpu_rgb[integrator](
                ctx, target, gpu_world, settings
            )
        else:
            enqueue_render_gpu[integrator](ctx, target, gpu_world, settings)
        pixels = download_gpu_pixels(ctx, target)
        render_ns = Int(perf_counter_ns() - render_t0)

    return RenderResult(
        pixels^,
        RenderTimings(
            Int(perf_counter_ns() - total_t0),
            init_ns,
            render_ns,
            pixel_count,
            sample_count,
            settings.max_depth,
        ),
    )


def render_gpu[
    integrator: Integrator = .path,
    _rgb_only: Bool = False,
](
    settings: RenderSettings,
    camera: Camera,
    world: SceneData,
) raises -> RenderResult:
    """Select geometry with WIDE4 spheres, CWBVH8 triangles/BLASes and TLAS4."""
    comptime if _rgb_only:
        _validate_rgb_settings(settings)
    match gpu_rt_scene_kind(world):
        case .spheres:
            return render_gpu_configured[
                .spheres, integrator, _rgb_only=_rgb_only
            ](settings, camera, world)
        case .triangles:
            return render_gpu_configured[
                .triangles, integrator, _rgb_only=_rgb_only
            ](settings, camera, world)
        case .spheres_triangles:
            return render_gpu_configured[
                .spheres_triangles, integrator, _rgb_only=_rgb_only
            ](settings, camera, world)
        case .instances:
            return render_gpu_configured[
                .instances, integrator, _rgb_only=_rgb_only
            ](settings, camera, world)
        case .spheres_instances:
            return render_gpu_configured[
                .spheres_instances, integrator, _rgb_only=_rgb_only
            ](settings, camera, world)
        case .triangles_instances:
            return render_gpu_configured[
                .triangles_instances, integrator, _rgb_only=_rgb_only
            ](settings, camera, world)
        case .all:
            return render_gpu_configured[.all, integrator, _rgb_only=_rgb_only](
                settings, camera, world
            )
