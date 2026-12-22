"""Persistent prepared GPU renderer ownership."""

from std.time import perf_counter_ns
from std.memory import bitcast
from std.reflection import reflect
from std.builtin.rebind import rebind
from max.gpu.host import (
    DeviceContext,
    DeviceGraph,
    DeviceGraphBuilder,
    DeviceBuffer,
    HostBuffer,
    DeviceEvent,
)

from bajo.core.camera import Camera
from bajo.core.color import Color
from bajo.bvh.gpu import GpuBvhBuildMethod
from bajo.rt.gpu.config import (
    GpuRtBvhFormat,
    GpuRtSceneKind,
    GPU_RT_BVH_CWBVH8,
    GPU_RT_BVH_TLAS4,
    _gpu_rt_kernel_formats,
    GPU_RT_BVH_WIDE4,
)
from bajo.rt.gpu.render import (
    enqueue_render_gpu,
    _enqueue_render_gpu_rgb,
    _validate_rgb_settings,
)
from bajo.rt.gpu.resources import (
    GpuRtRenderTarget,
    _GpuRtReadback,
    update_gpu_camera,
)
from bajo.rt.gpu.preview import GpuRtPreviewAccumulator, GpuRtPreviewResult
from bajo.rt.gpu.denoise_guides import enqueue_gpu_denoise_guides
from bajo.postprocess.gpu import GpuDenoiseGuides
from bajo.rt.gpu.scene import GpuRtScene, prepare_gpu_scene
from bajo.rt.gpu.views import (
    GpuRtSceneView,
    GpuRtTraceQueueView,
    gpu_rt_trace_queue_view,
)
from bajo.rt.render_types import (
    RenderResult,
    RenderSettings,
    RenderTimings,
    RenderColorMode,
)
from bajo.rt.material_types import Integrator
from bajo.rt.scene_data import SceneData


def _same_captured_fields[T: AnyType](a: T, b: T) -> Bool:
    # Compare initialized fields rather than struct padding. Float constants
    # compare by bits so a changed signed zero also invalidates the capture.
    comptime if T == Float32:
        return bitcast[.uint32](rebind[Float32](a)) == bitcast[.uint32](
            rebind[Float32](b)
        )
    elif T == Float64:
        return bitcast[.uint64](rebind[Float64](a)) == bitcast[.uint64](
            rebind[Float64](b)
        )
    elif conforms_to(T, Equatable):
        return a == b
    else:
        comptime for field in range(reflect[T].field_count()):
            if not _same_captured_fields(
                reflect[T].field_ref[field](a), reflect[T].field_ref[field](b)
            ):
                return False
        return True


def _same_optional_capture[T: Copyable](a: Optional[T], b: Optional[T]) -> Bool:
    if Bool(a) != Bool(b):
        return False
    return not a or _same_captured_fields(a.value(), b.value())


def _same_scene_capture(a: GpuRtSceneView, b: GpuRtSceneView) -> Bool:
    # Optional payloads are read only when present. All other scene fields
    # participate automatically, including buffer addresses and environment.
    if not (
        _same_optional_capture(a.spheres, b.spheres)
        and _same_optional_capture(a.triangles, b.triangles)
        and _same_optional_capture(a.instances, b.instances)
        and _same_optional_capture(a.spectral, b.spectral)
    ):
        return False
    comptime names = reflect[GpuRtSceneView].field_names()
    comptime for field in range(reflect[GpuRtSceneView].field_count()):
        comptime if names[field] != "spheres" and names[
            field
        ] != "triangles" and names[field] != "instances" and names[
            field
        ] != "spectral":
            if not _same_captured_fields(
                reflect[GpuRtSceneView].field_ref[field](a),
                reflect[GpuRtSceneView].field_ref[field](b),
            ):
                return False
    return True


@fieldwise_init
struct _RenderGraphArguments(Copyable):
    var settings: RenderSettings
    var scene: GpuRtSceneView
    var queues: GpuRtTraceQueueView
    var camera: Int
    var pixels: Int
    var integrator: Integrator
    # The configuration is captured in settings; retain only table identity
    # and dimensions here, since this cache key never reads table storage.
    var filter_data: Int
    var filter_nx: Int32
    var filter_ny: Int32

    def matches(self, other: Self) -> Bool:
        return (
            self.integrator == other.integrator
            and self.camera == other.camera
            and self.pixels == other.pixels
            and _same_captured_fields(self.settings, other.settings)
            and _same_scene_capture(self.scene, other.scene)
            and _same_captured_fields(self.queues, other.queues)
            and self.filter_data == other.filter_data
            and self.filter_nx == other.filter_nx
            and self.filter_ny == other.filter_ny
        )


struct GpuRtPreparedRenderer[
    kind: GpuRtSceneKind,
    sphere_format: GpuRtBvhFormat = GPU_RT_BVH_WIDE4,
    triangle_format: GpuRtBvhFormat = GPU_RT_BVH_CWBVH8,
    tlas_format: GpuRtBvhFormat = GPU_RT_BVH_TLAS4,
    blas_format: GpuRtBvhFormat = GPU_RT_BVH_CWBVH8,
    _rgb_only: Bool = False,
]:
    """Own a device context, prepared scene, and reusable render target."""

    var ctx: DeviceContext[]
    var scene: GpuRtScene[
        Self.kind,
        Self.sphere_format,
        Self.triangle_format,
        Self.tlas_format,
        Self.blas_format,
    ]
    var target: GpuRtRenderTarget
    var _sample_offset: DeviceBuffer[.uint32]
    var _sample_staging: HostBuffer[.uint32]
    var _sample_complete: DeviceEvent
    var _sample_pending: Bool
    var _last_offset: UInt32
    var _readback: Optional[_GpuRtReadback]
    var _preview: Optional[GpuRtPreviewAccumulator]
    var _preview_sequence_length: UInt32
    var _guide_sequence_length: UInt32
    var _preview_color_mode: RenderColorMode
    var _render_graph: Optional[DeviceGraph]
    var _graph_arguments: Optional[_RenderGraphArguments]

    def __init__[
        triangle_build_method: GpuBvhBuildMethod = .hploc,
        tlas_build_method: GpuBvhBuildMethod = .hploc,
        blas_build_method: GpuBvhBuildMethod = .hploc,
    ](
        out self,
        settings: RenderSettings,
        camera: Camera,
        data: SceneData,
    ) raises:
        comptime if Self._rgb_only:
            _validate_rgb_settings(settings)
        self._readback = {}
        self._preview = {}
        self._preview_sequence_length = 1
        self._guide_sequence_length = 0
        self._preview_color_mode = .rgb
        self._render_graph = {}
        self._graph_arguments = {}
        self.ctx = {}
        self.scene = prepare_gpu_scene[
            Self.kind,
            Self.sphere_format,
            Self.triangle_format,
            Self.tlas_format,
            Self.blas_format,
            triangle_build_method,
            tlas_build_method,
            blas_build_method,
        ](self.ctx, data)
        self.target = self.scene.make_render_target(self.ctx, settings, camera)
        self._sample_offset = self.ctx.enqueue_create_buffer[.uint32](1)
        self._sample_staging = self.ctx.enqueue_create_host_buffer[.uint32](1)
        self._sample_complete = self.ctx.create_event()
        self._sample_pending = False
        self._last_offset = 0

    def invalidate_graph(mut self):
        """Release the retained graph; the next frame uses direct submission."""
        self._render_graph = {}
        self._graph_arguments = {}

    def enqueue[
        integrator: Integrator
    ](mut self, settings: RenderSettings) raises:
        """Submit a frame without a download; repeated configurations replay a graph.

        Camera uploads and downstream device operations can use the retained
        context/target. The sample offset is uploaded separately; other sampling and film
        values remain part of the graph configuration.
        """
        comptime if Self._rgb_only:
            _validate_rgb_settings(settings)
        self.target.validate_compatible(settings)
        comptime if not Self._rgb_only and Integrator.is_path_tracing[
            integrator
        ]:
            if settings.color_mode == .spectral:
                self.scene.enable_spectral(self.ctx)
                self.target.ensure_spectral(self.ctx)
        if not self._sample_pending or self._last_offset != UInt32(
            settings.sample_offset
        ):
            if self._sample_pending:
                self._sample_complete.synchronize()
            self._sample_staging.as_span()[0] = UInt32(settings.sample_offset)
            self._sample_staging.enqueue_copy_to(self._sample_offset)
            self.ctx.stream().record_event(self._sample_complete)
            self._sample_pending = True
            self._last_offset = UInt32(settings.sample_offset)
        var captured_settings = settings.copy()
        captured_settings.sample_offset = 0
        var offset = (
            self._sample_offset.unsafe_ptr()
            .as_imm()
            .unsafe_origin_cast[ImmUnsafeUntrackedOrigin]()
        )
        self.target.filter.update(self.ctx, settings.filter)
        var queues = gpu_rt_trace_queue_view(
            self.target.arena,
            self.target.arena.path_a.path_ids,
            self.target.arena.path_a.fields,
            self.target.arena.path_b.path_ids,
            self.target.arena.path_b.fields,
        )
        queues.sample_base = (
            0  # The scheduler sets this independently per chunk.
        )
        var filter = self.target.filter.view()
        var arguments = _RenderGraphArguments(
            captured_settings.copy(),
            self.scene.view(),
            queues,
            Int(self.target.camera.unsafe_ptr()),
            Int(self.target.pixels.unsafe_ptr()),
            integrator,
            Int(filter.data.value()) if filter.data else 0,
            filter.nx,
            filter.ny,
        )
        if (
            not self._graph_arguments
            or not self._graph_arguments.value().matches(arguments)
        ):
            # Structural settings and buffer changes still submit directly;
            # changing only the sample offset reuses the recorded sequence.
            self.invalidate_graph()
            comptime if Self._rgb_only:
                _enqueue_render_gpu_rgb[integrator](
                    self.ctx,
                    self.target,
                    self.scene,
                    captured_settings,
                    Optional(offset),
                )
            else:
                enqueue_render_gpu[integrator](
                    self.ctx,
                    self.target,
                    self.scene,
                    captured_settings,
                    Optional(offset),
                )
            self._graph_arguments = arguments^
            return
        if not self._render_graph:
            # Capture the existing scheduler, keeping one implementation of
            # the bounce sequence. The owner retains all referenced buffers.
            var ctx = self.ctx.copy()
            ref target = self.target
            ref scene = self.scene

            def record(
                mut builder: DeviceGraphBuilder,
            ) raises {mut target, imm scene, captured_settings, offset}:
                var recording = builder.recording_context()
                comptime if Self._rgb_only:
                    _enqueue_render_gpu_rgb[integrator](
                        recording,
                        target,
                        scene,
                        captured_settings,
                        Optional(offset),
                    )
                else:
                    enqueue_render_gpu[integrator](
                        recording,
                        target,
                        scene,
                        captured_settings,
                        Optional(offset),
                    )

            self._render_graph = DeviceGraph.create(ctx, record)
        self._render_graph.value().replay()

    def _prepare_frame(
        mut self, settings: RenderSettings, camera: Camera
    ) raises:
        comptime if Self._rgb_only:
            _validate_rgb_settings(settings)
        settings.validate()
        var resized = (
            settings.image_width != self.target.image_width
            or settings.image_height != self.target.image_height
        )
        if (
            settings.image_width != self.target.image_width
            or settings.image_height != self.target.image_height
            or settings.samples_per_pixel != self.target.samples_per_pixel
        ):
            self.invalidate_graph()
            if resized:
                self._readback = {}
                self._preview = {}
            self.target = self.scene.make_render_target(
                self.ctx, settings, camera
            )
        else:
            update_gpu_camera(self.ctx, self.target, camera)

    def render[
        integrator: Integrator,
    ](
        mut self,
        settings: RenderSettings,
        camera: Camera,
    ) raises -> RenderResult:
        """Render while retaining the scene and every compatible allocation."""
        var total_t0 = perf_counter_ns()
        var init_t0 = perf_counter_ns()
        self._prepare_frame(settings, camera)
        if not self._readback:
            self._readback = _GpuRtReadback(self.ctx, self.target.pixel_count)
        var init_ns = Int(perf_counter_ns() - init_t0)

        var render_t0 = perf_counter_ns()
        self.enqueue[integrator](settings)
        var pixels = self._readback.value().download(self.ctx, self.target)
        var render_ns = Int(perf_counter_ns() - render_t0)
        return RenderResult(
            pixels^,
            RenderTimings(
                Int(perf_counter_ns() - total_t0),
                init_ns,
                render_ns,
                settings.image_width * settings.image_height,
                settings.image_width
                * settings.image_height
                * settings.samples_per_pixel,
                settings.max_depth,
            ),
        )

    def preview[
        integrator: Integrator
    ](
        mut self,
        settings: RenderSettings,
        camera: Camera,
        generation: UInt64,
        denoise: Bool = False,
    ) raises -> GpuRtPreviewResult:
        """Render a weighted progressive preview; advance generation on reset.

        Only RGBA is downloaded. Full Float32 output remains available through
        render(); changed image dimensions clear the retained preview accumulation.
        """
        var total_t0 = perf_counter_ns()
        self._prepare_frame(settings, camera)
        if self._preview_color_mode != settings.color_mode:
            self._preview = {}
        self._preview_color_mode = settings.color_mode
        self._preview_sequence_length = UInt32(settings.sample_sequence_length)
        if not self._preview:
            self._preview = GpuRtPreviewAccumulator(
                self.ctx, self.target.pixel_count
            )
        comptime if not Self._rgb_only and Integrator.is_path_tracing[
            integrator
        ]:
            if settings.color_mode == .spectral:
                self.scene.enable_spectral(self.ctx)
                self.target.ensure_spectral(self.ctx)
        # Collect samples even when presentation filtering is off.
        try:
            self.target.enable_denoising(self.ctx)
            self.target.denoise_samples.value().components.enqueue_fill(0)
        except error:
            self._preview.value().statistics_error = String(error)
        # Preview timings measure completed GPU work at stage boundaries.
        # The general asynchronous enqueue API remains unfenced.
        self.ctx.synchronize()
        var init_ns = Int(perf_counter_ns() - total_t0)
        var render_t0 = perf_counter_ns()
        self.enqueue[integrator](settings)
        self.ctx.synchronize()
        var batch_ns = Int(perf_counter_ns() - render_t0)
        var post_t0 = perf_counter_ns()
        self._preview.value().enqueue_add(
            self.ctx, self.target, generation, settings.samples_per_pixel
        )
        var rgba, postprocess_error = self._present_preview(
            camera, generation, denoise
        )
        return GpuRtPreviewResult(
            rgba^,
            RenderTimings(
                Int(perf_counter_ns() - total_t0),
                init_ns,
                batch_ns,
                self.target.pixel_count,
                self.target.sample_count,
                settings.max_depth,
            ),
            self._preview.value().samples,
            self._preview.value().batches,
            postprocess_error,
            preparation_ns=init_ns,
            batch_ns=batch_ns,
            postprocess_ns=Int(perf_counter_ns() - post_t0),
        )

    def _present_preview(
        mut self, camera: Camera, generation: UInt64, denoise: Bool
    ) raises -> Tuple[List[UInt8], String]:
        try:
            self._prepare_denoising(camera, generation, denoise)
            return self._preview.value().present(
                self.ctx, self.target, denoise
            ), String("")
        except error:
            if (
                not denoise
                or String(error) == "GPU RT wavefront queue overflow"
            ):
                raise Error(String(error))
            # Reconstruction never writes the raw sums. Publish those samples
            # even if optional guide allocation or filtering failed.
            var rgba = self._preview.value().present(
                self.ctx, self.target, False
            )
            return rgba^, String("Denoising failed: ") + String(error)

    def _prepare_denoising(
        mut self, camera: Camera, generation: UInt64, enabled: Bool
    ) raises:
        if not enabled:
            return
        ref preview = self._preview.value()
        if (
            not preview.guides
            or preview.guide_generation != generation
            or self._guide_sequence_length != self._preview_sequence_length
        ):
            if not preview.guides:
                preview.guides = GpuDenoiseGuides(
                    self.ctx, self.target.image_width, self.target.image_height
                )
            comptime Formats = _gpu_rt_kernel_formats[
                Self.kind,
                Self.sphere_format,
                Self.triangle_format,
                Self.tlas_format,
                Self.blas_format,
            ]
            enqueue_gpu_denoise_guides[Self.kind, Formats](
                self.ctx,
                self.scene.view(),
                self.target.camera,
                preview.guides.value(),
                self._preview_sequence_length,
            )
            preview.guide_generation = generation
            self._guide_sequence_length = self._preview_sequence_length

    def preview_pixels(mut self, generation: UInt64) raises -> List[Color]:
        guard (
            self._preview and self._preview.value().generation == generation
        ) else:
            raise Error("GPU preview generation is no longer available")
        return self._preview.value().linear_pixels()

    def refresh_preview(
        mut self, camera: Camera, generation: UInt64, denoise: Bool = False
    ) raises -> GpuRtPreviewResult:
        """Re-present retained samples without submitting transport work."""
        guard (
            self._preview and self._preview.value().generation == generation
        ) else:
            raise Error("GPU preview generation is no longer available")
        var t0 = perf_counter_ns()
        var rgba, postprocess_error = self._present_preview(
            camera, generation, denoise
        )
        return GpuRtPreviewResult(
            rgba^,
            RenderTimings(
                Int(perf_counter_ns() - t0), 0, 0, self.target.pixel_count, 0, 0
            ),
            self._preview.value().samples,
            self._preview.value().batches,
            postprocess_error,
            preparation_ns=0,
            batch_ns=0,
            postprocess_ns=Int(perf_counter_ns() - t0),
        )
