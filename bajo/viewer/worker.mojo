"""A native render worker keeps scene ownership and GPU contexts off the UI thread.

One POSIX thread serializes preparation and rendering. Release/acquire atomics
publish immutable requests and completed frames; raylib is never called here.
"""

from std.atomic import Atomic, Ordering
from std.time import perf_counter_ns
from std.ffi import external_call, c_int
from std.memory import Pointer
from std.memory.alloc import Allocation, Layout, alloc, dealloc
from std.sys import has_accelerator
from bajo.core.camera import Camera
from bajo.rt.material_types import Integrator
from bajo.core.color import Color
from bajo.rt.render_types import RenderSettings, RenderResult
from bajo.rt.image_output import write_image_from_colors
from bajo.rt.cpu.wavefront import (
    render_wavefront_configured,
    CpuWavefrontWorkspace,
)
from bajo.bvh.cpu import CpuTraversalMode
from bajo.rt.cpu.scene import CpuScene
from bajo.rt.gpu.auto_renderer import GpuRtAutoRenderer
from bajo.rt.preview_types import PreviewResult
from bajo.viewer.core import ViewerScene
from .debug import DebugBox, cpu_bvh_boxes
from .preview import CpuPreviewAccumulator
from bajo.rt.render_types import RenderTimings
from .notification import create_notification, notify, wait_notification


def _render_backend[
    integrator: Integrator
](
    mut renderer: GpuRtAutoRenderer[],
    settings: RenderSettings,
    camera: Camera,
    preview: Bool,
    generation: UInt64,
    mut output: Optional[PreviewResult],
    denoise: Bool = False,
    refresh: Bool = False,
    preparation_ns: Int = 0,
) raises -> RenderResult:
    if preview:
        if refresh:
            output = renderer.refresh_preview(camera, generation, denoise)
        else:
            output = renderer.preview[integrator](
                settings, camera, generation, denoise
            )
        output.value().preparation_ns += preparation_ns
        return RenderResult(List[Color](), output.value().timings)
    return renderer.render[integrator](settings, camera)


struct GpuBackend:
    var preview_result: Optional[PreviewResult]
    var renderer: Optional[GpuRtAutoRenderer[]]

    def __init__(out self):
        self.preview_result = {}
        self.renderer = {}

    def render[
        integrator: Integrator
    ](
        mut self,
        scene: ViewerScene[],
        settings: RenderSettings,
        camera: Camera,
        preview: Bool = False,
        generation: UInt64 = 0,
        denoise: Bool = False,
        refresh: Bool = False,
    ) raises -> RenderResult:
        self.preview_result = {}
        var preparation_t0 = perf_counter_ns()
        if not self.renderer:
            self.renderer = GpuRtAutoRenderer(
                settings, camera, scene.scene_data()
            )
        return _render_backend[integrator](
            self.renderer.value(),
            settings,
            camera,
            preview,
            generation,
            self.preview_result,
            denoise,
            refresh,
            Int(perf_counter_ns() - preparation_t0),
        )


struct CompletedFrame:
    var rgba: List[UInt8]
    var preview_samples: Int
    var preview_batches: Int
    var pixels: List[Color]
    var generation: UInt64
    var presentation_revision: UInt64
    var samples: Int
    var width: Int
    var height: Int
    var render_ms: Float64
    var preparation_ns: Int
    var batch_ns: Int
    var postprocess_ns: Int
    var work_ns: Int

    def __init__(
        out self,
        var result: RenderResult,
        generation: UInt64,
        settings: RenderSettings,
    ):
        self.rgba = {}
        self.preview_samples = 0
        self.preview_batches = 0
        self.render_ms = Float64(result.timings.render_ns) / 1_000_000
        self.preparation_ns = result.timings.init_ns
        self.batch_ns = result.timings.render_ns
        self.postprocess_ns = 0
        self.work_ns = result.timings.total_ns
        self.pixels = result.pixels^
        result.pixels = List[Color]()
        self.generation = generation
        self.presentation_revision = 0
        self.samples = settings.samples_per_pixel
        self.width = settings.image_width
        self.height = settings.image_height

    @staticmethod
    def from_preview(
        var result: PreviewResult,
        generation: UInt64,
        settings: RenderSettings,
    ) -> Self:
        var frame = Self(
            RenderResult(List[Color](), result.timings), generation, settings
        )
        frame.rgba = result.rgba^
        result.rgba = List[UInt8]()
        frame.preview_samples = result.samples
        frame.preview_batches = result.batches
        frame.preparation_ns = result.preparation_ns
        frame.batch_ns = result.batch_ns
        frame.postprocess_ns = result.postprocess_ns
        return frame^


def _render_cpu[
    traversal: CpuTraversalMode, integrator: Integrator
](
    settings: RenderSettings,
    camera: Camera,
    world: CpuScene[16, 16],
    mut workspace: CpuWavefrontWorkspace[16, integrator],
) raises -> RenderResult:
    var preview_settings = settings.copy()
    preview_settings.collect_denoise = integrator != Integrator.normals
    return render_wavefront_configured[
        traversal,
        integrator,
        16,
        1024,
        True,
        .task_partitions,
        16,
        16,
        16,
        8,
        4,
    ](preview_settings, camera, world, workspace)


struct _WorkerState[gpu_enabled: Bool]:
    var cpu_path: CpuWavefrontWorkspace[16, .path]
    var cpu_nee: CpuWavefrontWorkspace[16, .nee]
    var cpu_mis: CpuWavefrontWorkspace[16, .mis]
    var cpu_normals: CpuWavefrontWorkspace[16, .normals]
    var cpu_ao: CpuWavefrontWorkspace[16, .ao]
    var scene: ViewerScene[]
    var gpu: GpuBackend
    var camera: Camera
    var settings: RenderSettings
    var integrator: Int
    var backend: Int
    var generation: UInt64
    var status: UInt32
    var stop: UInt32
    var notification: c_int
    var result: Optional[CompletedFrame]
    var error: String
    var export_path: String
    var exported_path: String
    var build_method: Int
    var traversal: Int
    var debug_requested: Bool
    var trace_requested: Bool
    var boxes: List[DebugBox]
    var cpu_preview: Optional[CpuPreviewAccumulator]
    var preview_requested: Bool
    var refresh_requested: Bool
    var denoise_enabled: Bool
    var presentation_revision: UInt64
    var operation_preparation_ns: Int
    var operation_ns: Int

    def __init__(
        out self, var scene: ViewerScene[], build_method: Int, traversal: Int
    ):
        self.cpu_path = {}
        self.cpu_nee = {}
        self.cpu_mis = {}
        self.cpu_normals = {}
        self.cpu_ao = {}
        self.build_method = build_method
        self.traversal = traversal
        self.camera = scene.state.camera
        self.settings = scene.state.settings.copy()
        self.scene = scene^
        self.gpu = {}
        self.integrator = 0
        self.backend = 0
        self.generation = 0
        self.status = 0
        self.stop = 0
        self.notification = -1
        self.result = {}
        self.error = ""
        self.export_path = ""
        self.exported_path = ""
        self.debug_requested = False
        self.trace_requested = True
        self.boxes = {}
        self.cpu_preview = {}
        self.preview_requested = False
        self.refresh_requested = False
        self.denoise_enabled = False
        self.presentation_revision = 0
        self.operation_preparation_ns = 0
        self.operation_ns = 0

    def take_boxes(mut self) -> List[DebugBox]:
        var boxes = self.boxes^
        self.boxes = {}
        return boxes^

    def render_integrator[
        integrator: Integrator
    ](mut self) raises -> RenderResult:
        if self.backend == 1:
            comptime if not Self.gpu_enabled:
                raise Error("GPU tracing is disabled for this CPU-only worker")
            elif has_accelerator():
                return self.gpu.render[integrator](
                    self.scene,
                    self.settings,
                    self.camera,
                    True,
                    self.generation,
                    self.denoise_enabled and self.integrator != 3,
                    self.refresh_requested,
                )
            else:
                raise Error(
                    "GPU tracing is unavailable in this build; launch"
                    " viewer_gpu"
                )
        self.prepare_cpu()
        if self.traversal == 1:
            return self.render_cpu[.fixed_packet, integrator]()
        if self.traversal == 2:
            return self.render_cpu[.adaptive, integrator]()
        return self.render_cpu[.auto_coherent, integrator]()

    def render_cpu[
        traversal: CpuTraversalMode, integrator: Integrator
    ](mut self) raises -> RenderResult:
        comptime if integrator == .path:
            return _render_cpu[traversal, .path](
                self.settings,
                self.camera,
                self.scene.cpu_scene(),
                self.cpu_path,
            )
        elif integrator == .nee:
            return _render_cpu[traversal, .nee](
                self.settings, self.camera, self.scene.cpu_scene(), self.cpu_nee
            )
        elif integrator == .mis:
            return _render_cpu[traversal, .mis](
                self.settings, self.camera, self.scene.cpu_scene(), self.cpu_mis
            )
        elif integrator == .normals:
            return _render_cpu[traversal, .normals](
                self.settings,
                self.camera,
                self.scene.cpu_scene(),
                self.cpu_normals,
            )
        else:
            return _render_cpu[traversal, .ao](
                self.settings, self.camera, self.scene.cpu_scene(), self.cpu_ao
            )

    def prepare_cpu(mut self) raises:
        var already_prepared = self.scene.has_cpu_scene()
        var t0 = perf_counter_ns()
        match self.build_method:
            case 1:
                self.scene.prepare_cpu[.lbvh]()
            case 2:
                self.scene.prepare_cpu[.hploc]()
            case 3:
                self.scene.prepare_cpu[.median]()
            case _:
                self.scene.prepare_cpu()

        if not already_prepared:
            self.operation_preparation_ns += Int(perf_counter_ns() - t0)

    def render(mut self) raises:
        var t0 = perf_counter_ns()
        self.operation_preparation_ns = 0
        self.operation_ns = 0
        try:
            self._render()
        except error:
            self.operation_ns = Int(perf_counter_ns() - t0)
            raise error
        self.operation_ns = Int(perf_counter_ns() - t0)
        if case .some(ref result) = self.result:
            result.preparation_ns += self.operation_preparation_ns
            result.work_ns = self.operation_ns

    def _render(mut self) raises:
        if self.export_path:
            var pixels: List[Color]
            if self.backend == 0:
                guard (
                    self.cpu_preview
                    and self.cpu_preview.value().generation == self.generation
                ) else:
                    raise Error("CPU preview generation is no longer available")
                pixels = self.cpu_preview.value().linear_pixels()
            else:
                comptime if not Self.gpu_enabled:
                    raise Error(
                        "GPU tracing is disabled for this CPU-only worker"
                    )
                else:
                    if not self.gpu.renderer:
                        raise Error("GPU preview is not available")
                    pixels = self.gpu.renderer.value().preview_pixels(
                        self.generation
                    )
            write_image_from_colors(
                self.export_path,
                self.settings.image_width,
                self.settings.image_height,
                pixels,
            )
            self.exported_path = self.export_path.copy()
            return
        if self.debug_requested:
            self.prepare_cpu()
            self.boxes = cpu_bvh_boxes(self.scene.cpu_scene())
        if not self.trace_requested:
            return
        if self.refresh_requested and self.backend == 0:
            guard (
                self.cpu_preview
                and self.cpu_preview.value().generation == self.generation
            ) else:
                raise Error("CPU preview generation is no longer available")
            self._publish_cpu_preview(
                RenderTimings(
                    0,
                    0,
                    0,
                    self.settings.image_width * self.settings.image_height,
                    0,
                    self.settings.max_depth,
                )
            )
            return
        var result: RenderResult
        match self.integrator:
            case 0:
                result = self.render_integrator[.path]()
            case 1:
                result = self.render_integrator[.nee]()
            case 2:
                result = self.render_integrator[.mis]()
            case 3:
                result = self.render_integrator[.normals]()
            case 4:
                result = self.render_integrator[.ao]()
            case _:
                raise Error("unknown integrator")
        if self.backend == 1 and self.gpu.preview_result:
            ref preview = self.gpu.preview_result.value()
            self.error = preview.postprocess_error.copy()
            self.result = CompletedFrame.from_preview(
                self.gpu.preview_result.take(), self.generation, self.settings
            )
        elif self.preview_requested:
            if (
                not self.cpu_preview
                or self.cpu_preview.value().width != self.settings.image_width
                or self.cpu_preview.value().height != self.settings.image_height
            ):
                self.cpu_preview = CpuPreviewAccumulator(
                    self.settings.image_width, self.settings.image_height
                )
            var post_t0 = perf_counter_ns()
            self.cpu_preview.value().add(
                result.pixels,
                self.generation,
                self.settings.samples_per_pixel,
                result.denoise_samples,
            )
            self._publish_cpu_preview(result.timings)
            self.result.value().postprocess_ns = Int(
                perf_counter_ns() - post_t0
            )
        else:
            self.result = CompletedFrame(
                result^, self.generation, self.settings
            )
        if case .some(ref completed) = self.result:
            completed.presentation_revision = self.presentation_revision
            if self.refresh_requested:
                completed.samples = 0

    def _publish_cpu_preview(mut self, timings: RenderTimings) raises:
        var post_t0 = perf_counter_ns()
        ref preview = self.cpu_preview.value()
        var rgba: List[UInt8]
        try:
            rgba = preview.present(
                self.scene.cpu_scene(),
                self.camera,
                self.denoise_enabled and self.integrator != 3,
                UInt32(self.settings.sample_sequence_length),
            )
        except error:
            if not self.denoise_enabled:
                raise Error(String(error))
            rgba = preview.present(self.scene.cpu_scene(), self.camera, False)
            self.error = "Denoising failed: " + String(error)
        self.result = CompletedFrame.from_preview(
            PreviewResult(
                rgba^,
                timings.copy(),
                preview.samples,
                preview.batches,
                postprocess_ns=Int(perf_counter_ns() - post_t0),
            ),
            self.generation,
            self.settings,
        )
        self.result.value().presentation_revision = self.presentation_revision
        if self.refresh_requested:
            self.result.value().samples = 0


def _run_render_thread[gpu_enabled: Bool](address: UInt) -> UInt:
    var state = Pointer[_WorkerState[gpu_enabled], MutUnsafeUntrackedOrigin](
        unsafe_from_address=Int(address)
    )
    while not Atomic.load[ordering=Ordering.acquire](Pointer(to=state[].stop)):
        if (
            Atomic.load[ordering=Ordering.acquire](Pointer(to=state[].status))
            == 1
        ):
            try:
                state[].render()
            except error:
                state[].error = String(error)
            Atomic.store[ordering=Ordering.release](
                Pointer(to=state[].status), UInt32(2)
            )
        else:
            wait_notification(state[].notification)
    return 0


# C ABI is sufficient for pthread_create. Exporting these callbacks would force
# both rendering paths to compile even when only CpuRenderWorker is used.
def _bajo_viewer_render_thread(address: UInt) abi("C") -> UInt:
    return _run_render_thread[True](address)


def _bajo_viewer_cpu_render_thread(address: UInt) abi("C") -> UInt:
    return _run_render_thread[False](address)


struct _RenderWorker[gpu_enabled: Bool]:
    # The owning handle stays alive until the thread has joined. Accessors
    # borrow its storage; the status protocol controls sharing with the callback.
    var _allocation: Allocation[_WorkerState[Self.gpu_enabled]]
    var thread: UInt

    def __init__(
        out self,
        var scene: ViewerScene[],
        build_method: Int = 0,
        traversal: Int = 0,
    ) raises:
        var allocation = alloc(Layout[_WorkerState[Self.gpu_enabled]].single())
        var state = allocation.unsafe_ptr()
        state.unsafe_write(
            _WorkerState[Self.gpu_enabled](scene^, build_method, traversal)
        )
        state[].notification = create_notification()
        var thread = UInt(0)
        var code: c_int
        comptime if Self.gpu_enabled:
            code = external_call["pthread_create", c_int](
                Pointer(to=thread),
                UInt(0),
                _bajo_viewer_render_thread,
                UInt(Int(state)),
            )
        else:
            code = external_call["pthread_create", c_int](
                Pointer(to=thread),
                UInt(0),
                _bajo_viewer_cpu_render_thread,
                UInt(Int(state)),
            )
        if code:
            if state[].notification >= 0:
                _ = external_call["close", c_int](state[].notification)
            state.unsafe_deinit_pointee()
            dealloc(allocation^)
            raise Error("could not start native rendering thread")
        self._allocation = allocation^
        self.thread = thread

    def state(
        self,
    ) -> MutPointer[
        _WorkerState[Self.gpu_enabled],
        type_of(self._allocation.unsafe_ptr()).origin.unsafe_mut_cast[True](),
    ]:
        """Borrow shared state while retaining its owning allocation."""
        return self._allocation.unsafe_ptr().unsafe_mut_cast[True]()

    def idle(self) -> Bool:
        return (
            Atomic.load[ordering=Ordering.acquire](
                Pointer(to=self.state()[].status)
            )
            == 0
        )

    def ready(self) -> Bool:
        return (
            Atomic.load[ordering=Ordering.acquire](
                Pointer(to=self.state()[].status)
            )
            == 2
        )

    def submit(
        self,
        camera: Camera,
        settings: RenderSettings,
        generation: UInt64,
        integrator: Int,
        backend: Int,
        trace: Bool,
        debug: Bool,
        preview: Bool = False,
        refresh: Bool = False,
        denoise: Bool = False,
        presentation_revision: UInt64 = 0,
    ) raises:
        if not self.idle():
            raise Error("render worker is busy")
        self.state()[].camera = camera
        self.state()[].settings = settings.copy()
        self.state()[].generation = generation
        self.state()[].integrator = integrator
        self.state()[].backend = backend
        self.state()[].trace_requested = trace
        self.state()[].debug_requested = debug
        self.state()[].preview_requested = preview
        self.state()[].refresh_requested = refresh
        self.state()[].denoise_enabled = denoise
        self.state()[].presentation_revision = presentation_revision
        self.state()[].error = ""
        self.state()[].export_path = ""
        self.state()[].exported_path = ""
        Atomic.store[ordering=Ordering.release](
            Pointer(to=self.state()[].status), UInt32(1)
        )
        notify(self.state()[].notification)

    def submit_export(
        self, path: String, generation: UInt64, backend: Int
    ) raises:
        if not self.idle():
            raise Error("render worker is busy")
        self.state()[].generation = generation
        self.state()[].backend = backend
        self.state()[].export_path = path
        self.state()[].exported_path = ""
        self.state()[].error = ""
        self.state()[].result = {}
        Atomic.store[ordering=Ordering.release](
            Pointer(to=self.state()[].status), UInt32(1)
        )
        notify(self.state()[].notification)

    def save_image(self, path: String, generation: UInt64, backend: Int) raises:
        """Finish in-flight work and export before a native viewer closes."""
        while not self.idle():
            if self.ready():
                self.state()[].result = {}
                self.acknowledge()
                break
            _ = external_call["usleep", c_int](UInt32(1000))
        self.submit_export(path, generation, backend)
        while not self.ready():
            _ = external_call["usleep", c_int](UInt32(1000))
        var error = self.state()[].error.copy()
        self.acknowledge()
        if error:
            raise Error(error)

    def submit_preview(
        self,
        camera: Camera,
        settings: RenderSettings,
        generation: UInt64,
        integrator: Int,
        backend: Int,
        trace: Bool,
        debug: Bool,
        denoise: Bool,
        presentation_revision: UInt64,
    ) raises:
        self.submit(
            camera,
            settings,
            generation,
            integrator,
            backend,
            trace,
            debug,
            True,
            False,
            denoise,
            presentation_revision,
        )

    def refresh_preview(
        self,
        camera: Camera,
        settings: RenderSettings,
        generation: UInt64,
        integrator: Int,
        backend: Int,
        denoise: Bool,
        presentation_revision: UInt64,
    ) raises:
        self.submit(
            camera,
            settings,
            generation,
            integrator,
            backend,
            True,
            False,
            True,
            True,
            denoise,
            presentation_revision,
        )

    def acknowledge(self):
        # Call only after consuming the published result/error/debug snapshot.
        Atomic.store[ordering=Ordering.release](
            Pointer(to=self.state()[].status), UInt32(0)
        )

    def __deinit__(deinit self):
        Atomic.store[ordering=Ordering.release](
            Pointer(to=self.state()[].stop), UInt32(1)
        )
        notify(self.state()[].notification)
        _ = external_call["pthread_join", c_int](self.thread, UInt(0))
        if self.state()[].notification >= 0:
            _ = external_call["close", c_int](self.state()[].notification)
        self.state().unsafe_deinit_pointee()
        dealloc(self._allocation^)


# Preserve the default worker interface and GPU support. CPU-only clients use
# the same native thread/queues without instantiating the GPU render dispatch.
comptime WorkerState = _WorkerState[True]
comptime RenderWorker = _RenderWorker[True]
comptime CpuRenderWorker = _RenderWorker[False]
