"""Automatically selected persistent GPU renderer for backend-neutral scenes."""

from std.utils import Variant
from bajo.core.camera import Camera
from bajo.core.color import Color
from bajo.rt.scene_data import SceneData
from bajo.rt.render_types import RenderResult, RenderSettings
from bajo.rt.preview_types import PreviewResult
from bajo.rt.material_types import Integrator
from bajo.rt.gpu.prepared_renderer import GpuRtPreparedRenderer
from bajo.rt.gpu.config import GpuRtSceneKind
from bajo.rt.gpu.dispatch import gpu_rt_scene_kind


comptime _RendererVariant[rgb_only: Bool] = Variant[
    GpuRtPreparedRenderer[.spheres, _rgb_only=rgb_only],
    GpuRtPreparedRenderer[.triangles, _rgb_only=rgb_only],
    GpuRtPreparedRenderer[.spheres_triangles, _rgb_only=rgb_only],
    GpuRtPreparedRenderer[.instances, _rgb_only=rgb_only],
    GpuRtPreparedRenderer[.spheres_instances, _rgb_only=rgb_only],
    GpuRtPreparedRenderer[.triangles_instances, _rgb_only=rgb_only],
    GpuRtPreparedRenderer[.all, _rgb_only=rgb_only],
]


struct GpuRtAutoRenderer[rgb_only: Bool = False]:
    """Own exactly one geometry-specialized renderer selected at preparation.

    Reuse this owner for camera, sample-batch, and display changes. Construct a
    new owner after authored scene changes, matching GpuRtPreparedRenderer.
    """

    comptime _PreparedRenderer[kind: GpuRtSceneKind] = GpuRtPreparedRenderer[
        kind, _rgb_only=Self.rgb_only
    ]

    var _kind: GpuRtSceneKind
    var _renderer: _RendererVariant[Self.rgb_only]

    def __init__(
        out self, settings: RenderSettings, camera: Camera, data: SceneData
    ) raises:
        self._kind = gpu_rt_scene_kind(data)
        match self._kind:
            case .spheres:
                self._renderer = _RendererVariant[Self.rgb_only](
                    Self._PreparedRenderer[.spheres](settings, camera, data)
                )
            case .triangles:
                self._renderer = _RendererVariant[Self.rgb_only](
                    Self._PreparedRenderer[.triangles](settings, camera, data)
                )
            case .spheres_triangles:
                self._renderer = _RendererVariant[Self.rgb_only](
                    Self._PreparedRenderer[.spheres_triangles](
                        settings, camera, data
                    )
                )
            case .instances:
                self._renderer = _RendererVariant[Self.rgb_only](
                    Self._PreparedRenderer[.instances](settings, camera, data)
                )
            case .spheres_instances:
                self._renderer = _RendererVariant[Self.rgb_only](
                    Self._PreparedRenderer[.spheres_instances](
                        settings, camera, data
                    )
                )
            case .triangles_instances:
                self._renderer = _RendererVariant[Self.rgb_only](
                    Self._PreparedRenderer[.triangles_instances](
                        settings, camera, data
                    )
                )
            case .all:
                self._renderer = _RendererVariant[Self.rgb_only](
                    Self._PreparedRenderer[.all](settings, camera, data)
                )

    def scene_kind(self) -> GpuRtSceneKind:
        return self._kind

    def _dispatch[
        Result: Movable,
        Operation: def[kind: GpuRtSceneKind](
            mut renderer: Self._PreparedRenderer[kind]
        ) raises -> Result,
    ](mut self, operation: Operation) raises -> Result:
        """Borrow the selected renderer for one synchronous operation."""
        match self._kind:
            case .spheres:
                return operation[.spheres](
                    self._renderer[Self._PreparedRenderer[.spheres]]
                )
            case .triangles:
                return operation[.triangles](
                    self._renderer[Self._PreparedRenderer[.triangles]]
                )
            case .spheres_triangles:
                return operation[.spheres_triangles](
                    self._renderer[Self._PreparedRenderer[.spheres_triangles]]
                )
            case .instances:
                return operation[.instances](
                    self._renderer[Self._PreparedRenderer[.instances]]
                )
            case .spheres_instances:
                return operation[.spheres_instances](
                    self._renderer[Self._PreparedRenderer[.spheres_instances]]
                )
            case .triangles_instances:
                return operation[.triangles_instances](
                    self._renderer[Self._PreparedRenderer[.triangles_instances]]
                )
            case .all:
                return operation[.all](
                    self._renderer[Self._PreparedRenderer[.all]]
                )

    def render[
        integrator: Integrator
    ](
        mut self, settings: RenderSettings, camera: Camera
    ) raises -> RenderResult:
        def call[
            kind: GpuRtSceneKind
        ](mut renderer: Self._PreparedRenderer[kind]) raises {
            imm settings, imm camera
        } -> RenderResult:
            return renderer.render[integrator](settings, camera)

        return self._dispatch[RenderResult](call)

    def enqueue[
        integrator: Integrator
    ](mut self, settings: RenderSettings) raises:
        def call[
            kind: GpuRtSceneKind
        ](mut renderer: Self._PreparedRenderer[kind]) raises {imm settings}:
            renderer.enqueue[integrator](settings)

        self._dispatch[NoneType](call)

    def preview[
        integrator: Integrator
    ](
        mut self,
        settings: RenderSettings,
        camera: Camera,
        generation: UInt64,
        denoise: Bool = False,
    ) raises -> PreviewResult:
        def call[
            kind: GpuRtSceneKind
        ](mut renderer: Self._PreparedRenderer[kind]) raises {
            imm settings, imm camera, imm generation, imm denoise
        } -> PreviewResult:
            return renderer.preview[integrator](
                settings, camera, generation, denoise
            )

        return self._dispatch[PreviewResult](call)

    def preview_pixels(mut self, generation: UInt64) raises -> List[Color]:
        def call[
            kind: GpuRtSceneKind
        ](mut renderer: Self._PreparedRenderer[kind]) raises {
            imm generation
        } -> List[Color]:
            return renderer.preview_pixels(generation)

        return self._dispatch[List[Color]](call)

    def refresh_preview(
        mut self, camera: Camera, generation: UInt64, denoise: Bool = False
    ) raises -> PreviewResult:
        def call[
            kind: GpuRtSceneKind
        ](mut renderer: Self._PreparedRenderer[kind]) raises {
            imm camera, imm generation, imm denoise
        } -> PreviewResult:
            return renderer.refresh_preview(camera, generation, denoise)

        return self._dispatch[PreviewResult](call)
