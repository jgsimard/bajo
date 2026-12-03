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
from bajo.rt.gpu.dispatch import GPU_RT_SCENE_KINDS, gpu_rt_scene_kind


comptime _RendererVariant[rgb_only: Bool] = Variant[
    GpuRtPreparedRenderer[.SPHERES, _rgb_only=rgb_only],
    GpuRtPreparedRenderer[.TRIANGLES, _rgb_only=rgb_only],
    GpuRtPreparedRenderer[.SPHERES_TRIANGLES, _rgb_only=rgb_only],
    GpuRtPreparedRenderer[.INSTANCES, _rgb_only=rgb_only],
    GpuRtPreparedRenderer[.SPHERES_INSTANCES, _rgb_only=rgb_only],
    GpuRtPreparedRenderer[.TRIANGLES_INSTANCES, _rgb_only=rgb_only],
    GpuRtPreparedRenderer[.ALL, _rgb_only=rgb_only],
]


struct GpuRtAutoRenderer[rgb_only: Bool = False]:
    """Own exactly one geometry-specialized renderer selected at preparation.

    Reuse this owner for camera, sample-batch, and display changes. Construct a
    new owner after authored scene changes, matching GpuRtPreparedRenderer.
    """

    var _kind: GpuRtSceneKind
    var _renderer: _RendererVariant[Self.rgb_only]

    def __init__(
        out self, settings: RenderSettings, camera: Camera, data: SceneData
    ) raises:
        self._kind = gpu_rt_scene_kind(data)
        comptime for index in range(len(GPU_RT_SCENE_KINDS)):
            comptime kind = GPU_RT_SCENE_KINDS[index]
            if self._kind == kind:
                self._renderer = _RendererVariant[Self.rgb_only](
                    GpuRtPreparedRenderer[kind, _rgb_only=Self.rgb_only](
                        settings, camera, data
                    )
                )
                return
        raise Error("scene has no supported GPU geometry")

    def scene_kind(self) -> GpuRtSceneKind:
        return self._kind

    def render[
        integrator: Integrator
    ](
        mut self, settings: RenderSettings, camera: Camera
    ) raises -> RenderResult:
        comptime for index in range(len(GPU_RT_SCENE_KINDS)):
            comptime Renderer = GpuRtPreparedRenderer[
                GPU_RT_SCENE_KINDS[index], _rgb_only=Self.rgb_only
            ]
            if self._renderer.isa[Renderer]():
                return self._renderer[Renderer].render[integrator](
                    settings, camera
                )
        raise Error("invalid automatic GPU renderer state")

    def enqueue[
        integrator: Integrator
    ](mut self, settings: RenderSettings) raises:
        comptime for index in range(len(GPU_RT_SCENE_KINDS)):
            comptime Renderer = GpuRtPreparedRenderer[
                GPU_RT_SCENE_KINDS[index], _rgb_only=Self.rgb_only
            ]
            if self._renderer.isa[Renderer]():
                self._renderer[Renderer].enqueue[integrator](settings)
                return
        raise Error("invalid automatic GPU renderer state")

    def preview[
        integrator: Integrator
    ](
        mut self,
        settings: RenderSettings,
        camera: Camera,
        generation: UInt64,
        denoise: Bool = False,
    ) raises -> PreviewResult:
        comptime for index in range(len(GPU_RT_SCENE_KINDS)):
            comptime Renderer = GpuRtPreparedRenderer[
                GPU_RT_SCENE_KINDS[index], _rgb_only=Self.rgb_only
            ]
            if self._renderer.isa[Renderer]():
                return self._renderer[Renderer].preview[integrator](
                    settings, camera, generation, denoise
                )
        raise Error("invalid automatic GPU renderer state")

    def preview_pixels(mut self, generation: UInt64) raises -> List[Color]:
        comptime for index in range(len(GPU_RT_SCENE_KINDS)):
            comptime Renderer = GpuRtPreparedRenderer[
                GPU_RT_SCENE_KINDS[index], _rgb_only=Self.rgb_only
            ]
            if self._renderer.isa[Renderer]():
                return self._renderer[Renderer].preview_pixels(generation)
        raise Error("invalid automatic GPU renderer state")

    def refresh_preview(
        mut self, camera: Camera, generation: UInt64, denoise: Bool = False
    ) raises -> PreviewResult:
        comptime for index in range(len(GPU_RT_SCENE_KINDS)):
            comptime Renderer = GpuRtPreparedRenderer[
                GPU_RT_SCENE_KINDS[index], _rgb_only=Self.rgb_only
            ]
            if self._renderer.isa[Renderer]():
                return self._renderer[Renderer].refresh_preview(
                    camera, generation, denoise
                )
        raise Error("invalid automatic GPU renderer state")
