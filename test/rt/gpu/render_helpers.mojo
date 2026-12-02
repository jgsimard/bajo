"""RGB render submission and CPU/device comparisons for feature tests."""

from max.gpu.host import DeviceContext
from bajo.core.camera import Camera
from bajo.core.color import Color
from bajo.rt.cpu import CpuScene
from bajo.rt.cpu.rgb import render_wavefront
from bajo.rt.material_types import Integrator
from bajo.rt.render_types import RenderSettings
from bajo.rt.gpu.config import GpuRtSceneKind
from bajo.rt.gpu.scene import GpuRtScene
from bajo.rt.gpu.resources import GpuRtRenderTarget, download_gpu_pixels
from bajo.rt.gpu.rgb import enqueue_render_gpu
from test.rt.helpers import assert_pixels_close


def render_gpu_pixels[
    integrator: Integrator, kind: GpuRtSceneKind
](
    mut ctx: DeviceContext,
    settings: RenderSettings,
    camera: Camera,
    scene: GpuRtScene[kind],
    capacity: Int,
) raises -> List[Color]:
    var target = GpuRtRenderTarget(ctx, settings, camera, capacity)
    enqueue_render_gpu[integrator](ctx, target, scene, settings)
    return download_gpu_pixels(ctx, target)


def render_and_compare[
    integrator: Integrator, kind: GpuRtSceneKind
](
    mut ctx: DeviceContext,
    settings: RenderSettings,
    camera: Camera,
    world: CpuScene[16, 16],
    scene: GpuRtScene[kind],
    capacity: Int,
    atol: Float64 = 1e-5,
    rtol: Float64 = 1e-5,
) raises -> List[Color]:
    var cpu = render_wavefront[integrator, 4](settings, camera, world)
    var gpu = render_gpu_pixels[integrator](
        ctx, settings, camera, scene, capacity
    )
    assert_pixels_close(gpu, cpu.pixels, atol=atol, rtol=rtol)
    return gpu^
