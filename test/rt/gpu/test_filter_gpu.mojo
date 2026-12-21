"""Device filter samples and actual reconstruction match CPU and reference values."""

comptime TEST_FUNCTIONS = __functions_in_module()

from bajo.rt.render_types import RenderResult

from max.gpu import global_idx
from max.gpu.host import DeviceContext
from std.testing import assert_almost_equal, assert_equal
from bajo.rt.cpu.rgb import render_wavefront
from bajo.rt import CpuScene
from bajo.rt.gpu.rgb import (
    enqueue_render_gpu,
)
from bajo.rt.gpu import (
    prepare_gpu_scene,
    GpuRtRenderTarget,
    download_gpu_pixels,
)
from bajo.rt.filter import FilterView, FilterSampler, ReconstructionFilter
from bajo.rt.material_types import Integrator
from test.rt.filter_fixtures import make_filter_edge
from test.rt.helpers import assert_pixels_close


def _filter_kernel[
    _device: Bool = True
](view: FilterView, output: Pointer[Float32, MutUnsafeUntrackedOrigin]):
    var index = global_idx.x
    if index >= 257:
        return
    var u = Float32(index) / 257
    var v = Float32(256 - index) / 257
    var sample = view.sample(SIMD[.float32, 1](u), SIMD[.float32, 1](v))
    output[unsafe_offset=3 * index] = sample.pixel_u
    output[unsafe_offset=3 * index + 1] = sample.pixel_v
    output[unsafe_offset=3 * index + 2] = sample.weight


def test_gpu_filter_tables_sample_default_rectangular_and_analytic_filters() raises:
    with DeviceContext() as ctx:
        var device = FilterSampler(ctx, ReconstructionFilter())
        for config in [
            ReconstructionFilter.gaussian(),
            ReconstructionFilter.gaussian(2.25, 0.75, 0.35),
            ReconstructionFilter.triangle(2, 1),
            ReconstructionFilter(x_radius=1.2, y_radius=0.75),
        ]:
            var host = FilterSampler(DeviceContext.cpu(), config)
            device.update(ctx, config)
            var address = Int(
                device.data.value().unsafe_ptr()
            ) if device.data else 0
            device.update(ctx, config)
            assert_equal(
                Int(device.data.value().unsafe_ptr()) if device.data else 0,
                address,
            )
            var output = ctx.enqueue_create_buffer[.float32](257 * 3)
            ctx.enqueue_function[_filter_kernel[True]](
                device.view(), output, grid_dim=5, block_dim=64
            )
            with output.map_to_host() as values:
                for index in range(257):
                    var sample = host.view().sample(
                        SIMD[.float32, 1](Float32(index) / 257),
                        SIMD[.float32, 1](Float32(256 - index) / 257),
                    )
                    assert_almost_equal(
                        values[3 * index], sample.pixel_u, atol=2e-6
                    )
                    assert_almost_equal(
                        values[3 * index + 1], sample.pixel_v, atol=2e-6
                    )
                    assert_almost_equal(
                        values[3 * index + 2], sample.weight, atol=2e-6
                    )
            _ = host^
            _ = device^


def test_gpu_gaussian_reconstructs_light_outside_the_nominal_pixel() raises:
    var parsed = make_filter_edge()
    var settings = parsed.settings.copy()
    var camera = parsed.camera
    var world = CpuScene[16, 16](parsed^.take_data())
    with DeviceContext() as ctx:
        var scene = prepare_gpu_scene[kind=.triangles](ctx, world.scene_data())
        var target = GpuRtRenderTarget(ctx, settings, camera)
        for integrator in [Integrator.path, Integrator.nee, Integrator.mis]:
            var cpu: RenderResult
            if integrator == .path:
                cpu = render_wavefront[.path, 4](settings, camera, world)
            elif integrator == .nee:
                cpu = render_wavefront[.nee, 4](settings, camera, world)
            else:
                cpu = render_wavefront[.mis, 4](settings, camera, world)
            if integrator == .path:
                enqueue_render_gpu[.path](ctx, target, scene, settings)
            elif integrator == .nee:
                enqueue_render_gpu[.nee](ctx, target, scene, settings)
            else:
                enqueue_render_gpu[.mis](ctx, target, scene, settings)
            var gpu = download_gpu_pixels(ctx, target)
            assert_pixels_close(gpu, cpu.pixels, atol=1e-6)
            assert_almost_equal(gpu[0].x, Float32(0.074630116), atol=0.003)
        settings.filter = ReconstructionFilter()
        enqueue_render_gpu[.path](ctx, target, scene, settings)
        var box = download_gpu_pixels(ctx, target)
        assert_equal(box[0].x, Float32(0))
