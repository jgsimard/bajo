"""Actual CPU/device delta illumination, spectral bindings and shadow bounds."""

comptime TEST_FUNCTIONS = __functions_in_module()

from bajo.rt.texture_footprint import TextureRayContext
from bajo.rt.texture_path_state import TexturePathView
from bajo.rt.filter import FilterView
from max.gpu.host import DeviceContext
from std.testing import assert_equal, assert_almost_equal, assert_true
from bajo.core import Point3f32, Vec3f32, Rayf32
from bajo.core.color import Color
from bajo.rt import (
    SceneBuilder,
    SceneData,
    CpuScene,
    DeltaLight,
    LightKind,
    Environment,
    RenderSettings,
)
from bajo.rt.material_types import Integrator, SurfaceId
from bajo.rt.render_types import RenderColorMode, SamplingConfig
from bajo.rt.gpu import (
    prepare_gpu_scene,
    GpuRtRenderTarget,
    enqueue_render_gpu,
    download_gpu_pixels,
)
from bajo.rt.cpu import render_wavefront
from bajo.rt.gpu.views import GpuRtSceneView
from bajo.rt.gpu.config import _gpu_rt_kernel_formats
from bajo.rt.gpu.light_sampling import sample_gpu_light
from bajo.rt.gpu.scene_trace import _trace_scene_any
from bajo.rt.rays import spawn_surface_ray
from bajo.rt.wavefront_contract import DeviceWavePath
from test.rt.delta_light_fixtures import delta_scene, delta_camera


def test_delta_rgb_and_spectral_renders_match_cpu_for_nee_and_mis() raises:
    for kind in [LightKind.point, LightKind.spot, LightKind.distant]:
        var world = CpuScene[4, 4](delta_scene(kind))
        for mode in [RenderColorMode.rgb, RenderColorMode.spectral]:
            var settings = RenderSettings(
                5, 3, 4, 29, max_depth=1, color_mode=mode
            )
            comptime for integrator in [Integrator.nee, Integrator.mis]:
                var cpu = render_wavefront[
                    integrator,
                    4,
                    17,
                    False,
                    world_bvh_width=4,
                    instance_bvh_width=4,
                ](settings, delta_camera(), world)
                with DeviceContext() as ctx:
                    var scene = prepare_gpu_scene[.triangles](
                        ctx, world.scene_data()
                    )
                    if mode == .spectral:
                        scene.enable_spectral(ctx)
                    var target = GpuRtRenderTarget(
                        ctx, settings, delta_camera(), 17
                    )
                    enqueue_render_gpu[integrator](ctx, target, scene, settings)
                    var pixels = download_gpu_pixels(ctx, target)
                    for i in range(len(pixels)):
                        for channel in range(3):
                            assert_almost_equal(
                                pixels[i][channel],
                                cpu.pixels[i][channel],
                                atol=2e-4,
                                rtol=2e-4,
                            )
                        if mode == .rgb:
                            assert_almost_equal(
                                pixels[i].x, Float32(0.8), atol=2e-5
                            )


def _mixed_data(authored_only: Bool) raises -> SceneData:
    from bajo.rt.spectrum_sources import SpectrumSource

    var spot = DeltaLight.spot(
        Point3f32[.world](-1, 0, 2), Vec3f32[.world](1, 0, -2), Color(3, 2, 4)
    )
    var distant = DeltaLight.distant(
        Vec3f32[.world](0, 0, 1), Color(0.4, 0.5, 0.6)
    )
    var builder = SceneBuilder()
    var matte = builder.add_lambertian(Color(0.8, 0.6, 0.4))
    builder.add_triangle(
        Point3f32[.world](-20, -20, 0),
        Point3f32[.world](20, -20, 0),
        Point3f32[.world](0, 20, 0),
        matte,
    )
    if authored_only:
        builder.surfaces.spectrum_sources.append(SpectrumSource.constant(1))
        builder.delta_lights.append(
            DeltaLight.point(Point3f32[.world](0, 0, 2), Color(0), 0)
        )
        builder.environment = Environment.black()
    else:
        var emitter = builder.add_emissive(Color(2))
        builder.add_triangle(
            Point3f32[.world](1, -0.5, 2),
            Point3f32[.world](1.5, 0.5, 2),
            Point3f32[.world](2, -0.5, 2),
            emitter,
        )
        builder.delta_lights.append(
            DeltaLight.point(Point3f32[.world](0, 0, 2), Color(4, 2, 1))
        )
        builder.delta_lights.append(spot^)
        builder.delta_lights.append(distant^)
        builder.environment = Environment.uniform(Color(0.1))
    return builder^.finish()


def test_spectral_delta_sources_and_mixed_area_environment_sampling() raises:
    for authored in [False, True]:
        var world = CpuScene[4, 4](_mixed_data(authored))
        var settings = RenderSettings(
            5, 3, 16, 73, max_depth=1, color_mode=.spectral
        )
        var cpu = render_wavefront[
            .mis, 4, 37, False, world_bvh_width=4, instance_bvh_width=4
        ](settings, delta_camera(), world)
        var energy = Float32(0)
        with DeviceContext() as ctx:
            var scene = prepare_gpu_scene[.triangles](ctx, world.scene_data())
            scene.enable_spectral(ctx)
            var target = GpuRtRenderTarget(ctx, settings, delta_camera(), 37)
            enqueue_render_gpu[.mis](ctx, target, scene, settings)
            var gpu = download_gpu_pixels(ctx, target)
            for i in range(len(gpu)):
                for channel in range(3):
                    assert_almost_equal(
                        gpu[i][channel],
                        cpu.pixels[i][channel],
                        atol=3e-4,
                        rtol=3e-4,
                    )
                    energy += gpu[i][channel]
        assert_true(energy > 0)


def _shadow_kernel[
    _device: Bool = True
](scene: GpuRtSceneView, output: MutPointer[UInt32, MutUnsafeUntrackedOrigin]):
    var ray = Rayf32[.world](Point3f32[.world](0), Vec3f32[.world](0, 0, -1))
    var path = DeviceWavePath(
        0, 0, 0, 0, 0.001, 0, 0, -1, 1e30, 1, 1, 1, 0, True
    )
    var sample = sample_gpu_light[False](
        path,
        ray,
        0,
        Vec3f32[.world](0, 0, 1),
        SurfaceId[1](.lambertian, 0).value[0],
        scene,
        SamplingConfig(
            0,
            .independent,
            1,
            0,
            1,
            1,
            filter=FilterView(),
            textures=TexturePathView(),
        ),
        0,
    )
    comptime Formats = _gpu_rt_kernel_formats[.spheres]
    var shadow = spawn_surface_ray(ray.o, sample.direction, sample.shadow_t_max)
    output.unsafe_offset(0)[] = UInt32(
        sample.valid[0] and sample.is_delta[0] and not sample.is_environment[0]
    )
    output.unsafe_offset(1)[] = UInt32(
        _trace_scene_any[.spheres, Formats](
            scene, shadow, texture_context=TextureRayContext[1, _]()
        )
    )


def test_device_point_and_distant_shadow_ranges() raises:
    for distant in [False, True]:
        var light = DeltaLight.distant(
            Vec3f32[.world](0, 0, 1), Color(1)
        ) if distant else DeltaLight.point(Point3f32[.world](0, 0, 2), Color(1))
        for behind in [False, True]:
            var builder = SceneBuilder()
            var black = builder.add_lambertian(Color(0))
            builder.add_sphere(
                Point3f32[.world](0, 0, Float32(4 if behind else 1)), 0.1, black
            )
            builder.delta_lights.append(light.copy())
            builder.environment = Environment.black()
            var data = builder^.finish()
            with DeviceContext() as ctx:
                var scene = prepare_gpu_scene[.spheres](ctx, data)
                var output = ctx.enqueue_create_buffer[.uint32](2)
                ctx.enqueue_function[_shadow_kernel[True]](
                    scene.view(), output, grid_dim=1, block_dim=1
                )
                with output.map_to_host() as values:
                    assert_equal(values[0], UInt32(1))
                    assert_equal(values[1], UInt32(distant or not behind))


def test_spectral_point_energy_matches_independent_environment_reference() raises:
    from test.rt.delta_light_fixtures import unit_spectral_scene

    var world = CpuScene[4, 4](unit_spectral_scene(False))
    var settings = RenderSettings(
        5, 3, 8, 73, max_depth=1, color_mode=.spectral
    )
    var reference = render_wavefront[
        .path, 4, 17, False, world_bvh_width=4, instance_bvh_width=4
    ](settings, delta_camera(), world)
    with DeviceContext() as ctx:
        var scene = prepare_gpu_scene[.triangles](
            ctx, unit_spectral_scene(True)
        )
        scene.enable_spectral(ctx)
        var target = GpuRtRenderTarget(ctx, settings, delta_camera(), 17)
        enqueue_render_gpu[.mis](ctx, target, scene, settings)
        var pixels = download_gpu_pixels(ctx, target)
        for index in range(len(pixels)):
            for channel in range(3):
                assert_almost_equal(
                    pixels[index][channel],
                    reference.pixels[index][channel],
                    atol=3e-5,
                    rtol=3e-5,
                )


def _spot_probe[
    _device: Bool = True
](
    scene: GpuRtSceneView,
    output: MutPointer[Float32, MutUnsafeUntrackedOrigin],
    x: Float32,
    y: Float32,
    z: Float32,
):
    from bajo.core import normalize

    var ray = Rayf32[.world](
        Point3f32[.world](x, y, z), Vec3f32[.world](0, 0, -1)
    )
    var path = DeviceWavePath(
        0, x, y, z, 0.001, 0, 0, -1, 1e30, 1, 1, 1, 0, True
    )
    var sample = sample_gpu_light[False](
        path,
        ray,
        0,
        -normalize(Vec3f32[.world](x, y, z)),
        SurfaceId[1](.lambertian, 0).value[0],
        scene,
        SamplingConfig(
            0,
            .independent,
            1,
            0,
            1,
            1,
            filter=FilterView(),
            textures=TexturePathView(),
        ),
        0,
    )
    output.unsafe_offset(0)[] = Float32(sample.valid[0] and sample.is_delta[0])
    output.unsafe_offset(1)[] = sample.emission.x * (x * x + y * y + z * z)


def test_device_spot_falloff_preserves_nonuniform_scale_and_shear() raises:
    from std.math import cos, sqrt, pi
    from bajo.core import Affine3f32

    var outer = cos(Float32(30) * (pi / 180))
    var inner = cos(Float32(20) * (pi / 180))
    var cosine = 0.25 * inner + 0.75 * outer
    var radius = sqrt(1 - cosine * cosine)
    var direction = Vec3f32[.world](radius * 0.6, radius * 0.8, cosine)
    var spot = DeltaLight.spot(
        Point3f32[.world](0), Vec3f32[.world](0, 0, 1), Color(1), 30, 10
    )
    var transform = Affine3f32[.world, .world].identity()
    transform.m00 = 2
    transform.m01 = 0.3
    var light = spot.transformed(transform)
    var position = transform.vector(direction) * 2
    var builder = SceneBuilder()
    var matte = builder.add_lambertian(Color(0.5))
    builder.add_sphere(Point3f32[.world](100, 0, 0), 1, matte)
    builder.delta_lights.append(light^)
    builder.environment = Environment.black()
    var data = builder^.finish()
    with DeviceContext() as ctx:
        var scene = prepare_gpu_scene[.spheres](ctx, data)
        var output = ctx.enqueue_create_buffer[.float32](2)
        ctx.enqueue_function[_spot_probe[True]](
            scene.view(),
            output,
            position.x,
            position.y,
            position.z,
            grid_dim=1,
            block_dim=1,
        )
        with output.map_to_host() as values:
            assert_equal(values[0], Float32(1))
            assert_almost_equal(values[1], Float32(0.15625), atol=2e-6)
