"""Actual GPU environment sums, mixture sampling and spectral transport."""

comptime TEST_FUNCTIONS = __functions_in_module()

from bajo.rt.texture_path_state import TexturePathView
from bajo.rt.filter import FilterView
from max.gpu.host import DeviceContext
from max.gpu import global_idx
from std.testing import assert_almost_equal
from bajo.core import Point3f32, Vec3f32, Rayf32
from bajo.rt import CpuScene, RenderSettings
from bajo.rt.material_types import Integrator, SurfaceId
from bajo.rt.render_types import SamplingConfig, RenderColorMode
from bajo.rt.cpu import render_wavefront
from bajo.rt.cpu.lighting import _sample_direct_light_candidate
from bajo.rt.cpu.spectral_resources import CpuSpectralResources
from bajo.rt.shading_types import ShadingPoint
from bajo.rt.texture_footprint import TextureRayContext, RayDifferentials
from bajo.rt.common import path_stage_rng
from bajo.rt.environment_collection import (
    scene_environment_radiance,
    scene_environment_pdf,
)
from bajo.rt.gpu import (
    prepare_gpu_scene,
    GpuRtRenderTarget,
    enqueue_render_gpu,
    download_gpu_pixels,
)
from bajo.rt.gpu.views import GpuRtSceneView
from bajo.rt.gpu.environment import (
    _gpu_environment_radiance,
    _gpu_environment_pdf,
)
from bajo.rt.gpu.light_sampling import sample_gpu_light
from bajo.rt.wavefront_contract import DeviceWavePath, wavefront_rng_light_stage
from test.rt.environment_fixtures import (
    uniform_environments,
    image_environments,
)
from test.rt.delta_light_fixtures import delta_camera


def _probe[
    _device: Bool = True
](scene: GpuRtSceneView, output: MutPointer[Float32, MutUnsafeUntrackedOrigin]):
    from bajo.core.mappings import equal_area_square_to_sphere

    var index = Int(global_idx.x)
    if index >= 256:
        return
    var direction = equal_area_square_to_sphere[.world, 1](
        (Float32(index % 16) + 0.5) / 16, (Float32(index // 16) + 0.5) / 16
    )
    var context = TextureRayContext[1, _](
        rays=RayDifferentials[1](
            Vec3f32[.world](0),
            Vec3f32[.world](0),
            Vec3f32[.world](0.35, 0.12, 0),
            Vec3f32[.world](-0.08, 0.27, 0.05),
            True,
        )
    )
    var rgb = _gpu_environment_radiance(
        scene,
        scene.texture_descs,
        scene.texture_pixels,
        direction,
        context=context,
    )
    for channel in range(3):
        output.unsafe_offset(index * 19 + channel)[] = rgb[channel]
    output.unsafe_offset(index * 19 + 3)[] = _gpu_environment_pdf(
        scene, direction
    )
    output.unsafe_offset(index * 19 + 4)[] = _gpu_environment_pdf[True](
        scene, direction
    )
    var ray = Rayf32[.world](
        Point3f32[.world](0, 0, 1), Vec3f32[.world](0, 0, -1)
    )
    var path = DeviceWavePath(
        UInt32(index), 0, 0, 1, 0.001, 0, 0, -1, 1e30, 1, 1, 1, 0, True
    )
    comptime for spectral in [False, True]:
        var sample = sample_gpu_light[spectral](
            path,
            ray,
            1,
            Vec3f32[.world](0, 0, 1),
            SurfaceId[1](.lambertian, 0).value[0],
            scene,
            SamplingConfig(
                39,
                .independent,
                1,
                0,
                1,
                256,
                filter=FilterView(),
                textures=TexturePathView(),
            ),
            0,
        )
        comptime first = 12 if spectral else 5
        for channel in range(3):
            output.unsafe_offset(
                index * 19 + first + channel
            )[] = sample.direction[channel]
            output.unsafe_offset(
                index * 19 + first + 3 + channel
            )[] = sample.emission[channel]
        output.unsafe_offset(index * 19 + first + 6)[] = sample.light_pdf


def test_device_rotated_environment_radiance_pdfs_and_samples_match_cpu() raises:
    from bajo.core.mappings import equal_area_square_to_sphere

    var world = CpuScene[4, 4](image_environments(filtered=True, finite=True))
    var resources = CpuSpectralResources(world.scene_data().surfaces())
    resources.prepare_lighting(world.scene_data())
    var lighting = resources.lighting.value().view(resources.rgb.view())
    var point = ShadingPoint[1](
        Point3f32[.world](0), Vec3f32[.world](0, 0, 1), True
    )
    with DeviceContext() as ctx:
        var scene = prepare_gpu_scene[.spheres](ctx, world.scene_data())
        scene.enable_spectral(ctx)
        var output = ctx.enqueue_create_buffer[.float32](256 * 19)
        ctx.enqueue_function[_probe[True]](
            scene.view(), output, grid_dim=4, block_dim=64
        )
        with output.map_to_host() as values:
            for index in range(256):
                var direction = equal_area_square_to_sphere[.world, 1](
                    (Float32(index % 16) + 0.5) / 16,
                    (Float32(index // 16) + 0.5) / 16,
                )
                var context = TextureRayContext[1, _](
                    rays=RayDifferentials[1](
                        Vec3f32[.world](0),
                        Vec3f32[.world](0),
                        Vec3f32[.world](0.35, 0.12, 0),
                        Vec3f32[.world](-0.08, 0.27, 0.05),
                        True,
                    )
                )
                var rgb = scene_environment_radiance(
                    world.scene_data(), direction, context=context
                )
                for channel in range(3):
                    assert_almost_equal(
                        values[index * 19 + channel], rgb[channel], atol=2e-5
                    )
                assert_almost_equal(
                    values[index * 19 + 3],
                    scene_environment_pdf(world.scene_data(), direction),
                    atol=2e-6,
                )
                assert_almost_equal(
                    values[index * 19 + 4],
                    scene_environment_pdf(
                        world.scene_data(), direction, Optional(lighting)
                    ),
                    atol=2e-6,
                )
                for spectral in [False, True]:
                    var rng = path_stage_rng(
                        SamplingConfig(
                            39,
                            .independent,
                            1,
                            0,
                            1,
                            256,
                            filter=FilterView(),
                            textures=TexturePathView(),
                        ),
                        UInt32(index),
                        wavefront_rng_light_stage(0),
                    )
                    var distribution = Optional[type_of(lighting)]()
                    if spectral:
                        distribution = Optional(lighting)
                    var sample = _sample_direct_light_candidate(
                        world,
                        point,
                        rng,
                        lighting=distribution,
                        environment_context=TextureRayContext[
                            type_of(point).length, _
                        ](),
                    )
                    var first = 12 if spectral else 5
                    for channel in range(3):
                        assert_almost_equal(
                            values[index * 19 + first + channel],
                            sample.direction[channel],
                            atol=2e-5,
                        )
                        assert_almost_equal(
                            values[index * 19 + first + 3 + channel],
                            sample.emission[channel],
                            atol=2e-5,
                        )
                    assert_almost_equal(
                        values[index * 19 + first + 6],
                        sample.light_pdf,
                        atol=2e-6,
                    )


def test_device_split_uniform_renders_match_independent_single_environment() raises:
    for spectral in [False, True]:
        var world = CpuScene[4, 4](uniform_environments(False, spectral))
        var settings = RenderSettings(
            5,
            3,
            32,
            41,
            max_depth=1,
            color_mode=RenderColorMode.spectral if spectral else RenderColorMode.rgb,
        )
        with DeviceContext() as ctx:
            var scene = prepare_gpu_scene[.triangles](
                ctx, uniform_environments(True, spectral)
            )
            if spectral:
                scene.enable_spectral(ctx)
            comptime for integrator in [
                Integrator.path,
                Integrator.nee,
                Integrator.mis,
            ]:
                var reference = render_wavefront[
                    integrator,
                    4,
                    17,
                    False,
                    world_bvh_width=4,
                    instance_bvh_width=4,
                ](settings, delta_camera(), world)
                var target = GpuRtRenderTarget(
                    ctx, settings, delta_camera(), 17
                )
                enqueue_render_gpu[integrator](ctx, target, scene, settings)
                var pixels = download_gpu_pixels(ctx, target)
                for index in range(len(pixels)):
                    for channel in range(3):
                        assert_almost_equal(
                            pixels[index][channel],
                            reference.pixels[index][channel],
                            atol=2e-4,
                            rtol=2e-4,
                        )


def _spectral_probe[
    _device: Bool = True
](scene: GpuRtSceneView, output: MutPointer[Float32, MutUnsafeUntrackedOrigin]):
    from bajo.rt.gpu.spectral_render import _environment
    from bajo.core.sampled_spectrum import SampledSpectrum, SampledWavelengths

    var wavelengths = SampledWavelengths[1](
        SampledSpectrum[1](450, 550, 650, 750), SampledSpectrum[1](1)
    )
    var result = _environment(
        scene,
        Vec3f32[.world](0, 0, 1),
        wavelengths,
        context=TextureRayContext[1, _](),
    )
    for index in range(4):
        output.unsafe_offset(index)[] = result.packed()[index]


def test_device_authored_environment_spectra_match_independent_planck_reference() raises:
    from test.rt.environment_fixtures import (
        blackbody_environments,
        normalized_planck,
    )

    var data = blackbody_environments()
    with DeviceContext() as ctx:
        var scene = prepare_gpu_scene[.spheres](ctx, data)
        scene.enable_spectral(ctx)
        var output = ctx.enqueue_create_buffer[.float32](4)
        ctx.enqueue_function[_spectral_probe[True]](
            scene.view(), output, grid_dim=1, block_dim=1
        )
        with output.map_to_host() as values:
            for index in range(4):
                var nm = Float64(450 + 100 * index)
                var expected = normalized_planck(
                    nm, 3000
                ) + 2 * normalized_planck(nm, 10000)
                assert_almost_equal(
                    values[index], Float32(expected), rtol=2e-5, atol=1e-8
                )
