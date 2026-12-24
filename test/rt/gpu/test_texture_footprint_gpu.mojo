"""Actual device execution of ray footprints and stable path-state addressing."""

comptime TEST_FUNCTIONS = __functions_in_module()

from max.gpu import global_idx
from max.gpu.host import DeviceContext
from std.testing import assert_almost_equal
from bajo.core import Point3f32, Vec3f32, Rayf32
from bajo.rt.texture_footprint import RayDifferentials
from bajo.rt.texture_path_state import (
    TexturePathView,
    DeviceTexturePathView,
    TexturePathLayout,
)
from bajo.rt.gpu.config import GpuRtSceneKind


def _footprint_kernel[
    _device: Bool = True
](
    state: DeviceTexturePathView,
    output: MutPointer[Float32, MutUnsafeUntrackedOrigin],
):
    var index = global_idx.x
    if index >= 32:
        return
    var id = UInt32(500 + index)
    var ray = Rayf32[.world](
        Point3f32[.world](0), Vec3f32[.world](0.1, 0.2, -1)
    )
    var zero = Vec3f32[.world](0)
    var dx = Float32(index + 1) * 0.001
    var differential = RayDifferentials[1](
        zero,
        zero,
        Vec3f32[.world](dx, 0, 0),
        Vec3f32[.world](0, -0.01, 0),
        True,
    )
    state.store_ray(id, differential, True)
    var normal = Vec3f32[.world](0, 0, 1)
    var surface = state.context(id, True).surface(
        ray,
        Float32(3),
        normal,
        Vec3f32[.world](2, 0, 0),
        Vec3f32[.world](0.4, 3, 0),
    )
    state.store_surface(id, surface, normal, True)
    var fp = state.footprint(id, True)
    output.unsafe_offset(4 * index)[] = fp.dudx
    output.unsafe_offset(4 * index + 1)[] = fp.dvdx
    output.unsafe_offset(4 * index + 2)[] = fp.dudy
    output.unsafe_offset(4 * index + 3)[] = fp.dvdy


def test_device_differentials_and_path_storage_match_analytic_plane() raises:
    with DeviceContext() as ctx:
        var storage = ctx.enqueue_create_buffer[.float32](
            32 * TexturePathLayout.planes
        )
        var output = ctx.enqueue_create_buffer[.float32](32 * 4)
        var state = TexturePathView(
            storage.unsafe_ptr().unsafe_mut_cast[True](), 32, 500
        )
        ctx.enqueue_function[_footprint_kernel[True]](
            state, output, grid_dim=1, block_dim=32
        )
        with output.map_to_host() as values:
            for index in range(32):
                assert_almost_equal(
                    values[4 * index], Float32(index + 1) * 0.0015, atol=1e-7
                )
                assert_almost_equal(
                    values[4 * index + 1], Float32(0), atol=1e-7
                )
                assert_almost_equal(
                    values[4 * index + 2], Float32(0.002), atol=1e-7
                )
                assert_almost_equal(
                    values[4 * index + 3], Float32(-0.01), atol=1e-7
                )
        _ = storage^


def test_gpu_minified_checker_render_matches_cpu_across_filters_and_chunks() raises:
    from test.rt.texture_filter_fixtures import (
        make_texture_plane,
        texture_camera,
    )
    from bajo.core.texture_filter import TextureFilter
    from bajo.rt import CpuScene
    from bajo.rt.render_types import RenderSettings
    from bajo.rt.cpu.rgb import render_wavefront
    from bajo.rt.gpu import (
        prepare_gpu_scene,
        GpuRtRenderTarget,
        download_gpu_pixels,
    )
    from bajo.rt.gpu.rgb import enqueue_render_gpu
    from std.testing import assert_true

    var settings = RenderSettings(8, 6, 1, 19, max_depth=1)
    for filter in [
        TextureFilter.point,
        TextureFilter.bilinear,
        TextureFilter.trilinear,
        TextureFilter.ewa,
    ]:
        var world = CpuScene[4, 4](make_texture_plane(True, filter))
        var cpu = render_wavefront[
            .path, 4, 7, False, world_bvh_width=4, instance_bvh_width=4
        ](settings, texture_camera(), world)
        with DeviceContext() as ctx:
            var scene = prepare_gpu_scene[kind=.instances](
                ctx, world.scene_data()
            )
            for capacity in [7, 48]:
                var target = GpuRtRenderTarget(
                    ctx, settings, texture_camera(), capacity
                )
                enqueue_render_gpu[.path](ctx, target, scene, settings)
                assert_true(Bool(target.texture_state))
                var gpu = download_gpu_pixels(ctx, target)
                for index in range(len(gpu)):
                    for channel in range(3):
                        assert_almost_equal(
                            gpu[index][channel], Float32(0.5), atol=3e-5
                        )
                        assert_almost_equal(
                            gpu[index][channel],
                            cpu.pixels[index][channel],
                            atol=3e-5,
                        )


def test_gpu_filtered_receiver_nee_and_mis_match_cpu() raises:
    from test.rt.texture_filter_fixtures import (
        make_texture_plane,
        texture_camera,
    )
    from bajo.rt import CpuScene
    from bajo.rt.render_types import RenderSettings
    from bajo.rt.cpu.rgb import render_wavefront
    from bajo.rt.gpu import (
        prepare_gpu_scene,
        GpuRtRenderTarget,
        download_gpu_pixels,
    )
    from bajo.rt.gpu.rgb import enqueue_render_gpu

    var world = CpuScene[4, 4](make_texture_plane(True))
    var settings = RenderSettings(8, 6, 4, 29, max_depth=1)
    from bajo.rt.material_types import Integrator

    comptime for integrator in [Integrator.nee, Integrator.mis]:
        var cpu = render_wavefront[
            integrator, 4, 9, False, world_bvh_width=4, instance_bvh_width=4
        ](settings, texture_camera(), world)
        with DeviceContext() as ctx:
            var scene = prepare_gpu_scene[kind=.instances](
                ctx, world.scene_data()
            )
            var target = GpuRtRenderTarget(ctx, settings, texture_camera(), 17)
            enqueue_render_gpu[integrator](ctx, target, scene, settings)
            var gpu = download_gpu_pixels(ctx, target)
            for index in range(len(gpu)):
                for channel in range(3):
                    assert_almost_equal(
                        gpu[index][channel],
                        cpu.pixels[index][channel],
                        atol=1e-4,
                        rtol=1e-4,
                    )


def test_gpu_spectral_checker_render_matches_filtered_gray_reference() raises:
    from test.rt.texture_filter_fixtures import (
        make_texture_plane,
        texture_camera,
    )
    from bajo.rt import CpuScene
    from bajo.rt.render_types import RenderSettings
    from bajo.rt.gpu import (
        prepare_gpu_scene,
        GpuRtRenderTarget,
        download_gpu_pixels,
        enqueue_render_gpu,
    )

    var settings = RenderSettings(
        5, 3, 4, 27, max_depth=1, color_mode=.spectral
    )
    var reference = List[Float32]()
    for checker in [False, True]:
        var world = CpuScene[4, 4](make_texture_plane(checker))
        with DeviceContext() as ctx:
            var scene = prepare_gpu_scene[kind=.instances](
                ctx, world.scene_data()
            )
            scene.enable_spectral(ctx)
            var target = GpuRtRenderTarget(ctx, settings, texture_camera(), 9)
            enqueue_render_gpu[.path](ctx, target, scene, settings)
            var pixels = download_gpu_pixels(ctx, target)
            for index in range(len(pixels)):
                for channel in range(3):
                    if not checker:
                        reference.append(pixels[index][channel])
                    else:
                        assert_almost_equal(
                            pixels[index][channel],
                            reference[3 * index + channel],
                            atol=5e-5,
                            rtol=5e-5,
                        )


def _check_filtered_geometry[kind: GpuRtSceneKind]() raises:
    from test.rt.texture_filter_fixtures import (
        make_texture_plane,
        texture_camera,
    )
    from bajo.bvh.constants import PrimitiveKind
    from bajo.rt import CpuScene
    from bajo.rt.material_types import MaterialKind
    from bajo.rt.render_types import RenderSettings, RenderColorMode
    from bajo.rt.gpu import (
        prepare_gpu_scene,
        GpuRtRenderTarget,
        download_gpu_pixels,
        enqueue_render_gpu,
    )
    from bajo.rt.cpu.rgb import render_wavefront

    var shape = (
        PrimitiveKind.sphere if kind
        == .spheres else PrimitiveKind.triangle if kind
        == .triangles else PrimitiveKind.triangle_instance
    )
    for material in [
        MaterialKind.lambertian,
        MaterialKind.metal,
        MaterialKind.coated_diffuse,
    ]:
        for mode in [RenderColorMode.rgb, RenderColorMode.spectral]:
            var settings = RenderSettings(
                5, 3, 4, 71, max_depth=2, color_mode=mode
            )
            var reference = List[Float32]()
            for checker in [False, True]:
                var world = CpuScene[4, 4](
                    make_texture_plane(checker, material=material, shape=shape)
                )
                with DeviceContext() as ctx:
                    var scene = prepare_gpu_scene[kind](ctx, world.scene_data())
                    if mode == .spectral:
                        scene.enable_spectral(ctx)
                    var target = GpuRtRenderTarget(
                        ctx, settings, texture_camera(), 11
                    )
                    enqueue_render_gpu[.path](ctx, target, scene, settings)
                    var gpu = download_gpu_pixels(ctx, target)
                    for index in range(len(gpu)):
                        for channel in range(3):
                            if not checker:
                                reference.append(gpu[index][channel])
                            else:
                                assert_almost_equal(
                                    gpu[index][channel],
                                    reference[3 * index + channel],
                                    atol=2e-4,
                                    rtol=2e-4,
                                )
                    if mode == .rgb:
                        var cpu = render_wavefront[
                            .path,
                            4,
                            11,
                            False,
                            world_bvh_width=4,
                            instance_bvh_width=4,
                        ](settings, texture_camera(), world)
                        for index in range(len(gpu)):
                            for channel in range(3):
                                assert_almost_equal(
                                    gpu[index][channel],
                                    cpu.pixels[index][channel],
                                    atol=2e-4,
                                    rtol=2e-4,
                                )


def test_filtered_sphere_flat_triangle_and_instance_material_renders() raises:
    _check_filtered_geometry[.spheres]()
    _check_filtered_geometry[.triangles]()
    _check_filtered_geometry[.instances]()


def test_environment_primary_footprints_match_cpu_and_gray_spectral_reference() raises:
    from test.rt.texture_filter_fixtures import (
        make_texture_environment,
        texture_camera,
    )
    from bajo.rt import CpuScene
    from bajo.rt.render_types import RenderSettings, RenderColorMode
    from bajo.rt.gpu import (
        prepare_gpu_scene,
        GpuRtRenderTarget,
        download_gpu_pixels,
        enqueue_render_gpu,
    )
    from bajo.rt.cpu.rgb import render_wavefront

    for mode in [RenderColorMode.rgb, RenderColorMode.spectral]:
        var settings = RenderSettings(5, 3, 4, 51, max_depth=0, color_mode=mode)
        var reference = List[Float32]()
        for checker in [False, True]:
            var world = CpuScene[4, 4](make_texture_environment(checker))
            with DeviceContext() as ctx:
                var scene = prepare_gpu_scene[.spheres](ctx, world.scene_data())
                if mode == .spectral:
                    scene.enable_spectral(ctx)
                var target = GpuRtRenderTarget(
                    ctx, settings, texture_camera(), 11
                )
                enqueue_render_gpu[.mis](ctx, target, scene, settings)
                var gpu = download_gpu_pixels(ctx, target)
                for index in range(len(gpu)):
                    for channel in range(3):
                        if not checker:
                            reference.append(gpu[index][channel])
                        else:
                            assert_almost_equal(
                                gpu[index][channel],
                                reference[3 * index + channel],
                                atol=2e-4,
                                rtol=2e-4,
                            )
                        if mode == .rgb:
                            assert_almost_equal(
                                gpu[index][channel], Float32(0.5), atol=2e-4
                            )
                if mode == .rgb:
                    var cpu = render_wavefront[
                        .mis,
                        4,
                        11,
                        False,
                        world_bvh_width=4,
                        instance_bvh_width=4,
                    ](settings, texture_camera(), world)
                    for index in range(len(gpu)):
                        for channel in range(3):
                            assert_almost_equal(
                                gpu[index][channel],
                                cpu.pixels[index][channel],
                                atol=2e-4,
                            )
