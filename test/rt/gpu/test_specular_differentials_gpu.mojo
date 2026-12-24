"""Device optical derivatives and rendered reflected/refracted footprints."""

comptime TEST_FUNCTIONS = __functions_in_module()

from bajo.rt.filter import FilterView
from max.gpu import global_idx
from max.gpu.host import DeviceContext
from std.testing import assert_equal, assert_almost_equal, assert_true
from bajo.core import Point3f32, Vec3f32, Rayf32, reflect
from bajo.core.color import Color
from bajo.rt import CpuScene, SceneData, RenderSettings
from bajo.rt.render_types import SamplingConfig, RenderColorMode
from bajo.rt.texture_footprint import RayDifferentials, TextureRayContext
from bajo.rt.texture_path_state import TexturePathLayout, TexturePathView
from bajo.rt.gpu.config import GpuRtSceneKind, _gpu_rt_kernel_formats
from bajo.rt.gpu.views import GpuRtSceneView
from bajo.rt.gpu.surface_query import gpu_trace_surface
from bajo.rt.continuation import finish_continuation
from bajo.rt.shading import _sample_dielectric
from bajo.rt.shading_types import BsdfSample
from bajo.rt.gpu import (
    prepare_gpu_scene,
    GpuRtRenderTarget,
    download_gpu_pixels,
    enqueue_render_gpu,
)
from test.rt.specular_fixtures import (
    attributed_specular_mesh,
    specular_scene,
    specular_camera,
    reflected_camera,
)


def _geometry_kernel[
    kind: GpuRtSceneKind, transmitted: Bool
](
    scene: GpuRtSceneView,
    fields: MutPointer[Float32, MutUnsafeUntrackedOrigin],
    output: MutPointer[Float32, MutUnsafeUntrackedOrigin],
):
    var index = global_idx.x
    if index >= 32:
        return
    var id = UInt32(900 + 31 - index)
    var storage = TexturePathView(fields, 32, 900)
    var x = Float32(0.2) + Float32(index) / 10000
    var y = Float32(-0.1)
    comptime if kind == .spheres:
        if index == 0:
            x = 0
            y = 0
    var ray = Rayf32[.world](
        Point3f32[.world](x, y, 3),
        Vec3f32[.world](0, 0, -1),
    )
    var zero = Vec3f32[.world](0)
    storage.store_ray(
        id,
        RayDifferentials[1](
            Vec3f32[.world](0.1, 0, 0),
            Vec3f32[.world](0, 0.1, 0),
            zero,
            zero,
            True,
        ),
        SIMD[.bool, 1](True),
    )
    var sampling = SamplingConfig(
        0, .independent, 1, 0, 1, 32, textures=storage, filter=FilterView()
    )
    comptime Formats = _gpu_rt_kernel_formats[kind]
    var hit, _ = gpu_trace_surface[.path, kind, Formats](
        scene, ray, sampling, id, 0, 32, guide_context=TextureRayContext[1, _]()
    )
    var sample = BsdfSample[1](
        reflect(ray.d, hit.normal), Color(1), 1, True, hit.hit
    )
    comptime if transmitted:
        sample = _sample_dielectric(
            ray.d, hit.normal, Float32(1.5), hit.front_face, Float32(0.99)
        )
    var finished = finish_continuation(
        id,
        ray.o,
        ray.d,
        hit.t,
        Color(1),
        UInt32(0),
        sample,
        hit.hit,
        sampling,
        UInt32(1),
    )
    var continued = storage.context(id, SIMD[.bool, 1](True)).rays
    for c in range(3):
        output.unsafe_offset(16 * index + c)[] = hit.normal[c]
        output.unsafe_offset(
            16 * index + 3 + c
        )[] = hit.shading_differentials.normal_dx[c]
        output.unsafe_offset(
            16 * index + 6 + c
        )[] = hit.shading_differentials.normal_dy[c]
        output.unsafe_offset(16 * index + 9 + c)[] = continued.direction_dx[c]
        output.unsafe_offset(16 * index + 12 + c)[] = continued.direction_dy[c]
    output.unsafe_offset(16 * index + 15)[] = Float32(
        continued.valid[0] and finished.active[0]
    )


def _compare_geometry[
    kind: GpuRtSceneKind, transmitted: Bool
](var data: SceneData) raises:
    with DeviceContext() as ctx:
        var scene = prepare_gpu_scene[kind](ctx, data)
        var world = CpuScene[4, 4](data^)
        ref materials = world.scene_data().surfaces()
        var fields = ctx.enqueue_create_buffer[.float32](
            32 * TexturePathLayout.planes
        )
        var output = ctx.enqueue_create_buffer[.float32](32 * 16)
        ctx.enqueue_function[_geometry_kernel[kind, transmitted]](
            scene.view(), fields, output, grid_dim=1, block_dim=32
        )
        with output.map_to_host() as values:
            for index in range(32):
                var x = Float32(0.2) + Float32(index) / 10000
                var y = Float32(-0.1)
                comptime if kind == .spheres:
                    if index == 0:
                        x = 0
                        y = 0
                var ray = Rayf32[.world](
                    Point3f32[.world](x, y, 3),
                    Vec3f32[.world](0, 0, -1),
                )
                var zero = Vec3f32[.world](0)
                var differential = RayDifferentials[1](
                    Vec3f32[.world](0.1, 0, 0),
                    Vec3f32[.world](0, 0.1, 0),
                    zero,
                    zero,
                    True,
                )
                var context = TextureRayContext[1, _](differential)
                var hit = world.trace_surface(ray, texture_context=context)
                var normal = materials.shading_normal(
                    hit.surface,
                    hit.normal,
                    hit.uv_u,
                    hit.uv_v,
                    SIMD[.bool, 1](True),
                    hit.dpdu,
                    hit.front_face,
                    hit.footprint,
                )
                var derivatives = materials.shading_normal_differentials(
                    hit.surface,
                    hit.normal,
                    normal,
                    hit.uv_u,
                    hit.uv_v,
                    hit.dpdu,
                    hit.front_face,
                    hit.footprint,
                    hit.shading_differentials,
                    SIMD[.bool, 1](True),
                )
                var positions = context.surface(
                    ray, hit.t, hit.geometric_normal, hit.dpdu, hit.dpdv
                )
                var sample = BsdfSample[1](
                    reflect(ray.d, normal), Color(1), 1, True, hit.hit
                )
                comptime if transmitted:
                    sample = _sample_dielectric(
                        ray.d,
                        normal,
                        Float32(1.5),
                        hit.front_face,
                        Float32(0.99),
                    )
                var expected = differential.specular(
                    ray.d,
                    sample.direction,
                    normal,
                    derivatives.normal_dx,
                    derivatives.normal_dy,
                    positions.position_dx,
                    positions.position_dy,
                    sample.relative_eta,
                    sample.delta,
                )
                if not expected.valid[0]:
                    assert_equal(values[16 * index + 15], Float32(0))
                    for channel in range(3):
                        assert_almost_equal(
                            values[16 * index + channel],
                            normal[channel],
                            atol=2e-5,
                        )
                    continue
                for channel in range(3):
                    assert_almost_equal(
                        values[16 * index + channel], normal[channel], atol=2e-5
                    )
                    assert_almost_equal(
                        values[16 * index + 3 + channel],
                        derivatives.normal_dx[channel],
                        atol=2e-5,
                    )
                    assert_almost_equal(
                        values[16 * index + 6 + channel],
                        derivatives.normal_dy[channel],
                        atol=2e-5,
                    )
                    assert_almost_equal(
                        values[16 * index + 9 + channel],
                        expected.direction_dx[channel],
                        atol=5e-5,
                    )
                    assert_almost_equal(
                        values[16 * index + 12 + channel],
                        expected.direction_dy[channel],
                        atol=5e-5,
                    )
                assert_equal(values[16 * index + 15], Float32(1))


def test_device_optics_with_curved_mapped_and_mirrored_vertex_normals() raises:
    comptime for transmitted in [False, True]:
        for mapped in [False, True]:
            for mirrored in [False, True]:
                _compare_geometry[.instances, transmitted](
                    attributed_specular_mesh(mirrored, mapped)
                )
            _compare_geometry[.spheres, transmitted](
                specular_scene(True, curved=True, normal_map=mapped)
            )


def test_device_mirror_matches_reflected_camera_rgb_and_spectral() raises:
    from bajo.rt.cpu import render_wavefront

    for mode in [RenderColorMode.rgb, RenderColorMode.spectral]:
        var settings = RenderSettings(
            9, 7, 2, 71, max_depth=1, color_mode=mode, sample_sequence_length=16
        )
        var reference = CpuScene[4, 4](
            specular_scene(False, reference=True, noise=True)
        )
        var expected = render_wavefront[
            .path, 4, 11, False, world_bvh_width=4, instance_bvh_width=4
        ](settings, reflected_camera(), reference)
        with DeviceContext() as ctx:
            var scene = prepare_gpu_scene[.triangles](
                ctx, specular_scene(False, noise=True)
            )
            if mode == .spectral:
                scene.enable_spectral(ctx)
            var target = GpuRtRenderTarget(ctx, settings, specular_camera(), 11)
            enqueue_render_gpu[.path](ctx, target, scene, settings)
            var actual = download_gpu_pixels(ctx, target)
            for i in range(len(actual)):
                for channel in range(3):
                    assert_almost_equal(
                        actual[i][channel],
                        expected.pixels[i][channel],
                        atol=3e-4,
                        rtol=3e-4,
                    )
            assert_true(Bool(target.texture_state))
            with target.texture_state.value().map_to_host() as state:
                var capacity = target.arena.capacity
                var last_count = (target.sample_count - 1) % capacity + 1
                for i in range(last_count):
                    assert_equal(
                        state[TexturePathLayout.valid * capacity + i],
                        Float32(1),
                    )


def _check_glass_render[kind: GpuRtSceneKind]() raises:
    var curved = kind == .spheres
    for mode in [RenderColorMode.rgb, RenderColorMode.spectral]:
        var settings = RenderSettings(7, 5, 4, 23, max_depth=4, color_mode=mode)
        var reference = List[Float32]()
        for checker in [False, True]:
            with DeviceContext() as ctx:
                var scene = prepare_gpu_scene[kind](
                    ctx, specular_scene(True, checker=checker, curved=curved)
                )
                if mode == .spectral:
                    scene.enable_spectral(ctx)
                var target = GpuRtRenderTarget(
                    ctx, settings, specular_camera(), 13
                )
                enqueue_render_gpu[.path](ctx, target, scene, settings)
                var pixels = download_gpu_pixels(ctx, target)
                for i in range(len(pixels)):
                    for channel in range(3):
                        if not checker:
                            reference.append(pixels[i][channel])
                        else:
                            assert_almost_equal(
                                pixels[i][channel],
                                reference[3 * i + channel],
                                atol=3e-4,
                                rtol=3e-4,
                            )


def test_device_glass_plane_and_sphere_filter_transmitted_environment() raises:
    _check_glass_render[.triangles]()
    _check_glass_render[.spheres]()
