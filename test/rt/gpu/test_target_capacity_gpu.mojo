"""Scene-sized target allocation preserves explicit bounds and pixel alignment."""

comptime TEST_FUNCTIONS = __functions_in_module()

from std.memory import bitcast
from std.testing import assert_equal, assert_true, assert_false, assert_raises
from max.gpu.host import DeviceContext
from bajo.rt.gpu.rgb import (
    GpuRtPreparedRenderer,
    enqueue_render_gpu,
    render_gpu,
    render_gpu_configured,
)
from bajo.rt.gpu.preview import GpuRtPreviewAccumulator
from bajo.rt.gpu.resources import GpuRtRenderTarget
from bajo.rt.wavefront_contract import WAVE_COUNTER, WAVE_STATUS
from bajo.viewer.accumulation import FrameAccumulator
from bajo.viewer.worker import CompletedFrame
from test.viewer.frame_fixtures import _frame
from bajo.benchmark.gpu_harness import GPU_RT_CAMERA
from bajo.rt.film import FilmResponse


from bajo.core import Point3f32, Vec3f32
from bajo.rt.gpu.resources import download_gpu_pixels, update_gpu_camera
from bajo.rt.gpu.render import (
    enqueue_render_gpu as enqueue_render_gpu_auto,
    render_gpu_configured as render_gpu_configured_auto,
)
from bajo.rt.gpu.prepared_renderer import (
    GpuRtPreparedRenderer as ModeAwareRenderer,
)
from test.rt.scene_fixtures import (
    _textured_instance_world,
    _sphere_scene_data,
    _triangle_scene_data,
)
from bajo.rt.gpu.config import (
    _gpu_rt_kernel_formats,
    GPU_RT_BVH_WIDE2_LEAF4,
    GpuRtSceneKind,
    GpuRtBvhFormat,
    GPU_RT_BVH_WIDE4,
    GPU_RT_BVH_CWBVH8,
    GPU_RT_BVH_TLAS4,
)
from bajo.rt.scene_data import SceneData
from bajo.rt import Camera, Color, RenderSettings, SceneBuilder
from bajo.rt.filter import ReconstructionFilter
from bajo.rt.wavefront_contract import WavePathFloatAbi, WaveShadowFloatAbi
from bajo.rt.gpu.queue_layout import GPU_SHADE_PLANES
from bajo.rt.gpu import prepare_gpu_scene


def _camera() -> Camera:
    return Camera.from_vfov(
        Point3f32[.WORLD](0.0, 0.0, 3.0),
        Point3f32[.WORLD](0.0, 0.0, 0.0),
        Vec3f32[.WORLD](0.0, 1.0, 0.0),
        45.0,
    )


def test_gpu_rgb_entry_points_reject_spectral_settings_before_mutation() raises:
    var builder = SceneBuilder()
    var matte = builder.add_lambertian(Color(0.5))
    builder.add_sphere(Point3f32[.WORLD](0), 1, matte)
    var data = builder^.finish()
    var settings = RenderSettings(3, 2, 2, UInt64(2026), 2)
    var camera = _camera()
    var spectral = settings.copy()
    spectral.color_mode = .SPECTRAL
    # Invalid mode must be rejected before target resizing or graph changes.
    spectral.image_width = 9
    with assert_raises(contains="RGB-only GPU rendering"):
        _ = GpuRtPreparedRenderer[.SPHERES](spectral, camera, data)
    with assert_raises(contains="RGB-only GPU rendering"):
        _ = render_gpu_configured[.SPHERES, .MIS](spectral, camera, data)
    with assert_raises(contains="RGB-only GPU rendering"):
        _ = render_gpu[.NORMALS](spectral, camera, data)

    var renderer = GpuRtPreparedRenderer[.SPHERES](settings, camera, data)
    _ = renderer.render[.MIS](settings, camera)
    _ = renderer.render[.MIS](settings, camera)
    assert_true(Bool(renderer._render_graph))
    with assert_raises(contains="RGB-only GPU rendering"):
        enqueue_render_gpu[.MIS](
            renderer.ctx, renderer.target, renderer.scene, spectral
        )
    with assert_raises(contains="RGB-only GPU rendering"):
        renderer.enqueue[.MIS](spectral)
    with assert_raises(contains="RGB-only GPU rendering"):
        _ = renderer.render[.MIS](spectral, camera)
    with assert_raises(contains="RGB-only GPU rendering"):
        _ = renderer.preview[.MIS](spectral, camera, 0)
    assert_equal(renderer.target.image_width, settings.image_width)
    assert_true(Bool(renderer._render_graph))
    assert_false(Bool(renderer.target.spectral))


def test_gpu_rgb_entry_points_match_mode_aware_rendering_and_replay() raises:
    var builder = SceneBuilder()
    var matte = builder.add_lambertian(Color(0.5))
    builder.add_sphere(Point3f32[.WORLD](0), 1, matte)
    var data = builder^.finish()
    var settings = RenderSettings(3, 2, 2, UInt64(2026), 2)
    var camera = _camera()
    var expected = render_gpu_configured_auto[.SPHERES, .MIS](
        settings, camera, data
    )
    var explicit_rgb = render_gpu_configured[.SPHERES, .MIS](
        settings, camera, data
    )
    assert_equal(explicit_rgb.pixels, expected.pixels)

    var rgb = GpuRtPreparedRenderer[.SPHERES](settings, camera, data)
    var auto = ModeAwareRenderer[.SPHERES](settings, camera, data)
    # Direct submission, graph creation, then replay in each interface.
    for _ in range(3):
        var actual = rgb.render[.MIS](settings, camera)
        var reference = auto.render[.MIS](settings, camera)
        assert_equal(actual.pixels, reference.pixels)
    enqueue_render_gpu_auto[.MIS](rgb.ctx, rgb.target, rgb.scene, settings)
    var general = download_gpu_pixels(rgb.ctx, rgb.target)
    assert_equal(general, expected.pixels)
    assert_true(Bool(rgb._render_graph))
    assert_true(Bool(auto._render_graph))


def test_gpu_scene_target_bounds_and_alignment() raises:
    var builder = SceneBuilder()
    var coat = builder.add_coated_diffuse(Color(0.6), 0.2, 1.5)
    builder.add_sphere(Point3f32[.WORLD](0.0), 1.0, coat)
    var data = builder^.finish()
    var settings = RenderSettings(17, 19, 3, UInt64(653), 4)
    var camera = _camera()
    with DeviceContext() as ctx:
        var scene = prepare_gpu_scene[.SPHERES](ctx, data)
        var full = scene.make_render_target(ctx, settings, camera)
        var bounded = scene.make_render_target(ctx, settings, camera, 100)
        assert_equal(full.arena.capacity, 17 * 19 * 3)
        assert_equal(bounded.arena.capacity, 99)
        assert_equal(
            len(full.arena.path_a.fields),
            WavePathFloatAbi.PLANES * full.arena.capacity,
        )
        assert_equal(
            len(full.arena.shade.fields),
            GPU_SHADE_PLANES * full.arena.capacity,
        )
        assert_equal(
            len(bounded.arena.shadow.fields),
            WaveShadowFloatAbi.PLANES * bounded.arena.capacity,
        )
        var tiny_settings = RenderSettings(2, 3, 17, UInt64(659), 4)
        var tiny = scene.make_render_target(ctx, tiny_settings, camera, 1)
        assert_equal(tiny.arena.capacity, 17)
        var whole = scene.make_render_target(ctx, tiny_settings, camera)
        assert_equal(whole.arena.capacity, 102)


def test_gpu_prepared_renderer_resizes_and_replays() raises:
    var builder = SceneBuilder()
    var coat = builder.add_coated_diffuse(Color(0.6), 0.2, 1.5)
    builder.add_sphere(Point3f32[.WORLD](0.0), 1.0, coat)
    var data = builder^.finish()
    var camera = _camera()
    var initial = RenderSettings(17, 13, 3, UInt64(677), 4)
    var renderer = GpuRtPreparedRenderer[.SPHERES](initial, camera, data)
    assert_equal(renderer.target.arena.capacity, 17 * 13 * 3)
    for width, height in [(11, 7), (19, 17)]:
        var resized = RenderSettings(width, height, 3, UInt64(677), 4)
        var actual = renderer.render[.NORMALS](resized, camera)
        assert_equal(renderer.target.arena.capacity, width * height * 3)
        var expected = render_gpu_configured[
            kind=.SPHERES, integrator=.NORMALS
        ](resized, camera, data)
        var repeated = renderer.render[.NORMALS](resized, camera)
        assert_equal(actual.pixels, expected.pixels)
        assert_equal(repeated.pixels, actual.pixels)


def test_gpu_prepared_graph_replay_tracks_camera_sampling_film_and_integrator() raises:
    var builder = SceneBuilder()
    var coat = builder.add_coated_diffuse(Color(0.6, 0.3, 0.2), 0.2, 1.5)
    builder.add_sphere(Point3f32[.WORLD](0.0), 1.0, coat)
    var data = builder^.finish()
    var camera = _camera()
    var settings = RenderSettings(
        8, 5, 2, UInt64(701), 6, sample_sequence_length=8
    )
    var renderer = GpuRtPreparedRenderer[.SPHERES](settings, camera, data)
    var expected_target = renderer.scene.make_render_target(
        renderer.ctx, settings, camera
    )
    for phase in range(20):
        if phase == 1:
            camera = Camera.from_vfov(
                Point3f32[.WORLD](0.5, 0.0, 3.0),
                Point3f32[.WORLD](0.0),
                Vec3f32[.WORLD](0.0, 1.0, 0.0),
                50.0,
            )
        elif phase == 2:
            settings.rng_seed = UInt64(709)
        elif phase == 3:
            settings.max_depth = 3
        elif phase == 4:
            settings.sampler = .OWEN_SOBOL
        elif phase == 5:
            settings.sample_offset = 2
        elif phase == 6:
            settings.sample_sequence_length = 16
        elif phase == 7:
            settings.film.exposure = 0.5
            settings.film.red = Color(0.0, 1.0, 0.0)
        elif phase == 8:
            renderer.target = renderer.scene.make_render_target(
                renderer.ctx, settings, camera, 6
            )
        elif phase == 9:
            renderer.scene.environment_scale_x *= 0.5
        elif phase == 10:
            renderer.scene.environment_world_to_light.m01 = -0.0
        elif phase == 11:
            renderer.invalidate_graph()
        elif phase == 12:
            settings.film.max_component_value = 0.2
        elif phase == 13:
            settings.film.sensor_green = Color(7.0, 0.0, 0.0)
        elif phase == 14:
            settings.filter = ReconstructionFilter.gaussian(1.5, 0.75, 0.35)
        elif phase == 15:
            settings.filter = ReconstructionFilter(x_radius=1.25)
        elif phase == 16:
            settings.filter = ReconstructionFilter.triangle()
        elif phase == 17:
            settings.sampler = .Z_SOBOL
        elif phase == 18:
            settings.sample_offset = 4
        elif phase == 19:
            settings.sample_sequence_length = 32
        update_gpu_camera(renderer.ctx, renderer.target, camera)
        update_gpu_camera(renderer.ctx, expected_target, camera)
        enqueue_render_gpu[.MIS](
            renderer.ctx, expected_target, renderer.scene, settings
        )
        var expected = download_gpu_pixels(renderer.ctx, expected_target)
        for repeat in range(3):
            renderer.enqueue[.MIS](settings)
            if repeat == 0 and phase != 1 and phase != 5 and phase != 18:
                assert_false(Bool(renderer._render_graph))
            var actual = download_gpu_pixels(renderer.ctx, renderer.target)
            assert_equal(actual, expected)
        assert_true(Bool(renderer._render_graph))
    # Estimator switches must invalidate graphs even when tracing is shared.
    for switch_index in range(4):
        if switch_index % 2 == 0:
            enqueue_render_gpu[.NEE](
                renderer.ctx, expected_target, renderer.scene, settings
            )
        else:
            enqueue_render_gpu[.MIS](
                renderer.ctx, expected_target, renderer.scene, settings
            )
        var direct_expected = download_gpu_pixels(renderer.ctx, expected_target)
        for repeat in range(3):
            if switch_index % 2 == 0:
                renderer.enqueue[.NEE](settings)
            else:
                renderer.enqueue[.MIS](settings)
            if repeat == 0:
                assert_false(Bool(renderer._render_graph))
            assert_equal(
                download_gpu_pixels(renderer.ctx, renderer.target),
                direct_expected,
            )
        assert_true(Bool(renderer._render_graph))

    enqueue_render_gpu[.PATH](
        renderer.ctx, expected_target, renderer.scene, settings
    )
    var path_expected = download_gpu_pixels(renderer.ctx, expected_target)
    for _ in range(3):
        renderer.enqueue[.PATH](settings)
        assert_equal(
            download_gpu_pixels(renderer.ctx, renderer.target), path_expected
        )
    assert_true(Bool(renderer._render_graph))
    # Progressive offsets reuse the captured launch sequence.
    for offset in [4, 6, 8]:
        settings.sample_offset = offset
        renderer.enqueue[.PATH](settings)
        var progressive = download_gpu_pixels(renderer.ctx, renderer.target)
        enqueue_render_gpu[.PATH](
            renderer.ctx, expected_target, renderer.scene, settings
        )
        assert_equal(
            progressive, download_gpu_pixels(renderer.ctx, expected_target)
        )
        assert_true(Bool(renderer._render_graph))


def test_gpu_prepared_graph_replays_textured_instances() raises:
    var world = _textured_instance_world[True]()
    var camera = _camera()
    var settings = RenderSettings(8, 5, 2, UInt64(719), 5)
    var renderer = GpuRtPreparedRenderer[.INSTANCES](
        settings, camera, world.scene_data()
    )
    var expected = render_gpu_configured[kind=.INSTANCES, integrator=.MIS](
        settings, camera, world.scene_data()
    )
    for _ in range(3):
        assert_equal(
            renderer.render[.MIS](settings, camera).pixels, expected.pixels
        )
    assert_true(Bool(renderer._render_graph))


def test_gpu_preview_weights_reset_tails_and_failed_work() raises:
    with DeviceContext() as ctx:
        for count in [1, 3, 7, 17, 65, 4096]:
            var target = GpuRtRenderTarget(
                ctx,
                RenderSettings(count, 1, 1, 2026, 1),
                materialize[GPU_RT_CAMERA](),
            )
            var status = ctx.enqueue_create_host_buffer[.uint32](
                WAVE_COUNTER.COUNT
            )
            status.as_span().fill(0)
            status.enqueue_copy_to(target.arena.counters)
            var gpu = GpuRtPreviewAccumulator(ctx, count)
            var cpu = FrameAccumulator()
            var input = ctx.enqueue_create_host_buffer[.float32](count * 3)
            for phase in range(6):
                if phase == 3:
                    cpu.reset()
                var samples = (phase * 2 + 1) % 7 + 1
                var frame = _frame(count, samples, cpu.generation, phase)
                _ = cpu.add(frame)
                input.as_span().copy_from(
                    ImmSpan(
                        unsafe_ptr=frame.pixels.unsafe_ptr().unsafe_bitcast[
                            Float32
                        ](),
                        length=count * 3,
                    )
                )
                input.enqueue_copy_to(target.pixels)
                var rgba = gpu.add(ctx, target, cpu.generation, samples)
                assert_equal(gpu.samples, cpu.samples)
                assert_equal(gpu.batches, cpu.batches)
                for i in range(len(rgba)):
                    assert_equal(rgba[i], cpu.rgba[i])
                var linear = gpu.linear_pixels()
                for i in range(count):
                    for axis in range(3):
                        assert_equal(
                            bitcast[.uint32](linear[i][axis]),
                            bitcast[.uint32](
                                cpu.linear[i][axis] / Float32(cpu.samples)
                            ),
                        )
                with gpu.sums.map_to_host() as actual:
                    for i in range(count):
                        for axis in range(3):
                            assert_equal(
                                bitcast[.uint32](actual[i * 3 + axis]),
                                bitcast[.uint32](cpu.linear[i][axis]),
                            )
            status.as_span()[WAVE_COUNTER.STATUS] = WAVE_STATUS.SHADOW_OVERFLOW
            status.enqueue_copy_to(target.arena.counters)
            var rejected = False
            try:
                _ = gpu.add(ctx, target, cpu.generation + 1, 1)
            except:
                rejected = True
            assert_true(rejected)
            assert_equal(gpu.generation, cpu.generation)
            assert_equal(gpu.samples, cpu.samples)
            with gpu.sums.map_to_host() as actual:
                for i in range(count):
                    for axis in range(3):
                        assert_equal(
                            bitcast[.uint32](actual[i * 3 + axis]),
                            bitcast[.uint32](cpu.linear[i][axis]),
                        )


def test_gpu_preview_preserves_weights_across_batch_size_changes_and_resize() raises:
    var data = _textured_instance_world[True]()
    var settings = RenderSettings(11, 7, 1, 2026, 3, sample_sequence_length=32)
    var camera = _camera()
    var rgb = GpuRtPreparedRenderer[.INSTANCES](
        settings, camera, data.scene_data()
    )
    var preview = GpuRtPreparedRenderer[.INSTANCES](
        settings, camera, data.scene_data()
    )
    var cpu = FrameAccumulator()
    var display = FrameAccumulator()
    for phase in range(5):
        settings.samples_per_pixel = phase + 1
        settings.sample_offset = phase * 5
        if phase == 3:
            cpu.reset()
            display.reset()
            settings.image_width = 13
        var result = rgb.render[.MIS](settings, camera)
        var frame = CompletedFrame(result^, cpu.generation, settings)
        assert_true(cpu.add(frame))
        var device_result = preview.preview[.MIS](
            settings, camera, cpu.generation
        )
        var gpu_frame = CompletedFrame.from_preview(
            device_result^, cpu.generation, settings
        )
        assert_true(display.add(gpu_frame))
        assert_equal(display.samples, cpu.samples)
        assert_equal(display.batches, cpu.batches)
        assert_equal(len(display.rgba), len(cpu.rgba))
        for i in range(len(cpu.rgba)):
            assert_equal(display.rgba[i], cpu.rgba[i])
        var linear = preview.preview_pixels(cpu.generation)
        for i in range(len(linear)):
            for axis in range(3):
                assert_equal(
                    bitcast[.uint32](linear[i][axis]),
                    bitcast[.uint32](
                        cpu.linear[i][axis] / Float32(cpu.samples)
                    ),
                )
        with assert_raises():
            _ = preview.preview_pixels(cpu.generation + 100)


def test_gpu_sample_film_matches_across_sample_chunks() raises:
    var builder = SceneBuilder()
    var matte = builder.add_lambertian(Color(0.5))
    builder.add_sphere(Point3f32[.WORLD](0, 0, -1), 0.5, matte)
    var data = builder^.finish()
    var camera = _camera()
    with DeviceContext() as ctx:
        var scene = prepare_gpu_scene[.SPHERES](ctx, data)
        for samples in [1, 3, 4]:
            var settings = RenderSettings(7, 5, samples, 2026, 3)
            var reference = scene.make_render_target(ctx, settings, camera)
            var candidate = scene.make_render_target(ctx, settings, camera, 12)
            settings.film = FilmResponse(
                1.25,
                Color(0.9, 0.1, 0.03),
                Color(0.04, 0.8, 0.06),
                Color(0.02, 0.07, 1.1),
            )
            enqueue_render_gpu[.MIS](ctx, reference, scene, settings)
            enqueue_render_gpu[.MIS](ctx, candidate, scene, settings)
            var expected = download_gpu_pixels(ctx, reference)
            var actual = download_gpu_pixels(ctx, candidate)
            for i in range(len(expected)):
                for axis in range(3):
                    assert_equal(
                        bitcast[.uint32](actual[i][axis]),
                        bitcast[.uint32](expected[i][axis]),
                    )


def _assert_unused_geometry_formats[
    kind: GpuRtSceneKind
](data: SceneData) raises:
    var settings = RenderSettings(5, 4, 2, UInt64(2026), 2)
    var camera = _camera()
    var expected = render_gpu_configured[kind, .NORMALS](settings, camera, data)
    # Change only layouts for geometry that is absent. Present geometry keeps
    # its actual format and both owners must submit the same tracing behavior.
    var actual = render_gpu_configured[
        kind,
        .NORMALS,
        sphere_format=GPU_RT_BVH_WIDE4 if kind.has_spheres() else GpuRtBvhFormat(
            8, 4, .WIDE
        ),
        triangle_format=GPU_RT_BVH_CWBVH8 if kind.has_triangles() else GPU_RT_BVH_WIDE4,
        tlas_format=GPU_RT_BVH_TLAS4 if kind.has_instances() else GPU_RT_BVH_WIDE4,
        blas_format=GPU_RT_BVH_CWBVH8 if kind.has_instances() else GPU_RT_BVH_WIDE4,
    ](settings, camera, data)
    assert_equal(len(actual.pixels), 20)
    assert_equal(actual.pixels, expected.pixels)


def test_gpu_canonical_format_key_identity() raises:
    comptime Default = _gpu_rt_kernel_formats[.SPHERES]
    comptime ChangedUnused = _gpu_rt_kernel_formats[
        .SPHERES,
        GPU_RT_BVH_WIDE4,
        GPU_RT_BVH_WIDE4,
        GPU_RT_BVH_WIDE4,
        GPU_RT_BVH_WIDE4,
    ]
    comptime ChangedPresent = _gpu_rt_kernel_formats[
        .SPHERES, GPU_RT_BVH_WIDE2_LEAF4
    ]
    comptime assert Default == ChangedUnused
    comptime assert Default != ChangedPresent


def test_gpu_unused_geometry_formats_preserve_pixels() raises:
    _assert_unused_geometry_formats[.SPHERES](_sphere_scene_data())
    _assert_unused_geometry_formats[.TRIANGLES](_triangle_scene_data())
    var instances = _textured_instance_world()
    _assert_unused_geometry_formats[.INSTANCES](instances.scene_data())
