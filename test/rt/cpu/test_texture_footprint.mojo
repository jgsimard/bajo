"""Independent tangent-plane, UV chart and camera-footprint references."""

comptime TEST_FUNCTIONS = __functions_in_module()

from std.testing import assert_equal, assert_almost_equal, assert_true
from std.utils.numerics import isfinite
from bajo.core import Point3, Vec3, Ray, Point3f32, Vec3f32, Rayf32
from bajo.core.camera import Camera
from bajo.rt.texture_footprint import (
    RayDifferentials,
    TextureRayContext,
    differential_sample_spacing,
)


def test_equal_area_footprints_unfold_edges_and_corners() raises:
    from bajo.rt.environment_footprint import unfold_environment_uv
    from bajo.core.mappings import SquareUV

    var center = SquareUV[1](0.001, 0.25)
    var delta = unfold_environment_uv(center, SquareUV[1](0.001, 0.75))
    assert_almost_equal(delta.u, Float32(-0.002), atol=1e-7)
    assert_almost_equal(delta.v, Float32(0), atol=1e-7)
    delta = unfold_environment_uv(
        SquareUV[1](0.001, 0.001), SquareUV[1](0.999, 0.999)
    )
    assert_almost_equal(delta.u, Float32(-0.002), atol=1e-7)
    assert_almost_equal(delta.v, Float32(-0.002), atol=1e-7)


def test_primary_environment_filtering_matches_spatial_average() raises:
    from test.rt.texture_filter_fixtures import (
        make_texture_environment,
        texture_camera,
    )
    from bajo.rt import CpuScene
    from bajo.rt.render_types import RenderSettings
    from bajo.rt.cpu.rgb import render_wavefront

    var world = CpuScene[4, 4](make_texture_environment(True))
    var settings = RenderSettings(7, 5, 4, 57, max_depth=0)
    comptime for width in [1, 4, 16]:
        var result = render_wavefront[
            .path, width, 11, False, world_bvh_width=4, instance_bvh_width=4
        ](settings, texture_camera(), world)
        for pixel in result.pixels:
            for channel in range(3):
                assert_almost_equal(pixel[channel], Float32(0.5), atol=2e-4)


def test_environment_mis_density_uses_base_texels_with_uniform_support() raises:
    from test.rt.texture_filter_fixtures import (
        make_texture_environment,
        texture_camera,
    )
    from bajo.rt import CpuScene
    from bajo.rt.common import (
        environment_light_pdf,
        filtered_environment_radiance,
    )
    from bajo.rt.cpu.lighting import _environment_miss_weight
    from bajo.core.mappings import equal_area_square_to_sphere
    from bajo.rt.material_types import Integrator
    from std.math import pi

    var world = CpuScene[4, 4](make_texture_environment(True))
    ref data = world.scene_data()
    var camera = texture_camera()
    var context = TextureRayContext[1](
        camera=Pointer(to=camera)
        .unsafe_mut_cast[False]()
        .unsafe_origin_cast[ImmUnsafeUntrackedOrigin](),
        angular_step=0.5,
    )
    for white in [False, True]:
        var direction = equal_area_square_to_sphere[.world, 1](
            (Float32(8 + Int(white)) + 0.5) / 256, Float32(16.5) / 256
        )
        var pdf = environment_light_pdf(
            data.environment(),
            data.surfaces(),
            data.environment_weight(),
            data.total_light_weight(),
            direction,
        )
        var expected = Float32(3 if white else 1) / (8 * pi)
        assert_almost_equal(pdf, expected, atol=2e-6)
        var radiance = filtered_environment_radiance(
            data.environment(), data.surfaces(), direction, context
        )
        assert_almost_equal(radiance.x, Float32(0.5), atol=2e-4)
        var weight = _environment_miss_weight(
            Integrator.mis,
            world,
            direction,
            1,
            Float32(0.2),
            SIMD[.bool, 1](False),
        )
        assert_almost_equal(
            weight, 0.04 / (0.04 + expected * expected), atol=2e-6
        )

    _ = camera


def test_filtered_environment_sampler_covers_dark_texels_without_losing_energy() raises:
    from test.rt.texture_filter_fixtures import (
        make_texture_environment,
        texture_camera,
    )
    from bajo.rt import CpuScene
    from bajo.rt.cpu.lighting import _sample_environment_candidate
    from bajo.rt.shading_types import ShadingPoint
    from std.math import pi

    var world = CpuScene[4, 4](make_texture_environment(True))
    var camera = texture_camera()
    var context = TextureRayContext[1](
        camera=Pointer(to=camera)
        .unsafe_mut_cast[False]()
        .unsafe_origin_cast[ImmUnsafeUntrackedOrigin](),
        angular_step=0.5,
    )
    var point = ShadingPoint[1](
        Point3f32[.world](0), Vec3f32[.world](0, 0, 1), True
    )
    var integral = Float64(0)
    var uniform_dark = 0
    for index in range(4096):
        var sample = _sample_environment_candidate(
            world,
            point,
            (Float32(index) + 0.5) / 4096,
            Float32(0.37),
            Float32(0.61),
            SIMD[.bool, 1](True),
            environment_context=context,
        )
        assert_true(sample.valid[0])
        assert_almost_equal(sample.emission.x, Float32(0.5), atol=2e-4)
        uniform_dark += Int(sample.light_pdf < Float32(1) / (4 * pi))
        integral += Float64(sample.emission.x / sample.light_pdf)
    assert_true(uniform_dark > 900 and uniform_dark < 1150)
    assert_almost_equal(integral / 4096, Float64(2 * pi), atol=0.03)

    _ = camera


def test_ray_differentials_match_independent_plane_intersections() raises:
    comptime for width in [1, 4, 16]:
        var ray = Ray[.float32, .world, width](
            Point3[.float32, .world, width](100, -200, 0),
            Vec3[.float32, .world, width](0.1, 0.2, -1),
        )
        var ox = Vec3[.float32, .world, width](0.03, 0.02, 0.01)
        var oy = Vec3[.float32, .world, width](-0.01, 0.04, -0.02)
        var dx = Vec3[.float32, .world, width](0.02, 0.01, 0.005)
        var dy = Vec3[.float32, .world, width](-0.01, 0.03, -0.002)
        var differential = RayDifferentials[width](
            ox, oy, dx, dy, SIMD[.bool, width](fill=True)
        )
        var result = differential.surface(
            ray,
            SIMD[.float32, width](3),
            Vec3[.float32, .world, width](0, 0, 1),
            Vec3[.float32, .world, width](2, 0, 0),
            Vec3[.float32, .world, width](0.4, 3, 0),
        )
        var px = ray.o + ox + (ray.d + dx) * ((-3 - ox.z) / (ray.d.z + dx.z))
        var py = ray.o + oy + (ray.d + dy) * ((-3 - oy.z) / (ray.d.z + dy.z))
        var center = ray.at(SIMD[.float32, width](3))
        var x = px - center
        var y = py - center
        for lane in range(width):
            assert_almost_equal(
                result.position_dx.x[lane], x.x[lane], atol=2e-5
            )
            assert_almost_equal(
                result.position_dx.y[lane], x.y[lane], atol=2e-5
            )
            assert_almost_equal(
                result.position_dx.z[lane], Float32(0), atol=1e-6
            )
            assert_almost_equal(
                result.footprint.dvdx[lane], x.y[lane] / 3, atol=1e-5
            )
            assert_almost_equal(
                result.footprint.dudx[lane],
                (x.x[lane] - 0.4 * x.y[lane] / 3) / 2,
                atol=1e-5,
            )
            assert_almost_equal(
                result.footprint.dvdy[lane], y.y[lane] / 3, atol=1e-5
            )
            assert_almost_equal(
                result.footprint.dudy[lane],
                (y.x[lane] - 0.4 * y.y[lane] / 3) / 2,
                atol=1e-5,
            )


def test_degenerate_chart_and_absent_differentials_have_zero_uv_changes() raises:
    var ray = Rayf32[.world](Point3f32[.world](0), Vec3f32[.world](0, 0, -1))
    var zero = Vec3f32[.world](0)
    var valid = RayDifferentials[1](
        zero,
        zero,
        Vec3f32[.world](0.01, 0, 0),
        Vec3f32[.world](0, 0.01, 0),
        True,
    )
    var result = valid.surface(
        ray, Float32(1), Vec3f32[.world](0, 0, 1), zero, zero
    )
    assert_equal(result.footprint.dudx, Float32(0))
    var absent = RayDifferentials[1]().surface(
        ray, Float32(1), Vec3f32[.world](0, 0, 1), zero, zero
    )
    assert_equal(absent.footprint.dudx, Float32(0))
    assert_equal(absent.footprint.dvdy, Float32(0))


def test_camera_fallback_remains_defined_outside_the_view_volume() raises:
    var camera = Camera.from_vfov(
        Point3f32[.world](0),
        Point3f32[.world](0, 0, -1),
        Vec3f32[.world](0, 1, 0),
        90,
    )
    var context = TextureRayContext[1](
        camera=Pointer(to=camera)
        .unsafe_mut_cast[False]()
        .unsafe_origin_cast[ImmUnsafeUntrackedOrigin](),
        angular_step=0.02,
    )
    for side in [-1, 1]:
        var ray = Rayf32[.world](
            Point3f32[.world](0), Vec3f32[.world](0, 0, Float32(side))
        )
        var result = context.surface(
            ray,
            Float32(5),
            Vec3f32[.world](0, 0, 1),
            Vec3f32[.world](1, 0, 0),
            Vec3f32[.world](0, 1, 0),
        )
        assert_almost_equal(abs(result.footprint.dudx), Float32(0.1), atol=1e-6)
        assert_almost_equal(abs(result.footprint.dvdy), Float32(0.1), atol=1e-6)
        assert_true(isfinite(result.footprint.dudx)[0])
    _ = camera
    assert_equal(differential_sample_spacing(1), Float32(1))
    assert_equal(differential_sample_spacing(16), Float32(0.25))
    assert_equal(differential_sample_spacing(256), Float32(0.125))


def test_path_texture_state_survives_reordering_and_masks_chunk_padding() raises:
    from bajo.rt.texture_path_state import TexturePathView, TexturePathLayout
    from bajo.rt.texture_footprint import SurfaceDifferentials
    from bajo.core.texture_filter import TextureFootprint

    var storage = List[Float32](length=11 * TexturePathLayout.planes, fill=-99)
    var view = TexturePathView(
        storage.unsafe_ptr().unsafe_origin_cast[MutUnsafeUntrackedOrigin](),
        11,
        500,
    )
    var ids = SIMD[.uint32, 4](500, 503, 505, 9000)
    var active = SIMD[.bool, 4](True, True, True, False)
    var zero = Vec3[.float32, .world, 4](0)
    var dx = SIMD[.float32, 4](1, 2, 3, 0)
    view.store_ray(
        ids,
        RayDifferentials[4](
            zero, zero, Vec3[.float32, .world, 4](dx, 0, 0), zero, active
        ),
        active,
    )
    view.store_surface(
        ids,
        SurfaceDifferentials[4](
            TextureFootprint[4](dx, dx * 2, dx * 3, dx * 4), zero, zero
        ),
        zero,
        active,
    )
    var reordered = SIMD[.uint32, 4](505, 500, 503, 9999)
    var fp = view.footprint(reordered, active)
    assert_equal(fp.dudx, SIMD[.float32, 4](3, 1, 2, 0))
    assert_equal(fp.dvdy, SIMD[.float32, 4](12, 4, 8, 0))
    var context = view.context(reordered, active)
    assert_equal(context.rays.direction_dx.x, SIMD[.float32, 4](3, 1, 2, 0))
    view.invalidate(reordered, active)
    assert_equal(view.context(reordered, active).rays.valid.reduce_or(), False)
    _ = storage^


def test_minified_cpu_render_recovers_checkerboard_mean_across_packets_and_chunks() raises:
    from test.rt.texture_filter_fixtures import (
        make_texture_plane,
        texture_camera,
    )
    from bajo.core.texture_filter import TextureFilter
    from bajo.rt import CpuScene
    from bajo.rt.cpu.rgb import render_wavefront
    from bajo.rt.render_types import RenderSettings

    var camera = texture_camera()
    for filter in [
        TextureFilter.point,
        TextureFilter.bilinear,
        TextureFilter.trilinear,
        TextureFilter.ewa,
    ]:
        var world = CpuScene[4, 4](make_texture_plane(True, filter))
        var settings = RenderSettings(8, 6, 1, 19, max_depth=1)
        comptime for width in [1, 4, 16]:
            var image = render_wavefront[
                .path, width, 7, False, world_bvh_width=4, instance_bvh_width=4
            ](settings, camera, world)
            for pixel in image.pixels:
                for channel in range(3):
                    assert_almost_equal(pixel[channel], Float32(0.5), atol=2e-5)


def test_minified_opacity_is_filtered_before_primary_and_shadow_acceptance() raises:
    from test.rt.texture_filter_fixtures import make_texture_plane
    from bajo.core.texture_filter import TextureFilter
    from bajo.rt import CpuScene

    var world = CpuScene[4, 4](make_texture_plane(True, .point, opacity=True))
    var accepted = 0
    for batch in range(64):
        var origin_x = SIMD[.float32, 16](0.046875)
        for lane in range(16):
            origin_x[lane] += Float32(batch * 16 + lane) / 1000000
        var rays = Ray[.float32, .world, 16](
            Point3[.float32, .world, 16](origin_x, 0.015625, 2),
            Vec3[.float32, .world, 16](0, 0, -1),
        )
        var zero = Vec3[.float32, .world, 16](0)
        var differential = RayDifferentials[16](
            zero,
            zero,
            Vec3[.float32, .world, 16](0.2, 0, 0),
            Vec3[.float32, .world, 16](0, 0.2, 0),
            SIMD[.bool, 16](fill=True),
        )
        var context = TextureRayContext[16](differential)
        assert_equal(world.trace_surface(rays).hit.reduce_or(), False)
        var hit = world.trace_surface(rays, texture_context=context)
        var shadow = world.occluded(rays, texture_context=context)
        assert_equal(hit.hit, shadow)
        for lane in range(16):
            accepted += Int(hit.hit[lane])
    assert_true(accepted > 450 and accepted < 575)


def test_spectral_filtered_checker_matches_its_gray_reference() raises:
    from test.rt.texture_filter_fixtures import (
        make_texture_plane,
        texture_camera,
    )
    from bajo.rt import CpuScene
    from bajo.rt.cpu import render_wavefront
    from bajo.rt.render_types import RenderSettings

    var checker = CpuScene[4, 4](make_texture_plane(True))
    var gray = CpuScene[4, 4](make_texture_plane(False))
    var settings = RenderSettings(
        5, 3, 4, 27, max_depth=1, color_mode=.spectral
    )
    var actual = render_wavefront[
        .path,
        length=4,
        CHUNK_PATHS=7,
        PARALLEL=False,
        world_bvh_width=4,
        instance_bvh_width=4,
    ](settings, texture_camera(), checker)
    var expected = render_wavefront[
        .path,
        length=4,
        CHUNK_PATHS=64,
        PARALLEL=False,
        world_bvh_width=4,
        instance_bvh_width=4,
    ](settings, texture_camera(), gray)
    for index in range(len(actual.pixels)):
        for channel in range(3):
            assert_almost_equal(
                actual.pixels[index][channel],
                expected.pixels[index][channel],
                atol=2e-5,
            )


def test_rank_one_triangle_uv_mapping_keeps_its_varying_coordinate() raises:
    from bajo.core import AABB, Affine3f32
    from bajo.rt import SceneBuilder, CpuScene
    from bajo.core.color import Color

    for mirrored in [False, True]:
        var builder = SceneBuilder()
        var matte = builder.add_lambertian(Color(1))
        var vertices: List[Point3f32[.local]] = [
            Point3f32[.local](-10, -10, 0),
            Point3f32[.local](10, -10, 0),
            Point3f32[.local](-10, 10, 0),
        ]
        var bounds = AABB[.local].invalid()
        for point in vertices:
            bounds.grow(point)
        var transform = Affine3f32[.local, .world].identity()
        transform.m00 = -2 if mirrored else 1
        transform.m11 = 3 if mirrored else 1
        var uv: List[Float32] = [0, 0, 1, 0, 0, 0]
        _ = builder.add_owned_triangle_mesh_instance(
            vertices^, List[Float32](), uv^, transform, bounds, matte
        )
        var world = CpuScene[4, 4](builder^.finish())
        var ray = Rayf32[.world](
            Point3f32[.world](Float32(1 if mirrored else -1), -1, 2),
            Vec3f32[.world](0, 0, -1),
        )
        var zero = Vec3f32[.world](0)
        var context = TextureRayContext[1](
            RayDifferentials[1](
                zero,
                zero,
                Vec3f32[.world](0.2, 0, 0),
                Vec3f32[.world](0, 0.2, 0),
                True,
            )
        )
        var hit = world.trace_surface(ray, texture_context=context)
        assert_equal(hit.hit[0], True)
        assert_almost_equal(
            hit.footprint.dudx, Float32(-0.01 if mirrored else 0.02), atol=1e-6
        )
        assert_equal(hit.footprint.dvdx, Float32(0))
        assert_equal(hit.footprint.dvdy, Float32(0))


def test_primary_differentials_use_sequence_length_across_progressive_batches() raises:
    from bajo.rt.render_types import SamplingConfig, RenderSettings
    from bajo.rt.texture_path_state import TexturePathView, TexturePathLayout
    from bajo.rt.cpu.wavefront.primary import _initialize_path_packets_range
    from bajo.rt.wavefront_queue import PacketPathQueue
    from test.rt.texture_filter_fixtures import texture_camera

    var full_fields = List[Float32](
        length=32 * TexturePathLayout.planes, fill=0
    )
    var batch_fields = List[Float32](
        length=2 * TexturePathLayout.planes, fill=0
    )
    var full_settings = RenderSettings(2, 1, 16, 31, sampler=.halton)
    var batch_settings = RenderSettings(
        2,
        1,
        1,
        31,
        sampler=.halton,
        sample_offset=14,
        sample_sequence_length=16,
    )
    var full = SamplingConfig.from_settings(full_settings)
    var batch = SamplingConfig.from_settings(batch_settings)
    full.textures = TexturePathView(
        full_fields.unsafe_ptr().unsafe_origin_cast[MutUnsafeUntrackedOrigin](),
        32,
    )
    batch.textures = TexturePathView(
        batch_fields.unsafe_ptr().unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ](),
        2,
    )
    var full_paths = PacketPathQueue[4](32)
    var batch_paths = PacketPathQueue[4](2)
    var full_weights = List[Float32](length=32, fill=0)
    var batch_weights = List[Float32](length=2, fill=0)
    _initialize_path_packets_range(
        full_paths, full_settings, full, texture_camera(), 0, 32, full_weights
    )
    _initialize_path_packets_range(
        batch_paths,
        batch_settings,
        batch,
        texture_camera(),
        0,
        2,
        batch_weights,
    )
    for pixel in range(2):
        var a = full.textures.context(
            UInt32(pixel * 16 + 14), SIMD[.bool, 1](True)
        ).rays
        var b = batch.textures.context(UInt32(pixel), SIMD[.bool, 1](True)).rays
        for channel in range(3):
            assert_almost_equal(
                a.direction_dx[channel], b.direction_dx[channel], atol=1e-7
            )
            assert_almost_equal(
                a.direction_dy[channel], b.direction_dy[channel], atol=1e-7
            )
    _ = full_fields^
    _ = batch_fields^


def test_constant_uvs_remain_constant_when_auxiliary_plane_intersections_fail() raises:
    var zero = Vec3f32[.world](0)
    var ray = Rayf32[.world](Point3f32[.world](0), Vec3f32[.world](1, 0, 0))
    var differential = RayDifferentials[1](zero, zero, zero, zero, True)
    var result = differential.surface(
        ray,
        Float32(1),
        Vec3f32[.world](0, 0, 1),
        Vec3f32[.world](1, 0, 0),
        Vec3f32[.world](0, 1, 0),
    )
    assert_equal(isfinite(result.footprint.dudx)[0], False)
    var constant = result.mapped(zero, zero)
    assert_equal(constant.footprint.dudx, Float32(0))
    assert_equal(constant.footprint.dvdx, Float32(0))
    assert_equal(constant.footprint.dudy, Float32(0))
    assert_equal(constant.footprint.dvdy, Float32(0))


def test_equidistant_environment_folds_keep_the_same_ellipse_under_rounding() raises:
    from bajo.rt.environment_footprint import unfold_environment_uv
    from bajo.core.mappings import SquareUV

    for offset in [Float32(-1e-7), 0, 1e-7]:
        var result = unfold_environment_uv(
            SquareUV[1](0.5 + offset, 1), SquareUV[1](0.52, 0.98)
        )
        assert_almost_equal(result.u, Float32(0.02), atol=2e-7)
        assert_almost_equal(result.v, Float32(-0.02), atol=2e-7)
