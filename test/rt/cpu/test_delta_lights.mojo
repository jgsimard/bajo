"""Delta light sampling, inverse-square transport and MIS regressions."""

comptime TEST_FUNCTIONS = __functions_in_module()

from bajo.rt.texture_footprint import TextureRayContext
from std.testing import assert_equal, assert_almost_equal, assert_true
from std.math import pi, cos, sqrt
from bajo.core import Point3f32, Vec3f32, Affine3f32
from bajo.core.color import Color
from bajo.core.random import Rng
from bajo.rt import CpuScene, DeltaLight, LightKind, RenderSettings
from bajo.rt.material_types import Integrator
from bajo.rt.lighting import _direct_light_scale
from bajo.rt.cpu.lighting import _sample_direct_light_candidate
from bajo.rt.shading_types import ShadingPoint
from test.rt.delta_light_fixtures import delta_scene, delta_camera


def test_delta_selection_probability_shadow_bounds_and_mis_weight() raises:
    for kind in [LightKind.point, LightKind.spot, LightKind.distant]:
        var world = CpuScene[4, 4](delta_scene(kind))
        assert_equal(len(world.scene_data().lights().records), 1)
        assert_true(world.scene_data().lights().records[0].kind() == kind)
        var rng = Rng[1](seed=19, id=0)
        var point = ShadingPoint[1](
            Point3f32[.world](0), Vec3f32[.world](0, 0, 1), True
        )
        var sample = _sample_direct_light_candidate(
            world,
            point,
            rng,
            environment_context=TextureRayContext[type_of(point).length, _](),
        )
        assert_true(sample.valid[0] and sample.is_delta[0])
        assert_equal(sample.is_environment[0], False)
        assert_equal(sample.light_pdf, Float32(1))
        assert_almost_equal(sample.emission.x, Float32(pi), atol=2e-6)
        if kind != .distant:
            assert_almost_equal(sample.shadow_t_max, Float32(1.998), atol=1e-6)
            assert_equal(sample.radiance_scale, Float32(0.25))
        else:
            assert_true(sample.shadow_t_max > 1e20)
            assert_equal(sample.radiance_scale, Float32(1))
        var nee = _direct_light_scale(
            Integrator.nee,
            sample.surface_cosine,
            sample.light_pdf,
            Float32(1) / pi,
            sample.valid,
            sample.is_delta,
        )
        var mis = _direct_light_scale(
            Integrator.mis,
            sample.surface_cosine,
            sample.light_pdf,
            Float32(1) / pi,
            sample.valid,
            sample.is_delta,
        )
        assert_equal(mis, nee)
        assert_equal(mis, Float32(1))


def test_point_spot_and_distant_render_known_lambertian_irradiance() raises:
    from bajo.rt.cpu.rgb import render_wavefront

    var settings = RenderSettings(1, 1, 4, 27, max_depth=1)
    for kind in [LightKind.point, LightKind.spot, LightKind.distant]:
        var world = CpuScene[4, 4](delta_scene(kind))
        comptime for integrator in [Integrator.nee, Integrator.mis]:
            comptime for width in [1, 4, 16]:
                var result = render_wavefront[
                    integrator,
                    width,
                    7,
                    False,
                    world_bvh_width=4,
                    instance_bvh_width=4,
                ](settings, delta_camera(), world)
                assert_almost_equal(result.pixels[0].x, Float32(0.8), atol=2e-5)
                assert_almost_equal(result.pixels[0].y, Float32(0.6), atol=2e-5)
                assert_almost_equal(result.pixels[0].z, Float32(0.4), atol=2e-5)


def test_spot_has_cubic_cosine_falloff_and_preserves_affine_cones() raises:
    from bajo.rt import SceneBuilder, Environment
    from bajo.core import normalize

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
    var builder = SceneBuilder()
    var matte = builder.add_lambertian(Color(0.5))
    builder.add_sphere(Point3f32[.world](100, 0, 0), 1, matte)
    builder.environment = Environment.black()
    builder.delta_lights.append(light^)
    var world = CpuScene[4, 4](builder^.finish())
    var position = transform.vector(direction) * 2
    var point = ShadingPoint[1](
        Point3f32[.world](position.x, position.y, position.z),
        -normalize(position),
        True,
    )
    var rng = Rng[1](seed=17, id=0)
    var sample = _sample_direct_light_candidate(
        world,
        point,
        rng,
        environment_context=TextureRayContext[type_of(point).length, _](),
    )
    assert_true(sample.valid[0])
    var distance_squared = (
        position.x * position.x
        + position.y * position.y
        + position.z * position.z
    )
    assert_almost_equal(
        sample.emission.x * distance_squared, Float32(0.15625), atol=2e-6
    )


def test_finite_shadows_stop_at_the_source_and_distant_shadows_do_not() raises:
    from bajo.rt import SceneBuilder, Environment
    from bajo.rt.rays import spawn_surface_ray

    for distant in [False, True]:
        for behind in [False, True]:
            var light = DeltaLight.distant(
                Vec3f32[.world](0, 0, 1), Color(1)
            ) if distant else DeltaLight.point(
                Point3f32[.world](0, 0, 2), Color(1)
            )
            var builder = SceneBuilder()
            var black = builder.add_lambertian(Color(0))
            builder.add_sphere(
                Point3f32[.world](0, 0, Float32(4 if behind else 1)), 0.1, black
            )
            builder.delta_lights.append(light^)
            builder.environment = Environment.black()
            var world = CpuScene[4, 4](builder^.finish())
            var point = ShadingPoint[1](
                Point3f32[.world](0), Vec3f32[.world](0, 0, 1), True
            )
            var rng = Rng[1](seed=7, id=0)
            var sample = _sample_direct_light_candidate(
                world,
                point,
                rng,
                environment_context=TextureRayContext[
                    type_of(point).length, _
                ](),
            )
            assert_true(sample.valid[0])
            var shadow = spawn_surface_ray(
                point.p, sample.direction, sample.shadow_t_max
            )
            assert_equal(
                world.occluded(
                    shadow,
                    texture_context=TextureRayContext[
                        type_of(shadow).length, _
                    ](),
                ),
                SIMD[.bool, 1](distant or not behind),
            )


def test_authored_spectral_point_matches_independent_unit_environment() raises:
    from test.rt.delta_light_fixtures import unit_spectral_scene
    from bajo.rt.cpu import render_wavefront

    var point = CpuScene[4, 4](unit_spectral_scene(True))
    var environment = CpuScene[4, 4](unit_spectral_scene(False))
    var settings = RenderSettings(
        5, 3, 8, 73, max_depth=1, color_mode=.spectral
    )
    var actual = render_wavefront[
        .mis, 4, 17, False, world_bvh_width=4, instance_bvh_width=4
    ](settings, delta_camera(), point)
    var reference = render_wavefront[
        .path, 4, 17, False, world_bvh_width=4, instance_bvh_width=4
    ](settings, delta_camera(), environment)
    var energy = Float32(0)
    for index in range(len(actual.pixels)):
        for channel in range(3):
            assert_almost_equal(
                actual.pixels[index][channel],
                reference.pixels[index][channel],
                atol=3e-5,
                rtol=3e-5,
            )
            energy += actual.pixels[index][channel]
    assert_true(energy > 0)
