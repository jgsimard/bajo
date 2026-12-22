"""Environment sums, mixture densities and CPU RGB/spectral transport."""

comptime TEST_FUNCTIONS = __functions_in_module()

from bajo.rt.texture_footprint import TextureRayContext
from std.math import pi
from std.testing import assert_equal, assert_almost_equal, assert_true
from bajo.core import Point3f32, Vec3f32
from bajo.core.color import Color
from bajo.core.mappings import equal_area_square_to_sphere
from bajo.core.random import Rng
from bajo.rt import SceneBuilder, CpuScene, Environment, RenderSettings
from bajo.rt.material_types import Integrator
from bajo.rt.render_types import RenderColorMode
from bajo.rt.environment_collection import (
    scene_environment_radiance,
    scene_environment_pdf,
)
from bajo.rt.cpu.lighting import _sample_environment_candidate
from bajo.rt.cpu import render_wavefront
from bajo.rt.shading_types import ShadingPoint
from test.rt.environment_fixtures import (
    uniform_environments,
    image_environments,
)
from test.rt.delta_light_fixtures import delta_camera


def test_environment_storage_preserves_components_and_replace_clears_them() raises:
    var data = image_environments()
    assert_equal(data.environment_count(), 4)
    assert_equal(data.environment_component_weight(0), Float32(0))
    assert_equal(len(data.environment_alias_probabilities(2)), 8)
    assert_equal(len(data.environment_alias_probabilities(3)), 6)
    assert_almost_equal(data.environment_weight(), Float32(5 * pi), atol=3e-6)
    assert_equal(data.environment(2).world_to_light.m01, Float32(1))
    assert_equal(data.environment(3).world_to_light.m12, Float32(1))
    var builder = SceneBuilder()
    var matte = builder.add_lambertian(Color(1))
    builder.add_sphere(Point3f32[.world](0), 1, matte)
    builder.add_environment(Environment.uniform(Color(3)))
    builder.set_environment(Environment.uniform(Color(2)))
    var replaced = builder^.finish()
    assert_equal(replaced.environment_count(), 1)
    assert_almost_equal(
        replaced.environment_weight(), Float32(8 * pi), atol=2e-6
    )


def test_rotated_image_mixture_integrates_to_known_radiance_and_density() raises:
    var data = image_environments()
    var radiance = Color(0)
    var pdf = Float64(0)
    for y in range(128):
        for x in range(128):
            # Equal-area square quadrature gives every direction the same measure.
            var direction = equal_area_square_to_sphere[.world, 1](
                (Float32(x) + 0.5) / 128, (Float32(y) + 0.5) / 128
            )
            radiance += scene_environment_radiance(
                data,
                direction,
                context=TextureRayContext[type_of(direction).width, _](),
            )
            pdf += Float64(scene_environment_pdf(data, direction))
    for channel in range(3):
        assert_almost_equal(
            radiance[channel] / 16384, Float32(1.25), atol=0.015
        )
    assert_almost_equal(Float32(pdf * (4 * pi) / 16384), Float32(1), atol=0.006)


def test_sampled_environment_mixture_uses_summed_energy_and_matching_pdf() raises:
    var world = CpuScene[4, 4](image_environments())
    var point = ShadingPoint[1](
        Point3f32[.world](0), Vec3f32[.world](0, 0, 1), True
    )
    var rng = Rng[1](seed=33, id=0)
    var integral = Color(0)
    for _ in range(16384):
        var u = rng.f32()
        var v = rng.f32()
        var jitter = rng.f32()
        var component = rng.f32()
        var sample = _sample_environment_candidate(
            world,
            point,
            u,
            v,
            jitter,
            True,
            component_u=component,
            environment_context=TextureRayContext[type_of(point).length, _](),
        )
        assert_true(sample.valid[0] and sample.is_environment[0])
        assert_almost_equal(
            sample.light_pdf,
            scene_environment_pdf(world.scene_data(), sample.direction),
            atol=2e-7,
        )
        integral += sample.emission / sample.light_pdf
    for channel in range(3):
        assert_almost_equal(
            integral[channel] / 16384, Float32(5 * pi), rtol=0.025
        )


def test_split_uniform_environments_match_single_in_rgb_and_spectral_transport() raises:
    for spectral in [False, True]:
        var split = CpuScene[4, 4](uniform_environments(True, spectral))
        var single = CpuScene[4, 4](uniform_environments(False, spectral))
        var settings = RenderSettings(
            3,
            2,
            128,
            37,
            max_depth=1,
            color_mode=RenderColorMode.spectral if spectral else RenderColorMode.rgb,
        )
        comptime for integrator in [
            Integrator.path,
            Integrator.nee,
            Integrator.mis,
        ]:
            comptime for width in [1, 4]:
                var actual = render_wavefront[
                    integrator,
                    width,
                    17,
                    False,
                    world_bvh_width=4,
                    instance_bvh_width=4,
                ](settings, delta_camera(), split)
                var expected = render_wavefront[
                    integrator,
                    width,
                    17,
                    False,
                    world_bvh_width=4,
                    instance_bvh_width=4,
                ](settings, delta_camera(), single)
                for pixel in range(len(actual.pixels)):
                    for channel in range(3):
                        assert_almost_equal(
                            actual.pixels[pixel][channel],
                            expected.pixels[pixel][channel],
                            atol=2e-5,
                            rtol=2e-5,
                        )


def test_environment_mixture_competes_with_finite_lights_at_its_total_power() raises:
    from bajo.rt.cpu.lighting import _sample_direct_light_candidate

    var world = CpuScene[4, 4](image_environments(finite=True))
    var point = ShadingPoint[1](
        Point3f32[.world](0), Vec3f32[.world](0, 0, 1), True
    )
    var rng = Rng[1](seed=47, id=0)
    var environments = 0
    for _ in range(8192):
        var sample = _sample_direct_light_candidate(
            world,
            point,
            rng,
            allow_transmission=True,
            environment_context=TextureRayContext[type_of(point).length, _](),
        )
        assert_true(sample.valid[0])
        if sample.is_environment[0]:
            environments += 1
            assert_almost_equal(
                sample.light_pdf,
                scene_environment_pdf(world.scene_data(), sample.direction),
                atol=2e-7,
            )
        else:
            assert_true(sample.is_delta[0])
            assert_almost_equal(sample.light_pdf, Float32(4) / 9, atol=2e-7)
    assert_almost_equal(Float32(environments) / 8192, Float32(5) / 9, atol=0.02)


def test_authored_environment_spectra_keep_independent_shapes_and_scales() raises:
    from bajo.rt.cpu.spectral_resources import CpuSpectralResources
    from bajo.rt.environment_collection import scene_spectral_environment
    from bajo.core.sampled_spectrum import SampledSpectrum, SampledWavelengths
    from test.rt.environment_fixtures import (
        blackbody_environments,
        normalized_planck,
    )

    var data = blackbody_environments()
    var resources = CpuSpectralResources(data.surfaces())
    resources.prepare_lighting(data)
    var wavelengths = SampledWavelengths[1](
        SampledSpectrum[1](450, 550, 650, 750), SampledSpectrum[1](1)
    )
    var result = scene_spectral_environment(
        data,
        resources.view(),
        Vec3f32[.world](0, 0, 1),
        wavelengths,
        context=TextureRayContext[1, _](),
    )
    for index in range(4):
        var nm = Float64(450 + 100 * index)
        var expected = normalized_planck(nm, 3000) + 2 * normalized_planck(
            nm, 10000
        )
        assert_almost_equal(
            result.packed()[index], Float32(expected), rtol=2e-5, atol=1e-8
        )


def test_simd_lanes_choose_independent_image_components_in_rgb_and_spectral_proposals() raises:
    from bajo.core import Point3, Vec3
    from bajo.rt.cpu.spectral_resources import CpuSpectralResources

    var world = CpuScene[4, 4](image_environments())
    var resources = CpuSpectralResources(world.scene_data().surfaces())
    resources.prepare_lighting(world.scene_data())
    var spectral = resources.lighting.value().view(resources.rgb.view())
    for use_spectral in [False, True]:
        var distribution = Optional[type_of(spectral)]()
        if use_spectral:
            distribution = Optional(spectral)
        comptime for width in [4, 16]:
            var u = SIMD[.float32, width](0)
            var v = SIMD[.float32, width](0)
            var jitter = SIMD[.float32, width](0)
            var selector = SIMD[.float32, width](0)
            for lane in range(width):
                u[lane] = (Float32(lane) + 0.37) / Float32(width)
                v[lane] = (Float32(width - lane) - 0.19) / Float32(width)
                jitter[lane] = 0.61
                selector[lane] = (Float32(lane) + 0.5) / Float32(width)
            var point = ShadingPoint[width](
                Point3[.float32, .world, width](0),
                Vec3[.float32, .world, width](0, 0, 1),
                SIMD[.bool, width](fill=True),
            )
            var packet = _sample_environment_candidate(
                world,
                point,
                u,
                v,
                jitter,
                SIMD[.bool, width](fill=True),
                lighting=distribution,
                component_u=selector,
                environment_context=TextureRayContext[
                    type_of(point).length, _
                ](),
            )
            for lane in range(width):
                var scalar_point = ShadingPoint[1](
                    Point3f32[.world](0), Vec3f32[.world](0, 0, 1), True
                )
                var scalar = _sample_environment_candidate(
                    world,
                    scalar_point,
                    u[lane],
                    v[lane],
                    jitter[lane],
                    True,
                    lighting=distribution,
                    component_u=selector[lane],
                    environment_context=TextureRayContext[
                        type_of(scalar_point).length, _
                    ](),
                )
                assert_equal(packet.valid[lane], scalar.valid[0])
                assert_almost_equal(
                    packet.light_pdf[lane], scalar.light_pdf, atol=2e-6
                )
                for channel in range(3):
                    assert_almost_equal(
                        packet.direction[channel][lane],
                        scalar.direction[channel],
                        atol=2e-6,
                    )
                    assert_almost_equal(
                        packet.emission[channel][lane],
                        scalar.emission[channel],
                        atol=2e-6,
                    )
