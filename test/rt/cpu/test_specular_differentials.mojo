"""Specular footprints checked against independent perturbed optical paths."""

comptime TEST_FUNCTIONS = __functions_in_module()

from bajo.rt.filter import FilterView
from std.testing import assert_equal, assert_almost_equal, assert_true
from bajo.core import (
    Vec3,
    Vec3f32,
    Point3f32,
    Rayf32,
    normalize,
    dot,
    reflect,
    refract,
)
from bajo.rt.texture_footprint import (
    RayDifferentials,
    TextureRayContext,
    normalized_derivative,
)


def _double(value: Vec3f32[.world]) -> Vec3[.float64, .world]:
    return Vec3[.float64, .world](
        Float64(value.x), Float64(value.y), Float64(value.z)
    )


def test_reflection_and_refraction_match_double_precision_perturbations() raises:
    var incident = normalize(Vec3f32[.world](0.3, 0.2, -1))
    var normal = Vec3f32[.world](0, 0, 1)
    var dx = normalized_derivative(incident, Vec3f32[.world](0.01, 0.02, 0))
    var dy = normalized_derivative(incident, Vec3f32[.world](-0.02, 0.01, 0))
    var nx = Vec3f32[.world](0.015, 0.004, 0)
    var ny = Vec3f32[.world](-0.002, 0.02, 0)
    var px = Vec3f32[.world](0.02, 0, 0)
    var py = Vec3f32[.world](0, 0.03, 0)
    for transmitted in [False, True]:
        for eta in [Float32(1), Float32(2) / 3, 1.5]:
            var outgoing = refract(
                incident, normal, eta
            ) if transmitted else reflect(incident, normal)
            comptime for width in [1, 4, 16]:
                var zero = Vec3[.float32, .world, width](0)
                var rays = RayDifferentials[width](
                    zero,
                    zero,
                    dx.broadcast[width](),
                    dy.broadcast[width](),
                    SIMD[.bool, width](fill=True),
                )
                var result = rays.specular(
                    incident.broadcast[width](),
                    outgoing.broadcast[width](),
                    normal.broadcast[width](),
                    nx.broadcast[width](),
                    ny.broadcast[width](),
                    px.broadcast[width](),
                    py.broadcast[width](),
                    SIMD[.float32, width](eta),
                    SIMD[.bool, width](fill=True),
                )
                assert_true(result.valid.reduce_and())
                for axis in range(2):
                    var dd = dx if axis == 0 else dy
                    var dn = nx if axis == 0 else ny
                    var direction_plus = normalize(
                        _double(incident) + _double(dd) * Float64(1e-4)
                    )
                    var direction_minus = normalize(
                        _double(incident) - _double(dd) * Float64(1e-4)
                    )
                    var normal_plus = normalize(
                        _double(normal) + _double(dn) * Float64(1e-4)
                    )
                    var normal_minus = normalize(
                        _double(normal) - _double(dn) * Float64(1e-4)
                    )
                    var plus = refract(
                        direction_plus, normal_plus, Float64(eta)
                    ) if transmitted else reflect(direction_plus, normal_plus)
                    var minus = refract(
                        direction_minus, normal_minus, Float64(eta)
                    ) if transmitted else reflect(direction_minus, normal_minus)
                    var reference = (plus - minus) / Float64(2e-4)
                    var actual = (
                        result.direction_dx if axis
                        == 0 else result.direction_dy
                    )
                    for lane in range(Int(width)):
                        for channel in range(3):
                            assert_almost_equal(
                                actual[channel][lane],
                                Float32(reference[channel]),
                                atol=2e-7,
                            )
                assert_equal(result.origin_dx.x, SIMD[.float32, width](0.02))
                assert_equal(result.origin_dy.y, SIMD[.float32, width](0.03))


def test_nondelta_and_critical_transmission_drop_differentials() raises:
    var zero = Vec3f32[.world](0)
    var rays = RayDifferentials[1](
        zero,
        zero,
        Vec3f32[.world](0.01, 0, 0),
        Vec3f32[.world](0, 0.01, 0),
        True,
    )
    var normal = Vec3f32[.world](0, 0, 1)
    var diffuse = rays.specular(
        -normal, normal, normal, zero, zero, zero, zero, Float32(1), False
    )
    assert_equal(diffuse.valid[0], False)
    var critical = rays.specular(
        normalize(Vec3f32[.world](1, 0, -1)),
        Vec3f32[.world](1, 0, -1e-8),
        normal,
        zero,
        zero,
        zero,
        zero,
        Float32(1.5),
        True,
    )
    assert_equal(critical.valid[0], False)


def test_dielectric_sample_retains_incident_to_transmitted_eta() raises:
    from bajo.rt.shading import _sample_dielectric

    var normal = Vec3f32[.world](0, 0, 1)
    for front in [False, True]:
        var sample = _sample_dielectric(
            -normal, normal, Float32(1.5), SIMD[.bool, 1](front), Float32(0.99)
        )
        assert_true(sample.ok[0] and sample.delta[0])
        assert_true(dot(sample.direction, normal) < 0)
        assert_almost_equal(
            sample.relative_eta,
            Float32(2) / 3 if front else Float32(1.5),
            atol=1e-7,
        )


def test_constant_uvs_do_not_hide_an_invalid_geometric_differential() raises:
    from bajo.rt.texture_path_state import TexturePathView, TexturePathLayout
    from bajo.rt.shading_types import BsdfSample
    from bajo.rt.continuation import finish_continuation
    from bajo.rt.render_types import SamplingConfig
    from bajo.core.color import Color

    var normal = Vec3f32[.world](0, 0, 1)
    var zero = Vec3f32[.world](0)
    var ray = Rayf32[.world](Point3f32[.world](0, 0, 1), -normal)
    var differential = RayDifferentials[1](
        zero, zero, Vec3f32[.world](1, 0, 1), zero, True
    )
    var surface = differential.surface(
        ray,
        Float32(1),
        normal,
        Vec3f32[.world](1, 0, 0),
        Vec3f32[.world](0, 1, 0),
    ).mapped(zero, zero)
    assert_equal(surface.footprint.dudx, Float32(0))
    assert_equal(surface.valid[0], False)
    var fields = List[Float32](length=TexturePathLayout.planes, fill=0)
    var storage = TexturePathView(
        fields.unsafe_ptr(),
        1,
        42,
    )
    storage.store_ray(UInt32(42), differential, SIMD[.bool, 1](True))
    storage.store_surface(UInt32(42), surface, normal, SIMD[.bool, 1](True))
    var sampling = SamplingConfig(
        0, .independent, 1, 0, 1, 1, textures=storage, filter=FilterView()
    )
    _ = finish_continuation(
        UInt32(42),
        ray.o,
        ray.d,
        Float32(1),
        Color(1),
        UInt32(0),
        BsdfSample[1](normal, Color(1), 1, True, True),
        SIMD[.bool, 1](True),
        sampling,
        UInt32(1),
    )
    assert_equal(
        storage.context(UInt32(42), SIMD[.bool, 1](True)).rays.valid[0], False
    )


def test_sphere_normal_and_tangent_derivatives_match_perturbed_intersections() raises:
    from bajo.rt import SceneBuilder, CpuScene, Color
    from std.math import abs

    for signed_radius in [Float32(2), -2]:
        var builder = SceneBuilder()
        var glass = builder.add_dielectric(1.5)
        builder.add_sphere(Point3f32[.world](0), signed_radius, glass)
        var world = CpuScene[4, 4](builder^.finish())
        var direction = normalize(Vec3f32[.world](0.1, 0.15, -1))
        var ray = Rayf32[.world](Point3f32[.world](0, 0, 4), direction)
        var zero = Vec3f32[.world](0)
        var dx = Vec3f32[.world](0.01, 0, 0)
        var dy = Vec3f32[.world](0, 0.01, 0)
        var context = TextureRayContext[1, _](
            RayDifferentials[1](dx, dy, zero, zero, True)
        )
        var hit = world.trace_surface(ray, texture_context=context)
        assert_true(hit.hit[0])
        for axis in range(2):
            var dp = dx if axis == 0 else dy
            var plus = world.trace_surface(
                Rayf32[.world](ray.o + dp * 0.05, direction),
                texture_context=TextureRayContext[
                    type_of(
                        Rayf32[.world](ray.o + dp * 0.05, direction)
                    ).length,
                    _,
                ](),
            )
            var minus = world.trace_surface(
                Rayf32[.world](ray.o - dp * 0.05, direction),
                texture_context=TextureRayContext[
                    type_of(
                        Rayf32[.world](ray.o - dp * 0.05, direction)
                    ).length,
                    _,
                ](),
            )
            var dn = (plus.normal - minus.normal) / Float32(0.1)
            var dt = (plus.dpdu - minus.dpdu) / Float32(0.1)
            var actual = (
                hit.shading_differentials.normal_dx if axis
                == 0 else hit.shading_differentials.normal_dy
            )
            var tangent = (
                hit.shading_differentials.tangent_dx if axis
                == 0 else hit.shading_differentials.tangent_dy
            )
            for channel in range(3):
                assert_almost_equal(actual[channel], dn[channel], atol=3e-6)
                assert_almost_equal(tangent[channel], dt[channel], atol=3e-5)


def test_rank_one_uv_instance_normals_keep_both_spatial_derivatives() raises:
    from test.rt.specular_fixtures import attributed_specular_mesh
    from bajo.rt import CpuScene

    for mirrored in [False, True]:
        var world = CpuScene[4, 4](attributed_specular_mesh(mirrored))
        var ray = Rayf32[.world](
            Point3f32[.world](0.2, -0.1, 3), Vec3f32[.world](0, 0, -1)
        )
        var zero = Vec3f32[.world](0)
        var dx = Vec3f32[.world](0.01, 0, 0)
        var dy = Vec3f32[.world](0, 0.01, 0)
        var hit = world.trace_surface(
            ray,
            texture_context=TextureRayContext[1, _](
                RayDifferentials[1](dx, dy, zero, zero, True)
            ),
        )
        assert_true(hit.hit[0])
        assert_equal(hit.footprint.dvdy, Float32(0))
        assert_true(
            dot(
                hit.shading_differentials.normal_dy,
                hit.shading_differentials.normal_dy,
            )
            > 1e-8
        )
        for axis in range(2):
            var dp = dx if axis == 0 else dy
            var plus = world.trace_surface(
                Rayf32[.world](ray.o + dp * 0.05, ray.d),
                texture_context=TextureRayContext[
                    type_of(Rayf32[.world](ray.o + dp * 0.05, ray.d)).length, _
                ](),
            )
            var minus = world.trace_surface(
                Rayf32[.world](ray.o - dp * 0.05, ray.d),
                texture_context=TextureRayContext[
                    type_of(Rayf32[.world](ray.o - dp * 0.05, ray.d)).length, _
                ](),
            )
            var reference = (plus.normal - minus.normal) / Float32(0.1)
            var actual = (
                hit.shading_differentials.normal_dx if axis
                == 0 else hit.shading_differentials.normal_dy
            )
            for channel in range(3):
                assert_almost_equal(
                    actual[channel], reference[channel], atol=3e-6
                )


def test_mapped_normal_derivatives_include_interpolated_frame_changes() raises:
    from test.rt.specular_fixtures import attributed_specular_mesh
    from bajo.rt import CpuScene

    for mirrored in [False, True]:
        var world = CpuScene[4, 4](attributed_specular_mesh(mirrored, True))
        ref materials = world.scene_data().surfaces()
        var ray = Rayf32[.world](
            Point3f32[.world](0.2, -0.1, 3), Vec3f32[.world](0, 0, -1)
        )
        var zero = Vec3f32[.world](0)
        var dx = Vec3f32[.world](0.1, 0, 0)
        var dy = Vec3f32[.world](0, 0.1, 0)
        var hit = world.trace_surface(
            ray,
            texture_context=TextureRayContext[1, _](
                RayDifferentials[1](dx, dy, zero, zero, True)
            ),
        )
        var mapped = materials.shading_normal(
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
            mapped,
            hit.uv_u,
            hit.uv_v,
            hit.dpdu,
            hit.front_face,
            hit.footprint,
            hit.shading_differentials,
            SIMD[.bool, 1](True),
        )
        for axis in range(2):
            var dp = dx if axis == 0 else dy
            var plus = world.trace_surface(
                Rayf32[.world](ray.o + dp * 0.05, ray.d),
                texture_context=TextureRayContext[
                    type_of(Rayf32[.world](ray.o + dp * 0.05, ray.d)).length, _
                ](),
            )
            var minus = world.trace_surface(
                Rayf32[.world](ray.o - dp * 0.05, ray.d),
                texture_context=TextureRayContext[
                    type_of(Rayf32[.world](ray.o - dp * 0.05, ray.d)).length, _
                ](),
            )
            var normal_plus = materials.shading_normal(
                plus.surface,
                plus.normal,
                plus.uv_u,
                plus.uv_v,
                SIMD[.bool, 1](True),
                plus.dpdu,
                plus.front_face,
                hit.footprint,
            )
            var normal_minus = materials.shading_normal(
                minus.surface,
                minus.normal,
                minus.uv_u,
                minus.uv_v,
                SIMD[.bool, 1](True),
                minus.dpdu,
                minus.front_face,
                hit.footprint,
            )
            var reference = (normal_plus - normal_minus) / Float32(0.1)
            var actual = (
                derivatives.normal_dx if axis == 0 else derivatives.normal_dy
            )
            for channel in range(3):
                assert_almost_equal(
                    actual[channel], reference[channel], atol=1e-5
                )


def test_mapped_sphere_pole_uses_finite_shading_and_invalidates_optical_derivatives() raises:
    from test.rt.specular_fixtures import specular_scene
    from bajo.rt import CpuScene

    var world = CpuScene[4, 4](
        specular_scene(True, curved=True, normal_map=True)
    )
    ref materials = world.scene_data().surfaces()
    var zero = Vec3f32[.world](0)
    var ray = Rayf32[.world](
        Point3f32[.world](0, 0, 3), Vec3f32[.world](0, 0, -1)
    )
    var rays = RayDifferentials[1](
        Vec3f32[.world](0.1, 0, 0), Vec3f32[.world](0, 0.1, 0), zero, zero, True
    )
    var hit = world.trace_surface(
        ray, texture_context=TextureRayContext[1, _](rays)
    )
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
    assert_true(normal.is_finite()[0])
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
    assert_equal(derivatives.normal_dx.is_finite()[0], False)
    var continued = rays.specular(
        ray.d,
        reflect(ray.d, normal),
        normal,
        derivatives.normal_dx,
        derivatives.normal_dy,
        zero,
        zero,
        Float32(1),
        SIMD[.bool, 1](True),
    )
    assert_equal(continued.valid[0], False)


def test_planar_mirror_matches_independent_reflected_camera() raises:
    from test.rt.specular_fixtures import (
        specular_scene,
        specular_camera,
        reflected_camera,
    )
    from bajo.rt import CpuScene, RenderSettings
    from bajo.rt.render_types import RenderColorMode
    from bajo.rt.cpu import render_wavefront

    for mode in [RenderColorMode.rgb, RenderColorMode.spectral]:
        var settings = RenderSettings(
            9, 7, 2, 71, max_depth=1, color_mode=mode, sample_sequence_length=16
        )
        var mirror = CpuScene[4, 4](specular_scene(False, noise=True))
        var direct = CpuScene[4, 4](
            specular_scene(False, reference=True, noise=True)
        )
        var actual = render_wavefront[
            .path, 4, 11, False, world_bvh_width=4, instance_bvh_width=4
        ](settings, specular_camera(), mirror)
        var expected = render_wavefront[
            .path, 4, 11, False, world_bvh_width=4, instance_bvh_width=4
        ](settings, reflected_camera(), direct)
        for i in range(len(actual.pixels)):
            for channel in range(3):
                assert_almost_equal(
                    actual.pixels[i][channel],
                    expected.pixels[i][channel],
                    atol=2e-4,
                    rtol=2e-4,
                )


def test_glass_plane_and_sphere_filter_transmitted_environment() raises:
    from test.rt.specular_fixtures import specular_scene, specular_camera
    from bajo.rt import CpuScene, RenderSettings
    from bajo.rt.render_types import RenderColorMode
    from bajo.rt.cpu import render_wavefront

    for curved in [False, True]:
        for mode in [RenderColorMode.rgb, RenderColorMode.spectral]:
            var settings = RenderSettings(
                7, 5, 4, 23, max_depth=4, color_mode=mode
            )
            var checker = CpuScene[4, 4](
                specular_scene(True, checker=True, curved=curved)
            )
            var gray = CpuScene[4, 4](specular_scene(True, curved=curved))
            var actual = render_wavefront[
                .path, 4, 13, False, world_bvh_width=4, instance_bvh_width=4
            ](settings, specular_camera(), checker)
            var expected = render_wavefront[
                .path, 4, 13, False, world_bvh_width=4, instance_bvh_width=4
            ](settings, specular_camera(), gray)
            for i in range(len(actual.pixels)):
                for channel in range(3):
                    assert_almost_equal(
                        actual.pixels[i][channel],
                        expected.pixels[i][channel],
                        atol=2e-4,
                        rtol=2e-4,
                    )
