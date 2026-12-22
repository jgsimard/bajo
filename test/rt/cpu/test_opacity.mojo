"""Alpha rejection before hit reduction, including coplanar primitives."""

comptime TEST_FUNCTIONS = __functions_in_module()

from bajo.rt.texture_footprint import TextureRayContext
from test.rt.opacity_fixtures import (
    _coplanar_textured_source,
    _textured_emitter_source,
)

from std.memory import bitcast
from std.testing import (
    assert_equal,
    assert_almost_equal,
    assert_true,
    assert_raises,
)
from bajo.core import Point3f32, Vec3f32, Rayf32, Point3, Vec3, Ray
from bajo.parser.pbrt import parse_pbrt, read_pbrt
from bajo.parser import MemoryAssetLoader
from bajo.rt import CpuScene, SceneBuilder
from bajo.rt.material_types import ImageTexture, NO_TEXTURE, PrimitiveId
from bajo.rt.shading_types import ShadingPoint
from bajo.rt.cpu.lighting import _sample_direct_light_candidate
from bajo.core.random import Rng
from bajo.rt.cpu.rgb import render_wavefront
from bajo.rt import Color
from bajo.rt.opacity import (
    Opacity,
    opacity_accepts,
    opacity_point_sample,
    opacity_ray_sample,
)
from bajo.rt.lighting import _sample_triangle_light_surface, light_sample_uv
from test.parser.png_fixtures import _encode


def _ray(t_max: Float32 = 100.0) -> Rayf32[.world]:
    return Rayf32[.world](
        Point3f32[.world](0.2, 0.3, 2), Vec3f32[.world](0, 0, -1), 1e-4, t_max
    )


def test_opacity_rejects_unknown_primitive_kind() raises:
    var builder = SceneBuilder()
    var matte = builder.add_lambertian(Color(0.5))
    builder.add_sphere(Point3f32[.world](0), 1.0, matte)
    builder.opacity.records[UInt32(3) << 28] = Opacity(
        1.0, NO_TEXTURE, 1.0, 1.0
    )
    with assert_raises():
        _ = builder^.finish()


def test_coplanar_flat_alpha_rejection_preserves_opaque_hit() raises:
    var parsed = parse_pbrt(
        """WorldBegin
Material "diffuse" "rgb reflectance" [1 0 0]
Shape "trianglemesh" "point3 P" [0 0 0 1 0 0 0 1 0] "float alpha" 0
Material "diffuse" "rgb reflectance" [0 0 1]
Shape "trianglemesh" "point3 P" [0 0 0 1 0 0 0 1 0]
"""
    )
    assert_equal(len(parsed.data.opacity().records), 1)
    var world = CpuScene[4, 4](parsed^.take_data())
    var hit = world.trace_surface(
        _ray(), texture_context=TextureRayContext[type_of(_ray()).length, _]()
    )
    assert_equal(hit.hit[0], True)
    assert_almost_equal(hit.t[0], 2.0)
    assert_equal(hit.surface.index()[0], UInt32(2))
    assert_equal(
        world.occluded(
            _ray(),
            texture_context=TextureRayContext[type_of(_ray()).length, _](),
        )[0],
        True,
    )
    assert_equal(
        world.occluded(
            _ray(1.99),
            texture_context=TextureRayContext[type_of(_ray(1.99)).length, _](),
        )[0],
        False,
    )
    _check_opacity_packet[16](world)


def test_coplanar_candidates_in_one_mesh_use_png_alpha() raises:
    var loader = MemoryAssetLoader()
    loader.add_file("main.pbrt", _coplanar_textured_source())
    loader.add_image_file(
        "alpha.png",
        _encode([UInt8(0), 255, 0, 0, 0, 255, 0, 0, 255], 2, 1, color=6),
    )
    var parsed = read_pbrt("main.pbrt", loader)
    var world = CpuScene[4, 4](parsed^.take_data())
    var hit = world.trace_surface(
        _ray(), texture_context=TextureRayContext[type_of(_ray()).length, _]()
    )
    assert_equal(hit.hit[0], True)
    assert_almost_equal(hit.t[0], 2.0)
    assert_almost_equal(hit.uv_u[0], 0.75)
    assert_equal(
        world.occluded(
            _ray(),
            texture_context=TextureRayContext[type_of(_ray()).length, _](),
        )[0],
        True,
    )
    assert_equal(
        world.occluded(
            _ray(1.99),
            texture_context=TextureRayContext[type_of(_ray(1.99)).length, _](),
        )[0],
        False,
    )
    _check_opacity_packet[16](world)


def test_transparent_only_instance_is_invisible_to_primary_and_shadow_packets() raises:
    var loader = MemoryAssetLoader()
    loader.add_file("main.pbrt", _coplanar_textured_source(False))
    loader.add_image_file(
        "alpha.png",
        _encode([UInt8(0), 255, 0, 0, 0, 255, 0, 0, 255], 2, 1, color=6),
    )
    var parsed = read_pbrt("main.pbrt", loader)
    var world = CpuScene[4, 4](parsed^.take_data())
    var rays = Ray[.float32, .world, 4](
        Point3[.float32, .world, 4](0.2, 0.3, 2),
        Vec3[.float32, .world, 4](0, 0, -1),
    )
    var valid = SIMD[.bool, 4](True, False, True, False)
    var hit = world.trace_surface(
        rays,
        valid,
        texture_context=TextureRayContext[type_of(rays).length, _](),
    )
    var blocked = world.occluded(
        rays,
        valid,
        texture_context=TextureRayContext[type_of(rays).length, _](),
    )
    for lane in range(4):
        assert_equal(hit.hit[lane], False)
        assert_equal(blocked[lane], False)


def test_fractional_alpha_has_expected_coverage_and_visibility_agreement() raises:
    var parsed = parse_pbrt(
        """WorldBegin
Shape "trianglemesh" "point3 P" [-10 -10 0 10 -10 0 0 10 0] "float alpha" .25
"""
    )
    var world = CpuScene[4, 4](parsed^.take_data())
    var accepted = 0
    for index in range(4096):
        var ray = Rayf32[.world](
            Point3f32[.world](Float32(index) / 8192.0, 0.1, 2),
            Vec3f32[.world](0, 0, -1),
        )
        var primary = world.trace_surface(
            ray, texture_context=TextureRayContext[type_of(ray).length, _]()
        )
        var shadow = world.occluded(
            ray, texture_context=TextureRayContext[type_of(ray).length, _]()
        )
        assert_equal(primary.hit[0], shadow[0])
        accepted += Int(primary.hit[0])
    assert_true(accepted > 940 and accepted < 1110)


def test_scalar_image_alpha_and_rgb_average_rules() raises:
    var alpha = ImageTexture(1, 1, [1, 0.2, 0.3], [0.25])
    assert_almost_equal(alpha.sample_scalar_bilinear(0.5, 0.5)[0], 0.25)
    var opaque = ImageTexture(1, 1, [0.9, 0.3, 0.6], [1.0])
    assert_almost_equal(opaque.sample_scalar_bilinear(0.5, 0.5)[0], 0.6)


def _emitter_source(alpha: String) -> String:
    return (
        """WorldBegin
AreaLightSource "diffuse" "rgb L" [4 4 4]
Shape "trianglemesh" "point3 P" [-1 -1 2 0 1 2 1 -1 2]
 "float alpha" """
        + alpha
    )


def test_masked_emitter_sampling_preserves_pdf_and_fractional_coverage() raises:
    var opaque_parsed = parse_pbrt(_emitter_source("1"))
    var masked_parsed = parse_pbrt(_emitter_source(".25"))
    var transparent_parsed = parse_pbrt(_emitter_source("0"))
    var opaque = CpuScene[4, 4](opaque_parsed^.take_data())
    var masked = CpuScene[4, 4](masked_parsed^.take_data())
    var transparent = CpuScene[4, 4](transparent_parsed^.take_data())
    var point = ShadingPoint[4](
        Point3[.float32, .world, 4](0.0),
        Vec3[.float32, .world, 4](0, 0, 1),
        SIMD[.bool, 4](fill=True),
    )
    var accepted = 0
    for index in range(1024):
        var ids = SIMD[.uint64, 4](
            UInt64(4 * index),
            UInt64(4 * index + 1),
            UInt64(4 * index + 2),
            UInt64(4 * index + 3),
        )
        var rng = Rng[4](17, ids)
        var masked_rng = Rng[4](17, ids)
        var transparent_rng = Rng[4](17, ids)
        var full = _sample_direct_light_candidate(
            opaque,
            point,
            rng,
            environment_context=TextureRayContext[type_of(point).length, _](),
        )
        var sample = _sample_direct_light_candidate(
            masked,
            point,
            masked_rng,
            environment_context=TextureRayContext[type_of(point).length, _](),
        )
        var zero = _sample_direct_light_candidate(
            transparent,
            point,
            transparent_rng,
            environment_context=TextureRayContext[type_of(point).length, _](),
        )
        for lane in range(4):
            assert_equal(full.valid[lane], True)
            assert_equal(zero.valid[lane], False)
            if sample.valid[lane]:
                accepted += 1
                assert_almost_equal(
                    sample.light_pdf[lane], full.light_pdf[lane], atol=1e-6
                )
                assert_almost_equal(sample.emission.x[lane], 4.0)
    assert_true(accepted > 900 and accepted < 1150)


def test_png_masked_emitter_is_dark_and_opaque_half_still_illuminates() raises:
    for mirrored in [False, True]:
        for opaque in [False, True]:
            var loader = MemoryAssetLoader()
            loader.add_file(
                "main.pbrt",
                _textured_emitter_source(".75" if opaque else ".25", mirrored),
            )
            loader.add_image_file(
                "alpha.png",
                _encode(
                    [UInt8(0), 255, 255, 255, 0, 255, 255, 255, 255],
                    2,
                    1,
                    color=6,
                ),
            )
            var parsed = read_pbrt("main.pbrt", loader)
            var settings = parsed.settings.copy()
            var camera = parsed.camera
            var world = CpuScene[16, 16](parsed^.take_data())
            var image = render_wavefront[.mis, 4](settings, camera, world)
            var energy = Float32(0.0)
            for pixel in image.pixels:
                energy += pixel.x + pixel.y + pixel.z
            if opaque:
                assert_true(energy > 0.1)
            else:
                assert_almost_equal(energy, 0.0, atol=1e-7)


def test_fractional_emissive_hit_uses_position_stable_alpha() raises:
    var parsed = parse_pbrt(_emitter_source(".5"))
    var world = CpuScene[4, 4](parsed^.take_data())
    var tested = 0
    var masked = 0
    for index in range(1024):
        var ray = Rayf32[.world](
            Point3f32[.world](Float32(index) / 4096.0, 0, 0),
            Vec3f32[.world](0, 0, 1),
        )
        var hit = world.trace_surface(
            ray, texture_context=TextureRayContext[type_of(ray).length, _]()
        )
        if hit.hit:
            tested += 1
            var visible = opacity_accepts(
                0.5, opacity_point_sample(ray.at(hit.t))
            )
            assert_equal(hit.emission_visible[0], visible)
            masked += Int(not visible)
    assert_true(tested > 450 and tested < 580)
    assert_true(masked > 180 and masked < 330)


def test_mirrored_emitter_uvs_follow_the_swapped_geometry_corners() raises:
    var parsed = parse_pbrt(
        """WorldBegin
Scale -1 1 1
AreaLightSource "diffuse" "rgb L" [4 4 4]
Shape "trianglemesh" "point3 P" [-1 -1 2 0 1 2 1 -1 2]
 "point2 uv" [0 0 0 1 1 0]
"""
    )
    ref light = parsed.data.lights().records[0]
    var sample = _sample_triangle_light_surface(
        light.p0, light.p1, light.p2, Float32(0.36), Float32(0.25)
    )
    var uv = light_sample_uv(
        light.uv0_u,
        light.uv0_v,
        light.uv1_u,
        light.uv1_v,
        light.uv2_u,
        light.uv2_v,
        sample.u,
        sample.v,
    )
    assert_almost_equal(uv[0], 0.45, atol=1e-6)
    assert_almost_equal(uv[1], 0.15, atol=1e-6)
    # Undo the mirror and reconstruct the original triangle from its UVs.
    assert_almost_equal(-sample.point.x, -1.0 + uv[1] + 2.0 * uv[0], atol=1e-6)
    assert_almost_equal(sample.point.y, -1.0 + 2.0 * uv[1], atol=1e-6)


def _check_opacity_packet[width: SIMDLength](world: CpuScene[4, 4]) raises:
    var rays = Ray[.float32, .world, width](
        Point3[.float32, .world, width](0),
        Vec3[.float32, .world, width](0, 0, -1),
    )
    var valid = SIMD[.bool, width](fill=True)
    for lane in range(Int(width)):
        rays.o.x[lane] = Float32(lane % 5) * 0.11 + 0.05
        rays.o.y[lane] = 0.21
        rays.o.z[lane] = 3
        rays.d.z[lane] = -1 if lane % 3 else -2
        rays.t_max[lane] = 1 if lane % 4 == 0 else 100
        valid[lane] = lane % 7 != 1
    var primary = world.trace_surface(
        rays,
        valid,
        texture_context=TextureRayContext[type_of(rays).length, _](),
    )
    var shadow = world.occluded(
        rays,
        valid,
        texture_context=TextureRayContext[type_of(rays).length, _](),
    )
    var samples = opacity_ray_sample(rays)
    for lane in range(Int(width)):
        var ray = Rayf32[.world](
            Point3f32[.world](rays.o.x[lane], rays.o.y[lane], rays.o.z[lane]),
            Vec3f32[.world](rays.d.x[lane], rays.d.y[lane], rays.d.z[lane]),
            rays.t_min[lane],
            rays.t_max[lane],
        )
        assert_equal(samples[lane], opacity_ray_sample(ray)[0])
        if not valid[lane]:
            assert_equal(primary.hit[lane], False)
            assert_equal(shadow[lane], False)
            continue
        var expected = world.trace_surface(
            ray, texture_context=TextureRayContext[type_of(ray).length, _]()
        )
        assert_equal(primary.hit[lane], expected.hit[0])
        assert_equal(
            shadow[lane],
            world.occluded(
                ray, texture_context=TextureRayContext[type_of(ray).length, _]()
            )[0],
        )
        if expected.hit[0]:
            assert_almost_equal(primary.t[lane], expected.t[0], atol=2e-6)
            assert_equal(primary.surface.value[lane], expected.surface.value[0])
            assert_almost_equal(primary.uv_u[lane], expected.uv_u[0], atol=2e-6)
            assert_almost_equal(
                primary.normal.z[lane], expected.normal.z[0], atol=2e-6
            )


def test_opacity_packets_match_scalar_for_world_instances_spheres_and_scaled_rays() raises:
    var parsed = parse_pbrt(
        """WorldBegin
Shape "sphere" "float radius" .8 "float alpha" .35
Translate 0 0 -1
Shape "trianglemesh" "point3 P" [-2 -2 0 2 -2 0 0 2 0] "float alpha" .6
AttributeBegin
Translate 0 0 -1
Scale -1 2 .5
Shape "trianglemesh" "point3 P" [-2 -2 0 2 -2 0 0 2 0] "point2 uv" [0 0 1 0 .5 1]
AttributeEnd
"""
    )
    var world = CpuScene[4, 4](parsed^.take_data())
    comptime for width in [1, 4, 8, 16, 32]:
        _check_opacity_packet[width](world)


def test_sphere_alpha_rejects_front_root_and_accepts_back_root() raises:
    var builder = SceneBuilder()
    var matte = builder.add_lambertian(Color(0.5))
    builder.add_sphere(Point3f32[.world](0), 1, matte)
    var texture = builder.surfaces.add_image_texture(
        ImageTexture(1, 2, [1, 1, 1, 1, 1, 1], [1, 0])
    )
    builder.opacity.records[PrimitiveId(.sphere, 0).value] = Opacity(
        1, texture, 1, 1
    )
    var world = CpuScene[4, 4](builder^.finish())
    var rays = Ray[.float32, .world, 8](
        Point3[.float32, .world, 8](0.70710678, 0, 2),
        Vec3[.float32, .world, 8](0, 0, -1),
    )
    var hit = world.trace_surface(
        rays, texture_context=TextureRayContext[type_of(rays).length, _]()
    )
    for lane in range(8):
        assert_equal(hit.hit[lane], True)
        assert_almost_equal(hit.t[lane], Float32(2.70710678), atol=2e-6)
    rays.t_max = 2
    assert_equal(
        world.occluded(
            rays, texture_context=TextureRayContext[type_of(rays).length, _]()
        ).reduce_or(),
        False,
    )
    rays.t_max = 3
    assert_equal(
        world.occluded(
            rays, texture_context=TextureRayContext[type_of(rays).length, _]()
        ).reduce_and(),
        True,
    )


def test_point_opacity_hash_packets_preserve_scalar_golden_bits() raises:
    var cases = [
        (UInt32(0), UInt32(0), UInt32(0), UInt32(1060838855)),
        (UInt32(2147483648), UInt32(0), UInt32(0), UInt32(1061204501)),
        (
            UInt32(2139095040),
            UInt32(4286578688),
            UInt32(2143363909),
            UInt32(1031275488),
        ),
        (UInt32(4294967295), UInt32(1), UInt32(8388607), UInt32(1061330039)),
        (
            UInt32(1065353216),
            UInt32(1073741824),
            UInt32(1077936128),
            UInt32(1059609183),
        ),
        (
            UInt32(8388608),
            UInt32(2155872256),
            UInt32(1056964608),
            UInt32(1063195674),
        ),
    ]
    comptime for width in [1, 2, 4, 8, 16, 32]:
        for first in range(len(cases)):
            var points = Point3[.float32, .world, width](0)
            var expected = SIMD[.uint32, width](0)
            for lane in range(width):
                var bits = cases[(first + lane) % len(cases)]
                points.x[lane] = bitcast[.float32](bits[0])
                points.y[lane] = bitcast[.float32](bits[1])
                points.z[lane] = bitcast[.float32](bits[2])
                expected[lane] = bits[3]
            var samples = opacity_point_sample(points)
            for lane in range(width):
                assert_equal(bitcast[.uint32](samples[lane]), expected[lane])


def test_scalar_opacity_pyramids_retain_channels_policies_and_shared_storage() raises:
    from test.rt.opacity_fixtures import make_filtered_opacity_scene
    from bajo.rt.gpu.opacity_tables import pack_opacity_tables
    from bajo.rt.gpu.views import GpuOpacityView
    from bajo.rt.gpu.opacity import gpu_opacity_value
    from bajo.rt.material_storage import TextureDescLayout
    from bajo.core.texture_filter import TextureFootprint

    var data = make_filtered_opacity_scene()
    var packed = pack_opacity_tables(data)
    var view = GpuOpacityView(
        packed.keys.unsafe_ptr().as_imm(),
        packed.descriptors.unsafe_ptr().as_imm(),
        packed.parameters.unsafe_ptr().as_imm(),
        packed.pixels.unsafe_ptr().as_imm(),
        Int32(len(packed.keys)),
    )
    assert_equal(len(packed.keys), 13)
    # 7x5, 3x2, 1x1 for six images; bindings do not duplicate shared pixels.
    assert_equal(len(packed.pixels), 6 * (35 + 6 + 1))
    for index in range(6):
        for field in range(TextureDescLayout.STRIDE):
            assert_equal(
                packed.descriptors[
                    2 * index * TextureDescLayout.STRIDE + field
                ],
                packed.descriptors[
                    (2 * index + 1) * TextureDescLayout.STRIDE + field
                ],
            )
    for index in range(13):
        var key = PrimitiveId(.sphere, UInt32(index)).value
        ref opacity = data.opacity().records[key]
        for sample in range(12):
            var u = Float32(sample) / 7 - 0.3
            var v = Float32(sample % 5) / 3 - 0.2
            var footprint = TextureFootprint[1](
                Float32(sample) / 17, 0.04, -0.03, 0.07
            )
            var expected = opacity.evaluate(data.surfaces(), u, v, footprint)
            var actual = gpu_opacity_value(view, key, u, v, footprint)
            assert_almost_equal(actual, expected, atol=2e-6)
    assert_equal(
        gpu_opacity_value(view, UInt32.max, Float32(0), Float32(0)), Float32(1)
    )
    # The device ABI erases origins; retain host arrays until its last read.
    _ = packed^
