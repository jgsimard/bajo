"""Authored delta lights preserve spectra, transforms and physical controls."""

comptime TEST_FUNCTIONS = __functions_in_module()

from std.math import cos, pi
from std.testing import assert_equal, assert_almost_equal, assert_true
from bajo.parser.pbrt import parse_pbrt, PbrtError, PbrtErrorKind
from bajo.rt import LightKind
from bajo.core import Vec3f32


def test_delta_light_kinds_positions_directions_and_spectrum_roots() raises:
    var scene = parse_pbrt(
        """WorldBegin
AttributeBegin
Translate 1 2 3
LightSource "point" "rgb I" [2 4 6] "float scale" 3 "point3 from" [1 0 0]
AttributeEnd
LightSource "spot" "point3 from" [0 0 2] "point3 to" [0 0 0]
LightSource "distant" "point3 from" [0 0 2] "point3 to" [0 0 0]
Shape "sphere"
"""
    )
    ref lights = scene.data.lights()
    assert_equal(len(lights.records), 3)
    assert_equal(lights.records[0].kind(), LightKind.point)
    assert_equal(lights.records[1].kind(), LightKind.spot)
    assert_equal(lights.records[2].kind(), LightKind.distant)
    assert_equal(lights.records[0].p0.x, Float32(2))
    assert_equal(lights.records[0].p0.y, Float32(2))
    assert_equal(lights.records[0].p0.z, Float32(3))
    assert_equal(lights.records[0].radiance.x, Float32(6))
    assert_equal(lights.records[0].radiance.z, Float32(18))
    assert_equal(lights.records[1].p1.z, Float32(-1))
    assert_equal(lights.records[2].p1.z, Float32(1))
    for source in lights.spectrum_ids:
        assert_true(
            source < UInt32(len(scene.data.surfaces().spectrum_sources))
        )
    var root = (
        scene.data.surfaces()
        .spectrum_sources[Int(lights.spectrum_ids[0])]
        .copy()
    )
    assert_equal(
        scene.data.surfaces().spectrum_sources[Int(root.second)].value.x,
        Float32(3),
    )


def test_power_illuminance_and_nonuniform_spot_transform() raises:
    var outer = cos(Float32(30) * (pi / 180))
    var inner = cos(Float32(25) * (pi / 180))
    var solid_angle = 2 * pi * ((1 - inner) + (inner - outer) / 2)
    var scene = parse_pbrt(
        String(
            t"""WorldBegin
LightSource "point" "float power" {8 * pi}
AttributeBegin
Scale 2 1 1
LightSource "spot" "float power" {2 * solid_angle}
AttributeEnd
LightSource "distant" "float illuminance" 7
Shape "sphere"
"""
        )
    )
    ref lights = scene.data.lights()
    assert_almost_equal(lights.records[0].radiance.x, Float32(2), atol=2e-6)
    assert_almost_equal(lights.records[1].radiance.x, Float32(2), atol=2e-6)
    assert_equal(lights.records[2].radiance.x, Float32(7))
    var local = lights.records[1].spot_inverse.vector(Vec3f32[.WORLD](2, 0, 1))
    assert_almost_equal(local.x, Float32(1), atol=1e-6)
    assert_almost_equal(local.z, Float32(1), atol=1e-6)


def test_bad_delta_light_parameters_raise_typed_errors() raises:
    for declaration in [
        String('LightSource "point" "point3 from" [1 2]'),
        'LightSource "spot" "float coneangle" 10 "float conedeltaangle" 11',
        'LightSource "distant" "point3 from" [1 2 3] "point3 to" [1 2 3]',
        'LightSource "point" "float scale" -1',
        'Scale 0 1 1\nLightSource "point"',
    ]:
        var caught = False
        try:
            _ = parse_pbrt(
                "WorldBegin\n" + declaration + '\nShape "sphere"', "lights.pbrt"
            )
        except PbrtError as error:
            caught = True
            assert_equal(error.kind, PbrtErrorKind.invalid_input)
            assert_equal(error.directive, "LightSource")
            assert_equal(error.path, "lights.pbrt")
        assert_true(caught)


def test_point_emission_curve_between_rgb_proxy_wavelengths_is_retained() raises:
    var scene = parse_pbrt(
        """WorldBegin
LightSource "point" "spectrum I" [499 0 500 1 501 0]
Shape "sphere"
"""
    )
    ref data = scene.data
    assert_equal(len(data.lights().records), 1)
    assert_true(data.total_light_weight() > 0)
    var root = (
        data.surfaces()
        .spectrum_sources[Int(data.lights().spectrum_ids[0])]
        .copy()
    )
    var source = data.surfaces().spectrum_sources[Int(root.first)].copy()
    assert_equal(
        data.surfaces()
        .optical_spectra[Int(source.first)]
        .evaluate(Float32(500)),
        Float32(1),
    )


def test_multiple_infinite_lights_keep_transforms_scales_sources_and_shared_images() raises:
    from bajo.parser import MemoryAssetLoader
    from bajo.parser.pbrt import read_pbrt
    from test.parser.png_fixtures import _encode

    var loader = MemoryAssetLoader()
    loader.add_file(
        "scene.pbrt",
        """WorldBegin
LightSource "infinite" "rgb L" [1 2 3] "float scale" 2
AttributeBegin
Rotate 90 0 0 1
LightSource "infinite" "string filename" "map.png" "rgb L" [2 1 1]
AttributeEnd
AttributeBegin
Rotate 90 1 0 0
LightSource "infinite" "string filename" "map.png" "float scale" 3
AttributeEnd
LightSource "infinite" "spectrum L" [499 0 500 1 501 0]
Shape "sphere"
""",
    )
    loader.add_image_file(
        "map.png", _encode([UInt8(0), 255, 128, 64], 1, 1, color=2)
    )
    var scene = read_pbrt("scene.pbrt", loader)
    ref data = scene.data
    assert_equal(data.environment_count(), 4)
    assert_equal(data.environment(0).scale.x, Float32(2))
    assert_equal(data.environment(0).scale.z, Float32(6))
    assert_equal(len(data.surfaces().image_textures), 1)
    assert_equal(
        data.environment(1).texture_index, data.environment(2).texture_index
    )
    assert_almost_equal(
        data.environment(1).world_to_light.m01, Float32(1), atol=1e-6
    )
    assert_almost_equal(
        data.environment(2).world_to_light.m12, Float32(1), atol=1e-6
    )
    assert_equal(data.environment(2).scale.x, Float32(3))
    for index in range(4):
        assert_true(
            data.environment(index).spectrum
            < UInt32(len(data.surfaces().spectrum_sources))
        )
    assert_true(data.environment(3).scale.max_component() > 0)
