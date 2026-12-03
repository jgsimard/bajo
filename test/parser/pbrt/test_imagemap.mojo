"""PBRT image policies survive loading without conflating different encodings."""

comptime TEST_FUNCTIONS = __functions_in_module()

from std.math import pow
from std.testing import assert_equal, assert_almost_equal, assert_true
from bajo.core.color import srgb_to_linear
from bajo.core.texture_filter import (
    TextureFilter,
    TextureWrap,
    TextureFootprint,
)
from bajo.parser import MemoryAssetLoader
from bajo.parser.pbrt import read_pbrt, parse_pbrt, PbrtError, PbrtErrorKind
from test.parser.png_fixtures import _encode


def test_imagemap_encoding_and_sampling_cache_identity() raises:
    var loader = MemoryAssetLoader()
    loader.add_file(
        "scene.pbrt",
        """WorldBegin
Texture "default" "spectrum" "imagemap" "string filename" "map.png"
Texture "same" "float" "imagemap" "string filename" "map.png"
Texture "linear" "spectrum" "imagemap" "string filename" "map.png"
 "string encoding" "linear" "string filter" "point" "string wrap" "clamp"
Texture "srgb" "spectrum" "imagemap" "string filename" "map.png"
 "string encoding" "sRGB" "string filter" "trilinear" "string wrap" "black"
Texture "gamma" "float" "imagemap" "string filename" "map.png"
 "string encoding" "gamma 2.2" "string filter" "ewa" "float maxanisotropy" 32
Texture "gamma_same" "float" "imagemap" "string filename" "map.png"
 "string encoding" "gamma 2.20" "string filter" "ewa" "float maxanisotropy" 32
Material "diffuse" "texture reflectance" "default"
Shape "sphere"
""",
    )
    loader.add_image_file(
        "map.png", _encode([UInt8(0), 128, 64, 255, 32], 1, 1, color=6)
    )
    var scene = read_pbrt("scene.pbrt", loader)
    ref images = scene.data.surfaces().image_textures
    assert_equal(len(images), 4)
    var encoded = Float32(128) / 255
    var alpha = Float32(32) / 255
    assert_equal(images[0].pixels[0], srgb_to_linear(encoded))
    assert_equal(images[0].sampling.filter, TextureFilter.bilinear)
    assert_equal(images[0].sampling.wrap, TextureWrap.repeat)
    assert_equal(images[0].sampling.max_anisotropy, Float32(8))
    assert_equal(images[1].pixels[0], encoded)
    assert_equal(images[1].sampling.filter, TextureFilter.point)
    assert_equal(images[1].sampling.wrap, TextureWrap.clamp)
    assert_equal(images[2].pixels[0], srgb_to_linear(encoded))
    assert_equal(images[2].sampling.filter, TextureFilter.trilinear)
    assert_equal(images[2].sampling.wrap, TextureWrap.black)
    assert_almost_equal(images[3].pixels[0], pow(encoded, 2.2), atol=1e-7)
    assert_equal(images[3].sampling.filter, TextureFilter.ewa)
    assert_equal(images[3].sampling.max_anisotropy, Float32(32))
    for index in range(len(images)):
        assert_equal(images[index].alpha[0], alpha)
        assert_equal(
            images[index].sample_scalar_filtered(
                Float32(0.5), Float32(0.5), TextureFootprint[1].point()
            ),
            alpha,
        )


def test_imagemap_options_fail_before_loading_with_typed_source_errors() raises:
    for options, kind in [
        (String('"string filter" "cubic"'), PbrtErrorKind.unsupported_feature),
        ('"string wrap" "mirror"', PbrtErrorKind.unsupported_feature),
        ('"string encoding" "aces"', PbrtErrorKind.unsupported_feature),
        ('"float maxanisotropy" 0', PbrtErrorKind.invalid_input),
        ('"float maxanisotropy" -2', PbrtErrorKind.invalid_input),
        ('"string encoding" "gamma 0"', PbrtErrorKind.invalid_input),
        ('"string encoding" "gamma -1"', PbrtErrorKind.invalid_input),
        ('"string encoding" "gamma 2.2garbage"', PbrtErrorKind.invalid_input),
    ]:
        var caught = False
        try:
            _ = parse_pbrt(
                String(
                    t'WorldBegin\nTexture "t" "spectrum" "imagemap" "string'
                    t' filename" "absent.png" {options}\nShape "sphere"'
                ),
                "bad.pbrt",
            )
        except PbrtError as error:
            caught = True
            assert_equal(error.kind, kind)
            assert_equal(error.path, "bad.pbrt")
            assert_equal(error.directive, "Texture")
            assert_equal(error.line, 2)
        assert_true(caught)
