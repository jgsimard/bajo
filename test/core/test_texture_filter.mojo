"""Analytical constant, checker and anisotropic footprint filtering cases."""

comptime TEST_FUNCTIONS = __functions_in_module()

from std.math import iota
from std.memory import bitcast
from std.testing import assert_almost_equal, assert_equal, assert_true
from bajo.core import Vec3
from bajo.core.texture_filter import (
    TextureFilter,
    TextureFootprint,
    TexturePyramid,
    MipDimensions,
    sample_texture,
)


@fieldwise_init
struct _PatternPyramid[constant: Bool](TexturePyramid, TrivialRegisterPassable):
    def level_count(self) -> Int:
        return 7

    def dimensions[
        width: SIMDLength
    ](self, level: SIMD[.int32, width]) -> MipDimensions[width]:
        var size = max(SIMD[.int32, width](64) >> level, 1)
        return MipDimensions[width](size, size)

    def texel[
        width: SIMDLength
    ](
        self,
        level: SIMD[.int32, width],
        x: SIMD[.int32, width],
        y: SIMD[.int32, width],
    ) -> Vec3[.float32, .WORLD, width]:
        comptime if Self.constant:
            return Vec3[.float32, .WORLD, width](3, -2, 100)
        else:
            var value = level.eq(0).select((x & 1).cast[.float32](), 0.5)
            return Vec3[.float32, .WORLD, width](value, value, value)


def test_filters_preserve_constant_signed_hdr_color_at_every_footprint() raises:
    var texture = _PatternPyramid[True]()
    comptime for width in [1, 4, 16]:
        var u = (iota[.float32, width]() + 0.3) / Float32(width)
        for filter in [
            TextureFilter.point,
            TextureFilter.bilinear,
            TextureFilter.trilinear,
            TextureFilter.ewa,
        ]:
            for footprint in [
                TextureFootprint[width].point(),
                TextureFootprint[width](0.1, 0.03, -0.01, 0.02),
                TextureFootprint[width](10, 0, 0, 10),
            ]:
                var color = sample_texture(
                    texture, u, SIMD[.float32, width](0.4), footprint, filter
                )
                for lane in range(width):
                    assert_almost_equal(color.x[lane], 3, atol=2e-5)
                    assert_almost_equal(color.y[lane], -2, atol=2e-5)
                    assert_almost_equal(color.z[lane], 100, atol=1e-3)


def test_trilinear_minification_resolves_stripes_to_their_average() raises:
    var texture = _PatternPyramid[False]()
    comptime for width in [1, 4, 16]:
        var u = (iota[.float32, width]() + 0.5) / 64
        var color = sample_texture(
            texture,
            u,
            SIMD[.float32, width](0.5),
            TextureFootprint[width](2.0 / 64, 0, 0, 2.0 / 64),
            .trilinear,
        )
        for lane in range(width):
            assert_equal(color.x[lane], Float32(0.5))


def test_point_and_bilinear_filters_select_the_mip_for_their_footprint() raises:
    var texture = _PatternPyramid[False]()
    for filter in [TextureFilter.point, TextureFilter.bilinear]:
        var fine = sample_texture(
            texture,
            Float32(0.5 / 64),
            Float32(0.5),
            TextureFootprint[1].point(),
            filter,
        )
        var coarse = sample_texture(
            texture,
            Float32(0.5 / 64),
            Float32(0.5),
            TextureFootprint[1](8.0 / 64, 0, 0, 8.0 / 64),
            filter,
        )
        assert_equal(fine.x, Float32(0))
        assert_equal(coarse.x, Float32(0.5))


def test_ewa_orients_its_ellipse_and_preserves_detail_across_the_minor_axis() raises:
    var texture = _PatternPyramid[False]()
    comptime for width in [1, 4, 16]:
        var u = (2 * iota[.float32, width]() + 0.5) / 64
        var horizontal = sample_texture(
            texture,
            u,
            SIMD[.float32, width](0.5),
            TextureFootprint[width](8.0 / 64, 0, 0, 0.5 / 64),
            .ewa,
            16,
        )
        var vertical = sample_texture(
            texture,
            u,
            SIMD[.float32, width](0.5),
            TextureFootprint[width](0.5 / 64, 0, 0, 8.0 / 64),
            .ewa,
            16,
        )
        for lane in range(width):
            assert_almost_equal(horizontal.x[lane], 0.5, atol=0.03)
            assert_true(vertical.x[lane] < 0.4)


def test_missing_footprint_is_bilinear_and_nonfinite_footprints_use_coarsest_mip() raises:
    var texture = _PatternPyramid[False]()
    comptime for width in [1, 4, 16]:
        var u = (iota[.float32, width]() + 0.75) / 64
        var v = SIMD[.float32, width](0.25)
        var bilinear = sample_texture(
            texture, u, v, TextureFootprint[width].point(), .bilinear
        )
        var fallback = sample_texture(
            texture, u, v, TextureFootprint[width].point(), .ewa
        )
        var nan = bitcast[.float32](UInt32(0x7FC00000))
        var coarse = sample_texture(
            texture,
            u,
            v,
            TextureFootprint[width](SIMD[.float32, width](nan), 0, 0, 0),
            .ewa,
        )
        for lane in range(width):
            assert_equal(fallback.x[lane], bilinear.x[lane])
            assert_equal(coarse.x[lane], Float32(0.5))
