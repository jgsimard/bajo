"""Mip reductions preserve linear color, straight alpha, and odd image edges."""

comptime TEST_FUNCTIONS = __functions_in_module()

from std.testing import assert_equal, assert_almost_equal, assert_raises
from bajo.core.mipmap import build_image_mipmaps
from bajo.core.image import ImageTexture
from bajo.core.texture_filter import TextureFootprint


def test_odd_and_narrow_mipmaps_preserve_full_image_mean() raises:
    for width, height in [(1, 1), (1, 7), (7, 1), (3, 5), (9, 13), (16, 8)]:
        var pixels = List[Float32]()
        var alpha = List[Float32]()
        var expected = Array[Float64, 3](fill=0)
        var expected_alpha: Float64 = 0
        for index in range(width * height):
            var value = Float32(index)
            pixels.extend([value, -value - 0.5, value * 1000])
            alpha.append(Float32(index % 3) * 0.5)
            for channel in range(3):
                expected[channel] += Float64(
                    pixels[3 * index + channel]
                ) / Float64(width * height)
            expected_alpha += Float64(alpha[index]) / Float64(width * height)
        var mips = build_image_mipmaps(width, height, pixels, ImmSpan(alpha))
        if width == 1 and height == 1:
            assert_equal(mips.level_count(), 1)
            assert_equal(len(mips.pixels), 0)
            continue
        var final = len(mips.descriptors) - 3
        assert_equal(mips.descriptors[final], UInt32(1))
        assert_equal(mips.descriptors[final + 1], UInt32(1))
        var offset = Int(mips.descriptors[final + 2])
        for channel in range(3):
            assert_almost_equal(
                mips.pixels[3 * offset + channel],
                Float32(expected[channel]),
                atol=0.005,
                rtol=1e-6,
            )
        assert_almost_equal(
            mips.alpha[offset], Float32(expected_alpha), atol=1e-6
        )


def test_mipmaps_keep_straight_color_and_alpha_independent() raises:
    var pixels = List[Float32]([Float32(4), 0, 0, 0, 2, 0, 0, 0, 6, 4, 2, 6])
    var alpha = List[Float32]([Float32(0), 1, 1, 0])
    var mips = build_image_mipmaps(2, 2, pixels, ImmSpan(alpha))
    assert_equal(mips.pixels[0], Float32(2))
    assert_equal(mips.pixels[1], Float32(1))
    assert_equal(mips.pixels[2], Float32(3))
    assert_equal(mips.alpha[0], Float32(0.5))
    var opaque = build_image_mipmaps(2, 2, pixels)
    assert_equal(len(opaque.alpha), 0)


def test_mipmap_rejects_invalid_channel_and_dimension_counts() raises:
    var empty = List[Float32]()
    for width, height in [(0, 1), (1, 0), (-1, 1), (1, 1), (Int.max, 2)]:
        with assert_raises():
            _ = build_image_mipmaps(width, height, empty)
    with assert_raises():
        _ = build_image_mipmaps(
            1, 1, [Float32(1), 2, 3], ImmSpan([Float32(0), 1])
        )


def test_image_texture_filters_mixed_packet_lods_and_scalar_alpha() raises:
    var pixels = List[Float32]()
    var alpha = List[Float32]()
    for y in range(8):
        for x in range(8):
            pixels.extend([Float32(x & 1), 0, 0])
            alpha.append(Float32(y & 1))
    var image = ImageTexture(8, 8, pixels^, alpha^)
    image.prepare_mipmaps()
    comptime for width in [1, 4, 16]:
        var du = SIMD[.float32, width](0)
        for lane in range(width):
            du[lane] = 1.0 if lane % 2 else 0.0
        var footprint = TextureFootprint[width](du, 0, 0, du)
        var rgb = image.sample_filtered(
            SIMD[.float32, width](0.0625),
            SIMD[.float32, width](0.9375),
            footprint,
            .trilinear,
        )
        var scalar = image.sample_scalar_filtered(
            SIMD[.float32, width](0.0625),
            SIMD[.float32, width](0.9375),
            footprint,
            .trilinear,
        )
        for lane in range(width):
            var expected: Float32 = 0.5 if lane % 2 else 0.0
            assert_equal(rgb.x[lane], expected)
            assert_equal(rgb.y[lane], Float32(0))
            assert_equal(scalar[lane], expected)
    var edited = ImageTexture(1, 1, [Float32(2), 4, 6], [Float32(1)])
    edited.alpha[0] = 0
    edited.prepare_mipmaps()
    assert_equal(
        edited.sample_scalar_filtered(
            Float32(0.5), Float32(0.5), TextureFootprint[1].point()
        ),
        Float32(0),
    )
    edited.alpha[0] = 1
    edited.prepare_mipmaps()
    assert_equal(
        edited.sample_scalar_filtered(
            Float32(0.5), Float32(0.5), TextureFootprint[1].point()
        ),
        Float32(4),
    )


def test_configured_wrap_modes_apply_to_every_filter_and_scalar_channel() raises:
    from bajo.core.texture_filter import (
        TextureFilter,
        TextureWrap,
        TextureSampling,
    )

    # A constant image isolates addressing from mip and interpolation details.
    var image = ImageTexture(
        2,
        2,
        List[Float32](length=12, fill=4),
        List[Float32](length=4, fill=0.25),
    )
    image.prepare_mipmaps()
    for wrap in [TextureWrap.repeat, TextureWrap.clamp, TextureWrap.black]:
        for filter in [
            TextureFilter.point,
            TextureFilter.bilinear,
            TextureFilter.trilinear,
            TextureFilter.ewa,
        ]:
            image.sampling = TextureSampling(filter, wrap, 16)
            comptime for width in [1, 4, 16]:
                var u = SIMD[.float32, width](0)
                for lane in range(width):
                    u[lane] = -2 if lane % 2 else 0.5
                var footprint = TextureFootprint[width](0.05, 0.01, -0.01, 0.05)
                var rgb = image.sample_filtered(
                    u, SIMD[.float32, width](0.5), footprint
                )
                var scalar = image.sample_scalar_filtered(
                    u, SIMD[.float32, width](0.5), footprint
                )
                for lane in range(width):
                    var outside = wrap == .black and lane % 2 != 0
                    assert_almost_equal(
                        rgb.x[lane], Float32(0 if outside else 4), atol=1e-6
                    )
                    assert_almost_equal(
                        scalar[lane],
                        Float32(0.0 if outside else 0.25),
                        atol=1e-6,
                    )
                # Black extends by zero instead of renormalizing edge weights.
            image.sampling.filter = .bilinear
            var edge = image.sample_filtered(
                Float32(0), Float32(0.5), TextureFootprint[1].point()
            )
            assert_almost_equal(
                edge.x, Float32(2 if wrap == .black else 4), atol=1e-6
            )
