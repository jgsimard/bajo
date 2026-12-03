"""Linear HDR export preserves channel bits, scanline order and dimensions."""

comptime TEST_FUNCTIONS = __functions_in_module()

from std.memory import bitcast
from std.tempfile import TemporaryDirectory
from std.testing import assert_equal, assert_raises
from bajo.core.color import Color
from bajo.parser.exr import read_exr
from bajo.rt.image_output import write_exr_from_colors, write_image_from_colors


def test_float_exr_round_trip_preserves_hdr_signed_channels_and_scanline_order() raises:
    with TemporaryDirectory() as directory:
        for width, height in [(1, 1), (3, 2), (1, 7), (17, 3)]:
            var pixels = List[Color]()
            for y in range(height):
                for x in range(width):
                    pixels.append(
                        Color(
                            Float32(x) + 0.125,
                            -Float32(y) - 0.25,
                            65536 + Float32(17 * x + y),
                        )
                    )
            var path = directory + "/linear.exr"
            write_exr_from_colors(path, width, height, pixels)
            var decoded = read_exr(path)
            assert_equal(decoded.width, width)
            assert_equal(decoded.height, height)
            for index in range(len(pixels)):
                for channel in range(3):
                    assert_equal(
                        bitcast[.uint32](decoded.pixels[3 * index + channel]),
                        bitcast[.uint32](pixels[index][channel]),
                    )


def test_exr_preserves_signed_zero_subnormals_and_float_extremes() raises:
    with TemporaryDirectory() as directory:
        var pixels = List[Color](
            [
                Color(
                    bitcast[.float32](UInt32(0x80000000)),
                    bitcast[.float32](UInt32(1)),
                    bitcast[.float32](UInt32(0x7F7FFFFF)),
                ),
                Color(
                    bitcast[.float32](UInt32(0xFF7FFFFF)),
                    bitcast[.float32](UInt32(0x00800000)),
                    0,
                ),
            ]
        )
        var path = directory + "/bits.exr"
        write_exr_from_colors(path, 2, 1, pixels)
        var decoded = read_exr(path)
        for index in range(2):
            for channel in range(3):
                assert_equal(
                    bitcast[.uint32](decoded.pixels[3 * index + channel]),
                    bitcast[.uint32](pixels[index][channel]),
                )


def test_image_export_selects_exr_by_extension_and_rejects_invalid_inputs() raises:
    with TemporaryDirectory() as directory:
        var pixels = List[Color]([Color(2, -1, 0.5)])
        var path = directory + "/image.EXR"
        write_image_from_colors(path, 1, 1, pixels)
        assert_equal(read_exr(path).pixels[0], Float32(2))
        for width, height in [
            (0, 1),
            (1, 0),
            (-1, 1),
            (2, 2),
            (Int(Int32.max), 1),
        ]:
            with assert_raises():
                write_exr_from_colors(path, width, height, pixels)
        # Invalid arguments are rejected before opening or truncating the file.
        assert_equal(read_exr(path).pixels[1], Float32(-1))
        with assert_raises():
            write_image_from_colors(directory + "/image.unknown", 1, 1, pixels)
