"""Single-part OpenEXR scanlines with uncompressed linear Float32 RGB."""

from std.memory import bitcast
from bajo.core.color import Color


def _u32(mut data: List[UInt8], value: UInt32):
    comptime for byte in range(4):
        data.append(UInt8(value >> UInt32(8 * byte)))


def _u64(mut data: List[UInt8], value: UInt64):
    comptime for byte in range(8):
        data.append(UInt8(value >> UInt64(8 * byte)))


def _text(mut data: List[UInt8], value: String):
    data.extend(StringSpan(value).as_bytes())
    data.append(0)


def _attribute(
    mut header: List[UInt8],
    name: String,
    kind: String,
    value: ImmSpan[UInt8, _],
):
    _text(header, name)
    _text(header, kind)
    _u32(header, UInt32(len(value)))
    header.extend(value)


def _header(width: Int, height: Int) -> List[UInt8]:
    var header = List[UInt8](capacity=512)
    _u32(header, 0x01312F76)
    _u32(header, 2)
    var channels = List[UInt8]()
    for name in [String("B"), "G", "R"]:
        _text(channels, name)
        _u32(channels, 2)  # FLOAT
        _u32(channels, 0)  # pLinear and three reserved bytes
        _u32(channels, 1)  # xSampling
        _u32(channels, 1)  # ySampling
    channels.append(0)
    _attribute(header, "channels", "chlist", channels)
    var zero = List[UInt8]([UInt8(0)])
    _attribute(header, "compression", "compression", zero)
    var bounds = List[UInt8]()
    _u32(bounds, 0)
    _u32(bounds, 0)
    _u32(bounds, UInt32(width - 1))
    _u32(bounds, UInt32(height - 1))
    _attribute(header, "dataWindow", "box2i", bounds)
    _attribute(header, "displayWindow", "box2i", bounds)
    _attribute(header, "lineOrder", "lineOrder", zero)
    var one = List[UInt8]()
    _u32(one, bitcast[.uint32](Float32(1)))
    _attribute(header, "pixelAspectRatio", "float", one)
    var center = List[UInt8]()
    _u64(center, 0)
    _attribute(header, "screenWindowCenter", "v2f", center)
    _attribute(header, "screenWindowWidth", "float", one)
    var chromaticities = List[UInt8]()
    # Linear sRGB / Rec.709 chromaticities: red, green, blue, then D65 white.
    # fmt: off
    var xy: Array[Float32, 8] = [.64, .33, .30, .60, .15, .06, .3127, .3290]
    # fmt: on
    for value in xy:
        _u32(chromaticities, bitcast[.uint32](value))
    _attribute(header, "chromaticities", "chromaticities", chromaticities)
    var software = List(StringSpan("Bajo").as_bytes())
    _attribute(header, "software", "string", software)
    header.append(0)
    return header^


def write_exr_from_colors(
    path: String, width: Int, height: Int, pixels: ImmSpan[Color, _]
) raises:
    """Write top-to-bottom linear RGB without tone mapping or precision loss.

    Rows are streamed with one scanline of scratch storage. Pixel bits, including
    negative channels and IEEE nonfinite values, are preserved exactly.
    """
    if (
        width <= 0
        or height <= 0
        or width > Int(Int32.max) // 12
        or height > Int(Int32.max)
        or height > Int.max // width
        or len(pixels) != width * height
    ):
        raise Error(
            "EXR output requires valid dimensions and matching RGB pixels"
        )
    var header = _header(width, height)
    var offsets = List[UInt8](capacity=8 * height)
    var row_bytes = 12 * width
    var chunk_bytes = UInt64(row_bytes + 8)
    var first_chunk = UInt64(len(header)) + UInt64(height) * 8
    for y in range(height):
        _u64(offsets, first_chunk + UInt64(y) * chunk_bytes)
    var row = List[UInt8](capacity=row_bytes + 8)
    with open(path, "w") as output:
        output.write_bytes(header)
        output.write_bytes(offsets)
        for y in range(height):
            row.clear()
            _u32(row, UInt32(y))
            _u32(row, UInt32(row_bytes))
            # EXR channel planes follow the alphabetical header order B, G, R.
            comptime for channel in [2, 1, 0]:
                for x in range(width):
                    _u32(row, bitcast[.uint32](pixels[y * width + x][channel]))
            output.write_bytes(row)
