"""Linear-color area mipmaps with exact non-power-of-two pixel coverage."""

from std.math import ceil, floor


struct ImageMipmaps(Copyable, Defaultable):
    # Levels after the original image: width, height, and texel offset.
    var descriptors: List[UInt32]
    var pixels: List[Float32]
    var alpha: List[Float32]

    def level_count(self) -> Int:
        return 1 + len(self.descriptors) // 3


def build_image_mipmaps(
    width: Int,
    height: Int,
    pixels: ImmSpan[Float32, _],
    alpha: Optional[ImmSpan[Float32, _]] = Optional[
        ImmSpan[Float32, ImmStaticOrigin]
    ](),
) raises -> ImageMipmaps:
    """Build a pyramid after linear decoding, retaining straight RGB and alpha.

    Every destination texel integrates its full rectangular source footprint.
    This keeps constants and the image mean intact for odd dimensions, without
    duplicating edge texels or dropping the final row/column. The base image is
    borrowed; only the smaller levels own additional pixel storage.
    """
    var alpha_count = len(alpha.value()) if alpha else 0
    if (
        width <= 0
        or height <= 0
        or width > Int(Int32.max)
        or height > Int(Int32.max)
        or height > Int.max // 3 // width
        or len(pixels) != 3 * width * height
        or (alpha_count != 0 and alpha_count != width * height)
    ):
        raise Error("mipmap dimensions and image channels do not match")
    var result = ImageMipmaps()
    var source_width = width
    var source_height = height
    var source_offset = 0
    var base = True
    while source_width > 1 or source_height > 1:
        var target_width = max(source_width // 2, 1)
        var target_height = max(source_height // 2, 1)
        var target_offset = len(result.pixels) // 3
        if target_offset > Int(UInt32.max) - target_width * target_height:
            raise Error("mipmap storage exceeds 32-bit texel offsets")
        result.descriptors.extend(
            [UInt32(target_width), UInt32(target_height), UInt32(target_offset)]
        )
        result.pixels.resize(
            len(result.pixels) + 3 * target_width * target_height, fill=0
        )
        if alpha_count:
            result.alpha.resize(
                len(result.alpha) + target_width * target_height, fill=0
            )
        for y in range(target_height):
            var y0 = (
                Float64(y) * Float64(source_height) / Float64(target_height)
            )
            var y1 = (
                Float64(y + 1) * Float64(source_height) / Float64(target_height)
            )
            for x in range(target_width):
                var x0 = (
                    Float64(x) * Float64(source_width) / Float64(target_width)
                )
                var x1 = (
                    Float64(x + 1)
                    * Float64(source_width)
                    / Float64(target_width)
                )
                var rgb = Array[Float64, 3](fill=0)
                var opacity: Float64 = 0
                for sy in range(
                    Int(floor(y0)), min(Int(ceil(y1)), source_height)
                ):
                    var wy = min(y1, Float64(sy + 1)) - max(y0, Float64(sy))
                    for sx in range(
                        Int(floor(x0)), min(Int(ceil(x1)), source_width)
                    ):
                        var weight = wy * (
                            min(x1, Float64(sx + 1)) - max(x0, Float64(sx))
                        )
                        var source = sy * source_width + sx
                        for channel in range(3):
                            var value = pixels[
                                3 * source + channel
                            ] if base else result.pixels[
                                3 * (source_offset + source) + channel
                            ]
                            rgb[channel] += weight * Float64(value)
                        if alpha_count:
                            var value = alpha.value()[
                                source
                            ] if base else result.alpha[source_offset + source]
                            opacity += weight * Float64(value)
                var area = (x1 - x0) * (y1 - y0)
                var target = target_offset + y * target_width + x
                for channel in range(3):
                    result.pixels[3 * target + channel] = Float32(
                        rgb[channel] / area
                    )
                if alpha_count:
                    result.alpha[target] = Float32(opacity / area)
        source_width = target_width
        source_height = target_height
        source_offset = target_offset
        base = False
    return result^
