"""Compile-time shuffle masks for packed RGB and planar SIMD packets."""


def rgb_channel_mask[
    length: Int, channel: Int
]() -> Array[SIMDLength, 2 * length]:
    var mask = Array[SIMDLength, 2 * length](fill=0)
    for lane in range(2 * length):
        var offset = 3 * lane + channel
        mask[lane] = SIMDLength(
            (offset if offset < 2 * length else offset + length) if lane
            < length else 0
        )
    return mask^


def rgb_rg_mask[length: Int, part: Int]() -> Array[SIMDLength, length]:
    var mask = Array[SIMDLength, length](fill=0)
    for lane in range(length):
        var offset = part * length + lane
        mask[lane] = SIMDLength(
            offset // 3 + (offset % 3) * length if offset % 3 < 2 else 0
        )
    return mask^


def rgb_blue_mask[length: Int, part: Int]() -> Array[SIMDLength, length]:
    var mask = Array[SIMDLength, length](fill=0)
    for lane in range(length):
        var offset = part * length + lane
        mask[lane] = SIMDLength(
            length + offset // 3 if offset % 3 == 2 else lane
        )
    return mask^
