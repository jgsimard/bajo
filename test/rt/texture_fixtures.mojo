"""Raw and palette-friendly textures with exact Float32 patterns."""

from std.memory import bitcast
from bajo.rt.material_types import SurfaceStore, ImageTexture
from std.builtin.globals import global_constant
from bajo.core.color import _SRGB_U8_VALUES


def make_textures() -> SurfaceStore:
    var surfaces = SurfaceStore()
    _ = surfaces.add_image_texture(ImageTexture(1, 1, [3.5, 0.125, 0.75]))
    var pixels = List[Float32]()
    ref table = global_constant[_SRGB_U8_VALUES]()
    for index in range(17 * 17 * 3):
        pixels.append(table[index % 256])
    _ = surfaces.add_image_texture(ImageTexture(17, 17, pixels^))
    pixels = List[Float32]()
    for index in range(257 * 3):
        # More than 256 distinct values, with the overflow late enough to
        # exercise rollback after packed texels have already been appended.
        pixels.append(Float32(index // 3) / Float32(257.0) + 0.000001)
    _ = surfaces.add_image_texture(ImageTexture(257, 1, pixels^))
    pixels = List[Float32]()
    for index in range(17 * 17 * 3):
        # Arbitrary Float32 bits, including distinct signs of zero and HDR.
        var code = index % 256
        var word = UInt32(0x3E800001) + UInt32(code * 67991)
        if code == 0:
            word = UInt32(0x80000000)
        elif code == 1:
            word = 0
        pixels.append(bitcast[.float32](word))
    _ = surfaces.add_image_texture(ImageTexture(17, 17, pixels^))
    return surfaces^
