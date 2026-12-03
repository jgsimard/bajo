"""Pixel addressing, RGB sampling and bulk color-image conversion."""

from layout import TileTensor, Coord, Idx, row_major
from max.algorithm import parallelize
from std.builtin.globals import global_constant
from std.math import ceildiv, floor
from std.sys import num_logical_cores, simd_width_of
from bajo.core import Vec3
from bajo.core.color import _SRGB_U8_VALUES, luminance
from bajo.core.tensor_gather import gather_record_vec3, gather_record_field
from .mipmap import ImageMipmaps, build_image_mipmaps
from .texture_filter import (
    TextureFilter,
    TextureFootprint,
    TexturePyramid,
    MipDimensions,
    sample_texture,
    image_coordinates,
    TextureSampling,
    TextureWrap,
)

comptime SRGB_SIMD_WIDTH = simd_width_of[Float32]()
comptime SRGB_CHANNELS_PER_TASK = 4 * 1024 * 1024


def linearize_srgb_u8[
    channels_per_task: Int = SRGB_CHANNELS_PER_TASK
](encoded: List[UInt8]) -> List[Float32]:
    """Convert exact u8 sRGB values with threaded native-width SIMD gathers."""
    ref table = global_constant[_SRGB_U8_VALUES]()
    var pixels = List[Float32](unsafe_uninit_length=len(encoded))
    var vector_end = len(encoded) - len(encoded) % SRGB_SIMD_WIDTH
    var vector_count = vector_end // SRGB_SIMD_WIDTH
    comptime assert channels_per_task >= SRGB_SIMD_WIDTH
    var vectors_per_task = channels_per_task // SRGB_SIMD_WIDTH
    var task_count = ceildiv(vector_count, vectors_per_task)

    def worker(task_idx: Int) {imm, mut pixels}:
        var vector_begin = task_idx * vectors_per_task
        var vector_stop = min(vector_begin + vectors_per_task, vector_count)
        var encoded_ptr = encoded.unsafe_ptr()
        var table_ptr = table.unsafe_ptr()
        var pixels_ptr = pixels.unsafe_ptr()
        for vector_idx in range(vector_begin, vector_stop):
            var base = vector_idx * SRGB_SIMD_WIDTH
            var indices = (
                encoded_ptr.unsafe_offset(base)
                .unsafe_load[width=SRGB_SIMD_WIDTH]()
                .cast[.int32]()
            )
            var linear = table_ptr.unsafe_gather(indices)
            pixels_ptr.unsafe_offset(base).unsafe_store[width=SRGB_SIMD_WIDTH](
                linear
            )

    if task_count > 1:
        parallelize(worker, task_count, min(num_logical_cores(), task_count))
    elif task_count == 1:
        worker(0)

    for index in range(vector_end, len(encoded)):
        pixels[index] = table[Int(encoded[index])]
    return pixels^


@inline(.always)
def image_pixel_index[
    length: SIMDLength = 1
](
    width: Int,
    height: Int,
    u: SIMD[.float32, length],
    v: SIMD[.float32, length],
) -> SIMD[.int64, length]:
    """Repeat UVs and map their lower-left origin to top-to-bottom RGB rows."""
    var wrapped_u = u - floor(u)
    var wrapped_v = v - floor(v)
    var x = min(
        (wrapped_u * Float32(width)).cast[.int64](),
        SIMD[.int64, length](width - 1),
    )
    var y = min(
        ((1.0 - wrapped_v) * Float32(height)).cast[.int64](),
        SIMD[.int64, length](height - 1),
    )
    return y * SIMD[.int64, length](width) + x


@inline(.always)
def sample_image_texture[
    length: SIMDLength,
](
    pixels: TileTensor[.float32, _, _],
    width: Int,
    height: Int,
    u: SIMD[.float32, length],
    v: SIMD[.float32, length],
) -> Vec3[.float32, .WORLD, length]:
    return gather_record_vec3(pixels, image_pixel_index(width, height, u, v))


@inline(.always)
def load_environment_texel[
    length: SIMDLength,
](
    pixels: TileTensor[.float32, _, _],
    index: SIMD[.int64, length],
) -> Vec3[
    .float32, .WORLD, length
]:
    var value = gather_record_vec3(pixels, index)
    return Vec3[.float32, .WORLD, length](
        max(value.x, 0.0), max(value.y, 0.0), max(value.z, 0.0)
    )


@inline(.always)
def sample_environment_texture[
    length: SIMDLength,
](
    pixels: TileTensor[.float32, _, _],
    width: Int,
    height: Int,
    u: SIMD[.float32, length],
    v: SIMD[.float32, length],
) -> Vec3[.float32, .WORLD, length]:
    """Clamp equal-area UVs to the environment's top-to-bottom RGB rows."""
    var x = (
        (u * Float32(width))
        .cast[.int64]()
        .clamp(0, SIMD[.int64, length](width - 1))
    )
    var y = (
        (v * Float32(height))
        .cast[.int64]()
        .clamp(0, SIMD[.int64, length](height - 1))
    )
    return load_environment_texel(pixels, y * SIMD[.int64, length](width) + x)


@inline(.always)
def sample_image_texture_bilinear[
    length: SIMDLength,
](
    pixels: TileTensor[.float32, _, _],
    width: Int,
    height: Int,
    u: SIMD[.float32, length],
    v: SIMD[.float32, length],
) -> Vec3[.float32, .WORLD, length]:
    var x = (u - floor(u)) * Float32(width) - 0.5
    var y = (1.0 - (v - floor(v))) * Float32(height) - 0.5
    var fx = floor(x)
    var fy = floor(y)
    var dx = x - fx
    var dy = y - fy
    var x0 = fx.cast[.int64]()
    var y0 = fy.cast[.int64]()
    var w = SIMD[.int64, length](width)
    var h = SIMD[.int64, length](height)
    var x1 = ((x0 + 1) % w + w) % w
    var y1 = ((y0 + 1) % h + h) % h
    x0 = (x0 % w + w) % w
    y0 = (y0 % h + h) % h
    var top = (
        gather_record_vec3(pixels, y0 * w + x0) * (1.0 - dx)
        + gather_record_vec3(pixels, y0 * w + x1) * dx
    )
    var bottom = (
        gather_record_vec3(pixels, y1 * w + x0) * (1.0 - dx)
        + gather_record_vec3(pixels, y1 * w + x1) * dx
    )
    return top * (1.0 - dy) + bottom * dy


@inline(.always)
def sample_scalar_texture_bilinear[
    length: SIMDLength,
](
    pixels: TileTensor[.float32, _, _],
    width: Int,
    height: Int,
    u: SIMD[.float32, length],
    v: SIMD[.float32, length],
) -> SIMD[.float32, length]:
    var x = (u - floor(u)) * Float32(width) - 0.5
    var y = (1.0 - (v - floor(v))) * Float32(height) - 0.5
    var fx = floor(x)
    var fy = floor(y)
    var dx = x - fx
    var dy = y - fy
    var x0 = fx.cast[.int64]()
    var y0 = fy.cast[.int64]()
    var w = SIMD[.int64, length](width)
    var h = SIMD[.int64, length](height)
    var x1 = ((x0 + 1) % w + w) % w
    var y1 = ((y0 + 1) % h + h) % h
    x0 = (x0 % w + w) % w
    y0 = (y0 % h + h) % h
    var top = (
        gather_record_field[0](pixels, y0 * w + x0) * (1.0 - dx)
        + gather_record_field[0](pixels, y0 * w + x1) * dx
    )
    var bottom = (
        gather_record_field[0](pixels, y1 * w + x0) * (1.0 - dx)
        + gather_record_field[0](pixels, y1 * w + x1) * dx
    )
    return top * (1.0 - dy) + bottom * dy


struct ImageTexture:
    """Linear RGB image used by host-side material sampling."""

    var width: Int
    var height: Int
    var pixels: List[Float32]
    var alpha: List[Float32]
    var has_scalar_alpha: Bool
    var mipmaps: ImageMipmaps
    var sampling: TextureSampling

    def __init__(
        out self,
        width: Int,
        height: Int,
        var pixels: List[Float32],
        var alpha: List[Float32] = {},
        sampling: TextureSampling = TextureSampling(),
    ):
        self.width = width
        self.height = height
        self.pixels = pixels^
        self.alpha = alpha^
        self.has_scalar_alpha = False
        self.mipmaps = {}
        self.sampling = sampling
        for value in self.alpha:
            if value != 1.0:
                self.has_scalar_alpha = True
                break

    def prepare_mipmaps(mut self) raises:
        """Prepare filtering after decoding or editing the linear pixel arrays.
        """
        self.sampling.validate()
        self.has_scalar_alpha = False
        for value in self.alpha:
            if value != 1:
                self.has_scalar_alpha = True
                break
        if self.has_scalar_alpha:
            self.mipmaps = build_image_mipmaps(
                self.width, self.height, self.pixels, self.alpha
            )
        else:
            self.mipmaps = build_image_mipmaps(
                self.width, self.height, self.pixels
            )

    def sample_filtered[
        length: SIMDLength = 1
    ](
        self,
        u: SIMD[.float32, length],
        v: SIMD[.float32, length],
        footprint: TextureFootprint[length],
    ) -> Vec3[.float32, .WORLD, length]:
        return self.sample_filtered(
            u, v, footprint, self.sampling.filter, self.sampling.max_anisotropy
        )

    def sample_filtered[
        length: SIMDLength = 1
    ](
        self,
        u: SIMD[.float32, length],
        v: SIMD[.float32, length],
        footprint: TextureFootprint[length],
        filter: TextureFilter,
        max_anisotropy: Float32 = 8,
    ) -> Vec3[.float32, .WORLD, length]:
        var view = _ImagePyramidView(Pointer(to=self), False, False)
        var s, t = self.sampling.coordinates(u, v)
        return sample_texture(
            view, s, t, footprint.scale(1, -1), filter, max_anisotropy
        )

    def sample_scalar_filtered[
        length: SIMDLength = 1
    ](
        self,
        u: SIMD[.float32, length],
        v: SIMD[.float32, length],
        footprint: TextureFootprint[length],
    ) -> SIMD[.float32, length]:
        return self.sample_scalar_filtered(
            u, v, footprint, self.sampling.filter, self.sampling.max_anisotropy
        )

    def sample_scalar_filtered[
        length: SIMDLength = 1
    ](
        self,
        u: SIMD[.float32, length],
        v: SIMD[.float32, length],
        footprint: TextureFootprint[length],
        filter: TextureFilter,
        max_anisotropy: Float32 = 8,
    ) -> SIMD[.float32, length]:
        var view = _ImagePyramidView(Pointer(to=self), True, False)
        var s, t = self.sampling.coordinates(u, v)
        return sample_texture(
            view, s, t, footprint.scale(1, -1), filter, max_anisotropy
        ).x

    def sample_environment_filtered[
        length: SIMDLength = 1
    ](
        self,
        u: SIMD[.float32, length],
        v: SIMD[.float32, length],
        footprint: TextureFootprint[length],
    ) -> Vec3[.float32, .WORLD, length]:
        return self.sample_environment_filtered(
            u, v, footprint, self.sampling.filter, self.sampling.max_anisotropy
        )

    def sample_environment_filtered[
        length: SIMDLength = 1
    ](
        self,
        u: SIMD[.float32, length],
        v: SIMD[.float32, length],
        footprint: TextureFootprint[length],
        filter: TextureFilter,
        max_anisotropy: Float32 = 8,
    ) -> Vec3[.float32, .WORLD, length]:
        var view = _ImagePyramidView(Pointer(to=self), False, True)
        return sample_texture(view, u, v, footprint, filter, max_anisotropy)

    @inline(.always)
    def sample[
        length: SIMDLength = 1
    ](self, u: SIMD[.float32, length], v: SIMD[.float32, length]) -> Vec3[
        .float32, .WORLD, length
    ]:
        return sample_image_texture(
            TileTensor(
                ptr=self.pixels.unsafe_ptr(),
                layout=row_major(Coord(self.width * self.height, Idx[3])),
            ),
            self.width,
            self.height,
            u,
            v,
        )

    @inline(.always)
    def sample_luminance[
        length: SIMDLength = 1
    ](self, u: SIMD[.float32, length], v: SIMD[.float32, length]) -> SIMD[
        .float32, length
    ]:
        return luminance(self.sample(u, v))

    @inline(.always)
    def sample_bilinear[
        length: SIMDLength = 1
    ](self, u: SIMD[.float32, length], v: SIMD[.float32, length]) -> Vec3[
        .float32, .WORLD, length
    ]:
        return sample_image_texture_bilinear(
            TileTensor(
                ptr=self.pixels.unsafe_ptr(),
                layout=row_major(Coord(self.width * self.height, Idx[3])),
            ),
            self.width,
            self.height,
            u,
            v,
        )

    @inline(.always)
    def sample_scalar_bilinear[
        length: SIMDLength = 1
    ](self, u: SIMD[.float32, length], v: SIMD[.float32, length]) -> SIMD[
        .float32, length
    ]:
        # PBRT scalar maps use meaningful alpha, otherwise average RGB.
        if self.has_scalar_alpha:
            return sample_scalar_texture_bilinear(
                TileTensor(
                    ptr=self.alpha.unsafe_ptr(),
                    layout=row_major(Coord(self.width * self.height, Idx[1])),
                ),
                self.width,
                self.height,
                u,
                v,
            )
        var rgb = self.sample_bilinear(u, v)
        return (rgb.x + rgb.y + rgb.z) / 3.0

    @inline(.always)
    def sample_environment[
        length: SIMDLength = 1
    ](self, u: SIMD[.float32, length], v: SIMD[.float32, length]) -> Vec3[
        .float32, .WORLD, length
    ]:
        """Nearest lookup in PBRT's top-to-bottom equal-area image domain."""
        return sample_environment_texture(
            TileTensor(
                ptr=self.pixels.unsafe_ptr(),
                layout=row_major(Coord(self.width * self.height, Idx[3])),
            ),
            self.width,
            self.height,
            u,
            v,
        )


@fieldwise_init
struct _ImagePyramidView[origin: ImmOrigin](
    TexturePyramid, TrivialRegisterPassable
):
    var image: ImmPointer[ImageTexture, Self.origin]
    var scalar: Bool
    var environment: Bool

    def level_count(self) -> Int:
        return self.image[].mipmaps.level_count()

    def dimensions[
        width: SIMDLength
    ](self, level: SIMD[.int32, width]) -> MipDimensions[width]:
        ref image = self.image[]
        var w = SIMD[.int32, width](Int32(image.width))
        var h = SIMD[.int32, width](Int32(image.height))
        if len(image.mipmaps.descriptors):
            var index = max(level - 1, 0).cast[.int64]() * 3
            var descriptors = image.mipmaps.descriptors.unsafe_ptr()
            w = level.eq(0).select(
                w, descriptors.unsafe_gather(index).cast[.int32]()
            )
            h = level.eq(0).select(
                h, descriptors.unsafe_gather(index + 1).cast[.int32]()
            )
        return MipDimensions[width](w, h)

    def texel[
        width: SIMDLength
    ](
        self,
        level: SIMD[.int32, width],
        x: SIMD[.int32, width],
        y: SIMD[.int32, width],
    ) -> Vec3[.float32, .WORLD, width]:
        ref image = self.image[]
        var dimensions = self.dimensions(level)
        var w = dimensions.width
        var h = dimensions.height
        var sx, sy = image_coordinates(
            x, y, w, h, self.environment, image.sampling.wrap
        )
        var index = sy.cast[.int64]() * w.cast[.int64]() + sx.cast[.int64]()
        var base = level.eq(0)
        var color = Vec3[.float32, .WORLD, width](0)
        if base.reduce_or():
            if self.scalar and image.has_scalar_alpha:
                var value = image.alpha.unsafe_ptr().unsafe_gather(
                    index, base, SIMD[.float32, width](0)
                )
                color = Vec3[.float32, .WORLD, width](value, value, value)
            else:
                comptime for channel in range(3):
                    color[channel] = image.pixels.unsafe_ptr().unsafe_gather(
                        3 * index + Int64(channel), base, color[channel]
                    )
        if (~base).reduce_or():
            var descriptor = max(level - 1, 0).cast[.int64]() * 3 + 2
            var offset = (
                image.mipmaps.descriptors.unsafe_ptr()
                .unsafe_gather(descriptor)
                .cast[.int64]()
            )
            index += offset
            if self.scalar and image.has_scalar_alpha:
                var value = image.mipmaps.alpha.unsafe_ptr().unsafe_gather(
                    index, ~base, SIMD[.float32, width](0)
                )
                color = Vec3.select(
                    base,
                    color,
                    Vec3[.float32, .WORLD, width](value, value, value),
                )
            else:
                comptime for channel in range(3):
                    color[
                        channel
                    ] = image.mipmaps.pixels.unsafe_ptr().unsafe_gather(
                        3 * index + Int64(channel), ~base, color[channel]
                    )
        if not self.environment and image.sampling.wrap == .black:
            var inside = x.ge(0) & x.lt(w) & y.ge(0) & y.lt(h)
            color = Vec3.select(inside, color, Vec3[.float32, .WORLD, width](0))
        if self.scalar and not image.has_scalar_alpha:
            var average = (color.x + color.y + color.z) / 3
            return Vec3[.float32, .WORLD, width](average, average, average)
        return color
