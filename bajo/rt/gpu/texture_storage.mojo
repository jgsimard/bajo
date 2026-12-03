"""Lossless GPU image packing with exact Float32 palettes and raw fallback."""

from layout import Coord, Idx, TileTensor, row_major
from std.memory import bitcast
from max.gpu.host import DeviceBuffer, DeviceContext
from bajo.rt.gpu.upload import _upload_nonempty
from bajo.rt.material_types import SurfaceStore, NO_TEXTURE
from bajo.rt.material_storage import TextureDescLayout


@fieldwise_init
struct PackedTextureTables:
    var descriptors: List[UInt32]
    var words: List[Float32]


@fieldwise_init
struct _TextureSource(TrivialRegisterPassable):
    var image: Int
    var width: Int
    var height: Int
    var first: Int
    var base: Bool
    var alpha: Bool


@fieldwise_init
struct TextureUploadPlan:
    var descriptors: List[UInt32]
    # Raw images stay in SurfaceStore; only compressed images own new words.
    var packed_images: List[List[Float32]]
    var word_count: Int
    var sources: List[_TextureSource]


def _source_pixels(
    surfaces: SurfaceStore, source: _TextureSource
) -> ImmSpan[Float32, origin_of(surfaces)]:
    ref image = surfaces.image_textures[source.image]
    if source.alpha:
        var pixels = ImmSpan(image.alpha) if source.base else ImmSpan(
            image.mipmaps.alpha
        )
        return ImmSpan(
            unsafe_ptr=pixels.unsafe_ptr()
            .unsafe_offset(source.first)
            .unsafe_origin_cast[origin_of(surfaces)](),
            length=source.width * source.height,
        )
    if source.base:
        return ImmSpan(
            unsafe_ptr=image.pixels.unsafe_ptr().unsafe_origin_cast[
                origin_of(surfaces)
            ](),
            length=len(image.pixels),
        )
    return ImmSpan(
        unsafe_ptr=image.mipmaps.pixels.unsafe_ptr()
        .unsafe_offset(source.first)
        .unsafe_origin_cast[origin_of(surfaces)](),
        length=3 * source.width * source.height,
    )


def _pack_level(pixels: ImmSpan[Float32, _]) -> Tuple[UInt32, List[Float32]]:
    var pixel_count = len(pixels) // 3
    var words = List[Float32]()
    if pixel_count <= 128:
        return (TextureDescLayout.RGB_F32, words^)
    var palette = Dict[UInt32, UInt32]()
    words = List[Float32](capacity=min(256 + pixel_count, 1024))
    words.resize(256, fill=0)
    for pixel in range(pixel_count):
        var packed = UInt32(0)
        comptime for channel in range(3):
            var value = pixels[3 * pixel + channel]
            var bits = bitcast[.uint32](value)
            var code: UInt32
            if case .some(existing) = palette.get(bits):
                code = existing
            else:
                if len(palette) == 256:
                    return (TextureDescLayout.RGB_F32, List[Float32]())
                code = UInt32(len(palette))
                palette[bits] = code
                words[Int(code)] = value
            packed |= code << UInt32(8 * channel)
        words.append(bitcast[.float32](packed))
    return (TextureDescLayout.PALETTE_RGB8, words^)


def plan_texture_upload(surfaces: SurfaceStore) raises -> TextureUploadPlan:
    """Store three 8-bit palette indices per texel when it saves memory.

    A palette contains the original Float32 bit patterns, not quantized values.
    Images with more than 256 distinct channel values remain Float32 RGB.
    The unused top byte of each packed texel stays zero, avoiding NaN payloads
    in the Float32 buffer that carries these words to the device.
    """
    var sources = List[_TextureSource]()
    for index in range(len(surfaces.image_textures)):
        ref image = surfaces.image_textures[index]
        sources.append(
            _TextureSource(index, image.width, image.height, 0, True, False)
        )
    for index in range(len(surfaces.image_textures)):
        ref image = surfaces.image_textures[index]
        for level in range(len(image.mipmaps.descriptors) // 3):
            sources.append(
                _TextureSource(
                    index,
                    Int(image.mipmaps.descriptors[3 * level]),
                    Int(image.mipmaps.descriptors[3 * level + 1]),
                    3 * Int(image.mipmaps.descriptors[3 * level + 2]),
                    False,
                    False,
                )
            )
    var scalar_indices = List[UInt32](
        length=len(surfaces.image_textures), fill=NO_TEXTURE
    )
    for index in range(len(surfaces.image_textures)):
        ref image = surfaces.image_textures[index]
        if not image.has_scalar_alpha:
            continue
        scalar_indices[index] = UInt32(len(sources))
        sources.append(
            _TextureSource(index, image.width, image.height, 0, True, True)
        )
        for level in range(len(image.mipmaps.descriptors) // 3):
            sources.append(
                _TextureSource(
                    index,
                    Int(image.mipmaps.descriptors[3 * level]),
                    Int(image.mipmaps.descriptors[3 * level + 1]),
                    Int(image.mipmaps.descriptors[3 * level + 2]),
                    False,
                    True,
                )
            )
    var descriptors = List[UInt32](
        length=len(sources) * TextureDescLayout.STRIDE,
        fill=0,
    )
    var records = TileTensor(
        descriptors,
        row_major(Coord(len(sources), Idx[TextureDescLayout.STRIDE])),
    )
    var packed_images = List[List[Float32]](capacity=len(sources))
    var word_count = 0
    for index in range(len(sources)):
        var source = sources[index]
        var offset = word_count
        var format = TextureDescLayout.scalar_f32
        var words = List[Float32]()
        if not source.alpha:
            format, words = _pack_level(_source_pixels(surfaces, source))
        if format == TextureDescLayout.scalar_f32:
            word_count += source.width * source.height
        elif format == TextureDescLayout.RGB_F32:
            word_count += 3 * source.width * source.height
        else:
            word_count += len(words)
        packed_images.append(words^)
        if word_count >= Int(UInt32.max):
            raise Error("GPU texture storage exceeds 32-bit word offsets")
        records[index, TextureDescLayout.PIXEL_OFFSET] = UInt32(offset)
        records[index, TextureDescLayout.WIDTH] = UInt32(source.width)
        records[index, TextureDescLayout.HEIGHT] = UInt32(source.height)
        records[index, TextureDescLayout.FORMAT] = format
        records[index, TextureDescLayout.mip_count] = 1
        records[index, TextureDescLayout.scalar_index] = NO_TEXTURE
        ref sampling = surfaces.image_textures[source.image].sampling
        records[index, TextureDescLayout.filter] = sampling.filter.value()
        records[index, TextureDescLayout.wrap] = sampling.wrap.value()
        records[index, TextureDescLayout.max_anisotropy] = bitcast[.uint32](
            sampling.max_anisotropy
        )
    var first_mip = len(surfaces.image_textures)
    for index in range(len(surfaces.image_textures)):
        ref image = surfaces.image_textures[index]
        records[index, TextureDescLayout.mip_first] = UInt32(first_mip)
        var levels = image.mipmaps.level_count()
        records[index, TextureDescLayout.mip_count] = UInt32(levels)
        first_mip += levels - 1
        var scalar = scalar_indices[index]
        records[index, TextureDescLayout.scalar_index] = scalar
        if scalar != NO_TEXTURE:
            records[Int(scalar), TextureDescLayout.mip_first] = scalar + 1
            records[Int(scalar), TextureDescLayout.mip_count] = UInt32(levels)
    return TextureUploadPlan(descriptors^, packed_images^, word_count, sources^)


def pack_texture_tables(surfaces: SurfaceStore) raises -> PackedTextureTables:
    """Materialize a plan for host-side inspection and reference checks."""
    var plan = plan_texture_upload(surfaces)
    var words = List[Float32](capacity=plan.word_count)
    var records = TileTensor(
        plan.descriptors,
        row_major(Coord(len(plan.sources), Idx[TextureDescLayout.STRIDE])),
    )
    for index in range(len(plan.sources)):
        if (
            records[index, TextureDescLayout.FORMAT]
            != TextureDescLayout.PALETTE_RGB8
        ):
            words.extend(_source_pixels(surfaces, plan.sources[index]))
        else:
            words.extend(ImmSpan(plan.packed_images[index]))
    return PackedTextureTables(plan.descriptors.copy(), words^)


def upload_texture_pixels(
    mut ctx: DeviceContext, surfaces: SurfaceStore, plan: TextureUploadPlan
) raises -> DeviceBuffer[.float32]:
    """Copy raw or packed images directly into pinned staging storage."""
    if plan.word_count == 0:
        return _upload_nonempty(ctx, List[Float32]())
    var staging = ctx.enqueue_create_host_buffer[.float32](plan.word_count)
    var target = ctx.enqueue_create_buffer[.float32](plan.word_count)
    var records = TileTensor(
        plan.descriptors,
        row_major(Coord(len(plan.sources), Idx[TextureDescLayout.STRIDE])),
    )
    for index in range(len(plan.sources)):
        var first = Int(records[index, TextureDescLayout.PIXEL_OFFSET])
        if (
            records[index, TextureDescLayout.FORMAT]
            != TextureDescLayout.PALETTE_RGB8
        ):
            var pixels = _source_pixels(surfaces, plan.sources[index])
            staging.as_span()[first : first + len(pixels)].copy_from(pixels)
        else:
            ref words = plan.packed_images[index]
            staging.as_span()[first : first + len(words)].copy_from(words)
    staging.enqueue_copy_to(target)
    return target^
