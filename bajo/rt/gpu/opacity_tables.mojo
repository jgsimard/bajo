"""Scalar image pyramids and primitive-opacity bindings for GPU traversal."""

from std.memory import bitcast
from max.gpu.host import DeviceBuffer, DeviceContext
from bajo.core.image import ImageTexture
from bajo.rt.gpu.upload import _upload_nonempty
from bajo.rt.gpu.views import GpuOpacityView
from bajo.rt.material_types import NO_TEXTURE
from bajo.rt.material_storage import TextureDescLayout
from bajo.rt.scene_data import SceneData


@fieldwise_init
struct PackedOpacityTables:
    var keys: List[UInt32]
    var descriptors: List[UInt32]
    var parameters: List[Float32]
    var pixels: List[Float32]


def _append_scalar_level(
    mut pixels: List[Float32], image: ImageTexture, level: Int
) raises -> List[UInt32]:
    var width = image.width
    var height = image.height
    var first = 0
    if level > 0:
        width = Int(image.mipmaps.descriptors[3 * (level - 1)])
        height = Int(image.mipmaps.descriptors[3 * (level - 1) + 1])
        first = Int(image.mipmaps.descriptors[3 * (level - 1) + 2])
    if len(pixels) + width * height >= Int(UInt32.max):
        raise Error("GPU scalar opacity images exceed 32-bit offsets")
    var offset = UInt32(len(pixels))
    if image.has_scalar_alpha:
        var source = ImmSpan(image.alpha) if level == 0 else ImmSpan(
            image.mipmaps.alpha
        )
        pixels.extend(source[first : first + width * height])
    else:
        var source = ImmSpan(image.pixels) if level == 0 else ImmSpan(
            image.mipmaps.pixels
        )
        for pixel in range(first, first + width * height):
            pixels.append(
                (
                    source[3 * pixel]
                    + source[3 * pixel + 1]
                    + source[3 * pixel + 2]
                )
                / 3
            )
    return List[UInt32](
        [
            offset,
            UInt32(width),
            UInt32(height),
            TextureDescLayout.scalar_f32,
            0,
            1,
            image.sampling.filter.value(),
            image.sampling.wrap.value(),
            bitcast[.uint32](image.sampling.max_anisotropy),
            NO_TEXTURE,
        ]
    )


def pack_opacity_tables(data: SceneData) raises -> PackedOpacityTables:
    var keys = List[UInt32]()
    for entry in data.opacity().records.items():
        keys.append(entry.key)
    sort(keys)
    var descriptors = List[UInt32](
        length=TextureDescLayout.STRIDE * len(keys), fill=0
    )
    var parameters = List[Float32](capacity=3 * len(keys))
    var pixels = List[Float32]()
    var images = Dict[UInt32, List[UInt32]]()
    for index in range(len(keys)):
        ref opacity = data.opacity().records[keys[index]]
        var row = List[UInt32](length=TextureDescLayout.STRIDE, fill=0)
        row[TextureDescLayout.PIXEL_OFFSET] = NO_TEXTURE
        if opacity.texture_index != NO_TEXTURE:
            if case .some(stored) = images.get(opacity.texture_index):
                row = stored.copy()
            else:
                ref image = data.surfaces().image_textures[
                    Int(opacity.texture_index)
                ]
                row = _append_scalar_level(pixels, image, 0)
                row[TextureDescLayout.mip_first] = UInt32(
                    len(descriptors) // TextureDescLayout.STRIDE
                )
                row[TextureDescLayout.mip_count] = UInt32(
                    image.mipmaps.level_count()
                )
                for level in range(1, image.mipmaps.level_count()):
                    descriptors.extend(
                        _append_scalar_level(pixels, image, level)
                    )
                images[opacity.texture_index] = row.copy()
        for field in range(TextureDescLayout.STRIDE):
            descriptors[index * TextureDescLayout.STRIDE + field] = row[field]
        parameters.extend([opacity.scale, opacity.u_scale, opacity.v_scale])
    return PackedOpacityTables(keys^, descriptors^, parameters^, pixels^)


struct GpuOpacityTables:
    var keys: DeviceBuffer[.uint32]
    var descriptors: DeviceBuffer[.uint32]
    var parameters: DeviceBuffer[.float32]
    var pixels: DeviceBuffer[.float32]
    var count: Int32
    var texture_descs: Optional[DeviceBuffer[.uint32]]
    var shared: Bool

    def __init__(
        out self,
        mut ctx: DeviceContext,
        data: SceneData,
        var texture_descs: Optional[DeviceBuffer[.uint32]] = {},
        texture_pixels: Optional[DeviceBuffer[.float32]] = {},
    ) raises:
        if Bool(texture_descs) != Bool(texture_pixels):
            raise Error(
                "shared opacity textures require descriptors and pixels"
                " together"
            )
        if texture_descs and texture_pixels:
            var keys = List[UInt32]()
            for entry in data.opacity().records.items():
                keys.append(entry.key)
            sort(keys)
            var indices = List[UInt32]()
            var parameters = List[Float32]()
            for key in keys:
                ref opacity = data.opacity().records[key]
                indices.append(opacity.texture_index)
                parameters.extend(
                    [opacity.scale, opacity.u_scale, opacity.v_scale]
                )
            self.count = Int32(len(keys))
            self.keys = _upload_nonempty(ctx, keys)
            self.descriptors = _upload_nonempty(ctx, indices)
            self.parameters = _upload_nonempty(ctx, parameters)
            self.pixels = texture_pixels.value().copy()
            self.texture_descs = texture_descs^
            self.shared = True
        else:
            var packed = pack_opacity_tables(data)
            self.count = Int32(len(packed.keys))
            self.keys = _upload_nonempty(ctx, packed.keys)
            self.descriptors = _upload_nonempty(ctx, packed.descriptors)
            self.parameters = _upload_nonempty(ctx, packed.parameters)
            self.pixels = _upload_nonempty(ctx, packed.pixels)
            self.texture_descs = {}
            self.shared = False

    def view(
        self,
    ) -> GpuOpacityView[
        origin_of(
            self.keys,
            self.descriptors,
            self.parameters,
            self.pixels,
            self.texture_descs.value(),
        )
    ]:
        comptime origin = origin_of(
            self.keys,
            self.descriptors,
            self.parameters,
            self.pixels,
            self.texture_descs.value(),
        )
        var descriptors: ImmPointer[
            UInt32, origin
        ] = self.descriptors.unsafe_ptr().as_imm()
        if self.shared:
            descriptors = self.texture_descs.value().unsafe_ptr().as_imm()
        return GpuOpacityView[origin](
            self.keys.unsafe_ptr().as_imm(),
            self.descriptors.unsafe_ptr().as_imm(),
            self.parameters.unsafe_ptr().as_imm(),
            self.pixels.unsafe_ptr().as_imm(),
            self.count,
            self.shared,
            descriptors,
        )
