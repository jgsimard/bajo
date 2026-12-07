"""Material record schemas shared by CPU preparation and GPU upload.

Logical coordinates are [material, field]. GPU records keep fields adjacent;
CPU tables keep materials adjacent so SIMD lanes can gather one field.
"""

from layout import TileTensor, TensorLayout, Coord, Idx, row_major, col_major
from bajo.core.tensor_gather import gather_record_field, gather_record_vec3
from bajo.rt.material_parameters import CoatedParameters
from bajo.rt.material_types import (
    SurfaceStore,
    CoatedDiffuse,
    _material_field_index,
)
from bajo.core.color import Color
from std.memory import bitcast


struct RgbMaterialLayout:
    comptime STRIDE = 3
    comptime R = 0
    comptime G = 1
    comptime B = 2


struct MetalLayout:
    comptime STRIDE = 5
    comptime ALBEDO = 0
    comptime FUZZ = 3
    comptime texture = 4


struct CoatedDiffuseLayout:
    comptime STRIDE = 27
    comptime ALBEDO = 0
    comptime ROUGHNESS = 3
    comptime ETA = 4
    comptime THICKNESS = 5
    comptime LAYER_ALBEDO = 6
    comptime G = 9
    comptime MAX_DEPTH = 10
    comptime N_SAMPLES = 11
    comptime DISPLACEMENT_SCALE = 12
    comptime DISPLACEMENT_U_SCALE = 13
    comptime DISPLACEMENT_V_SCALE = 14
    comptime CONDUCTOR_ETA = 15
    comptime CONDUCTOR_K = 18
    comptime CONDUCTOR_ROUGHNESS = 21
    comptime ROUGHNESS_SCALE = 22
    comptime ROUGHNESS_U_SCALE = 23
    comptime ROUGHNESS_V_SCALE = 24
    comptime REMAP_ROUGHNESS = 25
    comptime CONDUCTOR_REFLECTANCE = 26

    comptime FIELDS = ParameterList.Of[
        StaticString("albedo"),
        StaticString("roughness"),
        StaticString("eta"),
        StaticString("thickness"),
        StaticString("layer_albedo"),
        StaticString("g"),
        StaticString("max_depth"),
        StaticString("n_samples"),
        StaticString("displacement_scale"),
        StaticString("displacement_u_scale"),
        StaticString("displacement_v_scale"),
        StaticString("conductor_eta"),
        StaticString("conductor_k"),
        StaticString("conductor_roughness"),
        StaticString("roughness_scale"),
        StaticString("roughness_u_scale"),
        StaticString("roughness_v_scale"),
        StaticString("remap_roughness"),
        StaticString("conductor_reflectance"),
    ]()

    comptime TEXTURE_STRIDE = 3
    comptime ALBEDO_TEXTURE = 0
    comptime DISPLACEMENT_TEXTURE = 1
    comptime ROUGHNESS_TEXTURE = 2


struct DielectricLayout:
    comptime STRIDE = 6
    comptime ETA = 0
    comptime DISPLACEMENT_SCALE = 1
    comptime DISPLACEMENT_U_SCALE = 2
    comptime DISPLACEMENT_V_SCALE = 3
    comptime DISPLACEMENT_TEXTURE = 4
    comptime ROUGHNESS = 5


struct TextureDescLayout:
    comptime STRIDE = 10
    comptime PIXEL_OFFSET = 0
    comptime WIDTH = 1
    comptime HEIGHT = 2
    comptime FORMAT = 3
    comptime mip_first = 4
    comptime mip_count = 5
    comptime filter = 6
    comptime wrap = 7
    comptime max_anisotropy = 8
    comptime scalar_index = 9
    comptime scalar_f32 = UInt32(2)
    comptime RGB_F32 = UInt32(0)
    comptime PALETTE_RGB8 = UInt32(1)


def load_coated_parameters[
    Layout: TensorLayout,
    //,
    length: SIMDLength,
](
    records: TileTensor[.float32, Layout, _],
    ids: SIMD[.uint32, length],
    uniform: Bool = False,
) -> CoatedParameters[length]:
    """Decode the same fields from scalar records or SIMD material columns.

    Callers replace inactive IDs with a valid ID before gathering. Texture
    sampling stays in each backend and replaces conductor roughness afterwards.
    """
    return CoatedParameters[length](
        gather_record_field[CoatedDiffuseLayout.ROUGHNESS](
            records, ids, uniform
        ),
        gather_record_field[CoatedDiffuseLayout.ETA](records, ids, uniform),
        gather_record_field[CoatedDiffuseLayout.THICKNESS](
            records, ids, uniform
        ),
        gather_record_vec3[.WORLD, CoatedDiffuseLayout.LAYER_ALBEDO](
            records, ids, uniform
        ),
        gather_record_field[CoatedDiffuseLayout.G](records, ids, uniform),
        gather_record_field[CoatedDiffuseLayout.MAX_DEPTH](
            records, ids, uniform
        ),
        gather_record_field[CoatedDiffuseLayout.N_SAMPLES](
            records, ids, uniform
        ),
        gather_record_vec3[.WORLD, CoatedDiffuseLayout.CONDUCTOR_ETA](
            records, ids, uniform
        ),
        gather_record_vec3[.WORLD, CoatedDiffuseLayout.CONDUCTOR_K](
            records, ids, uniform
        ),
        gather_record_field[CoatedDiffuseLayout.CONDUCTOR_ROUGHNESS](
            records, ids, uniform
        ),
    )


def _material_record_width[Material: Copyable, *names: StaticString]() -> Int:
    var width = 0
    comptime for index in range(len(names)):
        comptime field = _material_field_index[Material, names[index]]()
        comptime assert field >= 0, "unknown material record field"
        width += 3 if reflect[Material].field_types()[field] == Color else 1
    return width


@inline(.always)
def _store_material_record[
    Material: Copyable,
    origin: MutOrigin,
    Layout: TensorLayout,
    dtype: DType,
    //,
    *names: StaticString,
](records: TileTensor[dtype, Layout, origin], row: Int, material: Material):
    var offset = 0
    comptime for index in range(len(names)):
        comptime field = _material_field_index[Material, names[index]]()
        comptime Value = reflect[Material].field_types()[field]
        ref value = reflect[Material].field_ref[field](material)
        comptime if Value == Color:
            var color = rebind[Color](value)
            comptime for axis in range(3):
                records[row, offset + axis] = color[axis].cast[dtype]()
        elif Value == UInt32:
            var bits = rebind[UInt32](value)
            comptime if dtype == .float32:
                records[row, offset] = bitcast[.float32](bits).cast[dtype]()
            else:
                records[row, offset] = bits.cast[dtype]()
        elif Value == Bool:
            records[row, offset] = UInt32(1 if rebind[Bool](value) else 0).cast[
                dtype
            ]()
        elif Value == Int:
            records[row, offset] = Float32(rebind[Int](value)).cast[dtype]()
        else:
            comptime assert (
                Value == Float32
            ), "unsupported material record field"
            records[row, offset] = rebind[Float32](value).cast[dtype]()
        offset += 3 if Value == Color else 1


def pack_material_records[
    Material: Copyable,
    //,
    COLUMN_MAJOR: Bool,
    dtype: DType,
    *names: StaticString,
](materials: ImmSpan[Material, _]) -> List[Scalar[dtype]]:
    """Pack named authoring fields; all field selection is resolved at compile time.
    """
    comptime width = _material_record_width[Material, *names]()
    var out = List[Scalar[dtype]](unsafe_uninit_length=len(materials) * width)
    var shape = Coord(len(materials), Idx[width])
    comptime if COLUMN_MAJOR:
        var records = TileTensor(out, col_major(shape))
        for row in range(len(materials)):
            _store_material_record[*names](records, row, materials[row])
    else:
        var records = TileTensor(out, row_major(shape))
        for row in range(len(materials)):
            _store_material_record[*names](records, row, materials[row])
    return out^


def store_coated_material[
    origin: MutOrigin, Layout: TensorLayout
](
    records: TileTensor[.float32, Layout, origin],
    idx: Int,
    material: CoatedDiffuse,
):
    _store_material_record[*CoatedDiffuseLayout.FIELDS](records, idx, material)


def pack_coated_materials[
    COLUMN_MAJOR: Bool
](surfaces: SurfaceStore) -> List[Float32]:
    comptime assert (
        _material_record_width[CoatedDiffuse, *CoatedDiffuseLayout.FIELDS]()
        == CoatedDiffuseLayout.STRIDE
    )
    return pack_material_records[
        COLUMN_MAJOR, .float32, *CoatedDiffuseLayout.FIELDS
    ](surfaces.coated_diffuses)
