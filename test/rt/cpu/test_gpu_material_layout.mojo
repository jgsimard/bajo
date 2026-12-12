"""CPU/GPU material layouts retain field offsets and decoder semantics."""

comptime TEST_FUNCTIONS = __functions_in_module()

from layout import TileTensor, Coord, Idx, row_major, col_major
from bajo.rt.material_storage import (
    CoatedDiffuseLayout,
    pack_coated_materials,
    load_coated_parameters,
)

from std.memory import bitcast
from std.testing import assert_equal, assert_raises

from bajo.core import Point3f32, Vec3f32, normalize
from test.helpers import assert_vec_equal
from bajo.rt.material_types import (
    ImageTexture,
    NO_TEXTURE,
    SurfaceId,
    SurfaceStore,
    Lambertian,
    Dielectric,
    Emissive,
)
from bajo.core.color import Color
from bajo.rt.scene_data import SceneBuilder, SceneData
from bajo.rt.gpu.config import GpuRtSceneKind
from bajo.rt.gpu.material_layout import _load_gpu_coated_parameters
from bajo.rt.gpu.prepared_renderer import (
    _same_captured_fields,
    _same_optional_capture,
)
from bajo.rt.gpu.texture_storage import pack_texture_tables
from bajo.rt.gpu.materials import (
    _flatten_coated_diffuse_texture_indices,
    _flatten_metals,
    _flatten_lambertians,
    _flatten_dielectrics,
    _flatten_emissives,
)
from bajo.rt.gpu.textures import (
    _sample_gpu_coated_albedo,
    _GpuImageTextureView,
    _gpu_bump_normal,
)


def test_scene_kind_masks_preserve_external_ids() raises:
    var kinds = [
        GpuRtSceneKind.spheres,
        GpuRtSceneKind.triangles,
        GpuRtSceneKind.spheres_triangles,
        GpuRtSceneKind.instances,
        GpuRtSceneKind.spheres_instances,
        GpuRtSceneKind.triangles_instances,
        GpuRtSceneKind.all,
    ]
    for index in range(len(kinds)):
        var bits = index + 1
        var kind = GpuRtSceneKind(bits)
        assert_equal(kind == kinds[index], True)
        assert_equal(Int(kind), bits)
        assert_equal(kind.has_spheres(), Bool(bits & 1))
        assert_equal(kind.has_triangles(), Bool(bits & 2))
        assert_equal(kind.has_instances(), Bool(bits & 4))
    comptime for bits in range(1, 8):
        comptime kind = GpuRtSceneKind.__init__[bits]()
        comptime assert Int(kind) == bits
    for bits in [Int.min, -1, 0, 8, Int.max]:
        with assert_raises():
            _ = GpuRtSceneKind(bits)


def test_texture_view_offsets_wrapping_and_bump_gradients() raises:
    # A second 2x2 texture follows an unrelated 1x1 texture in packed storage.
    # Fixed rows pin pixel offset, dimensions, format, mip range, filter,
    # addressing and Float32 anisotropy bits independently of layout constants.
    # fmt: off
    var descs: List[UInt32] = [
        0, 1, 1, 0, 0, 1, 1, 0, 0x41000000, 0xffffffff,
        3, 2, 2, 0, 0, 1, 1, 0, 0x41000000, 0xffffffff,
    ]
    # fmt: on
    # fmt: off
    var pixels: List[Float32] = [
        10, 11, 12,  # 1x1 prefix texture
        0, 0, 0,   1, 1, 1,  # 2x2 texture, row 0
        2, 2, 2,   3, 3, 3,  # 2x2 texture, row 1
    ]
    # fmt: on
    var desc_ptr = descs.unsafe_ptr().unsafe_mut_cast[False]()
    var pixel_ptr = pixels.unsafe_ptr().unsafe_mut_cast[False]()
    var texture = _GpuImageTextureView.load(1, desc_ptr, pixel_ptr)
    assert_equal(texture.width, 2)
    assert_equal(texture.height, 2)
    assert_vec_equal(texture.sample(0.25, 0.75), Color(0))
    assert_vec_equal(texture.sample(0.75, 0.75), Color(1))
    assert_vec_equal(texture.sample(0.25, 0.25), Color(2))
    assert_vec_equal(texture.sample(1.75, -0.25), Color(1))

    var normal = Vec3f32[.world](0, 0, 1)
    var bumped = _gpu_bump_normal(
        normal, 0.25, 0.5, 1, 0.125, 1, 1, desc_ptr, pixel_ptr
    )
    assert_vec_equal(bumped, normalize(Vec3f32[.world](0, 0.5, 1)))
    assert_vec_equal(
        _gpu_bump_normal(
            normal, 0.25, 0.5, NO_TEXTURE, 0.125, 1, 1, desc_ptr, pixel_ptr
        ),
        normal,
    )


def _world() raises -> SceneData:
    var builder = SceneBuilder()
    _ = builder.surfaces.add_image_texture(
        ImageTexture(1, 1, [0.5, 0.25, 0.75])
    )
    _ = builder.surfaces.add_image_texture(ImageTexture(1, 1, [0.25, 0.5, 1.0]))
    _ = builder.surfaces.add_coated_diffuse(
        Color(0.5, 0.75, 0.25),
        0.125,
        1.5,
        texture_index=0,
        displacement_texture_index=1,
        displacement_scale=0.25,
        displacement_u_scale=2.0,
        displacement_v_scale=3.0,
        thickness=0.0625,
        layer_albedo=Color(0.125, 0.25, 0.5),
        g=-0.25,
        max_depth=7,
        n_samples=2,
    )
    _ = builder.surfaces.add_coated_diffuse(
        Color(0.25, 0.5, 0.75),
        0.25,
        1.25,
        texture_index=1,
        displacement_scale=0.5,
        displacement_u_scale=4.0,
        displacement_v_scale=5.0,
        thickness=0.125,
        layer_albedo=Color(0.5, 0.25, 0.125),
        g=0.5,
        max_depth=9,
        n_samples=3,
    )
    var surface = builder.add_metal(Color(0.25, 0.5, 0.75), 0.125)
    _ = builder.add_metal(Color(0.75, 0.5, 0.25), 0.5)
    builder.add_sphere(Point3f32[.world](0.0, 0.0, 0.0), 1.0, surface)
    return builder^.finish()


def test_material_upload_keeps_packed_abi() raises:
    var world = _world()
    var coated = pack_coated_materials[False](world.surfaces())
    # Fixed records intentionally do not use layout constants: changing the
    # schema must not silently change the established upload representation.
    # fmt: off
    var expected: List[Float32] = [
        # First coated material.
        0.5, 0.75, 0.25,     # albedo RGB
        0.125, 1.5, 0.0625,  # roughness, eta, thickness
        0.125, 0.25, 0.5,    # layer albedo RGB
        -0.25, 7.0, 2.0,     # g, max depth, sample count
        0.25, 2.0, 3.0,      # displacement scale, U scale, V scale
        0.0, 0.0, 0.0,       # conductor eta RGB
        0.0, 0.0, 0.0,       # conductor k RGB
        0.0, 1.0, 1.0, 1.0,  # conductor roughness, roughness scale, U scale, V scale
        1.0, 0.0,            # remap roughness, conductor reflectance

        # Second coated material.
        0.25, 0.5, 0.75,     # albedo RGB
        0.25, 1.25, 0.125,   # roughness, eta, thickness
        0.5, 0.25, 0.125,    # layer albedo RGB
        0.5, 9.0, 3.0,       # g, max depth, sample count
        0.5, 4.0, 5.0,       # displacement scale, U scale, V scale
        0.0, 0.0, 0.0,       # conductor eta RGB
        0.0, 0.0, 0.0,       # conductor k RGB
        0.0, 1.0, 1.0, 1.0,  # conductor roughness, roughness scale, U scale, V scale
        1.0, 0.0,            # remap roughness, conductor reflectance
    ]
    # fmt: on
    assert_equal(len(coated), len(expected))
    for index in range(len(expected)):
        assert_equal(
            bitcast[.uint32](coated[index]), bitcast[.uint32](expected[index])
        )

    var metals = _flatten_metals(world)
    expected = [
        Float32(0.25),
        0.5,
        0.75,
        0.125,
        bitcast[.float32](NO_TEXTURE),
        0.75,
        0.5,
        0.25,
        0.5,
        bitcast[.float32](NO_TEXTURE),
    ]
    assert_equal(len(metals), len(expected))
    for index in range(len(expected)):
        assert_equal(
            bitcast[.uint32](metals[index]), bitcast[.uint32](expected[index])
        )

    var parameters = _load_gpu_coated_parameters(
        coated.unsafe_ptr().unsafe_mut_cast[False](),
        1,
    )
    assert_equal(parameters.roughness, Float32(0.25))
    assert_equal(parameters.eta, Float32(1.25))
    assert_equal(parameters.thickness, Float32(0.125))
    assert_equal(parameters.layer_albedo.x, Float32(0.5))
    assert_equal(parameters.layer_albedo.y, Float32(0.25))
    assert_equal(parameters.layer_albedo.z, Float32(0.125))
    assert_equal(parameters.g, Float32(0.5))
    assert_equal(parameters.max_depth, Float32(9.0))
    assert_equal(parameters.n_samples, Float32(3.0))


def test_material_texture_tables_address_second_record() raises:
    var world = _world()
    var coated = pack_coated_materials[False](world.surfaces())
    var indices = _flatten_coated_diffuse_texture_indices(world)
    var textures = pack_texture_tables(world.surfaces())
    ref descs = textures.descriptors
    ref pixels = textures.words
    var expected_indices: List[UInt32] = [
        0,
        1,
        NO_TEXTURE,
        1,
        NO_TEXTURE,
        NO_TEXTURE,
    ]
    assert_equal(len(indices), len(expected_indices))
    for index in range(len(expected_indices)):
        assert_equal(indices[index], expected_indices[index])
    # fmt: off
    var expected_descs: List[UInt32] = [
        0, 1, 1, 0, 2, 1, 1, 0, 0x41000000, 0xffffffff,
        3, 1, 1, 0, 2, 1, 1, 0, 0x41000000, 0xffffffff,
    ]
    # fmt: on
    assert_equal(len(descs), len(expected_descs))
    for index in range(len(expected_descs)):
        assert_equal(descs[index], expected_descs[index])
    var color = _sample_gpu_coated_albedo(
        SurfaceId.pack_raw(.coated_diffuse, 1),
        0.0,
        0.0,
        coated.unsafe_ptr().unsafe_mut_cast[False](),
        indices.unsafe_ptr().unsafe_mut_cast[False](),
        descs.unsafe_ptr().unsafe_mut_cast[False](),
        pixels.unsafe_ptr().unsafe_mut_cast[False](),
    )
    assert_equal(color.x, Float32(0.0625))
    assert_equal(color.y, Float32(0.25))
    assert_equal(color.z, Float32(0.75))


def test_conductor_upload_preserves_optics_and_substrate_roughness() raises:
    var builder = SceneBuilder()
    var surface = builder.surfaces.add_coated_conductor(
        Color(1.2, 0.9, 0.6), Color(7.2, 6.6, 5.4), 0.2, 0.1, 1.5
    )
    builder.add_sphere(Point3f32[.world](0.0), 1.0, surface)
    var world = builder^.finish()
    var records = pack_coated_materials[False](world.surfaces())
    var parameters = _load_gpu_coated_parameters(
        records.unsafe_ptr().unsafe_mut_cast[False](),
        0,
    )
    assert_equal(parameters.conductor_eta.x[0], Float32(1.2) / Float32(1.5))
    assert_equal(parameters.conductor_k.z[0], Float32(5.4) / Float32(1.5))
    assert_equal(parameters.conductor_roughness, Float32(0.2))
    assert_equal(parameters.roughness, Float32(0.1))


def _surfaces() -> SurfaceStore:
    var surfaces = SurfaceStore()
    for idx in range(5):
        var f = Float32(idx + 1)
        _ = surfaces.add_coated_diffuse(
            Color(0.1 * f),
            0.1 * f,
            1.0 + 0.1 * f,
            thickness=0.01 * f,
            layer_albedo=Color(0.02 * f, 0.03 * f, 0.04 * f),
            g=0.1 * f,
            max_depth=idx + 2,
            n_samples=idx + 1,
        )
        surfaces.coated_diffuses[idx].conductor_eta = Color(f, f + 1.0, f + 2.0)
        surfaces.coated_diffuses[idx].conductor_k = Color(
            f + 3.0, f + 4.0, f + 5.0
        )
        surfaces.coated_diffuses[idx].conductor_roughness = 0.05 * f
    return surfaces^


def test_coated_material_tiles_keep_the_same_logical_fields() raises:
    var surfaces = _surfaces()
    var rows = pack_coated_materials[False](surfaces)
    var columns = pack_coated_materials[True](surfaces)
    var gpu = TileTensor(
        rows,
        row_major(Coord(5, Idx[CoatedDiffuseLayout.STRIDE])),
    )
    var cpu = TileTensor(
        columns,
        col_major(Coord(5, Idx[CoatedDiffuseLayout.STRIDE])),
    )
    for material in range(5):
        for field in range(CoatedDiffuseLayout.STRIDE):
            assert_equal(cpu[(material, field)], gpu[(material, field)])
    # Distinct physical layouts, with independently specified addresses.
    assert_equal(rows[27 + 4], surfaces.coated_diffuses[1].eta)
    assert_equal(columns[4 * 5 + 1], surfaces.coated_diffuses[1].eta)


def _gathers[length: SIMDLength]() raises:
    var surfaces = _surfaces()
    var rows = pack_coated_materials[False](surfaces)
    var columns = pack_coated_materials[True](surfaces)
    var gpu = TileTensor(
        rows, row_major(Coord(5, Idx[CoatedDiffuseLayout.STRIDE]))
    )
    var cpu = TileTensor(
        columns,
        col_major(Coord(5, Idx[CoatedDiffuseLayout.STRIDE])),
    )
    var ids = SIMD[.uint32, length](0)
    for lane in range(Int(length)):
        ids[lane] = UInt32((lane * 3 + 2) % 5)
    var vector = load_coated_parameters(cpu, ids)
    # Static extents use the same affine field decoder as dynamic row and
    # column views; they must retain the same logical record coordinates.
    var static_records = TileTensor(rows, row_major(Coord(Idx[5], Idx[27])))
    var general = load_coated_parameters(static_records, ids)
    var uniform = load_coated_parameters(cpu, SIMD[.uint32, length](3), True)
    for lane in range(Int(length)):
        var scalar = load_coated_parameters(gpu, ids[lane])
        assert_equal(general.eta[lane], scalar.eta)
        assert_equal(general.layer_albedo.z[lane], scalar.layer_albedo.z)
        assert_equal(general.conductor_k.z[lane], scalar.conductor_k.z)
        assert_equal(vector.roughness[lane], scalar.roughness)
        assert_equal(vector.eta[lane], scalar.eta)
        assert_equal(vector.thickness[lane], scalar.thickness)
        assert_equal(vector.layer_albedo.x[lane], scalar.layer_albedo.x)
        assert_equal(vector.layer_albedo.y[lane], scalar.layer_albedo.y)
        assert_equal(vector.layer_albedo.z[lane], scalar.layer_albedo.z)
        assert_equal(vector.g[lane], scalar.g)
        assert_equal(vector.max_depth[lane], scalar.max_depth)
        assert_equal(vector.n_samples[lane], scalar.n_samples)
        assert_equal(vector.conductor_eta.x[lane], scalar.conductor_eta.x)
        assert_equal(vector.conductor_eta.y[lane], scalar.conductor_eta.y)
        assert_equal(vector.conductor_eta.z[lane], scalar.conductor_eta.z)
        assert_equal(vector.conductor_k.x[lane], scalar.conductor_k.x)
        assert_equal(vector.conductor_k.y[lane], scalar.conductor_k.y)
        assert_equal(vector.conductor_k.z[lane], scalar.conductor_k.z)
        assert_equal(
            vector.conductor_roughness[lane], scalar.conductor_roughness
        )
        assert_equal(uniform.eta[lane], surfaces.coated_diffuses[3].eta)


def test_coated_decoder_matches_scalar_records_and_uniform_broadcasts() raises:
    _gathers[1]()
    _gathers[4]()
    _gathers[8]()
    _gathers[16]()
    _gathers[32]()


def test_empty_coated_tables_are_valid() raises:
    var surfaces = SurfaceStore()
    assert_equal(len(pack_coated_materials[False](surfaces)), 0)
    assert_equal(len(pack_coated_materials[True](surfaces)), 0)


@fieldwise_init
struct _CaptureFields(Copyable):
    var tag: UInt8
    var value: Float64


def test_capture_comparison_preserves_float_bits_and_optional_presence() raises:
    assert_equal(_same_captured_fields(Float32(0.0), Float32(-0.0)), False)
    assert_equal(_same_captured_fields(Float64(0.0), Float64(-0.0)), False)
    var nan = bitcast[.float32](UInt32(0x7FC00001))
    assert_equal(_same_captured_fields(nan, nan), True)
    assert_equal(
        _same_captured_fields(nan, bitcast[.float32](UInt32(0x7FC00002))), False
    )
    var original = _CaptureFields(UInt8(1), 2.0)
    assert_equal(_same_captured_fields(original, original), True)
    assert_equal(
        _same_captured_fields(original, _CaptureFields(UInt8(2), 2.0)), False
    )
    assert_equal(
        _same_captured_fields(original, _CaptureFields(UInt8(1), 3.0)), False
    )
    var empty = Optional[_CaptureFields]()
    var present = Optional(original^)
    assert_equal(_same_optional_capture(empty, empty), True)
    assert_equal(_same_optional_capture(present, present), True)
    assert_equal(_same_optional_capture(empty, present), False)
    assert_equal(_same_optional_capture(present, empty), False)


def test_numeric_material_tables_preserve_order_signed_zero_and_texture_bits() raises:
    var world = _world()
    # Exercise serialization independently of scene validation: identifiers
    # can occupy NaN bit patterns in float tables and must never be converted.
    world._surfaces.metals[0].albedo.x = bitcast[.float32](UInt32(0x80000000))
    world._surfaces.metals[0].texture_index = UInt32(0x7FA12345)
    world._surfaces.lambertians.append(Lambertian(Color(-0.0, 0.5, 1.25)))
    world._surfaces.dielectrics.append(
        Dielectric(1.5, UInt32(0xFFC01234), -0.0, 2.0, -3.0, 0.125)
    )
    world._surfaces.emissives.append(Emissive(Color(-0.0, 4.0, 8.0)))
    var metals = _flatten_metals(world)
    var diffuse = _flatten_lambertians(world)
    var glass = _flatten_dielectrics(world)
    var emission = _flatten_emissives(world)
    # fmt: off
    var expected_metals: List[UInt32] = [
        0x80000000, 0x3F000000, 0x3F400000, 0x3E000000, 0x7FA12345,
        0x3F400000, 0x3F000000, 0x3E800000, 0x3F000000, 0xFFFFFFFF,
    ]
    var expected_diffuse: List[UInt32] = [0x80000000, 0x3F000000, 0x3FA00000]
    var expected_glass: List[UInt32] = [
        0x3FC00000, 0x80000000, 0x40000000, 0xC0400000, 0xFFC01234, 0x3E000000,
    ]
    var expected_emission: List[UInt32] = [0x80000000, 0x40800000, 0x41000000]
    # fmt: on
    assert_equal(len(metals), len(expected_metals))
    assert_equal(len(diffuse), len(expected_diffuse))
    assert_equal(len(glass), len(expected_glass))
    assert_equal(len(emission), len(expected_emission))
    for index in range(len(metals)):
        assert_equal(bitcast[.uint32](metals[index]), expected_metals[index])
    for index in range(len(diffuse)):
        assert_equal(bitcast[.uint32](diffuse[index]), expected_diffuse[index])
    for index in range(len(glass)):
        assert_equal(bitcast[.uint32](glass[index]), expected_glass[index])
    for index in range(len(emission)):
        assert_equal(
            bitcast[.uint32](emission[index]), expected_emission[index]
        )
