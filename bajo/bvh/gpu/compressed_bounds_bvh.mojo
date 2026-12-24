from layout import Coord, TileTensor, row_major
from std.atomic import Atomic, Ordering
from max.gpu import global_idx
from std.math import ceil, ceildiv, floor, fma, clamp, max, min, iota
from std.memory import bitcast
from max.gpu.host import DeviceBuffer, DeviceContext

from bajo.gpu.buffers import _device_span
from bajo.bvh.constants import (
    EMPTY_LANE,
    GPU_BOUNDS_BVH_BLOCK_SIZE,
    TRI_LEAF_VERTEX_STRIDE,
    WideNode,
    f32_max,
)
from bajo.bvh.gpu.builder.binary_layout import _segment_for_item

from bajo.bvh.wide_meta import (
    WIDE_META_COUNT_SHIFT,
    WIDE_META_INDEX_MASK,
    _wide_meta_count,
    _wide_meta_data,
    _wide_node_index,
)
from bajo.core import Frame, Rayf32


# Ylitie, Karras, Laine, HPG 2017, Figure 4.
comptime CWBVH_WIDTH = 8
comptime CWBVH_MAX_LEAF_SIZE = 3
comptime CWBVH_LEAF_STORAGE_WIDTH = 4
comptime CWBVH_NODE_WORDS = 20
comptime CWBVH_NODE_BYTES = 80
comptime CWBVH_TRIANGLE_WORDS = 12

comptime CWBVH_PX = 0
comptime CWBVH_PY = 1
comptime CWBVH_PZ = 2
comptime CWBVH_EXP_IMASK = 3
comptime CWBVH_CHILD_BASE = 4
comptime CWBVH_TRIANGLE_BASE = 5
comptime CWBVH_META_BASE = 6
comptime CWBVH_QUANTIZED_BASE = 8
comptime CWBVH_QUANTIZED_LAYOUT = row_major[6, 2]()


def _power_of_two_scale_exponent(extent: Float32) -> UInt32:
    if extent <= 0.0:
        return 127  # 2^0

    var required = extent / 255.0
    var bits = bitcast[.uint32](required)
    var exponent = (bits >> 23) & 0xFF
    if (bits & 0x007FFFFF) != 0:
        exponent += 1
    return clamp(exponent, 1, 254)


def _scale_from_exponent(exponent: UInt32) -> Float32:
    return bitcast[.float32](exponent << 23)


def _cwbvh_axis_scale(lower: Float32, upper: Float32) -> Tuple[UInt32, Float32]:
    """Choose a power-of-two grid whose decoded upper endpoint encloses bounds.
    """
    var exponent = _power_of_two_scale_exponent(upper - lower)
    var scale = _scale_from_exponent(exponent)
    if fma(scale, 255, lower) < upper and exponent < UInt32(254):
        exponent += 1
        scale = _scale_from_exponent(exponent)
    return (exponent, scale)


def _store_cwbvh_header(
    nodes: MutPointer[Float32, _],
    base: Int,
    x: Float32,
    y: Float32,
    z: Float32,
    exponent_x: UInt32,
    exponent_y: UInt32,
    exponent_z: UInt32,
    internal_mask: UInt32,
    child_base: UInt32,
    triangle_base: UInt32,
):
    nodes.unsafe_offset(base + CWBVH_PX)[] = x
    nodes.unsafe_offset(base + CWBVH_PY)[] = y
    nodes.unsafe_offset(base + CWBVH_PZ)[] = z
    var words = nodes.unsafe_bitcast[UInt32]()
    words.unsafe_offset(base + CWBVH_EXP_IMASK)[] = (
        exponent_x
        | (exponent_y << UInt32(8))
        | (exponent_z << UInt32(16))
        | (internal_mask << UInt32(24))
    )
    words.unsafe_offset(base + CWBVH_CHILD_BASE)[] = child_base
    words.unsafe_offset(base + CWBVH_TRIANGLE_BASE)[] = triangle_base


def _inverse_scale_from_exponent(exponent: UInt32) -> Float32:
    # Reciprocal of 2**(exponent - 127); exponent 254 is subnormal.
    if exponent == UInt32(254):
        return bitcast[.float32](UInt32(0x00400000))
    return _scale_from_exponent(UInt32(254) - exponent)


def _quantize_lower[
    use_inverse: Bool = False, width: SIMDLength = 1
](
    value: SIMD[.float32, width],
    start: Float32,
    scale: Float32,
    inverse_scale: Float32 = 0,
) -> SIMD[.uint32, width]:
    var scaled: SIMD[.float32, width]
    comptime if use_inverse:
        scaled = (value - start) * inverse_scale
    else:
        scaled = (value - start) / scale
    # Clamp before conversion, then correct decoded bounds conservatively.
    var q = clamp(floor(scaled), 0, 255).cast[.uint32]()
    var decoded = fma(
        q.cast[.float32](),
        SIMD[.float32, width](scale),
        SIMD[.float32, width](start),
    )
    return q - (decoded.gt(value) & q.gt(0)).cast[.uint32]()


def _quantize_upper[
    use_inverse: Bool = False, width: SIMDLength = 1
](
    value: SIMD[.float32, width],
    start: Float32,
    scale: Float32,
    inverse_scale: Float32 = 0,
) -> SIMD[.uint32, width]:
    var scaled: SIMD[.float32, width]
    comptime if use_inverse:
        scaled = (value - start) * inverse_scale
    else:
        scaled = (value - start) / scale
    var q = clamp(ceil(scaled), 0, 255).cast[.uint32]()
    var decoded = fma(
        q.cast[.float32](),
        SIMD[.float32, width](scale),
        SIMD[.float32, width](start),
    )
    return q + (decoded.lt(value) & q.lt(255)).cast[.uint32]()


def _unary_triangle_count(count: UInt32) -> UInt32:
    # Paper encoding: 1 -> 001, 2 -> 011, 3 -> 111 in the high bits.
    return ((1 << count) - 1) << 5


@inline(.always)
def _exclusive_prefix8(values: SIMD[.uint32, 8]) -> SIMD[.uint32, 8]:
    var zero = SIMD[.uint32, 8](0)
    var sums = values
    sums += sums.shuffle[8, 0, 1, 2, 3, 4, 5, 6](zero)
    sums += sums.shuffle[8, 8, 0, 1, 2, 3, 4, 5](zero)
    sums += sums.shuffle[8, 8, 8, 8, 0, 1, 2, 3](zero)
    return sums - values


def _encode_cwbvh8_node[
    leaf_width: SIMDLength,
](
    wide_nodes: ImmPointer[Float32, _],
    leaf_block_indices: ImmPointer[UInt32, _],
    cwbvh_nodes: MutPointer[Float32, _],
    compact_primitive_ids: MutPointer[UInt32, _],
    triangle_counter: MutPointer[UInt32, _],
    node_idx_i: Int,
):
    comptime assert leaf_width == CWBVH_LEAF_STORAGE_WIDTH
    var node_idx = UInt32(node_idx_i)
    var node_base = _wide_node_index[CWBVH_WIDTH](node_idx, 0, 0)
    var metadata = wide_nodes.unsafe_bitcast[UInt32]().unsafe_load[
        width=CWBVH_WIDTH
    ](node_base + WideNode.META * CWBVH_WIDTH)
    var valid = metadata.ne(EMPTY_LANE)
    var min_x = wide_nodes.unsafe_load[width=CWBVH_WIDTH](
        node_base + WideNode.MIN_X * CWBVH_WIDTH
    )
    var min_y = wide_nodes.unsafe_load[width=CWBVH_WIDTH](
        node_base + WideNode.MIN_Y * CWBVH_WIDTH
    )
    var min_z = wide_nodes.unsafe_load[width=CWBVH_WIDTH](
        node_base + WideNode.MIN_Z * CWBVH_WIDTH
    )
    var max_x = wide_nodes.unsafe_load[width=CWBVH_WIDTH](
        node_base + WideNode.MAX_X * CWBVH_WIDTH
    )
    var max_y = wide_nodes.unsafe_load[width=CWBVH_WIDTH](
        node_base + WideNode.MAX_Y * CWBVH_WIDTH
    )
    var max_z = wide_nodes.unsafe_load[width=CWBVH_WIDTH](
        node_base + WideNode.MAX_Z * CWBVH_WIDTH
    )
    var lo_x = valid.select(min_x, f32_max).reduce_min()
    var lo_y = valid.select(min_y, f32_max).reduce_min()
    var lo_z = valid.select(min_z, f32_max).reduce_min()
    var hi_x = valid.select(max_x, -f32_max).reduce_max()
    var hi_y = valid.select(max_y, -f32_max).reduce_max()
    var hi_z = valid.select(max_z, -f32_max).reduce_max()
    var counts = metadata >> WIDE_META_COUNT_SHIFT
    var internal = valid & counts.eq(0)
    var leaves = valid & counts.ne(0)
    var leaf_counts = leaves.select(counts, 0)
    var leaf_triangle_count = leaf_counts.reduce_add()
    var internal_count = internal.cast[.uint32]().reduce_add()
    var child_data = metadata & WIDE_META_INDEX_MASK
    var child_base = internal.select(child_data, UInt32.max).reduce_min()
    if internal_count == 0:
        child_base = 0
    var internal_offsets = _exclusive_prefix8(internal.cast[.uint32]())
    debug_assert["safe", _use_compiler_assume=True](
        (~internal | child_data.eq(child_base + internal_offsets)).reduce_and(),
        "CWBVH8 requires contiguous internal children",
    )
    debug_assert["safe", _use_compiler_assume=True](
        (~leaves | counts.le(UInt32(CWBVH_MAX_LEAF_SIZE))).reduce_and()
    )
    var imask = internal.select(
        SIMD[.uint32, 8](1) << iota[.uint32, 8](), 0
    ).reduce_add()

    debug_assert["safe", _use_compiler_assume=True](valid.reduce_or())
    debug_assert["safe", _use_compiler_assume=True](
        leaf_triangle_count <= UInt32(24),
        "CWBVH8 supports at most 24 triangles referenced by one node",
    )

    var triangle_base = Atomic.fetch_add[ordering=Ordering.relaxed](
        triangle_counter, leaf_triangle_count
    )
    var x_axis = _cwbvh_axis_scale(lo_x, hi_x)
    var y_axis = _cwbvh_axis_scale(lo_y, hi_y)
    var z_axis = _cwbvh_axis_scale(lo_z, hi_z)
    var exponent_x = x_axis[0]
    var exponent_y = y_axis[0]
    var exponent_z = z_axis[0]
    var scale_x = x_axis[1]
    var scale_y = y_axis[1]
    var scale_z = z_axis[1]
    var base = node_idx_i * CWBVH_NODE_WORDS
    _store_cwbvh_header(
        cwbvh_nodes,
        base,
        lo_x,
        lo_y,
        lo_z,
        exponent_x,
        exponent_y,
        exponent_z,
        imask,
        child_base,
        triangle_base,
    )
    var cwbvh_u32 = cwbvh_nodes.unsafe_bitcast[UInt32]()

    var leaf_offsets = _exclusive_prefix8(leaf_counts)
    var unary_counts = ((SIMD[.uint32, 8](1) << leaf_counts) - 1) << 5
    var meta_bytes = internal.select(
        UInt32(0x20) | (iota[.uint32, 8]() + UInt32(24)),
        leaves.select(unary_counts | leaf_offsets, 0),
    ).cast[.uint8]()
    # Primitive lists remain irregular, but metadata and prefix offsets are SIMD.
    comptime for lane in range(CWBVH_WIDTH):
        var count = leaf_counts[lane]
        if count != 0:
            var leaf_block = child_data[lane]
            var leaf_offset = leaf_offsets[lane]
            for item in range(Int(count)):
                compact_primitive_ids.unsafe_offset(
                    Int(triangle_base + leaf_offset) + item
                )[] = leaf_block_indices.unsafe_offset(
                    Int(leaf_block) * leaf_width + item
                )[]

    var packed_meta = bitcast[.uint32, 2](meta_bytes)
    cwbvh_u32.unsafe_offset(base + CWBVH_META_BASE + 0)[] = packed_meta[0]
    cwbvh_u32.unsafe_offset(base + CWBVH_META_BASE + 1)[] = packed_meta[1]

    var quantized_planes = TileTensor(
        ptr=cwbvh_u32.unsafe_offset(base + CWBVH_QUANTIZED_BASE),
        layout=CWBVH_QUANTIZED_LAYOUT,
    )
    comptime for plane in range(6):
        var q: SIMD[.uint32, CWBVH_WIDTH]
        comptime match plane:
            case 0:
                q = _quantize_lower(valid.select(min_x, lo_x), lo_x, scale_x)
            case 1:
                q = _quantize_lower(valid.select(min_y, lo_y), lo_y, scale_y)
            case 2:
                q = _quantize_lower(valid.select(min_z, lo_z), lo_z, scale_z)
            case 3:
                q = _quantize_upper(valid.select(max_x, lo_x), lo_x, scale_x)
            case 4:
                q = _quantize_upper(valid.select(max_y, lo_y), lo_y, scale_y)
            case _:
                q = _quantize_upper(valid.select(max_z, lo_z), lo_z, scale_z)
        var quantized = valid.select(q, 0).cast[.uint8]()
        var packed = bitcast[.uint32, 2](quantized)
        quantized_planes.store[width=2, alignment=4](Coord(plane, 0), packed)


def encode_segmented_cwbvh8_nodes_kernel[
    leaf_width: SIMDLength,
](
    wide_nodes: Pointer[Float32, ImmUnsafeUntrackedOrigin],
    leaf_block_indices: Pointer[UInt32, ImmUnsafeUntrackedOrigin],
    node_segment_offsets: ImmSpan[UInt32, ImmUnsafeUntrackedOrigin],
    leaf_block_segment_offsets: ImmSpan[UInt32, ImmUnsafeUntrackedOrigin],
    primitive_segment_offsets: ImmSpan[UInt32, ImmUnsafeUntrackedOrigin],
    node_counts: Pointer[UInt32, ImmUnsafeUntrackedOrigin],
    cwbvh_nodes: Pointer[Float32, MutUnsafeUntrackedOrigin],
    compact_primitive_ids: Pointer[UInt32, MutUnsafeUntrackedOrigin],
    triangle_counters: Pointer[UInt32, MutUnsafeUntrackedOrigin],
):
    """Encode packed wide segments while retaining local CWBVH indices."""
    comptime assert leaf_width == CWBVH_LEAF_STORAGE_WIDTH
    var physical_node = global_idx.x
    var node_capacity = Int(
        node_segment_offsets.unsafe_get(len(node_segment_offsets) - 1)
    )
    if physical_node >= node_capacity:
        return

    var segment_idx = _segment_for_item(node_segment_offsets, physical_node)
    var node_begin = Int(node_segment_offsets.unsafe_get(segment_idx))
    var local_node = physical_node - node_begin
    if local_node >= Int(node_counts.unsafe_offset(segment_idx)[]):
        return

    var leaf_block_begin = Int(
        leaf_block_segment_offsets.unsafe_get(segment_idx)
    )
    var primitive_begin = Int(primitive_segment_offsets.unsafe_get(segment_idx))
    _encode_cwbvh8_node[leaf_width](
        wide_nodes.unsafe_offset(
            node_begin * CWBVH_WIDTH * WideNode.CHILD_STRIDE
        ),
        leaf_block_indices.unsafe_offset(leaf_block_begin * leaf_width),
        cwbvh_nodes.unsafe_offset(node_begin * CWBVH_NODE_WORDS),
        compact_primitive_ids.unsafe_offset(primitive_begin),
        triangle_counters.unsafe_offset(segment_idx),
        local_node,
    )


def pack_segmented_cwbvh_triangles_kernel[
    single_segment: Bool = False,
](
    vertices: Pointer[Float32, ImmUnsafeUntrackedOrigin],
    primitive_ids: Pointer[UInt32, ImmUnsafeUntrackedOrigin],
    primitive_segment_offsets: ImmSpan[UInt32, ImmUnsafeUntrackedOrigin],
    triangles: Pointer[Float32, MutUnsafeUntrackedOrigin],
    triangle_count: Int32,
):
    var triangle_idx = global_idx.x
    if triangle_idx >= Int(triangle_count):
        return

    var primitive_begin = 0
    comptime if not single_segment:
        var segment_idx = _segment_for_item(
            primitive_segment_offsets, triangle_idx
        )
        primitive_begin = Int(primitive_segment_offsets.unsafe_get(segment_idx))
    var prim = primitive_ids.unsafe_offset(triangle_idx)[]
    comptime assert CWBVH_TRIANGLE_WORDS == 3 * 4
    var source = TileTensor(ptr=vertices, layout=row_major(Int(prim) + 1, 3, 3))
    var records = TileTensor(
        ptr=triangles, layout=row_major(Int(triangle_count), 3, 4)
    )
    var v0x = source.load[invariant=False](Coord(Int(prim), 0, 0))
    var v0y = source.load[invariant=False](Coord(Int(prim), 0, 1))
    var v0z = source.load[invariant=False](Coord(Int(prim), 0, 2))
    # Each 48-byte record starts at a 16-byte boundary. Three vector stores
    # avoid scattering twelve scalar stores over the same cache lines.
    records.store[width=4, alignment=16](
        Coord(triangle_idx, 0, 0),
        SIMD[.float32, 4](
            source.load[invariant=False](Coord(Int(prim), 1, 0)) - v0x,
            source.load[invariant=False](Coord(Int(prim), 1, 1)) - v0y,
            source.load[invariant=False](Coord(Int(prim), 1, 2)) - v0z,
            0.0,
        ),
    )
    records.store[width=4, alignment=16](
        Coord(triangle_idx, 1, 0),
        SIMD[.float32, 4](
            source.load[invariant=False](Coord(Int(prim), 2, 0)) - v0x,
            source.load[invariant=False](Coord(Int(prim), 2, 1)) - v0y,
            source.load[invariant=False](Coord(Int(prim), 2, 2)) - v0z,
            0.0,
        ),
    )
    records.store[width=4, alignment=16](
        Coord(triangle_idx, 2, 0),
        SIMD[.float32, 4](
            v0x,
            v0y,
            v0z,
            bitcast[.float32](prim - UInt32(primitive_begin)),
        ),
    )


struct GpuCwbvh8RepresentationWorkspace:
    """Reusable primitive remap and per-segment counters for CWBVH8 encoding."""

    var primitive_capacity: Int
    var segment_capacity: Int
    var compact_primitive_ids: DeviceBuffer[.uint32]
    var triangle_counters: DeviceBuffer[.uint32]

    def __init__(
        out self,
        mut ctx: DeviceContext,
        primitive_capacity: Int,
        segment_capacity: Int,
    ) raises:
        self.primitive_capacity = primitive_capacity
        self.segment_capacity = segment_capacity
        self.compact_primitive_ids = ctx.enqueue_create_buffer[.uint32](
            primitive_capacity
        )
        self.triangle_counters = ctx.enqueue_create_buffer[.uint32](
            segment_capacity
        )


def enqueue_segmented_cwbvh8_representation_with_workspace[
    leaf_width: SIMDLength,
    pack_triangles: Bool = True,
](
    mut ctx: DeviceContext,
    wide_nodes: DeviceBuffer[.float32],
    leaf_block_indices: DeviceBuffer[.uint32],
    node_segment_offsets: DeviceBuffer[.uint32],
    leaf_block_segment_offsets: DeviceBuffer[.uint32],
    primitive_segment_offsets: DeviceBuffer[.uint32],
    node_counts: DeviceBuffer[.uint32],
    vertices: DeviceBuffer[.float32],
    cwbvh_nodes: DeviceBuffer[.float32],
    triangles: DeviceBuffer[.float32],
    mut workspace: GpuCwbvh8RepresentationWorkspace,
) raises -> DeviceBuffer[.uint32]:
    """Queue CWBVH8 encoding while retaining remap and counter storage."""
    comptime assert leaf_width == CWBVH_LEAF_STORAGE_WIDTH
    var segment_count = len(primitive_segment_offsets) - 1
    var node_capacity = len(cwbvh_nodes) / CWBVH_NODE_WORDS
    var triangle_count = (
        len(triangles)
        / CWBVH_TRIANGLE_WORDS if pack_triangles else len(vertices)
        / TRI_LEAF_VERTEX_STRIDE
    )
    debug_assert["safe", _use_compiler_assume=True](
        workspace.primitive_capacity >= triangle_count
        and workspace.segment_capacity >= segment_count,
        "CWBVH8 representation workspace is too small",
    )
    ctx.enqueue_memset(workspace.triangle_counters, 0)
    ctx.enqueue_function[encode_segmented_cwbvh8_nodes_kernel[leaf_width]](
        wide_nodes,
        leaf_block_indices,
        _device_span[mut=False](node_segment_offsets),
        _device_span[mut=False](leaf_block_segment_offsets),
        _device_span[mut=False](primitive_segment_offsets),
        node_counts,
        cwbvh_nodes,
        workspace.compact_primitive_ids,
        workspace.triangle_counters,
        grid_dim=ceildiv(node_capacity, GPU_BOUNDS_BVH_BLOCK_SIZE),
        block_dim=GPU_BOUNDS_BVH_BLOCK_SIZE,
    )
    comptime if pack_triangles:
        ctx.enqueue_function[pack_segmented_cwbvh_triangles_kernel[False]](
            vertices,
            workspace.compact_primitive_ids,
            _device_span[mut=False](primitive_segment_offsets),
            triangles,
            Int32(triangle_count),
            grid_dim=ceildiv(triangle_count, GPU_BOUNDS_BVH_BLOCK_SIZE),
            block_dim=GPU_BOUNDS_BVH_BLOCK_SIZE,
        )
    return workspace.triangle_counters.copy()


def enqueue_segmented_cwbvh8_representation[
    leaf_width: SIMDLength,
](
    mut ctx: DeviceContext,
    wide_nodes: DeviceBuffer[.float32],
    leaf_block_indices: DeviceBuffer[.uint32],
    node_segment_offsets: DeviceBuffer[.uint32],
    leaf_block_segment_offsets: DeviceBuffer[.uint32],
    primitive_segment_offsets: DeviceBuffer[.uint32],
    node_counts: DeviceBuffer[.uint32],
    vertices: DeviceBuffer[.float32],
    cwbvh_nodes: DeviceBuffer[.float32],
    triangles: DeviceBuffer[.float32],
) raises -> DeviceBuffer[.uint32]:
    """Queue one CWBVH8 encoding and triangle pack for all segments."""
    var workspace = GpuCwbvh8RepresentationWorkspace(
        ctx,
        len(triangles) / CWBVH_TRIANGLE_WORDS,
        len(primitive_segment_offsets) - 1,
    )
    return enqueue_segmented_cwbvh8_representation_with_workspace[leaf_width](
        ctx,
        wide_nodes,
        leaf_block_indices,
        node_segment_offsets,
        leaf_block_segment_offsets,
        primitive_segment_offsets,
        node_counts,
        vertices,
        cwbvh_nodes,
        triangles,
        workspace,
    )


@fieldwise_init
struct Cwbvh8NodeTasks(TrivialRegisterPassable):
    """Native CWBVH8 traversal tasks emitted by one compressed node."""

    var child_base: UInt32
    var triangle_base: UInt32
    var node_group_mask: UInt32
    var triangle_group_mask: UInt32


def _packed_byte(word: UInt32, lane: Int) -> UInt32:
    return (word >> UInt32(lane * 8)) & UInt32(0xFF)


def _intersect_cwbvh8_node_tasks[
    frame: Frame,
    max_leaf_size: Int = CWBVH_MAX_LEAF_SIZE,
](
    cwbvh_nodes: ImmPointer[Float32, _],
    node_idx: UInt32,
    ray: Rayf32[frame],
    rcp_x: Float32,
    rcp_y: Float32,
    rcp_z: Float32,
    t_max: Float32,
    octant_inverse: UInt32,
    t_min: Float32 = 0.0,
) -> Cwbvh8NodeTasks:
    """Intersect five packed loads with a nonnegative entry-distance floor."""
    comptime assert CWBVH_NODE_WORDS == 5 * 4
    # Device allocations and the 80-byte node stride keep each SIMD word aligned.
    var record = TileTensor(
        ptr=cwbvh_nodes.unsafe_offset(Int(node_idx) * CWBVH_NODE_WORDS),
        layout=row_major[5, 4](),
    ).vectorize[1, 4]()
    var p_exp = record.load[alignment=16, invariant=False](Coord(0, 0))
    var child_tri_meta = record.load[alignment=16, invariant=False](Coord(1, 0))
    var qlox_qloy = record.load[alignment=16, invariant=False](Coord(2, 0))
    var qloz_qhix = record.load[alignment=16, invariant=False](Coord(3, 0))
    var qhiy_qhiz = record.load[alignment=16, invariant=False](Coord(4, 0))
    var p_exp_u32 = bitcast[.uint32](p_exp)
    var child_tri_meta_u32 = bitcast[.uint32](child_tri_meta)
    var qlox_qloy_u32 = bitcast[.uint32](qlox_qloy)
    var qloz_qhix_u32 = bitcast[.uint32](qloz_qhix)
    var qhiy_qhiz_u32 = bitcast[.uint32](qhiy_qhiz)

    var exp_imask = p_exp_u32[3]
    var idir_x = _scale_from_exponent(exp_imask & UInt32(0xFF)) * rcp_x
    var idir_y = (
        _scale_from_exponent((exp_imask >> UInt32(8)) & UInt32(0xFF)) * rcp_y
    )
    var idir_z = (
        _scale_from_exponent((exp_imask >> UInt32(16)) & UInt32(0xFF)) * rcp_z
    )
    var origin_x = (p_exp[0] - ray.o.x) * rcp_x
    var origin_y = (p_exp[1] - ray.o.y) * rcp_y
    var origin_z = (p_exp[2] - ray.o.z) * rcp_z
    var imask = exp_imask >> UInt32(24)
    var hitmask = UInt32(0)

    comptime for group in range(2):
        var meta4 = child_tri_meta_u32[group + 2]
        var qlo_x4 = qlox_qloy_u32[group]
        var qlo_y4 = qlox_qloy_u32[group + 2]
        var qlo_z4 = qloz_qhix_u32[group]
        var qhi_x4 = qloz_qhix_u32[group + 2]
        var qhi_y4 = qhiy_qhiz_u32[group]
        var qhi_z4 = qhiy_qhiz_u32[group + 2]
        var near_x4 = qlo_x4
        var near_y4 = qlo_y4
        var near_z4 = qlo_z4
        var far_x4 = qhi_x4
        var far_y4 = qhi_y4
        var far_z4 = qhi_z4
        if ray.d.x < 0.0:
            near_x4 = qhi_x4
            far_x4 = qlo_x4
        if ray.d.y < 0.0:
            near_y4 = qhi_y4
            far_y4 = qlo_y4
        if ray.d.z < 0.0:
            near_z4 = qhi_z4
            far_z4 = qlo_z4

        # Intersect the four bytes of each packed word together. Keeping two
        # groups preserves the original packed loads and limits live vectors.
        var meta = bitcast[.uint8, 4](meta4).cast[.uint32]()
        var tnear_x = fma(
            bitcast[.uint8, 4](near_x4).cast[.float32](),
            SIMD[.float32, 4](idir_x),
            SIMD[.float32, 4](origin_x),
        )
        var tnear_y = fma(
            bitcast[.uint8, 4](near_y4).cast[.float32](),
            SIMD[.float32, 4](idir_y),
            SIMD[.float32, 4](origin_y),
        )
        var tnear_z = fma(
            bitcast[.uint8, 4](near_z4).cast[.float32](),
            SIMD[.float32, 4](idir_z),
            SIMD[.float32, 4](origin_z),
        )
        var tfar_x = fma(
            bitcast[.uint8, 4](far_x4).cast[.float32](),
            SIMD[.float32, 4](idir_x),
            SIMD[.float32, 4](origin_x),
        )
        var tfar_y = fma(
            bitcast[.uint8, 4](far_y4).cast[.float32](),
            SIMD[.float32, 4](idir_y),
            SIMD[.float32, 4](origin_y),
        )
        var tfar_z = fma(
            bitcast[.uint8, 4](far_z4).cast[.float32](),
            SIMD[.float32, 4](idir_z),
            SIMD[.float32, 4](origin_z),
        )
        var tnear = max(
            max(tnear_x, tnear_y), max(tnear_z, SIMD[.float32, 4](t_min))
        )
        var tfar = min(
            min(tfar_x, tfar_y), min(tfar_z, SIMD[.float32, 4](t_max))
        )
        var lanes = iota[.uint32, 4]() + UInt32(group * 4)
        var internal = (
            SIMD[.uint32, 4](imask) & (SIMD[.uint32, 4](1) << lanes)
        ).ne(0)
        var bit_index = (meta & UInt32(0x1F)) ^ internal.select(
            SIMD[.uint32, 4](octant_inverse), 0
        )
        var unary_mask = meta >> UInt32(5)
        comptime if max_leaf_size == 1:
            unary_mask = meta.ne(0).cast[.uint32]()
        hitmask |= tnear.le(tfar).select(unary_mask << bit_index, 0).reduce_or()

    return Cwbvh8NodeTasks(
        child_tri_meta_u32[0],
        child_tri_meta_u32[1],
        (hitmask & UInt32(0xFF000000)) | imask,
        hitmask & UInt32(0x00FFFFFF),
    )
