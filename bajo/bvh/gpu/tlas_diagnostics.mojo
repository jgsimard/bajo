"""Diagnostic-only counters for nested GPU TLAS to CWBVH8 traversal."""

from layout import TileTensor, row_major
from std.math import ceildiv, min
from max.gpu import global_idx
from max.gpu.host import DeviceBuffer, DeviceContext

from bajo.bvh.constants import (
    EMPTY_LANE,
    GPU_BOUNDS_BVH_BLOCK_SIZE,
    TraceMode,
)
from bajo.bvh.gpu.camera_launch import _camera_ray
from bajo.bvh.gpu.ray_launch import _store_packed_hit
from bajo.bvh.gpu.trace import (
    GpuTraceResult,
    GpuTraversalStats,
)
from bajo.bvh.gpu.wide_layout import _intersect_wide_node_precomputed
from bajo.bvh.gpu.triangle_trace import _trace_cwbvh8_triangles_impl
from bajo.bvh.gpu.tlas import GpuTlas
from bajo.bvh.wide_meta import _wide_meta_count, _wide_meta_data
from bajo.bvh.tlas_common import (
    finalize_tlas_hit_normal,
    promote_tlas_local_hit,
)
from bajo.bvh.gpu.blas_storage import GpuBlasSet, GpuBvhLayout
from bajo.bvh.types import BlasDesc, Hit
from bajo.core import Affine3f32, Frame, Rayf32


@fieldwise_init
struct GpuTlasTraversalStats(TrivialRegisterPassable, Writable):
    comptime TLAS_NODE_VISITS = 0
    comptime TLAS_LEAVES = 1
    comptime BLAS_DISPATCHES = 2
    comptime BLAS_HITS = 3
    comptime BLAS_MISSES = 4
    comptime BLAS_NODE_VISITS = 5
    comptime BLAS_LEAVES = 6
    comptime BLAS_PRIMITIVES = 7
    comptime HIT_REPLACEMENTS = 8
    comptime TLAS_MAX_STACK = 9
    comptime BLAS_MAX_STACK = 10
    comptime WINNING_BLAS = 11
    comptime STRIDE = 12

    var tlas_node_visits: UInt32
    var tlas_leaves: UInt32
    var blas_dispatches: UInt32
    var blas_hits: UInt32
    var blas_misses: UInt32
    var blas_node_visits: UInt32
    var blas_leaves: UInt32
    var blas_primitives: UInt32
    var hit_replacements: UInt32
    var tlas_max_stack: UInt32
    var blas_max_stack: UInt32
    var winning_blas: UInt32

    @staticmethod
    def zero() -> Self:
        return Self(0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, EMPTY_LANE)

    def store(
        self,
        dst: MutPointer[UInt32, _],
        ray_idx: Int,
    ):
        var records = TileTensor(
            ptr=dst, layout=row_major(ray_idx + 1, Self.STRIDE)
        )
        records[ray_idx, Self.TLAS_NODE_VISITS] = self.tlas_node_visits
        records[ray_idx, Self.TLAS_LEAVES] = self.tlas_leaves
        records[ray_idx, Self.BLAS_DISPATCHES] = self.blas_dispatches
        records[ray_idx, Self.BLAS_HITS] = self.blas_hits
        records[ray_idx, Self.BLAS_MISSES] = self.blas_misses
        records[ray_idx, Self.BLAS_NODE_VISITS] = self.blas_node_visits
        records[ray_idx, Self.BLAS_LEAVES] = self.blas_leaves
        records[ray_idx, Self.BLAS_PRIMITIVES] = self.blas_primitives
        records[ray_idx, Self.HIT_REPLACEMENTS] = self.hit_replacements
        records[ray_idx, Self.TLAS_MAX_STACK] = self.tlas_max_stack
        records[ray_idx, Self.BLAS_MAX_STACK] = self.blas_max_stack
        records[ray_idx, Self.WINNING_BLAS] = self.winning_blas


@fieldwise_init
struct GpuTlasStatsSummary(Copyable, Writable):
    var rays: UInt64
    var tlas_node_visits: UInt64
    var tlas_leaves: UInt64
    var blas_dispatches: UInt64
    var blas_hits: UInt64
    var blas_misses: UInt64
    var blas_node_visits: UInt64
    var blas_leaves: UInt64
    var blas_primitives: UInt64
    var hit_replacements: UInt64
    var tlas_max_stack: UInt32
    var blas_max_stack: UInt32
    var winner_lanes: UInt64
    var winner_lanes_sharing_blas: UInt64


def _trace_cwbvh8_with_stats_in_frame[
    frame: Frame,
](
    nodes: ImmPointer[Float32, _],
    triangles: ImmPointer[Float32, _],
    root_idx: UInt32,
    ray: Rayf32[frame],
) -> GpuTraceResult[frame]:
    var stats = GpuTraversalStats.zero()
    var hit = _trace_cwbvh8_triangles_impl[
        frame, TraceMode.closest_hit, collect_stats=True
    ](
        nodes,
        triangles,
        triangles.unsafe_bitcast[UInt32](),
        triangles,
        root_idx,
        ray,
        stats,
    )
    return GpuTraceResult[frame](hit, stats)


def _trace_tlas2_leaf1_cwbvh8_with_stats(
    tlas_nodes: ImmPointer[Float32, _],
    tlas_leaf_instances: ImmPointer[UInt32, _],
    inst_inv_transform: ImmPointer[Float32, _],
    inst_blas_indices: ImmPointer[UInt32, _],
    blas_descs: ImmPointer[UInt32, _],
    blas_nodes: ImmPointer[Float32, _],
    blas_leaves: ImmPointer[Float32, _],
    instance_count: Int,
    tlas_root: UInt32,
    ray: Rayf32[.world],
) -> Tuple[Hit[.world], GpuTlasTraversalStats]:
    var hit = Hit[.world].miss(ray.t_max)
    var stats = GpuTlasTraversalStats.zero()
    var stack = Array[UInt32, 64](uninitialized=True)
    var stack_ptr = 0
    var current = tlas_root
    var bounds_origin = ray.origin[2]()
    var reciprocal_direction = ray.reciprocal_direction[2]()
    var inverse_span = Span(
        unsafe_ptr=inst_inv_transform,
        length=instance_count * Affine3f32.STRIDE,
    )

    while True:
        var count = _wide_meta_count(current)
        var data = _wide_meta_data(current)
        if count != 0:
            stats.tlas_leaves += 1
            var inst_idx = data
            var blas_idx = inst_blas_indices.unsafe_offset(Int(inst_idx))[]
            var blas_desc = BlasDesc.load(blas_descs, blas_idx)
            if blas_desc.prim_count != 0:
                stats.blas_dispatches += 1
                var inverse = Affine3f32[.world, .local].load(
                    inverse_span,
                    Int(inst_idx) * Affine3f32.STRIDE,
                )
                var local = _trace_cwbvh8_with_stats_in_frame[.local](
                    blas_nodes.unsafe_offset(Int(blas_desc.node_f32_base)),
                    blas_leaves.unsafe_offset(Int(blas_desc.leaf_f32_base)),
                    blas_desc.root_idx,
                    inverse.ray(ray, hit.t),
                )
                stats.blas_node_visits += local.stats.node_visits
                stats.blas_leaves += local.stats.leaf_blocks
                stats.blas_primitives += local.stats.primitive_tests
                if local.stats.max_stack_depth > stats.blas_max_stack:
                    stats.blas_max_stack = local.stats.max_stack_depth
                if local.hit.is_hit():
                    stats.blas_hits += 1
                else:
                    stats.blas_misses += 1
                if promote_tlas_local_hit(local.hit, inst_idx, hit):
                    stats.hit_replacements += 1
                    stats.winning_blas = blas_idx
        else:
            stats.tlas_node_visits += 1
            var node = _intersect_wide_node_precomputed[.world, 2](
                tlas_nodes,
                data,
                bounds_origin,
                reciprocal_direction,
                hit.t,
            )
            var m0 = node.meta[0]
            var m1 = node.meta[1]
            var valid0 = m0 != EMPTY_LANE and node.bounds_hit.mask[0]
            var valid1 = m1 != EMPTY_LANE and node.bounds_hit.mask[1]
            if valid0 and valid1:
                var swap = node.bounds_hit.t[1] < node.bounds_hit.t[0]
                debug_assert["safe", _use_compiler_assume=True](
                    stack_ptr < 64, "GPU ordered TLAS diagnostic stack overflow"
                )
                stack[stack_ptr] = m0 if swap else m1
                stack_ptr += 1
                if UInt32(stack_ptr) > stats.tlas_max_stack:
                    stats.tlas_max_stack = UInt32(stack_ptr)
                current = m1 if swap else m0
                continue
            elif valid0:
                current = m0
                continue
            elif valid1:
                current = m1
                continue
        if stack_ptr == 0:
            break
        stack_ptr -= 1
        current = stack[stack_ptr]

    if hit.is_hit():
        var inverse = Affine3f32[.world, .local].load(
            inverse_span,
            Int(hit.inst) * Affine3f32.STRIDE,
        )
        finalize_tlas_hit_normal(hit, inverse)
    return (hit, stats)


def trace_tlas_camera_diagnostic_kernel(
    tlas_nodes: Pointer[Float32, ImmUnsafeUntrackedOrigin],
    tlas_leaf_instances: Pointer[UInt32, ImmUnsafeUntrackedOrigin],
    inst_inv_transform: Pointer[Float32, ImmUnsafeUntrackedOrigin],
    inst_blas_indices: Pointer[UInt32, ImmUnsafeUntrackedOrigin],
    blas_descs: Pointer[UInt32, ImmUnsafeUntrackedOrigin],
    blas_nodes: Pointer[Float32, ImmUnsafeUntrackedOrigin],
    blas_leaves: Pointer[Float32, ImmUnsafeUntrackedOrigin],
    tlas_root: UInt32,
    camera_params: Pointer[Float32, ImmUnsafeUntrackedOrigin],
    hits: Pointer[Float32, MutUnsafeUntrackedOrigin],
    stats_out: Pointer[UInt32, MutUnsafeUntrackedOrigin],
    instance_count: Int32,
    ray_count: Int32,
    width: Int32,
    height: Int32,
    inv_height: Float32,
):
    var idx = global_idx.x
    if idx >= Int(ray_count):
        return
    var ray = _camera_ray(
        camera_params,
        Int(ray_count),
        idx,
        Int(width),
        Int(height),
        inv_height,
    )
    var result = _trace_tlas2_leaf1_cwbvh8_with_stats(
        tlas_nodes,
        tlas_leaf_instances,
        inst_inv_transform,
        inst_blas_indices,
        blas_descs,
        blas_nodes,
        blas_leaves,
        Int(instance_count),
        tlas_root,
        ray,
    )
    _store_packed_hit[.world](result[0], hits, Int(ray_count), idx)
    result[1].store(stats_out, idx)


def launch_triangle_tlas_camera_diagnostics[
    tlas_node_width: SIMDLength,
    blas_node_width: SIMDLength,
    tlas_leaf_width: SIMDLength,
    blas_leaf_width: SIMDLength,
    layout: GpuBvhLayout,
](
    ctx: DeviceContext,
    tlas: GpuTlas[
        .triangle,
        tlas_node_width,
        blas_node_width,
        tlas_leaf_width,
        blas_leaf_width,
        layout,
    ],
    blases: GpuBlasSet[
        .triangle,
        layout,
        blas_node_width,
        blas_leaf_width,
    ],
    camera_params: DeviceBuffer[.float32],
    hits: DeviceBuffer[.float32],
    stats: DeviceBuffer[.uint32],
    ray_count: Int,
    width: Int,
    height: Int,
) raises:
    comptime assert tlas_node_width == 2
    comptime assert tlas_leaf_width == 1
    comptime assert layout == .cwbvh8
    debug_assert["safe", _use_compiler_assume=True](
        len(stats) >= ray_count * GpuTlasTraversalStats.STRIDE,
        "TLAS diagnostic stats buffer is too short",
    )
    ctx.enqueue_function[trace_tlas_camera_diagnostic_kernel](
        tlas._tree.wide_nodes,
        tlas._tree.leaf_block_indices,
        tlas._inst_inv_transform,
        tlas._inst_blas_indices,
        blases.descs,
        blases.nodes,
        blases.leaves,
        tlas._tree.root_idx,
        camera_params,
        hits,
        stats,
        Int32(tlas._inst_count),
        Int32(ray_count),
        Int32(width),
        Int32(height),
        1.0 / Float32(height),
        grid_dim=ceildiv(ray_count, GPU_BOUNDS_BVH_BLOCK_SIZE),
        block_dim=GPU_BOUNDS_BVH_BLOCK_SIZE,
    )


def summarize_tlas_diagnostics(
    stats: DeviceBuffer[.uint32],
    ray_count: Int,
) raises -> GpuTlasStatsSummary:
    var out = GpuTlasStatsSummary(
        UInt64(ray_count), 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0
    )
    with stats.map_to_host() as mapped:
        var records = TileTensor(
            mapped.as_span()[: ray_count * GpuTlasTraversalStats.STRIDE],
            row_major(ray_count, GpuTlasTraversalStats.STRIDE),
        )
        for ray_idx in range(ray_count):
            out.tlas_node_visits += UInt64(
                records[ray_idx, GpuTlasTraversalStats.TLAS_NODE_VISITS]
            )
            out.tlas_leaves += UInt64(
                records[ray_idx, GpuTlasTraversalStats.TLAS_LEAVES]
            )
            out.blas_dispatches += UInt64(
                records[ray_idx, GpuTlasTraversalStats.BLAS_DISPATCHES]
            )
            out.blas_hits += UInt64(
                records[ray_idx, GpuTlasTraversalStats.BLAS_HITS]
            )
            out.blas_misses += UInt64(
                records[ray_idx, GpuTlasTraversalStats.BLAS_MISSES]
            )
            out.blas_node_visits += UInt64(
                records[ray_idx, GpuTlasTraversalStats.BLAS_NODE_VISITS]
            )
            out.blas_leaves += UInt64(
                records[ray_idx, GpuTlasTraversalStats.BLAS_LEAVES]
            )
            out.blas_primitives += UInt64(
                records[ray_idx, GpuTlasTraversalStats.BLAS_PRIMITIVES]
            )
            out.hit_replacements += UInt64(
                records[ray_idx, GpuTlasTraversalStats.HIT_REPLACEMENTS]
            )
            var tlas_stack = records[
                ray_idx, GpuTlasTraversalStats.TLAS_MAX_STACK
            ]
            var blas_stack = records[
                ray_idx, GpuTlasTraversalStats.BLAS_MAX_STACK
            ]
            if tlas_stack > out.tlas_max_stack:
                out.tlas_max_stack = tlas_stack
            if blas_stack > out.blas_max_stack:
                out.blas_max_stack = blas_stack

        for warp_base in range(0, ray_count, 32):
            var warp_end = min(warp_base + 32, ray_count)
            for lane in range(warp_base, warp_end):
                var winner = records[lane, GpuTlasTraversalStats.WINNING_BLAS]
                if winner == EMPTY_LANE:
                    continue
                out.winner_lanes += 1
                var shared = False
                for other in range(warp_base, warp_end):
                    if (
                        other != lane
                        and records[other, GpuTlasTraversalStats.WINNING_BLAS]
                        == winner
                    ):
                        shared = True
                        break
                if shared:
                    out.winner_lanes_sharing_blas += 1
    return out^
