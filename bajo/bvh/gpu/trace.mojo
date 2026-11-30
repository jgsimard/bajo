from layout import TileTensor, Coord, Idx, row_major
from std.math import iota
from std.memory import bitcast

from bajo.bvh.gpu.wide_layout import _intersect_wide_node_precomputed
from bajo.bvh.wide_meta import (
    WIDE_META_COUNT_SHIFT,
    WIDE_META_INDEX_MASK,
    _wide_meta_count,
    _wide_meta_data,
)
from bajo.bvh.constants import (
    GPU_STACK_SIZE,
    f32_max,
    TraceMode,
    EMPTY_LANE,
)
from bajo.bvh.types import Hit
from bajo.core import Frame, Rayf32


comptime GpuLeafFn[frame: Frame] = def(
    ImmPointer[Float32, _],
    UInt32,
    UInt32,
    Rayf32[frame],
    mut Hit[frame],
) thin -> Bool


comptime GpuLeafStateFn[frame: Frame, LeafState: AnyType] = def(
    LeafState,
    UInt32,
    UInt32,
    Rayf32[frame],
    mut Hit[frame],
) thin -> Bool


@fieldwise_init
struct GpuPrimitiveLeafState(TrivialRegisterPassable):
    var leaves: Pointer[Float32, ImmUntrackedOrigin]


def _dispatch_primitive_leaf[
    frame: Frame,
    mode: TraceMode,
    leaf_fn: GpuLeafFn[frame],
](
    state: GpuPrimitiveLeafState,
    data: UInt32,
    count: UInt32,
    ray: Rayf32[frame],
    mut hit: Hit[frame],
) -> Bool:
    var found = leaf_fn(state.leaves, data, count, ray, hit)
    comptime if mode == .ANY_HIT:
        if found:
            hit = Hit[frame].shadow_hit()
    return found


@fieldwise_init
struct GpuTraversalStats(TrivialRegisterPassable, Writable):
    comptime NODE_VISITS = 0
    comptime INTERNAL_CHILD_HITS = 1
    comptime LEAF_BLOCKS = 2
    comptime PRIMITIVE_TESTS = 3
    comptime MAX_STACK_DEPTH = 4
    comptime STRIDE = 5

    var node_visits: UInt32
    var internal_child_hits: UInt32
    var leaf_blocks: UInt32
    var primitive_tests: UInt32
    var max_stack_depth: UInt32

    @staticmethod
    def zero() -> Self:
        return Self(0, 0, 0, 0, 0)

    def store(
        self,
        dst: MutPointer[UInt32, _],
        ray_idx: Int,
    ):
        var records = TileTensor(
            ptr=dst, layout=row_major(Coord(ray_idx + 1, Idx[Self.STRIDE]))
        )
        records[ray_idx, Self.NODE_VISITS] = self.node_visits
        records[ray_idx, Self.INTERNAL_CHILD_HITS] = self.internal_child_hits
        records[ray_idx, Self.LEAF_BLOCKS] = self.leaf_blocks
        records[ray_idx, Self.PRIMITIVE_TESTS] = self.primitive_tests
        records[ray_idx, Self.MAX_STACK_DEPTH] = self.max_stack_depth


@fieldwise_init
struct GpuTraceResult[frame: Frame](TrivialRegisterPassable):
    var hit: Hit[Self.frame]
    var stats: GpuTraversalStats


def _pack_gpu_pending_task(child_ref: UInt32, child_t: Float32) -> UInt64:
    var t_bits = bitcast[.uint32, 1](SIMD[.float32, 1](child_t))[0]
    return UInt64(child_ref) | (UInt64(t_bits) << UInt64(32))


def _gpu_pending_task_ref(task: UInt64) -> UInt32:
    return UInt32(task)


def _gpu_pending_task_t(task: UInt64) -> Float32:
    var bits = SIMD[.uint32, 1](UInt32(task >> UInt64(32)))
    return bitcast[.float32, 1](bits)[0]


def _trace_bounds_bvh_with_counters[
    frame: Frame,
    width: SIMDLength,
    mode: TraceMode,
    leaf_fn: GpuLeafFn[frame],
    collect_stats: Bool,
    distance_aware: Bool = False,
    packed_distance_stack: Bool = False,
](
    wide_nodes: ImmPointer[Float32, _],
    leaves: ImmPointer[Float32, _],
    root_idx: UInt32,
    ray: Rayf32[frame],
) -> GpuTraceResult[frame]:
    """Shared node/leaf processing with compile-time stack policies."""
    var hit = Hit[frame].miss(ray.t_max)
    var stats = GpuTraversalStats.zero()
    # Comptime specialization removes the unused representation.
    var packed_tasks = Array[UInt64, GPU_STACK_SIZE](uninitialized=True)
    var stack = Array[UInt32, GPU_STACK_SIZE](uninitialized=True)
    var stack_near = Array[Float32, GPU_STACK_SIZE](uninitialized=True)
    var stack_ptr = 0
    var current = root_idx
    var bounds_origin = ray.origin[width]()
    var reciprocal_direction = ray.reciprocal_direction[width]()
    while True:
        comptime if collect_stats:
            stats.node_visits += 1
        var node_t_max = hit.t
        comptime if mode == .ANY_HIT:
            node_t_max = ray.t_max

        var node_hit = _intersect_wide_node_precomputed[frame, width](
            wide_nodes, current, bounds_origin, reciprocal_direction, node_t_max
        )
        var bounds_hit = node_hit.bounds_hit
        var child_valid = Array[Bool, width](fill=False)
        var child_data = Array[UInt32, width](fill=0)
        var child_t = Array[Float32, width](fill=0.0)

        comptime for node_lane in range(width):
            var meta = node_hit.meta[node_lane]
            var count = _wide_meta_count(meta)

            if count != EMPTY_LANE and bounds_hit.mask[node_lane]:
                var data = _wide_meta_data(meta)
                if count == 0:
                    comptime if collect_stats:
                        stats.internal_child_hits += 1
                    child_valid[node_lane] = True
                    child_data[node_lane] = data
                    child_t[node_lane] = bounds_hit.t[node_lane]
                else:
                    comptime if collect_stats:
                        stats.leaf_blocks += 1
                        stats.primitive_tests += count
                    var leaf_hit = leaf_fn(leaves, data, count, ray, hit)
                    comptime if mode == .ANY_HIT:
                        if leaf_hit:
                            return GpuTraceResult[frame](
                                Hit[frame].shadow_hit(), stats
                            )

        var nearest_lane = -1
        var nearest_t = f32_max
        comptime for lane in range(width):
            if child_valid[lane] and child_t[lane] < nearest_t:
                nearest_lane = lane
                nearest_t = child_t[lane]

        comptime for lane in range(width):
            if child_valid[lane] and lane != nearest_lane:
                comptime if mode == .CLOSEST_HIT:
                    if child_t[lane] > hit.t:
                        continue

                debug_assert["safe", _use_compiler_assume=True](
                    stack_ptr < GPU_STACK_SIZE,
                    "GPU BVH traversal stack overflow",
                )
                comptime if distance_aware and packed_distance_stack:
                    packed_tasks[stack_ptr] = _pack_gpu_pending_task(
                        child_data[lane], child_t[lane]
                    )
                else:
                    stack[stack_ptr] = child_data[lane]
                    comptime if distance_aware:
                        stack_near[stack_ptr] = child_t[lane]
                stack_ptr += 1
                comptime if collect_stats:
                    if UInt32(stack_ptr) > stats.max_stack_depth:
                        stats.max_stack_depth = UInt32(stack_ptr)

        if nearest_lane != -1:
            comptime if mode == .CLOSEST_HIT:
                if nearest_t > hit.t:
                    nearest_lane = -1

            if nearest_lane != -1:
                current = child_data[nearest_lane]
                continue

        comptime if distance_aware and mode == .CLOSEST_HIT:
            var found_pending = False
            while stack_ptr > 0:
                stack_ptr -= 1
                comptime if distance_aware and packed_distance_stack:
                    var task = packed_tasks[stack_ptr]
                    if _gpu_pending_task_t(task) <= hit.t:
                        current = _gpu_pending_task_ref(task)
                        found_pending = True
                        break
                else:
                    if stack_near[stack_ptr] <= hit.t:
                        current = stack[stack_ptr]
                        found_pending = True
                        break

            if not found_pending:
                break
        else:
            if stack_ptr == 0:
                break

            stack_ptr -= 1
            comptime if distance_aware and packed_distance_stack:
                current = _gpu_pending_task_ref(packed_tasks[stack_ptr])
            else:
                current = stack[stack_ptr]

    return GpuTraceResult[frame](hit, stats)


def _trace_bounds_bvh_state_bvh2_any[
    frame: Frame,
    LeafState: AnyType,
    leaf_fn: GpuLeafStateFn[frame, LeafState],
](
    wide_nodes: ImmPointer[Float32, _],
    leaf_state: LeafState,
    root_idx: UInt32,
    ray: Rayf32[frame],
) -> Hit[frame]:
    """Visit internal and leaf children in near-first order for any-hit.

    Pending entries retain packed metadata, sharing one leaf callback path.
    Leaves may remain pending along a skewed internal chain, so this stack
    has more capacity than the internal-only closest-hit stack.
    """
    comptime stack_size = 64
    var hit = Hit[frame].miss(ray.t_max)
    var stack = Array[UInt32, stack_size](uninitialized=True)
    var stack_ptr = 0
    var current = root_idx
    var bounds_origin = ray.origin[2]()
    var reciprocal_direction = ray.reciprocal_direction[2]()

    while True:
        var count = _wide_meta_count(current)
        var data = _wide_meta_data(current)
        if count != 0:
            if leaf_fn(leaf_state, data, count, ray, hit):
                return hit
        else:
            var node_hit = _intersect_wide_node_precomputed[frame, 2](
                wide_nodes, data, bounds_origin, reciprocal_direction, hit.t
            )
            var meta0 = node_hit.meta[0]
            var meta1 = node_hit.meta[1]
            var valid0 = meta0 != EMPTY_LANE and node_hit.bounds_hit.mask[0]
            var valid1 = meta1 != EMPTY_LANE and node_hit.bounds_hit.mask[1]
            if valid0 and valid1:
                var second_is_nearer = (
                    node_hit.bounds_hit.t[1] < node_hit.bounds_hit.t[0]
                )
                var near_meta = meta1 if second_is_nearer else meta0
                var far_meta = meta0 if second_is_nearer else meta1
                debug_assert["safe", _use_compiler_assume=True](
                    stack_ptr < stack_size,
                    "GPU BVH traversal stack overflow",
                )
                stack[stack_ptr] = far_meta
                stack_ptr += 1
                current = near_meta
                continue
            elif valid0:
                current = meta0
                continue
            elif valid1:
                current = meta1
                continue

        if stack_ptr == 0:
            break
        stack_ptr -= 1
        current = stack[stack_ptr]

    return hit


def _trace_bounds_bvh_state_bvh2_closest[
    frame: Frame,
    LeafState: AnyType,
    leaf_fn: GpuLeafStateFn[frame, LeafState],
](
    wide_nodes: ImmPointer[Float32, _],
    leaf_state: LeafState,
    root_idx: UInt32,
    ray: Rayf32[frame],
) -> Hit[frame]:
    """Order closest-hit leaf and internal children together."""
    comptime stack_size = 64
    var hit = Hit[frame].miss(ray.t_max)
    var stack = Array[UInt32, stack_size](uninitialized=True)
    var stack_ptr = 0
    var current = root_idx
    var bounds_origin = ray.origin[2]()
    var reciprocal_direction = ray.reciprocal_direction[2]()

    while True:
        var count = _wide_meta_count(current)
        var data = _wide_meta_data(current)
        if count != 0:
            _ = leaf_fn(leaf_state, data, count, ray, hit)
        else:
            var node_hit = _intersect_wide_node_precomputed[frame, 2](
                wide_nodes, data, bounds_origin, reciprocal_direction, hit.t
            )
            var meta0 = node_hit.meta[0]
            var meta1 = node_hit.meta[1]
            var valid0 = meta0 != EMPTY_LANE and node_hit.bounds_hit.mask[0]
            var valid1 = meta1 != EMPTY_LANE and node_hit.bounds_hit.mask[1]
            if valid0 and valid1:
                var second_is_nearer = (
                    node_hit.bounds_hit.t[1] < node_hit.bounds_hit.t[0]
                )
                var near_meta = meta1 if second_is_nearer else meta0
                var far_meta = meta0 if second_is_nearer else meta1
                debug_assert["safe", _use_compiler_assume=True](
                    stack_ptr < stack_size,
                    "GPU BVH traversal stack overflow",
                )
                stack[stack_ptr] = far_meta
                stack_ptr += 1
                current = near_meta
                continue
            elif valid0:
                current = meta0
                continue
            elif valid1:
                current = meta1
                continue

        if stack_ptr == 0:
            break
        stack_ptr -= 1
        current = stack[stack_ptr]

    return hit


def _trace_bounds_bvh_state_bvh2[
    frame: Frame,
    LeafState: AnyType,
    leaf_fn: GpuLeafStateFn[frame, LeafState],
    mode: TraceMode = .CLOSEST_HIT,
    near_first_leaves: Bool = True,
](
    wide_nodes: ImmPointer[Float32, _],
    leaf_state: LeafState,
    root_idx: UInt32,
    ray: Rayf32[frame],
) -> Hit[frame]:
    """Two-child near-first loop without generic width-N child arrays.

    Closest-hit keeps the nearest internal child as the direct continuation.
    Any-hit also orders leaf children, using one shared leaf callback path.
    """
    comptime if mode == .ANY_HIT and near_first_leaves:
        return _trace_bounds_bvh_state_bvh2_any[frame, LeafState, leaf_fn](
            wide_nodes, leaf_state, root_idx, ray
        )
    var hit = Hit[frame].miss(ray.t_max)
    var stack = Array[UInt32, GPU_STACK_SIZE](uninitialized=True)
    var stack_ptr = 0
    var current = root_idx
    var bounds_origin = ray.origin[2]()
    var reciprocal_direction = ray.reciprocal_direction[2]()

    while True:
        var node_hit = _intersect_wide_node_precomputed[frame, 2](
            wide_nodes,
            current,
            bounds_origin,
            reciprocal_direction,
            hit.t,
        )

        var child0_valid = False
        var child1_valid = False
        var child0_data = UInt32(0)
        var child1_data = UInt32(0)
        var child0_t = Float32(0.0)
        var child1_t = Float32(0.0)

        comptime for lane in range(2):
            var meta = node_hit.meta[lane]
            var count = _wide_meta_count(meta)
            if count != EMPTY_LANE and node_hit.bounds_hit.mask[lane]:
                var data = _wide_meta_data(meta)
                if count == 0:
                    if lane == 0:
                        child0_valid = True
                        child0_data = data
                        child0_t = node_hit.bounds_hit.t[lane]
                    else:
                        child1_valid = True
                        child1_data = data
                        child1_t = node_hit.bounds_hit.t[lane]
                else:
                    var found = leaf_fn(leaf_state, data, count, ray, hit)
                    comptime if mode == .ANY_HIT:
                        if found:
                            return hit

        var nearest_lane = -1
        var nearest_t = f32_max
        if child0_valid:
            nearest_lane = 0
            nearest_t = child0_t
        if child1_valid and (nearest_lane == -1 or child1_t < nearest_t):
            nearest_lane = 1
            nearest_t = child1_t

        if child0_valid and nearest_lane != 0 and child0_t <= hit.t:
            debug_assert["safe", _use_compiler_assume=True](
                stack_ptr < GPU_STACK_SIZE,
                "GPU BVH traversal stack overflow",
            )
            stack[stack_ptr] = child0_data
            stack_ptr += 1
        if child1_valid and nearest_lane != 1 and child1_t <= hit.t:
            debug_assert["safe", _use_compiler_assume=True](
                stack_ptr < GPU_STACK_SIZE,
                "GPU BVH traversal stack overflow",
            )
            stack[stack_ptr] = child1_data
            stack_ptr += 1

        if nearest_lane != -1 and nearest_t <= hit.t:
            if nearest_lane == 0:
                current = child0_data
            else:
                current = child1_data
            continue

        if stack_ptr == 0:
            break
        stack_ptr -= 1
        current = stack[stack_ptr]

    return hit


def trace_ordered_bounds_bvh_state[
    frame: Frame,
    width: SIMDLength,
    LeafState: AnyType,
    leaf_fn: GpuLeafStateFn[frame, LeafState],
](
    wide_nodes: ImmPointer[Float32, _],
    leaf_state: LeafState,
    root_idx: UInt32,
    ray: Rayf32[frame],
) -> Hit[frame]:
    """Closest-hit traversal ordering leaves and internal children together."""
    comptime assert width >= 2
    comptime if width == 2:
        return _trace_bounds_bvh_state_bvh2_closest[frame, LeafState, leaf_fn](
            wide_nodes, leaf_state, root_idx, ray
        )

    # Allow siblings along the same 64-level depth as the binary traversal.
    comptime stack_size = 64 * (Int(width) - 1)
    var stack = Array[UInt32, stack_size](uninitialized=True)
    var stack_ptr = 0
    var current = root_idx
    var hit = Hit[frame].miss(ray.t_max)
    var bounds_origin = ray.origin[width]()
    var reciprocal_direction = ray.reciprocal_direction[width]()
    while True:
        var count = _wide_meta_count(current)
        var data = _wide_meta_data(current)
        if count != 0:
            _ = leaf_fn(leaf_state, data, count, ray, hit)
        else:
            var node = _intersect_wide_node_precomputed[frame, width](
                wide_nodes, data, bounds_origin, reciprocal_direction, hit.t
            )
            var tasks = Array[UInt32, width](uninitialized=True)
            var distances = Array[Float32, width](uninitialized=True)
            var accepted = 0
            comptime for lane in range(width):
                if node.meta[lane] != EMPTY_LANE and node.bounds_hit.mask[lane]:
                    var position = accepted
                    var distance = node.bounds_hit.t[lane]
                    # Stable insertion preserves lane order for equal entries.
                    while position > 0:
                        if distance >= distances[position - 1]:
                            break
                        tasks[position] = tasks[position - 1]
                        distances[position] = distances[position - 1]
                        position -= 1
                    tasks[position] = node.meta[lane]
                    distances[position] = distance
                    accepted += 1
            if accepted > 0:
                for index in range(accepted - 1, 0, -1):
                    debug_assert["safe", _use_compiler_assume=True](
                        stack_ptr < stack_size, "GPU ordered BVH stack overflow"
                    )
                    stack[stack_ptr] = tasks[index]
                    stack_ptr += 1
                current = tasks[0]
                continue
        if stack_ptr == 0:
            break
        stack_ptr -= 1
        current = stack[stack_ptr]
    return hit


def trace_bounds_bvh_state[
    frame: Frame,
    width: SIMDLength,
    mode: TraceMode,
    LeafState: AnyType,
    leaf_fn: GpuLeafStateFn[frame, LeafState],
    compact_bvh2: Bool = False,
    near_first_leaves: Bool = True,
](
    wide_nodes: ImmPointer[Float32, _],
    leaf_state: LeafState,
    root_idx: UInt32,
    ray: Rayf32[frame],
) -> Hit[frame]:
    """Shared near-first BVH loop for primitive and instance leaf state."""
    comptime if compact_bvh2:
        comptime assert width == 2
        return _trace_bounds_bvh_state_bvh2[
            frame,
            LeafState,
            leaf_fn,
            mode,
            near_first_leaves,
        ](wide_nodes, leaf_state, root_idx, ray)

    var hit = Hit[frame].miss(ray.t_max)
    var stack = Array[UInt32, GPU_STACK_SIZE](uninitialized=True)
    var stack_ptr = 0
    var current = root_idx
    var bounds_origin = ray.origin[width]()
    var reciprocal_direction = ray.reciprocal_direction[width]()

    while True:
        var node_t_max = hit.t
        comptime if mode == .ANY_HIT:
            node_t_max = ray.t_max
        var node_hit = _intersect_wide_node_precomputed[frame, width](
            wide_nodes,
            current,
            bounds_origin,
            reciprocal_direction,
            node_t_max,
        )

        # Any-hit queries only need to find one leaf.  Keep this path
        # explicitly unordered: closest-hit's nearest-child reduction and
        # child-distance arrays are unnecessary work here.  The comptime
        # split preserves the generic leaf callback and the shared stack
        # while specializing the generated kernel for the query mode.
        comptime if mode == .ANY_HIT:
            comptime for node_lane in range(width):
                var meta = node_hit.meta[node_lane]
                var count = _wide_meta_count(meta)
                if count != EMPTY_LANE and node_hit.bounds_hit.mask[node_lane]:
                    var data = _wide_meta_data(meta)
                    if count == 0:
                        debug_assert["safe", _use_compiler_assume=True](
                            stack_ptr < GPU_STACK_SIZE,
                            "GPU BVH traversal stack overflow",
                        )
                        stack[stack_ptr] = data
                        stack_ptr += 1
                    else:
                        var leaf_hit = leaf_fn(
                            leaf_state, data, count, ray, hit
                        )
                        if leaf_hit:
                            return hit

            if stack_ptr == 0:
                break
            stack_ptr -= 1
            current = stack[stack_ptr]
            continue

        # Classify all children together; callback execution retains lane order.
        var counts = node_hit.meta >> UInt32(WIDE_META_COUNT_SHIFT)
        var valid = (
            node_hit.meta.ne(SIMD[.uint32, width](EMPTY_LANE))
            & node_hit.bounds_hit.mask
        )
        var child_valid = valid & counts.eq(SIMD[.uint32, width](0))
        var child_data = node_hit.meta & UInt32(WIDE_META_INDEX_MASK)
        var child_t = node_hit.bounds_hit.t
        var leaves = valid & counts.ne(SIMD[.uint32, width](0))
        comptime for lane in range(width):
            if leaves[lane]:
                _ = leaf_fn(
                    leaf_state, child_data[lane], counts[lane], ray, hit
                )

        # Preserve strict '<', including NaNs and ties at the initial maximum.
        var candidates = child_valid & child_t.lt(
            SIMD[.float32, width](f32_max)
        )
        var nearest_t = candidates.select(
            child_t, SIMD[.float32, width](f32_max)
        ).reduce_min()
        var nearest = candidates & child_t.eq(SIMD[.float32, width](nearest_t))
        var lane_ids = iota[.uint32, width]()
        # Lowest index wins ties; UINT32_MAX reinterprets as -1 when none qualify.
        var nearest_index = nearest.select(
            lane_ids, SIMD[.uint32, width](UInt32.max)
        ).reduce_min()
        var nearest_lane = Int(bitcast[.int32](nearest_index))
        var selected = lane_ids.eq(SIMD[.uint32, width](nearest_index))
        var nearest_data = selected.select(
            child_data, SIMD[.uint32, width](0)
        ).reduce_or()

        # Preserve ascending sibling pushes and the original stack pop order.
        comptime for lane in range(width):
            if child_valid[lane] and lane != nearest_lane:
                comptime if mode == .CLOSEST_HIT:
                    if child_t[lane] > hit.t:
                        continue
                debug_assert["safe", _use_compiler_assume=True](
                    stack_ptr < GPU_STACK_SIZE,
                    "GPU BVH traversal stack overflow",
                )
                stack[stack_ptr] = child_data[lane]
                stack_ptr += 1

        if nearest_lane != -1:
            comptime if mode == .CLOSEST_HIT:
                if nearest_t > hit.t:
                    nearest_lane = -1
            if nearest_lane != -1:
                current = nearest_data
                continue

        if stack_ptr == 0:
            break
        stack_ptr -= 1
        current = stack[stack_ptr]

    return hit


def trace_bounds_bvh[
    frame: Frame,
    width: SIMDLength,
    mode: TraceMode,
    leaf_fn: GpuLeafFn[frame],
    distance_aware: Bool = False,
    compact_bvh2: Bool = False,
    packed_distance_stack: Bool = False,
](
    wide_nodes: ImmPointer[Float32, _],
    leaves: ImmPointer[Float32, _],
    root_idx: UInt32,
    ray: Rayf32[frame],
) -> Hit[frame]:
    comptime if not distance_aware:
        return trace_bounds_bvh_state[
            frame,
            width,
            mode,
            GpuPrimitiveLeafState,
            _dispatch_primitive_leaf[frame, mode, leaf_fn],
            compact_bvh2,
        ](
            wide_nodes,
            GpuPrimitiveLeafState(
                leaves.unsafe_origin_cast[ImmUntrackedOrigin]()
            ),
            root_idx,
            ray,
        )
    return _trace_bounds_bvh_with_counters[
        frame,
        width,
        mode,
        leaf_fn,
        False,
        distance_aware,
        packed_distance_stack,
    ](wide_nodes, leaves, root_idx, ray).hit


def trace_bounds_bvh_with_stats[
    frame: Frame,
    width: SIMDLength,
    mode: TraceMode,
    leaf_fn: GpuLeafFn[frame],
    distance_aware: Bool = False,
](
    wide_nodes: ImmPointer[Float32, _],
    leaves: ImmPointer[Float32, _],
    root_idx: UInt32,
    ray: Rayf32[frame],
) -> GpuTraceResult[frame]:
    return _trace_bounds_bvh_with_counters[
        frame, width, mode, leaf_fn, True, distance_aware
    ](wide_nodes, leaves, root_idx, ray)
