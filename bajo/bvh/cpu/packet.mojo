"""Shared-stack SIMD ray-packet traversal for CPU wide BVHs."""

from std.bit import count_trailing_zeros
from std.math import fma
from std.memory import pack_bits

from bajo.bvh.constants import EMPTY_LANE, f32_min, f32_max
from bajo.bvh.cpu.bounds_bvh import WideBvhNode
from bajo.bvh.cpu.trace import _cpu_traversal_ref
from bajo.bvh.types import Hit
from bajo.bvh.tagged_ref import decode_ref_index, is_leaf_ref
from bajo.core import Frame, Point3, Ray, Vec3
from bajo.core.intersect import RayDistanceHit, intersect_ray_aabb_rcp
from bajo.core.utils import fmin, fmax


comptime CPU_PACKET_STACK_SIZE = 256


@inline(.always)
def _intersect_packet_child_fma_runtime[
    frame: Frame,
    length: SIMDLength,
](
    bounds_min: Point3[.float32, frame],
    bounds_max: Point3[.float32, frame],
    reciprocal_direction: Vec3[.float32, frame, length],
    origin_rcp_direction: Vec3[.float32, frame, length],
    max_dist: SIMD[.float32, length],
    positive_x: Bool,
    positive_y: Bool,
    positive_z: Bool,
) -> RayDistanceHit[.float32, length]:
    """Intersect one child against rays sharing one direction octant."""
    var near_x = bounds_min.x[0]
    var far_x = bounds_max.x[0]
    var near_y = bounds_min.y[0]
    var far_y = bounds_max.y[0]
    var near_z = bounds_min.z[0]
    var far_z = bounds_max.z[0]
    if not positive_x:
        near_x, far_x = far_x, near_x
    if not positive_y:
        near_y, far_y = far_y, near_y
    if not positive_z:
        near_z, far_z = far_z, near_z

    var tx_near = fma(
        SIMD[.float32, length](near_x),
        reciprocal_direction.x,
        -origin_rcp_direction.x,
    )
    var tx_far = fma(
        SIMD[.float32, length](far_x),
        reciprocal_direction.x,
        -origin_rcp_direction.x,
    )
    var ty_near = fma(
        SIMD[.float32, length](near_y),
        reciprocal_direction.y,
        -origin_rcp_direction.y,
    )
    var ty_far = fma(
        SIMD[.float32, length](far_y),
        reciprocal_direction.y,
        -origin_rcp_direction.y,
    )
    var tz_near = fma(
        SIMD[.float32, length](near_z),
        reciprocal_direction.z,
        -origin_rcp_direction.z,
    )
    var tz_far = fma(
        SIMD[.float32, length](far_z),
        reciprocal_direction.z,
        -origin_rcp_direction.z,
    )
    var bounds_t = fmax(fmax(tx_near, ty_near), fmax(tz_near, 0.0))
    var bounds_far = fmin(fmin(tx_far, ty_far), fmin(tz_far, max_dist))
    return RayDistanceHit[.float32, length](bounds_t.le(bounds_far), bounds_t)


@fieldwise_init
struct CoherentPacketFrustum[frame: Frame](TrivialRegisterPassable):
    """Conservative origin/direction intervals for one ray octant."""

    var near_rdir: Vec3[.float32, Self.frame]
    var far_rdir: Vec3[.float32, Self.frame]
    var near_org_rdir: Vec3[.float32, Self.frame]
    var far_org_rdir: Vec3[.float32, Self.frame]


@inline(.always)
def _coherent_packet_frustum_runtime[
    frame: Frame,
    length: SIMDLength,
](
    rays: Ray[.float32, frame, length],
    valid: SIMD[.bool, length],
    reciprocal_direction: Vec3[.float32, frame, length],
    positive_x: Bool,
    positive_y: Bool,
    positive_z: Bool,
) -> CoherentPacketFrustum[frame]:
    var positive_fill = SIMD[.float32, length](f32_max)
    var negative_fill = SIMD[.float32, length](f32_min)
    var min_origin = Vec3[.float32, frame](
        valid.select(rays.o.x, positive_fill).reduce_min(),
        valid.select(rays.o.y, positive_fill).reduce_min(),
        valid.select(rays.o.z, positive_fill).reduce_min(),
    )
    var max_origin = Vec3[.float32, frame](
        valid.select(rays.o.x, negative_fill).reduce_max(),
        valid.select(rays.o.y, negative_fill).reduce_max(),
        valid.select(rays.o.z, negative_fill).reduce_max(),
    )
    var min_rdir = Vec3[.float32, frame](
        valid.select(reciprocal_direction.x, positive_fill).reduce_min(),
        valid.select(reciprocal_direction.y, positive_fill).reduce_min(),
        valid.select(reciprocal_direction.z, positive_fill).reduce_min(),
    )
    var max_rdir = Vec3[.float32, frame](
        valid.select(reciprocal_direction.x, negative_fill).reduce_max(),
        valid.select(reciprocal_direction.y, negative_fill).reduce_max(),
        valid.select(reciprocal_direction.z, negative_fill).reduce_max(),
    )

    var near_rdir = min_rdir
    var far_rdir = max_rdir
    var near_origin = max_origin
    var far_origin = min_origin
    if not positive_x:
        near_rdir.x = max_rdir.x
        far_rdir.x = min_rdir.x
        near_origin.x = min_origin.x
        far_origin.x = max_origin.x
    if not positive_y:
        near_rdir.y = max_rdir.y
        far_rdir.y = min_rdir.y
        near_origin.y = min_origin.y
        far_origin.y = max_origin.y
    if not positive_z:
        near_rdir.z = max_rdir.z
        far_rdir.z = min_rdir.z
        near_origin.z = min_origin.z
        far_origin.z = max_origin.z

    return CoherentPacketFrustum[frame](
        near_rdir,
        far_rdir,
        near_origin * near_rdir,
        far_origin * far_rdir,
    )


@inline(.always)
def _intersect_coherent_packet_frustum_runtime[
    frame: Frame,
    bounds_width: SIMDLength,
](
    bounds_min: Point3[.float32, frame, bounds_width],
    bounds_max: Point3[.float32, frame, bounds_width],
    frustum: CoherentPacketFrustum[frame],
    max_dist: Float32,
    positive_x: Bool,
    positive_y: Bool,
    positive_z: Bool,
) -> SIMD[.bool, bounds_width]:
    var near_x = bounds_min.x
    var far_x = bounds_max.x
    var near_y = bounds_min.y
    var far_y = bounds_max.y
    var near_z = bounds_min.z
    var far_z = bounds_max.z
    if not positive_x:
        near_x, far_x = far_x, near_x
    if not positive_y:
        near_y, far_y = far_y, near_y
    if not positive_z:
        near_z, far_z = far_z, near_z

    var frustum_near = fmax(
        fmax(
            fma(
                near_x,
                frustum.near_rdir.x[0],
                -frustum.near_org_rdir.x[0],
            ),
            fma(
                near_y,
                frustum.near_rdir.y[0],
                -frustum.near_org_rdir.y[0],
            ),
        ),
        fmax(
            fma(
                near_z,
                frustum.near_rdir.z[0],
                -frustum.near_org_rdir.z[0],
            ),
            0.0,
        ),
    )
    var frustum_far = fmin(
        fmin(
            fma(
                far_x,
                frustum.far_rdir.x[0],
                -frustum.far_org_rdir.x[0],
            ),
            fma(
                far_y,
                frustum.far_rdir.y[0],
                -frustum.far_org_rdir.y[0],
            ),
        ),
        fmin(
            fma(
                far_z,
                frustum.far_rdir.z[0],
                -frustum.far_org_rdir.z[0],
            ),
            max_dist,
        ),
    )
    return frustum_near.le(frustum_far)


@inline(.always)
def _intersect_packet_child_fma[
    frame: Frame,
    length: SIMDLength,
    positive_x: Bool,
    positive_y: Bool,
    positive_z: Bool,
](
    bounds_min: Point3[.float32, frame],
    bounds_max: Point3[.float32, frame],
    reciprocal_direction: Vec3[.float32, frame, length],
    origin_rcp_direction: Vec3[.float32, frame, length],
    max_dist: SIMD[.float32, length],
) -> RayDistanceHit[.float32, length]:
    return _intersect_packet_child_fma_runtime[frame, length](
        bounds_min,
        bounds_max,
        reciprocal_direction,
        origin_rcp_direction,
        max_dist,
        positive_x,
        positive_y,
        positive_z,
    )


@inline(.always)
def _coherent_packet_frustum[
    frame: Frame,
    length: SIMDLength,
    positive_x: Bool,
    positive_y: Bool,
    positive_z: Bool,
](
    rays: Ray[.float32, frame, length],
    valid: SIMD[.bool, length],
    reciprocal_direction: Vec3[.float32, frame, length],
) -> CoherentPacketFrustum[frame]:
    return _coherent_packet_frustum_runtime[frame, length](
        rays, valid, reciprocal_direction, positive_x, positive_y, positive_z
    )


@inline(.always)
def _intersect_coherent_packet_frustum[
    frame: Frame,
    bounds_width: SIMDLength,
    positive_x: Bool,
    positive_y: Bool,
    positive_z: Bool,
](
    bounds_min: Point3[.float32, frame, bounds_width],
    bounds_max: Point3[.float32, frame, bounds_width],
    frustum: CoherentPacketFrustum[frame],
    max_dist: Float32,
) -> SIMD[.bool, bounds_width]:
    return _intersect_coherent_packet_frustum_runtime[frame, bounds_width](
        bounds_min,
        bounds_max,
        frustum,
        max_dist,
        positive_x,
        positive_y,
        positive_z,
    )


def trace_packet_stack_bounds_bvh[
    frame: Frame,
    bounds_width: SIMDLength,
    length: SIMDLength,
    LeafFn: def(
        SIMD[.bool, length],
        UInt32,
        mut Hit[frame, length],
    ),
    HybridFn: def(
        SIMD[.bool, length],
        UInt32,
        mut Hit[frame, length],
    ),
    PrefetchFn: def(UInt32),
    hybrid_threshold: Int = 0,
    hybrid_min_stack_tasks: Int = 4,
    root_scalar_max_tasks: Int = 0,
    common_octant_fma: Bool = False,
    positive_x: Bool = True,
    positive_y: Bool = True,
    positive_z: Bool = True,
    hybrid_internals: Bool = True,
    hybrid_leaves: Bool = False,
    coherent_frustum: Bool = False,
    prefetch_tasks: Bool = False,
    packed_meta: Bool = False,
    any_hit: Bool = False,
    ordered_tasks: Bool = True,
](
    nodes: ImmSpan[WideBvhNode[frame, bounds_width], _],
    rays: Ray[.float32, frame, length],
    reciprocal_direction: Vec3[.float32, frame, length],
    valid: SIMD[.bool, length],
    mut hit: Hit[frame, length],
    ref leaf_fn: LeafFn,
    ref hybrid_fn: HybridFn,
    ref prefetch_fn: PrefetchFn,
):
    """Keep the fixed-octant API while sharing the traversal implementation."""
    _trace_packet_stack_bounds_bvh_runtime[
        frame=frame,
        bounds_width=bounds_width,
        length=length,
        hybrid_threshold=hybrid_threshold,
        hybrid_min_stack_tasks=hybrid_min_stack_tasks,
        root_scalar_max_tasks=root_scalar_max_tasks,
        common_octant_fma=common_octant_fma,
        hybrid_internals=hybrid_internals,
        hybrid_leaves=hybrid_leaves,
        coherent_frustum=coherent_frustum,
        prefetch_tasks=prefetch_tasks,
        packed_meta=packed_meta,
        any_hit=any_hit,
        ordered_tasks=ordered_tasks,
    ](
        nodes,
        rays,
        reciprocal_direction,
        valid,
        hit,
        leaf_fn,
        hybrid_fn,
        prefetch_fn,
        positive_x,
        positive_y,
        positive_z,
    )


def _trace_packet_stack_bounds_bvh_runtime[
    frame: Frame,
    bounds_width: SIMDLength,
    length: SIMDLength,
    LeafFn: def(
        SIMD[.bool, length],
        UInt32,
        mut Hit[frame, length],
    ),
    HybridFn: def(
        SIMD[.bool, length],
        UInt32,
        mut Hit[frame, length],
    ),
    PrefetchFn: def(UInt32),
    hybrid_threshold: Int = 0,
    hybrid_min_stack_tasks: Int = 4,
    root_scalar_max_tasks: Int = 0,
    common_octant_fma: Bool = False,
    hybrid_internals: Bool = True,
    hybrid_leaves: Bool = False,
    coherent_frustum: Bool = False,
    prefetch_tasks: Bool = False,
    packed_meta: Bool = False,
    any_hit: Bool = False,
    ordered_tasks: Bool = True,
](
    nodes: ImmSpan[WideBvhNode[frame, bounds_width], _],
    rays: Ray[.float32, frame, length],
    reciprocal_direction: Vec3[.float32, frame, length],
    valid: SIMD[.bool, length],
    mut hit: Hit[frame, length],
    ref leaf_fn: LeafFn,
    ref hybrid_fn: HybridFn,
    ref prefetch_fn: PrefetchFn,
    positive_x: Bool,
    positive_y: Bool,
    positive_z: Bool,
):
    """Traverse one wide hierarchy with a shared stack and per-task ray mask.

    ``ordered_tasks=False`` is for callers that defer all hit work until this
    traversal returns. Such callers cannot tighten ``hit.t`` while walking the
    hierarchy, so near-order sorting and priority pruning are pure overhead.
    """
    if len(nodes) == 0:
        return

    if not valid.reduce_or():
        return

    var origin_rcp_direction = Vec3[.float32, frame, length](0.0)
    comptime if common_octant_fma:
        origin_rcp_direction = Vec3[.float32, frame, length](
            rays.o.x * reciprocal_direction.x,
            rays.o.y * reciprocal_direction.y,
            rays.o.z * reciprocal_direction.z,
        )
    var frustum = CoherentPacketFrustum[frame](
        Vec3[.float32, frame](0.0),
        Vec3[.float32, frame](0.0),
        Vec3[.float32, frame](0.0),
        Vec3[.float32, frame](0.0),
    )
    var frustum_max_dist = Float32(f32_max)
    comptime if coherent_frustum:
        comptime assert common_octant_fma
        frustum = _coherent_packet_frustum_runtime[frame, length](
            rays,
            valid,
            reciprocal_direction,
            positive_x,
            positive_y,
            positive_z,
        )
        frustum_max_dist = valid.select(
            rays.t_max, SIMD[.float32, length](f32_min)
        ).reduce_max()
    var stack_refs = Array[UInt32, CPU_PACKET_STACK_SIZE](uninitialized=True)
    var stack_masks = Array[SIMD[.bool, length], CPU_PACKET_STACK_SIZE](
        uninitialized=True
    )
    var stack_priorities = Array[Float32, CPU_PACKET_STACK_SIZE](
        uninitialized=True
    )
    var stack_ptr = 1
    stack_refs.unsafe_get(0) = UInt32(0)
    stack_masks.unsafe_get(0) = valid
    stack_priorities.unsafe_get(0) = 0.0

    def push_task(
        child_ref: UInt32,
        child_mask: SIMD[.bool, length],
        child_near: SIMD[.float32, length],
    ) {
        imm,
        mut stack_ptr,
        mut stack_refs,
        mut stack_masks,
        mut stack_priorities,
    }:
        debug_assert["safe", _use_compiler_assume=True](
            stack_ptr < CPU_PACKET_STACK_SIZE,
            "CPU packet BVH traversal stack overflow",
        )
        comptime if prefetch_tasks:
            prefetch_fn(child_ref)
        comptime if ordered_tasks:
            var priority = child_mask.select(child_near, f32_max).reduce_min()
            var insert_idx = stack_ptr
            while insert_idx > 0:
                var previous_idx = insert_idx - 1
                if stack_priorities.unsafe_get(previous_idx) >= priority:
                    break
                stack_refs.unsafe_get(insert_idx) = stack_refs.unsafe_get(
                    previous_idx
                )
                stack_masks.unsafe_get(insert_idx) = stack_masks.unsafe_get(
                    previous_idx
                )
                stack_priorities.unsafe_get(
                    insert_idx
                ) = stack_priorities.unsafe_get(previous_idx)
                insert_idx = previous_idx
            stack_refs.unsafe_get(insert_idx) = child_ref
            stack_masks.unsafe_get(insert_idx) = child_mask
            stack_priorities.unsafe_get(insert_idx) = priority
        else:
            stack_refs.unsafe_get(stack_ptr) = child_ref
            stack_masks.unsafe_get(stack_ptr) = child_mask
        stack_ptr += 1

    while stack_ptr > 0:
        stack_ptr -= 1
        var child_ref = stack_refs.unsafe_get(stack_ptr)
        var active = stack_masks.unsafe_get(stack_ptr)
        comptime if ordered_tasks:
            active &= SIMD[.float32, length](
                stack_priorities.unsafe_get(stack_ptr)
            ).le(hit.t)
        comptime if any_hit:
            active &= hit.t.ne(0.0)
        if not active.reduce_or():
            continue

        comptime if hybrid_threshold > 0:
            if (
                (hybrid_leaves and is_leaf_ref(child_ref))
                or (hybrid_internals and not is_leaf_ref(child_ref))
            ) and stack_ptr >= hybrid_min_stack_tasks:
                var active_count = active.reduce_bit_count()
                if active_count <= hybrid_threshold:
                    hybrid_fn(active, child_ref, hit)
                    continue

        if is_leaf_ref(child_ref):
            leaf_fn(active, decode_ref_index(child_ref), hit)
            comptime if any_hit:
                if not (valid & hit.t.ne(0.0)).reduce_or():
                    return
            comptime if coherent_frustum:
                frustum_max_dist = valid.select(
                    hit.t, SIMD[.float32, length](f32_min)
                ).reduce_max()
            continue

        ref node = nodes.unsafe_get(Int(child_ref))
        comptime if coherent_frustum:
            comptime assert common_octant_fma
            var frustum_mask = _intersect_coherent_packet_frustum_runtime[
                frame,
                bounds_width,
            ](
                node.aabb._min,
                node.aabb._max,
                frustum,
                frustum_max_dist,
                positive_x,
                positive_y,
                positive_z,
            )
            var child_bits = UInt32(pack_bits(frustum_mask))
            while child_bits != 0:
                var child_lane = Int(count_trailing_zeros(child_bits))
                child_bits &= child_bits - 1
                var data = node.data[child_lane]
                if data == EMPTY_LANE:
                    continue
                var next_ref = _cpu_traversal_ref[packed_meta](data)
                var bounds_hit = _intersect_packet_child_fma_runtime[
                    frame, length
                ](
                    Point3[.float32, frame](
                        node.aabb._min.x[child_lane],
                        node.aabb._min.y[child_lane],
                        node.aabb._min.z[child_lane],
                    ),
                    Point3[.float32, frame](
                        node.aabb._max.x[child_lane],
                        node.aabb._max.y[child_lane],
                        node.aabb._max.z[child_lane],
                    ),
                    reciprocal_direction,
                    origin_rcp_direction,
                    hit.t,
                    positive_x,
                    positive_y,
                    positive_z,
                )
                var bounds_t = bounds_hit.t
                var next_mask = active & bounds_hit.mask
                if next_mask.reduce_or():
                    push_task(next_ref, next_mask, bounds_t)
        else:
            # Iterate occupied children in lane order. Unrolling this body
            # duplicates traversal and stack insertion for every node lane in
            # every packet specialization, including unused child slots.
            var min_x = Pointer(to=node.aabb._min.x).unsafe_bitcast[Float32]()
            var min_y = Pointer(to=node.aabb._min.y).unsafe_bitcast[Float32]()
            var min_z = Pointer(to=node.aabb._min.z).unsafe_bitcast[Float32]()
            var max_x = Pointer(to=node.aabb._max.x).unsafe_bitcast[Float32]()
            var max_y = Pointer(to=node.aabb._max.y).unsafe_bitcast[Float32]()
            var max_z = Pointer(to=node.aabb._max.z).unsafe_bitcast[Float32]()
            var refs = Pointer(to=node.data).unsafe_bitcast[UInt32]()
            comptime mask_width = min(Int(bounds_width), 64)
            comptime for group in range(Int(bounds_width) // mask_width):
                var child_bits = pack_bits(
                    node.data.slice[mask_width, offset=group * mask_width]().ne(
                        EMPTY_LANE
                    )
                )
                while child_bits != 0:
                    var child_lane = group * mask_width + Int(
                        count_trailing_zeros(child_bits)
                    )
                    child_bits &= child_bits - 1
                    var data = refs[unsafe_offset=child_lane]
                    var next_ref = _cpu_traversal_ref[packed_meta](data)
                    var bounds_mask: SIMD[.bool, length]
                    var bounds_t: SIMD[.float32, length]
                    comptime if common_octant_fma:
                        var bounds_hit = _intersect_packet_child_fma_runtime[
                            frame, length
                        ](
                            Point3[.float32, frame](
                                min_x[unsafe_offset=child_lane],
                                min_y[unsafe_offset=child_lane],
                                min_z[unsafe_offset=child_lane],
                            ),
                            Point3[.float32, frame](
                                max_x[unsafe_offset=child_lane],
                                max_y[unsafe_offset=child_lane],
                                max_z[unsafe_offset=child_lane],
                            ),
                            reciprocal_direction,
                            origin_rcp_direction,
                            hit.t,
                            positive_x,
                            positive_y,
                            positive_z,
                        )
                        bounds_t = bounds_hit.t
                        bounds_mask = bounds_hit.mask
                    else:
                        var bmin = Point3[.float32, frame, length](
                            min_x[unsafe_offset=child_lane],
                            min_y[unsafe_offset=child_lane],
                            min_z[unsafe_offset=child_lane],
                        )
                        var bmax = Point3[.float32, frame, length](
                            max_x[unsafe_offset=child_lane],
                            max_y[unsafe_offset=child_lane],
                            max_z[unsafe_offset=child_lane],
                        )
                        var bounds_hit = intersect_ray_aabb_rcp(
                            rays.o, reciprocal_direction, bmin, bmax, hit.t
                        )
                        bounds_mask = bounds_hit.mask
                        bounds_t = bounds_hit.t
                    var next_mask = active & bounds_mask
                    if next_mask.reduce_or():
                        push_task(next_ref, next_mask, bounds_t)

        comptime if root_scalar_max_tasks > 0:
            if (
                child_ref == 0
                and stack_ptr > 0
                and stack_ptr <= root_scalar_max_tasks
            ):
                hybrid_fn(valid, UInt32(0), hit)
                stack_ptr = 0
