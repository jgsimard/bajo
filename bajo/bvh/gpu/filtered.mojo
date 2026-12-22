"""Filtered triangle traversal over existing wide and compressed GPU storage."""

from layout import Coord, TileTensor
from bajo.bvh.constants import (
    EMPTY_LANE,
    TRI_LEAF_PACKED_STRIDE,
    TRIANGLE_LEAF_LAYOUT,
    TraceMode,
)
from bajo.bvh.filter import TriangleHitFilter
from bajo.bvh.types import Hit
from bajo.bvh.gpu.blas_storage import GpuBvhLayout
from bajo.bvh.gpu.trace import trace_bounds_bvh_state
from bajo.bvh.gpu.triangle_trace import trace_cwbvh8_triangles_filtered
from bajo.core import (
    Frame,
    GeoKind,
    Point3f32,
    Rayf32,
    Vec3f32,
    cross,
    normalize,
)
from bajo.core.intersect import intersect_ray_tri_edges_scaled


@fieldwise_init
struct _FilteredTriangleLeaf[Filter: TriangleHitFilter, origin: ImmOrigin](
    Copyable
):
    var leaves: ImmPointer[Float32, Self.origin]
    var filter: Self.Filter


def _filtered_triangle_leaf[
    frame: Frame,
    width: SIMDLength,
    mode: TraceMode,
    Filter: TriangleHitFilter,
    origin: ImmOrigin,
](
    state: _FilteredTriangleLeaf[Filter, origin],
    block: UInt32,
    count: UInt32,
    ray: Rayf32[frame],
    mut hit: Hit[frame],
) -> Bool:
    var found = False
    var fields = TileTensor(
        ptr=state.leaves.unsafe_offset(
            Int(block) * TRI_LEAF_PACKED_STRIDE * width
        ),
        layout=TRIANGLE_LEAF_LAYOUT[width],
    )
    var words = fields.bitcast[.uint32]()
    for lane in range(Int(width)):
        var primitive = words.load[invariant=False](Coord(3, lane))
        if primitive == EMPTY_LANE:
            continue
        var v0 = Point3f32[frame](
            fields.load[invariant=False](Coord(0, lane)),
            fields.load[invariant=False](Coord(1, lane)),
            fields.load[invariant=False](Coord(2, lane)),
        )
        var e1 = Vec3f32[frame](
            fields.load[invariant=False](Coord(4, lane)),
            fields.load[invariant=False](Coord(5, lane)),
            fields.load[invariant=False](Coord(6, lane)),
        )
        var e2 = Vec3f32[frame](
            fields.load[invariant=False](Coord(8, lane)),
            fields.load[invariant=False](Coord(9, lane)),
            fields.load[invariant=False](Coord(10, lane)),
        )
        var candidate = intersect_ray_tri_edges_scaled(
            ray.o, ray.d, v0, e1, e2, hit.t, ray.t_min
        )
        if not candidate.mask:
            continue
        var inv_det = 1.0 / candidate.abs_det
        var u = candidate.u_scaled * inv_det
        var v = candidate.v_scaled * inv_det
        if not state.filter.accept(primitive, u, v):
            continue
        comptime if mode == .any_hit:
            hit = Hit[frame].shadow_hit()
            return True
        hit.t = candidate.t_scaled * inv_det
        hit.u = u
        hit.v = v
        hit.prim = primitive
        hit.inst = EMPTY_LANE
        hit.normal = normalize(cross(e1, e2)).unsafe_convert[
            new_kind=GeoKind.normal
        ]()
        found = True
    return found


def trace_gpu_blas_filtered[
    frame: Frame,
    node_width: SIMDLength,
    leaf_width: SIMDLength,
    mode: TraceMode,
    layout: GpuBvhLayout,
    Filter: TriangleHitFilter,
](
    nodes: ImmPointer[Float32, _],
    leaves: ImmPointer[Float32, _],
    root: UInt32,
    ray: Rayf32[frame],
    ref filter: Filter,
) -> Hit[frame]:
    comptime if layout == .cwbvh8:
        return trace_cwbvh8_triangles_filtered[frame, mode](
            nodes, leaves, root, ray, filter
        )
    else:
        var state = _FilteredTriangleLeaf(leaves, filter.copy())
        return trace_bounds_bvh_state[
            frame,
            node_width,
            mode,
            type_of(state),
            _filtered_triangle_leaf[
                frame, leaf_width, mode, Filter, leaves.origin
            ],
            node_width == 2,
        ](nodes, state, root, ray)
