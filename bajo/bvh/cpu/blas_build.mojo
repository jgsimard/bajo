"""CPU BLAS construction and packed-storage assembly."""

from max.algorithm import parallelize
from std.memory import bitcast
from std.sys.info import size_of, align_of

from bajo.bvh.constants import (
    EMPTY_LANE,
    SPHERE_LEAF_PACKED_STRIDE,
    CPU_TRI_LEAF_PACKED_STRIDE,
    WideNode,
)
from bajo.bvh.cpu.bounds_bvh import WideBvhNode
from bajo.bvh.cpu.sphere_bvh import _SphereBuild
from bajo.bvh.cpu.blas_storage import CpuBlasSet
from bajo.bvh.cpu.blas_assembly import (
    _assemble_exact_blases,
    _BlasBuildLayout,
    _store_empty_blas_desc,
    _finish_blas_workspace,
)
from bajo.bvh.cpu.build_method import CpuBvhBuildMethod
from bajo.bvh.cpu.triangle_bvh import (
    PARALLEL_TRIANGLE_BUILD_MIN_ITEMS,
    _TriangleBuild,
)
from bajo.bvh.cpu.parallel import _worker_count
from bajo.bvh.tagged_ref import (
    decode_ref_index,
    is_leaf_ref,
    _BVH_LEAF_FLAG,
    _BVH_INDEX_MASK,
)
from bajo.bvh.types import BlasDesc, BlasDescLayout, SphereLeafBlock
from bajo.core.geometry import Sphere
from bajo.bvh.wide_meta import _pack_wide_meta_lanes, wide_node_tile
from bajo.core import Frame, Point3f32

comptime CPU_BLAS_OUTER_PARALLEL_MIN_PRIMITIVES = 4096
comptime EXACT_MULTI_BLAS_MIN_PRIMITIVES = 4096


@inline(.always)
def _store_wide_blas_node[
    frame: Frame, width: SIMDLength
](
    node: WideBvhNode[frame, width],
    leaf_counts: SIMD[.uint32, width],
    nodes: MutPointer[Float32, _],
    node_idx: UInt32,
    node_f32_base: Int,
):
    """Serialize one wide node using primitive-specific leaf counts."""
    var fields = wide_node_tile[width](
        nodes.unsafe_offset(node_f32_base), node_idx
    )
    fields.store[width=width]((WideNode.MIN_X, 0), node.aabb._min.x)
    fields.store[width=width]((WideNode.MIN_Y, 0), node.aabb._min.y)
    fields.store[width=width]((WideNode.MIN_Z, 0), node.aabb._min.z)
    fields.store[width=width]((WideNode.MAX_X, 0), node.aabb._max.x)
    fields.store[width=width]((WideNode.MAX_Y, 0), node.aabb._max.y)
    fields.store[width=width]((WideNode.MAX_Z, 0), node.aabb._max.z)
    var leaf = (node.data & _BVH_LEAF_FLAG).ne(0)
    var data = leaf.select(node.data & _BVH_INDEX_MASK, node.data)
    var counts = node.data.eq(EMPTY_LANE).select(
        SIMD[.uint32, width](EMPTY_LANE), leaf.select(leaf_counts, 0)
    )
    var packed_meta = _pack_wide_meta_lanes(data, counts)
    fields.store[width=width](
        (WideNode.META, 0), bitcast[.float32](packed_meta)
    )


def _pack_built_triangle_blas[
    frame: Frame,
    node_width: SIMDLength,
    leaf_width: SIMDLength,
    hploc_microleaf_size: Int,
    use_dp_collapse: Bool,
    copy_leaves: Bool = True,
](
    bvh: _TriangleBuild[
        frame,
        node_width,
        leaf_width,
        hploc_microleaf_size,
        use_dp_collapse,
    ],
    descs: MutPointer[UInt32, _],
    nodes: MutPointer[Float32, _],
    leaves: MutSpan[Float32, _],
    blas_idx: Int,
    node_f32_base: Int,
    leaf_f32_base: Int,
):
    def pack_node(node_idx: Int) {imm}:
        ref node = bvh.tree.nodes[node_idx]
        var leaf_counts = SIMD[.uint32, node_width](0)
        var leaf = node.data.ne(EMPTY_LANE) & (node.data & _BVH_LEAF_FLAG).ne(0)
        if leaf.reduce_or():
            var ids = leaf.select(node.data & _BVH_INDEX_MASK, 0).cast[.int64]()
            leaf_counts = bvh.packed_leaf_counts.unsafe_ptr().unsafe_gather(
                ids, leaf, leaf_counts
            )
        _store_wide_blas_node(
            node, leaf_counts, nodes, UInt32(node_idx), node_f32_base
        )

    def pack_leaf(block_idx: Int) {imm}:
        var block_stride = leaf_width * CPU_TRI_LEAF_PACKED_STRIDE
        var source_base = block_idx * block_stride
        var destination_base = leaf_f32_base + source_base
        leaves[destination_base : destination_base + block_stride].copy_from(
            bvh.packed_leaf_blocks[source_base : source_base + block_stride]
        )

    var node_count = len(bvh.tree.nodes)
    var leaf_count = bvh.leaf_block_count()
    comptime if not copy_leaves:
        leaf_count = 0
    var pack_count = node_count + leaf_count
    if bvh.tri_count >= PARALLEL_TRIANGLE_BUILD_MIN_ITEMS:

        def pack_item(item_idx: Int) {imm}:
            if item_idx < node_count:
                pack_node(item_idx)
            else:
                pack_leaf(item_idx - node_count)

        parallelize(pack_item, pack_count, _worker_count(pack_count))
    else:
        for node_idx in range(node_count):
            pack_node(node_idx)
        for block_idx in range(leaf_count):
            pack_leaf(block_idx)

    BlasDesc(
        UInt32(node_f32_base),
        UInt32(leaf_f32_base),
        UInt32(0),
        UInt32(len(bvh.tree.nodes)),
        UInt32(bvh.leaf_block_count()),
        UInt32(bvh.tri_count),
    ).store(descs, blas_idx)


def _pack_triangle_blas[
    frame: Frame,
    node_width: SIMDLength,
    leaf_width: SIMDLength,
    method: CpuBvhBuildMethod,
    hploc_microleaf_size: Int,
    use_dp_collapse: Bool,
](
    vertices: ImmSpan[Point3f32[frame], _],
    descs: MutPointer[UInt32, _],
    nodes: MutPointer[Float32, _],
    leaves: MutSpan[Float32, _],
    blas_idx: Int,
    node_f32_base: Int,
    leaf_f32_base: Int,
):
    var bvh = _TriangleBuild[
        frame,
        node_width,
        leaf_width,
        hploc_microleaf_size,
        use_dp_collapse,
    ].__init__[method](vertices)
    _pack_built_triangle_blas[
        frame,
        node_width,
        leaf_width,
        hploc_microleaf_size,
        use_dp_collapse,
    ](
        bvh,
        descs,
        nodes,
        leaves,
        blas_idx,
        node_f32_base,
        leaf_f32_base,
    )


def _build_single_triangle_blas[
    node_width: SIMDLength,
    leaf_width: SIMDLength,
    method: CpuBvhBuildMethod,
    frame: Frame,
    hploc_microleaf_size: Int,
    use_dp_collapse: Bool,
](
    vertices: ImmSpan[Point3f32[frame], _],
) -> CpuBlasSet[
    .TRIANGLE, node_width, leaf_width
]:
    """Build one BLAS into exact private packed storage."""
    var descs = List[UInt32](length=BlasDescLayout.STRIDE, fill=0)
    if len(vertices) == 0:
        _store_empty_blas_desc(descs.unsafe_ptr(), 0, 0, 0)
        return CpuBlasSet[.TRIANGLE, node_width, leaf_width](
            descs^, List[Float32](), List[Float32](), 1
        )

    var bvh = _TriangleBuild[
        frame,
        node_width,
        leaf_width,
        hploc_microleaf_size,
        use_dp_collapse,
    ].__init__[method](vertices)
    var exact_node_count = (
        len(bvh.tree.nodes) * node_width * WideNode.CHILD_STRIDE
    )
    var nodes = List[Float32](unsafe_uninit_length=exact_node_count)
    var unused_leaf = List[Float32]()
    _pack_built_triangle_blas[
        frame,
        node_width,
        leaf_width,
        hploc_microleaf_size,
        use_dp_collapse,
        copy_leaves=False,
    ](
        bvh,
        descs.unsafe_ptr(),
        nodes.unsafe_ptr(),
        unused_leaf,
        0,
        0,
        0,
    )
    var leaves = bvh.take_packed_leaf_blocks()
    return CpuBlasSet[.TRIANGLE, node_width, leaf_width](
        descs^, nodes^, leaves^, 1
    )


def _build_exact_triangle_blas_batch[
    node_width: SIMDLength,
    leaf_width: SIMDLength,
    method: CpuBvhBuildMethod,
    frame: Frame,
    hploc_microleaf_size: Int,
    use_dp_collapse: Bool,
](
    vertex_sets: ImmSpan[List[Point3f32[frame]], _],
) -> CpuBlasSet[
    .TRIANGLE, node_width, leaf_width
]:
    """Build private exact BLASes, prefix their sizes, then concatenate once."""
    comptime Blas = CpuBlasSet[.TRIANGLE, node_width, leaf_width]
    var built = List[Blas](
        length=len(vertex_sets),
        fill_with=lambda (i: Int) -> Blas: Blas(
            List[UInt32](), List[Float32](), List[Float32](), 1
        ),
    )
    var total_triangle_count = 0
    var allow_across_blas_parallelism = len(vertex_sets) > 1
    for vertices in vertex_sets:
        var tri_count = len(vertices) / 3
        total_triangle_count += tri_count
        if tri_count >= PARALLEL_TRIANGLE_BUILD_MIN_ITEMS:
            allow_across_blas_parallelism = False
    allow_across_blas_parallelism &= (
        total_triangle_count >= CPU_BLAS_OUTER_PARALLEL_MIN_PRIMITIVES
    )

    def build_one(blas_idx: Int) {imm, mut built}:
        built[blas_idx] = _build_single_triangle_blas[
            node_width,
            leaf_width,
            method,
            frame,
            hploc_microleaf_size,
            use_dp_collapse,
        ](vertex_sets[blas_idx])

    if allow_across_blas_parallelism:
        parallelize(build_one, len(vertex_sets))
    else:
        # Large BLASes already use internal parallelism. Build those first,
        # then distribute the remaining disjoint small builds across workers.
        var small_blases = List[Int](capacity=len(vertex_sets))
        for blas_idx in range(len(vertex_sets)):
            if (
                len(vertex_sets[blas_idx]) // 3
                >= PARALLEL_TRIANGLE_BUILD_MIN_ITEMS
            ):
                build_one(blas_idx)
            else:
                small_blases.append(blas_idx)

        def build_small(task_idx: Int) {imm, mut build_one}:
            build_one(small_blases[task_idx])

        if len(small_blases) > 1:
            parallelize(build_small, len(small_blases))
        elif len(small_blases) == 1:
            build_one(small_blases[0])

    return _assemble_exact_blases[.TRIANGLE, node_width, leaf_width](built)


def build_cpu_triangle_blas_set[
    node_width: SIMDLength,
    leaf_width: SIMDLength = node_width,
    method: CpuBvhBuildMethod = .SAH,
    frame: Frame = .LOCAL,
    hploc_microleaf_size: Int = 0,
    use_dp_collapse: Bool = method != .LBVH,
](
    vertices: ImmSpan[Point3f32[frame], _],
) -> CpuBlasSet[
    .TRIANGLE, node_width, leaf_width
]:
    """Build one borrowed triangle mesh without an owning batch wrapper."""
    var local_vertices = ImmSpan(
        unsafe_ptr=vertices.unsafe_ptr().unsafe_bitcast[Point3f32[.LOCAL]](),
        length=len(vertices),
    )
    return _build_single_triangle_blas[
        node_width,
        leaf_width,
        method,
        Frame.LOCAL,
        hploc_microleaf_size,
        use_dp_collapse,
    ](local_vertices)


def build_cpu_triangle_blas_set[
    node_width: SIMDLength,
    leaf_width: SIMDLength = node_width,
    method: CpuBvhBuildMethod = .SAH,
    frame: Frame = .LOCAL,
    hploc_microleaf_size: Int = 0,
    use_dp_collapse: Bool = method != .LBVH,
](
    vertex_sets: ImmSpan[List[Point3f32[frame]], _],
) -> CpuBlasSet[
    .TRIANGLE, node_width, leaf_width
]:
    # Lists are only borrowed here: their headers and trivial geometry values
    # have the same layout for every frame label. No owner is copied or moved.
    comptime assert size_of[Point3f32[frame]]() == size_of[Point3f32[.LOCAL]]()
    comptime assert (
        align_of[Point3f32[frame]]() == align_of[Point3f32[.LOCAL]]()
    )
    comptime assert (
        size_of[List[Point3f32[frame]]]() == size_of[List[Point3f32[.LOCAL]]]()
    )
    comptime assert (
        align_of[List[Point3f32[frame]]]()
        == align_of[List[Point3f32[.LOCAL]]]()
    )
    var local_sets = ImmSpan(
        unsafe_ptr=vertex_sets.unsafe_ptr().unsafe_bitcast[
            List[Point3f32[.LOCAL]]
        ](),
        length=len(vertex_sets),
    )
    return _build_triangle_blas_set_local[
        node_width, leaf_width, method, hploc_microleaf_size, use_dp_collapse
    ](local_sets)


def _build_triangle_blas_set_local[
    node_width: SIMDLength,
    leaf_width: SIMDLength = node_width,
    method: CpuBvhBuildMethod = .SAH,
    hploc_microleaf_size: Int = 0,
    use_dp_collapse: Bool = method != .LBVH,
](
    vertex_sets: ImmSpan[List[Point3f32[.LOCAL]], _],
) -> CpuBlasSet[
    .TRIANGLE, node_width, leaf_width
]:
    comptime frame = Frame.LOCAL
    debug_assert["safe", _use_compiler_assume=True](
        len(vertex_sets) > 0, "CPU BLAS batch must be nonempty"
    )

    # A single BLAS needs no preassigned inter-BLAS offsets. Build its topology
    # first, then allocate exact uninitialized packed buffers and write once.
    if len(vertex_sets) == 1:
        return _build_single_triangle_blas[
            node_width,
            leaf_width,
            method,
            frame,
            hploc_microleaf_size,
            use_dp_collapse,
        ](vertex_sets[0])

    var exact_candidate_count = 0
    for vertices in vertex_sets:
        exact_candidate_count += len(vertices) / 3
    if exact_candidate_count >= EXACT_MULTI_BLAS_MIN_PRIMITIVES:
        return _build_exact_triangle_blas_batch[
            node_width,
            leaf_width,
            method,
            frame,
            hploc_microleaf_size,
            use_dp_collapse,
        ](vertex_sets)

    var layout = _BlasBuildLayout[
        node_width * WideNode.CHILD_STRIDE,
        leaf_width * CPU_TRI_LEAF_PACKED_STRIDE,
    ].__init__[Point3f32[frame], 3](vertex_sets)
    var descs = List[UInt32](
        length=len(vertex_sets) * BlasDescLayout.STRIDE, fill=0
    )
    var nodes = List[Float32](unsafe_uninit_length=layout.node_f32_count)
    var leaves = List[Float32](unsafe_uninit_length=layout.leaf_f32_count)
    var descs_ptr = descs.unsafe_ptr()
    var nodes_ptr = nodes.unsafe_ptr()
    var leaves_span = Span(leaves)

    def build_one(blas_idx: Int) {imm}:
        if len(vertex_sets[blas_idx]) == 0:
            _store_empty_blas_desc(
                descs_ptr,
                blas_idx,
                layout.node_bases[blas_idx],
                layout.leaf_bases[blas_idx],
            )
            return
        _pack_triangle_blas[
            frame,
            node_width,
            leaf_width,
            method,
            hploc_microleaf_size,
            use_dp_collapse,
        ](
            vertex_sets[blas_idx],
            descs_ptr,
            nodes_ptr,
            leaves_span,
            blas_idx,
            layout.node_bases[blas_idx],
            layout.leaf_bases[blas_idx],
        )

    # Larger batches have already dispatched to the exact parallel builder.
    for blas_idx in range(len(vertex_sets)):
        build_one(blas_idx)

    return _finish_blas_workspace[
        .TRIANGLE,
        node_width,
        leaf_width,
        node_width * WideNode.CHILD_STRIDE,
        leaf_width * CPU_TRI_LEAF_PACKED_STRIDE,
    ](descs^, nodes, leaves)


def _sphere_leaf_count[
    frame: Frame,
    width: SIMDLength,
](block: SphereLeafBlock[frame, width]) -> UInt32:
    return block.prim_indices.ne(EMPTY_LANE).cast[.uint32]().reduce_add()


def _pack_built_sphere_blas[
    frame: Frame,
    width: SIMDLength,
](
    bvh: _SphereBuild[frame, width],
    descs: MutPointer[UInt32, _],
    nodes: MutPointer[Float32, _],
    leaves: MutPointer[Float32, _],
    blas_idx: Int,
    node_f32_base: Int,
    leaf_f32_base: Int,
):
    for node_idx in range(len(bvh.tree.nodes)):
        ref node = bvh.tree.nodes[node_idx]
        var leaf_counts = SIMD[.uint32, width](0)
        comptime for lane in range(width):
            var data = node.data[lane]
            if data != EMPTY_LANE and is_leaf_ref(data):
                leaf_counts[lane] = _sphere_leaf_count[frame, width](
                    bvh.leaf_blocks[Int(decode_ref_index(data))]
                )
        _store_wide_blas_node(
            node, leaf_counts, nodes, UInt32(node_idx), node_f32_base
        )

    for block_idx in range(len(bvh.leaf_blocks)):
        bvh.leaf_blocks[block_idx].store(
            leaves.unsafe_offset(leaf_f32_base), UInt32(block_idx)
        )

    BlasDesc(
        UInt32(node_f32_base),
        UInt32(leaf_f32_base),
        UInt32(0),
        UInt32(len(bvh.tree.nodes)),
        UInt32(len(bvh.leaf_blocks)),
        UInt32(bvh.sphere_count),
    ).store(descs, blas_idx)


def _pack_sphere_blas[
    frame: Frame,
    width: SIMDLength,
    method: CpuBvhBuildMethod,
](
    spheres: ImmSpan[Sphere[frame], _],
    descs: MutPointer[UInt32, _],
    nodes: MutPointer[Float32, _],
    leaves: MutPointer[Float32, _],
    blas_idx: Int,
    node_f32_base: Int,
    leaf_f32_base: Int,
):
    var bvh = _SphereBuild[frame, width].__init__[method](spheres)
    _pack_built_sphere_blas[frame, width](
        bvh,
        descs,
        nodes,
        leaves,
        blas_idx,
        node_f32_base,
        leaf_f32_base,
    )


def _build_single_sphere_blas[
    width: SIMDLength,
    method: CpuBvhBuildMethod,
    frame: Frame,
](spheres: ImmSpan[Sphere[frame], _]) -> CpuBlasSet[.SPHERE, width]:
    """Build one sphere BLAS into exact private packed storage."""
    var descs = List[UInt32](length=BlasDescLayout.STRIDE, fill=0)
    if len(spheres) == 0:
        _store_empty_blas_desc(descs.unsafe_ptr(), 0, 0, 0)
        return CpuBlasSet[.SPHERE, width](
            descs^, List[Float32](), List[Float32](), 1
        )

    var bvh = _SphereBuild[frame, width].__init__[method](spheres)
    var exact_node_count = len(bvh.tree.nodes) * width * WideNode.CHILD_STRIDE
    var exact_leaf_count = (
        len(bvh.leaf_blocks) * width * SPHERE_LEAF_PACKED_STRIDE
    )
    var nodes = List[Float32](unsafe_uninit_length=exact_node_count)
    var leaves = List[Float32](unsafe_uninit_length=exact_leaf_count)
    _pack_built_sphere_blas[frame, width](
        bvh,
        descs.unsafe_ptr(),
        nodes.unsafe_ptr(),
        leaves.unsafe_ptr(),
        0,
        0,
        0,
    )
    return CpuBlasSet[.SPHERE, width](descs^, nodes^, leaves^, 1)


def _build_exact_sphere_blas_batch[
    width: SIMDLength,
    method: CpuBvhBuildMethod,
    frame: Frame,
](sphere_sets: ImmSpan[List[Sphere[frame]], _]) -> CpuBlasSet[.SPHERE, width]:
    comptime Blas = CpuBlasSet[.SPHERE, width]
    var built = List[Blas](
        length=len(sphere_sets),
        fill_with=lambda (i: Int) -> Blas: Blas(
            List[UInt32](), List[Float32](), List[Float32](), 1
        ),
    )

    def build_one(blas_idx: Int) {imm, mut built}:
        built[blas_idx] = _build_single_sphere_blas[width, method, frame](
            sphere_sets[blas_idx]
        )

    parallelize(build_one, len(sphere_sets))

    return _assemble_exact_blases[.SPHERE, width, width](built)


def build_cpu_sphere_blas_set[
    width: SIMDLength,
    method: CpuBvhBuildMethod = .SAH,
    frame: Frame = .LOCAL,
](sphere_sets: ImmSpan[List[Sphere[frame]], _],) -> CpuBlasSet[.SPHERE, width]:
    # Lists are only borrowed here: their headers and trivial geometry values
    # have the same layout for every frame label. No owner is copied or moved.
    comptime assert size_of[Sphere[frame]]() == size_of[Sphere[.LOCAL]]()
    comptime assert align_of[Sphere[frame]]() == align_of[Sphere[.LOCAL]]()
    comptime assert (
        size_of[List[Sphere[frame]]]() == size_of[List[Sphere[.LOCAL]]]()
    )
    comptime assert (
        align_of[List[Sphere[frame]]]() == align_of[List[Sphere[.LOCAL]]]()
    )
    var local_sets = ImmSpan(
        unsafe_ptr=sphere_sets.unsafe_ptr().unsafe_bitcast[
            List[Sphere[.LOCAL]]
        ](),
        length=len(sphere_sets),
    )
    return _build_sphere_blas_set_local[width, method](local_sets)


def _build_sphere_blas_set_local[
    width: SIMDLength,
    method: CpuBvhBuildMethod = .SAH,
](sphere_sets: ImmSpan[List[Sphere[.LOCAL]], _],) -> CpuBlasSet[.SPHERE, width]:
    comptime frame = Frame.LOCAL
    debug_assert["safe", _use_compiler_assume=True](
        len(sphere_sets) > 0, "CPU BLAS batch must be nonempty"
    )

    if len(sphere_sets) == 1:
        return _build_single_sphere_blas[width, method, frame](sphere_sets[0])

    var exact_candidate_count = 0
    for spheres in sphere_sets:
        exact_candidate_count += len(spheres)
    if exact_candidate_count >= EXACT_MULTI_BLAS_MIN_PRIMITIVES:
        return _build_exact_sphere_blas_batch[width, method, frame](sphere_sets)

    var layout = _BlasBuildLayout[
        width * WideNode.CHILD_STRIDE, width * SPHERE_LEAF_PACKED_STRIDE
    ].__init__[Sphere[frame], 1](sphere_sets)
    var descs = List[UInt32](
        length=len(sphere_sets) * BlasDescLayout.STRIDE, fill=0
    )
    var nodes = List[Float32](unsafe_uninit_length=layout.node_f32_count)
    var leaves = List[Float32](unsafe_uninit_length=layout.leaf_f32_count)
    var descs_ptr = descs.unsafe_ptr()
    var nodes_ptr = nodes.unsafe_ptr()
    var leaves_ptr = leaves.unsafe_ptr()

    def build_one(blas_idx: Int) {imm}:
        if len(sphere_sets[blas_idx]) == 0:
            _store_empty_blas_desc(
                descs_ptr,
                blas_idx,
                layout.node_bases[blas_idx],
                layout.leaf_bases[blas_idx],
            )
            return
        _pack_sphere_blas[frame, width, method](
            sphere_sets[blas_idx],
            descs_ptr,
            nodes_ptr,
            leaves_ptr,
            blas_idx,
            layout.node_bases[blas_idx],
            layout.leaf_bases[blas_idx],
        )

    # Larger batches have already dispatched to the exact parallel builder.
    for blas_idx in range(len(sphere_sets)):
        build_one(blas_idx)

    return _finish_blas_workspace[
        .SPHERE,
        width,
        width,
        width * WideNode.CHILD_STRIDE,
        width * SPHERE_LEAF_PACKED_STRIDE,
    ](descs^, nodes, leaves)
