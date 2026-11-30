from std.math import min
from std.testing import (
    TestSuite,
    assert_equal,
    assert_true,
    assert_almost_equal,
)

from bajo.core import (
    AABB,
    AxisAlignedBoundingBox,
    Vec3f32,
    Point3f32,
    Normal3f32,
    Frame,
    Vec3W,
    Point3W,
    Point3,
    Ray,
    Rayf32,
    Vec3,
)
from bajo.core.intersect import intersect_ray_aabb_rcp
from bajo.bvh.cpu import (
    CpuBlasSet,
    CpuBvhBuildMethod,
    CpuTraversalMode,
    AdaptiveStreamHitSink,
    build_cpu_sphere_blas_set,
    build_cpu_triangle_blas_set,
    trace_blas_set,
    trace_blas_set_adaptive_stream,
    trace_blas_set_packet,
    trace_blas_set_packet_any_hit,
    trace_blas_set_packet_adaptive,
    trace_blas_set_packet_selected,
)
from bajo.bvh.types import BlasDesc, Hit
from bajo.core.geometry import Sphere
from bajo.core.random import Rng
from bajo.bvh.constants import (
    EMPTY_LANE,
    TraceMode,
    SPHERE_LEAF_PACKED_STRIDE,
    CPU_TRI_LEAF_PACKED_STRIDE,
    WideNode,
    f32_max,
)
from bajo.bvh.cpu.bounds_bvh import (
    BinaryBoundsBvh,
    BoundsItem,
    BoundsBvh,
    WideLeafRange,
    WideBvhNode,
)
from bajo.bvh.cpu.packet import (
    _coherent_packet_frustum,
    _intersect_coherent_packet_frustum,
)
from bajo.bvh.tagged_ref import decode_ref_index, is_leaf_ref, encode_leaf_ref
from bajo.bvh.cpu.builder.hploc import _HplocClusterBounds, _nearest_neighbors
from bajo.bvh.cpu.builder.lbvh import (
    MortonItem,
    _radix_sort_morton_pairs,
    _radix_sort_morton_pairs_parallel,
)
from bajo.bvh.cpu.builder.sah import _find_sah_split, _partition_items_by_bin

from bajo.bvh.cpu.trace import (
    _extract_f32_lane,
    _extract_u32_lane,
    trace_bounds_bvh_from_ref,
)

from test.bvh.fixtures import _brute_triangle_trace, _brute_sphere_trace


def test_any_hit_continuation_accepts_tagged_leaf_references() raises:
    var nodes = List[WideBvhNode[.WORLD, 4]]()
    nodes.append(WideBvhNode[.WORLD, 4]())

    def leaf_fn(
        ray: Rayf32[.WORLD],
        _origin: Point3[.float32, .WORLD, 4],
        _direction: Vec3[.float32, .WORLD, 4],
        _ray_a: SIMD[.float32, 4],
        _ray_inv_a: SIMD[.float32, 4],
        leaf_idx: UInt32,
        mut _hit: Hit[.WORLD],
    ) -> Bool:
        return leaf_idx == 7 and ray.t_min <= 2.0 and ray.t_max >= 2.0

    for leaf in range(7, 9):
        for limit in range(1, 4):
            var ray = Rayf32[.WORLD](
                Point3W(0.0), Vec3W(0.0, 0.0, 1.0), 0.0, Float32(limit)
            )
            var hit = trace_bounds_bvh_from_ref[
                frame=.WORLD, bounds_width=4, leaf_width=4, mode=.ANY_HIT
            ](
                nodes,
                ray,
                encode_leaf_ref(UInt32(leaf)),
                Hit[.WORLD].miss(ray.t_max),
                leaf_fn,
            )
            assert_true(hit.is_occluded() == (leaf == 7 and limit >= 2))


def test_overlapping_wide_frontiers_spill_without_losing_tasks() raises:
    # An acyclic tree whose overlapping bounds create >1000 pending tasks.
    # Closest-hit must visit every leaf; any-hit must reach the deep terminal.
    comptime depth = 80
    var nodes = List[WideBvhNode[.WORLD, 16]]()
    for index in range(depth * 16):
        var node = WideBvhNode[.WORLD, 16]()
        if index < depth:
            node.aabb = AxisAlignedBoundingBox[.float32, .WORLD, 16](
                Point3[.float32, .WORLD, 16](-1, -1, 1),
                Point3[.float32, .WORLD, 16](1, 1, 2),
            )
            for lane in range(15):
                node.data[lane] = UInt32(depth + index * 15 + lane)
            node.data[15] = UInt32(
                index + 1
            ) if index + 1 < depth else encode_leaf_ref(UInt32(0))
        else:
            node.aabb._min.x[0] = -1
            node.aabb._min.y[0] = -1
            node.aabb._min.z[0] = 1
            node.aabb._max.x[0] = 1
            node.aabb._max.y[0] = 1
            node.aabb._max.z[0] = 2
            node.data[0] = encode_leaf_ref(UInt32(index))
        nodes.append(node^)
    comptime for mode in [TraceMode.CLOSEST_HIT, TraceMode.ANY_HIT]:
        var visited = 0

        def leaf_fn(
            ray: Rayf32[.WORLD],
            _origin: Point3[.float32, .WORLD, 4],
            _direction: Vec3[.float32, .WORLD, 4],
            _a: SIMD[.float32, 4],
            _inv: SIMD[.float32, 4],
            _leaf: UInt32,
            mut _hit: Hit[.WORLD],
        ) {mut visited} -> Bool:
            visited += 1
            return mode == .ANY_HIT

        var ray = Rayf32[.WORLD](Point3W(0), Vec3W(0, 0, 1))
        var hit = trace_bounds_bvh_from_ref[
            frame=.WORLD, bounds_width=16, leaf_width=4, mode=mode
        ](nodes, ray, 0, Hit[.WORLD].miss(ray.t_max), leaf_fn)
        comptime if mode == .CLOSEST_HIT:
            assert_equal(visited, depth * 15 + 1)
            assert_true(not hit.is_hit())
        else:
            assert_equal(visited, 1)
            assert_true(hit.is_occluded())


def test_shadow_hit_sentinel_distinguishes_bounded_miss() raises:
    assert_true(Hit[.WORLD].shadow_hit().is_occluded())
    assert_true(not Hit[.WORLD].miss(4.0).is_occluded())


def test_hit_load_store_span_with_nonzero_index() raises:
    var data = List[Float32](length=2 * Hit.STRIDE, fill=-1.0)
    var expected = Hit[.WORLD](
        0.25,
        0.5,
        UInt32(7),
        UInt32(3),
        Normal3f32[.WORLD](1.0, 2.0, 3.0),
        4.0,
    )

    expected.store(data, 1)
    var actual = Hit[.WORLD].load(data, 1)

    assert_almost_equal(actual.u, expected.u)
    assert_almost_equal(actual.v, expected.v)
    assert_true(actual.prim == expected.prim)
    assert_true(actual.inst == expected.inst)
    assert_almost_equal(actual.normal.x, expected.normal.x)
    assert_almost_equal(actual.normal.y, expected.normal.y)
    assert_almost_equal(actual.normal.z, expected.normal.z)
    assert_almost_equal(actual.t, expected.t)


def _test_extract_lane[width: SIMDLength]() raises:
    var u32_values = SIMD[.uint32, width](0)
    var f32_values = SIMD[.float32, width](0.0)
    for lane in range(width):
        u32_values[lane] = UInt32(100 + lane)
        f32_values[lane] = Float32(lane) + 0.25

    for lane in range(Int(width)):
        assert_true(_extract_u32_lane(u32_values, lane) == UInt32(100 + lane))
        assert_almost_equal(
            _extract_f32_lane(f32_values, lane), Float32(lane) + 0.25
        )


def test_extract_lane_all_cpu_bvh_widths() raises:
    comptime for width in [2, 4, 8, 16]:
        _test_extract_lane[width]()


def _rng_f32(mut rng: Rng[1], lo: Float32, hi: Float32) -> Float32:
    return lo + (hi - lo) * rng.f32()


def _z_ray[frame: Frame](origin: Point3f32[frame]) -> Rayf32[frame]:
    return Rayf32[frame](origin, Vec3f32[frame](0.0, 0.0, 1.0))


def _make_random_xy_triangles[
    frame: Frame
](count: Int, seed: UInt64) -> List[Point3f32[frame]]:
    var rng = Rng(seed, 0)
    var verts = List[Point3f32[frame]](capacity=count * 3)

    for _ in range(count):
        var cx = _rng_f32(rng, -8.0, 8.0)
        var cy = _rng_f32(rng, -8.0, 8.0)
        var z = _rng_f32(rng, 1.0, 30.0)
        var sx = _rng_f32(rng, 0.25, 1.25)
        var sy = _rng_f32(rng, 0.25, 1.25)

        # Flat XY triangle. This deliberately creates zero-thickness AABBs on Z,
        # which catches the tmin == tmax AABB case.
        verts.append(Point3f32[frame](cx - sx, cy - sy, z))
        verts.append(Point3f32[frame](cx + sx, cy - sy, z))
        verts.append(Point3f32[frame](cx, cy + sy, z))

    return verts^


def _make_strip[frame: Frame](count: Int) -> List[Point3f32[frame]]:
    """Create `count` separated triangles at z = 2.

    PrimitiveKind i is centered at x = i * 4 - count * 2.
    """
    var verts = List[Point3f32[frame]](capacity=count * 3)

    for i in range(count):
        var cx = Float32(i * 4 - count * 2)
        verts.append(Point3f32[frame](cx - 1.0, -1.0, 2.0))
        verts.append(Point3f32[frame](cx + 1.0, -1.0, 2.0))
        verts.append(Point3f32[frame](cx, 1.0, 2.0))

    return verts^


def _make_depth_pair[frame: Frame]() -> List[Point3f32[frame]]:
    var verts = List[Point3f32[frame]](capacity=6)

    # PrimitiveKind 0 at z = 2.
    verts.append(Point3f32[frame](-1.0, -1.0, 2.0))
    verts.append(Point3f32[frame](1.0, -1.0, 2.0))
    verts.append(Point3f32[frame](0.0, 1.0, 2.0))

    # PrimitiveKind 1 at z = 4, behind primitive 0.
    verts.append(Point3f32[frame](-1.0, -1.0, 4.0))
    verts.append(Point3f32[frame](1.0, -1.0, 4.0))
    verts.append(Point3f32[frame](0.0, 1.0, 4.0))

    return verts^


def _make_bounds_items[
    frame: Frame
](verts: List[Point3f32[frame]]) -> List[BoundsItem[frame]]:
    var tri_count = len(verts) / 3
    var items = List[BoundsItem[frame]](capacity=tri_count)

    for i in range(tri_count):
        ref v0 = verts[i * 3 + 0]
        ref v1 = verts[i * 3 + 1]
        ref v2 = verts[i * 3 + 2]

        items.append(BoundsItem(AABB(v0, v1, v2), UInt32(i)))

    return items^


def _make_spheres[frame: Frame]() -> List[Sphere[frame]]:
    return [
        Sphere(Point3f32[frame](0.0, 0.0, 2.0), 1.0),
        Sphere(Point3f32[frame](4.0, 0.0, 4.0), 1.0),
        Sphere(Point3f32[frame](-4.0, 0.0, 6.0), 1.0),
        Sphere(Point3f32[frame](0.0, 4.0, 8.0), 1.0),
    ]


def _triangle_center_xy[
    frame: Frame
](verts: List[Point3f32[frame]], prim_idx: Int) -> Point3f32[frame]:
    ref v0 = verts[prim_idx * 3 + 0]
    ref v1 = verts[prim_idx * 3 + 1]
    ref v2 = verts[prim_idx * 3 + 2]

    var out = v0.unsafe_add(v1).unsafe_add(v2) / 3.0
    out.z = 0.0
    return out


def _assert_builder_leaf_sizes_at_most(
    builder: BinaryBoundsBvh,
    max_leaf_size: UInt32,
) raises:
    var leaf_item_total = UInt32(0)

    for i in range(Int(builder.nodes_used)):
        ref node = builder.nodes[i]

        if node.is_leaf():
            assert_true(node.item_count > 0)
            assert_true(
                node.item_count <= max_leaf_size,
                String(
                    t"leaf_size invariant violated,"
                    t" {node.item_count} {max_leaf_size}"
                ),
            )
            assert_true(
                Int(node.first_item()) + Int(node.item_count)
                <= len(builder.item_indices)
            )
            leaf_item_total += node.item_count
        else:
            assert_true(node.item_count == 0)
            assert_true(node.left_child() + 1 < builder.nodes_used)

    assert_true(leaf_item_total == builder.item_count)


def _assert_wide_leaf_ranges_at_most_width[
    frame: Frame, width: SIMDLength, method: CpuBvhBuildMethod
](builder: BinaryBoundsBvh[frame, width, method]) raises:
    var leaf_ranges = List[WideLeafRange]()

    @inline(.always)
    def pack_leaf_range(
        first_item: UInt32, item_count: UInt32
    ) {imm, mut leaf_ranges} -> UInt32:
        var leaf_range_idx = UInt32(len(leaf_ranges))
        leaf_ranges.append(WideLeafRange(first_item, item_count))
        return leaf_range_idx

    var wide = BoundsBvh[frame, width](builder, pack_leaf_range)
    for node in wide.nodes:
        for lane in range(width):
            var child_ref = node.data[lane]

            if child_ref == EMPTY_LANE:
                continue

            if is_leaf_ref(child_ref):
                var leaf_range_idx = decode_ref_index(child_ref)
                assert_true(Int(leaf_range_idx) < len(leaf_ranges))

                ref leaf_range = leaf_ranges[Int(leaf_range_idx)]
                assert_true(leaf_range.item_count > 0)
                assert_true(leaf_range.item_count <= UInt32(width))
                assert_true(
                    Int(leaf_range.first_item) + Int(leaf_range.item_count)
                    <= len(builder.item_indices)
                )
            else:
                assert_true(child_ref < UInt32(len(wide.nodes)))


def _assert_triangle_blas_matches_bruteforce[
    frame: Frame,
    bounds_width: SIMDLength,
    leaf_width: SIMDLength = bounds_width,
](
    blases: CpuBlasSet[.TRIANGLE, bounds_width, leaf_width],
    verts: List[Point3f32[frame]],
    origin: Point3f32[frame],
    check_shadow: Bool = False,
) raises:
    var ray = _z_ray(origin)
    var hit = trace_blas_set[bounds_width, leaf_width, .CLOSEST_HIT, frame](
        blases, UInt32(0), ray
    )

    var brute = _brute_triangle_trace(
        verts,
        origin,
        Vec3f32[frame](0.0, 0.0, 1.0),
    )
    var brute_hit = brute.is_hit()
    if check_shadow:
        var shadow = trace_blas_set[bounds_width, leaf_width, .ANY_HIT, frame](
            blases, UInt32(0), ray
        )
        assert_true(shadow.is_occluded() == brute_hit)

    var bvh_hit = hit.is_hit()

    assert_true(
        bvh_hit == brute_hit,
        "triangle CpuBlasSet hit/miss differs from brute force",
    )

    if brute_hit:
        assert_true(
            hit.prim == brute.prim,
            "triangle CpuBlasSet returned the wrong primitive",
        )
        assert_almost_equal(hit.t, brute.t)
        assert_almost_equal(
            hit.normal.x * hit.normal.x
            + hit.normal.y * hit.normal.y
            + hit.normal.z * hit.normal.z,
            1.0,
        )


def _assert_sphere_blas_matches_bruteforce[
    frame: Frame, width: SIMDLength
](
    blases: CpuBlasSet[.SPHERE, width],
    spheres: List[Sphere[frame]],
    origin: Point3f32[frame],
    check_shadow: Bool = False,
) raises:
    var ray = _z_ray(origin)
    var hit = trace_blas_set[width, width, .CLOSEST_HIT, frame](
        blases, UInt32(0), ray
    )

    var brute = _brute_sphere_trace(
        spheres,
        origin,
        Vec3f32[frame](0.0, 0.0, 1.0),
    )
    var brute_hit = brute.is_hit()
    if check_shadow:
        var shadow = trace_blas_set[width, width, .ANY_HIT, frame](
            blases, UInt32(0), ray
        )
        assert_true(shadow.is_occluded() == brute_hit)

    var bvh_hit = hit.is_hit()

    assert_true(
        bvh_hit == brute_hit,
        "sphere CpuBlasSet hit/miss differs from brute force",
    )

    if brute_hit:
        assert_true(
            hit.prim == brute.prim,
            "sphere CpuBlasSet returned the wrong primitive",
        )
        assert_almost_equal(hit.t, brute.t)


def _test_bounds_bvh_leaf_invariant[
    frame: Frame,
    width: SIMDLength,
    method: CpuBvhBuildMethod,
]() raises:
    var verts = _make_random_xy_triangles[frame](
        24 * width, UInt64(606060 + width)
    )
    var items = _make_bounds_items(verts)

    var builder = BinaryBoundsBvh[frame, width, method](items^)

    assert_true(builder.nodes_used > 0)
    assert_true(Int(builder.nodes_used) == len(builder.nodes))

    _assert_builder_leaf_sizes_at_most(builder, UInt32(width))

    _assert_wide_leaf_ranges_at_most_width[frame, width, method](builder)


def test_bounds_bvh_leaf_invariants() raises:
    comptime for w in [2, 16]:
        comptime for method in [
            CpuBvhBuildMethod.MEDIAN,
            CpuBvhBuildMethod.SAH,
            CpuBvhBuildMethod.LBVH,
            CpuBvhBuildMethod.HPLOC,
        ]:
            _test_bounds_bvh_leaf_invariant[.WORLD, w, method]()


def test_parallel_sah_builder_leaf_invariants() raises:
    # Cross the parallel-build threshold and validate both the compacted
    # binary storage and the final wide leaf ranges.
    var verts = _make_random_xy_triangles[.WORLD](5000, UInt64(909090))
    var items = _make_bounds_items(verts)
    var builder = BinaryBoundsBvh[.WORLD, 16, .SAH](items^)

    assert_true(Int(builder.nodes_used) == len(builder.nodes))
    _assert_builder_leaf_sizes_at_most(builder, UInt32(16))

    _assert_wide_leaf_ranges_at_most_width[.WORLD, 16, .SAH](builder)


def test_parallel_median_builder_leaf_invariants() raises:
    var verts = _make_random_xy_triangles[.WORLD](1500, UInt64(919191))
    var items = _make_bounds_items(verts)
    var builder = BinaryBoundsBvh[.WORLD, 16, .MEDIAN](items^)

    assert_true(Int(builder.nodes_used) == len(builder.nodes))
    _assert_builder_leaf_sizes_at_most(builder, UInt32(16))

    _assert_wide_leaf_ranges_at_most_width[.WORLD, 16, .MEDIAN](builder)


def test_parallel_radix_lbvh_builder_leaf_invariants() raises:
    var verts = _make_random_xy_triangles[.WORLD](17000, UInt64(929292))
    var items = _make_bounds_items(verts)
    var builder = BinaryBoundsBvh[.WORLD, 16, .LBVH](items^)

    assert_true(Int(builder.nodes_used) == len(builder.nodes))
    _assert_builder_leaf_sizes_at_most(builder, UInt32(16))

    _assert_wide_leaf_ranges_at_most_width[.WORLD, 16, .LBVH](builder)


def test_parallel_hploc_builder_leaf_invariants() raises:
    # Cross the H-PLOC parallel topology/emission threshold and validate the
    # compacted binary storage and final wide leaf ranges.
    var verts = _make_random_xy_triangles[.WORLD](5000, UInt64(939393))
    var items = _make_bounds_items(verts)
    var builder = BinaryBoundsBvh[.WORLD, 16, .HPLOC](items.copy())
    var repeated = BinaryBoundsBvh[.WORLD, 16, .HPLOC](items^)

    assert_true(Int(builder.nodes_used) == len(builder.nodes))
    _assert_builder_leaf_sizes_at_most(builder, UInt32(16))
    assert_equal(len(builder.item_indices), len(repeated.item_indices))
    for i, item_idx in enumerate(builder.item_indices):
        assert_equal(item_idx, repeated.item_indices[i])

    _assert_wide_leaf_ranges_at_most_width[.WORLD, 16, .HPLOC](builder)


def _reference_hploc_neighbors(
    boxes: List[AABB[.WORLD]], search_radius: Int
) -> List[Int]:
    # Keep an independent, scalar oracle in the test rather than production.
    var nearest = List[Int]()
    for position in range(len(boxes)):
        var best_area = Float32.max
        var best = -1
        for radius in range(1, min(search_radius, len(boxes) - 1) + 1):
            for candidate in [position + radius, position - radius]:
                if 0 <= candidate < len(boxes):
                    var area = (
                        AABB[.WORLD]
                        .merge(boxes[position], boxes[candidate])
                        .surface_area()[0]
                    )
                    if area < best_area:
                        best_area = area
                        best = candidate
        nearest.append(best)
    return nearest^


def _check_hploc_neighbors[
    width: SIMDLength
](bounds: _HplocClusterBounds, expected: List[Int], radius: Int) raises:
    var actual = _nearest_neighbors[width](bounds, len(expected), radius)
    for i in range(len(expected)):
        assert_equal(actual[i], expected[i])


def test_hploc_simd_neighbors_match_reference() raises:
    var rng = Rng(UInt64(949494), 0)
    var radii: List[Int] = [1, 2, 8, 9, 31, 1000]
    for tied in range(2):
        for cluster_count in range(2, 33):
            var bounds = _HplocClusterBounds()
            var boxes = List[AABB[.WORLD]]()
            for i in range(cluster_count):
                var x = _rng_f32(rng, -20.0, 20.0)
                var y = _rng_f32(rng, -20.0, 20.0)
                var z = _rng_f32(rng, -20.0, 20.0)
                var dx = _rng_f32(rng, 0.0, 4.0)
                var dy = _rng_f32(rng, 0.0, 4.0)
                var dz = _rng_f32(rng, 0.0, 4.0)
                var box = AABB[.WORLD](
                    Point3W(x, y, z), Point3W(x + dx, y + dy, z + dz)
                ) if not tied else AABB[.WORLD](Point3W(0.0), Point3W(1.0))
                boxes.append(box)
                bounds.set(i, box)
            bounds.initialize_padding(cluster_count)
            for radius in radii:
                var expected = _reference_hploc_neighbors(boxes, radius)
                _check_hploc_neighbors[1](bounds, expected, radius)
                _check_hploc_neighbors[4](bounds, expected, radius)
                _check_hploc_neighbors[8](bounds, expected, radius)
                _check_hploc_neighbors[16](bounds, expected, radius)
                _check_hploc_neighbors[32](bounds, expected, radius)


def test_cpu_lbvh_radix_sort_orders_all_bytes() raises:
    var pairs = List[MortonItem](capacity=7)
    pairs.append(MortonItem(UInt32(0xFF000000), UInt32(0)))
    pairs.append(MortonItem(UInt32(0x000000FF), UInt32(1)))
    pairs.append(MortonItem(UInt32(0x00FF0000), UInt32(2)))
    pairs.append(MortonItem(UInt32(0x0000FF00), UInt32(3)))
    pairs.append(MortonItem(UInt32(0x00000000), UInt32(4)))
    pairs.append(MortonItem(UInt32(0xFFFFFFFF), UInt32(5)))
    pairs.append(MortonItem(UInt32(0x000000FF), UInt32(6)))
    var expected_codes = [
        UInt32(0x00000000),
        UInt32(0x000000FF),
        UInt32(0x000000FF),
        UInt32(0x0000FF00),
        UInt32(0x00FF0000),
        UInt32(0xFF000000),
        UInt32(0xFFFFFFFF),
    ]
    var expected_indices = [
        UInt32(4),
        UInt32(1),
        UInt32(6),
        UInt32(3),
        UInt32(2),
        UInt32(0),
        UInt32(5),
    ]

    var serial = pairs.copy()
    var parallel = pairs.copy()
    _radix_sort_morton_pairs(serial)
    _radix_sort_morton_pairs_parallel(parallel, 3)

    for i, serial_pair in enumerate(serial):
        assert_equal(serial_pair.code, expected_codes[i])
        assert_equal(serial_pair.item_idx, expected_indices[i])
        assert_equal(parallel[i].code, expected_codes[i])
        assert_equal(parallel[i].item_idx, expected_indices[i])


def test_ray_rcp_direction_uses_finite_parallel_axes() raises:
    var ray = Rayf32[.WORLD](Point3W(0.0), Vec3W(2.0, 0.0, -4.0))
    var rcp_dir = ray.reciprocal_direction[4]()

    assert_almost_equal(rcp_dir.x, 0.5)
    assert_almost_equal(rcp_dir.y, 1.0e9)
    assert_almost_equal(rcp_dir.z, -0.25)


def test_bounds_item_bounds_and_payload_mapping() raises:
    var bounds = AABB(
        Point3W(-1.0, 2.0, 3.0),
        Point3W(2.0, -4.0, 5.0),
        Point3W(0.0, 1.0, -6.0),
    )
    var item = BoundsItem(bounds, UInt32(42))

    assert_true(item.payload == 42)
    assert_almost_equal(item.bounds._min.x, -1.0)
    assert_almost_equal(item.bounds._min.y, -4.0)
    assert_almost_equal(item.bounds._min.z, -6.0)
    assert_almost_equal(item.bounds._max.x, 2.0)
    assert_almost_equal(item.bounds._max.y, 2.0)
    assert_almost_equal(item.bounds._max.z, 5.0)
    assert_almost_equal(item.center_axis(0), 0.5)


def test_bounds_sah_clear_separation() raises:
    var verts: List[Point3f32[.WORLD]] = [
        Point3W(-11.0, -1.0, 0.0),
        Point3W(-9.0, -1.0, 0.0),
        Point3W(-10.0, 1.0, 0.0),  # Tri 0, centered near x=-10
        Point3W(9.0, -1.0, 0.0),
        Point3W(11.0, -1.0, 0.0),
        Point3W(10.0, 1.0, 0.0),  # Tri 1, centered near x=10
    ]
    var items = _make_bounds_items(verts)
    var builder = BinaryBoundsBvh[.WORLD, 2, .SAH](items^)
    var centroid_bounds = builder.update_node_bounds_and_centroid_bounds(0)

    var split = _find_sah_split[.WORLD, 16](
        builder.nodes[0],
        centroid_bounds,
        builder.item_indices,
        builder.items,
    )

    assert_true(split.axis == 0)
    assert_true(split.pos > -10.0 and split.pos < 10.0)
    assert_true(split.cost < 20.0)
    assert_true(split.bin >= 0)

    var partition = _partition_items_by_bin[.WORLD, 16](
        builder.item_indices,
        builder.items,
        0,
        2,
        split.axis,
        split.bin,
        split.bin_min,
        split.bin_scale,
    )
    assert_true(partition.split_idx == 1)
    assert_almost_equal(partition.left_bounds._min.x, -11.0)
    assert_almost_equal(partition.left_bounds._max.x, -9.0)
    assert_almost_equal(partition.right_bounds._min.x, 9.0)
    assert_almost_equal(partition.right_bounds._max.x, 11.0)
    assert_almost_equal(partition.left_centroid_bounds._min.x, -10.0)
    assert_almost_equal(partition.right_centroid_bounds._min.x, 10.0)


def test_bounds_sah_degenerate() raises:
    var verts: List[Point3f32[.WORLD]] = [
        Point3W(0.0, 0.0, 0.0),
        Point3W(1.0, 0.0, 0.0),
        Point3W(0.0, 1.0, 0.0),
        Point3W(0.0, 0.0, 0.0),
        Point3W(1.0, 0.0, 0.0),
        Point3W(0.0, 1.0, 0.0),
    ]
    var items = _make_bounds_items(verts)
    var builder = BinaryBoundsBvh[.WORLD, 2, .SAH](items^)
    var centroid_bounds = builder.update_node_bounds_and_centroid_bounds(0)

    var split = _find_sah_split[.WORLD, 16](
        builder.nodes[0],
        centroid_bounds,
        builder.item_indices,
        builder.items,
    )

    assert_true(split.axis == -1)
    assert_true(not split.valid())


def test_triangle_bvh2_leaf_size_equals_width_returns_nearest_triangle() raises:
    var verts = _make_depth_pair[.WORLD]()
    var blases = build_cpu_triangle_blas_set[2, 2, .MEDIAN, .WORLD]([verts^])

    var hit = trace_blas_set[2, 2, .CLOSEST_HIT, .WORLD](
        blases, UInt32(0), _z_ray(Point3W(0.0, 0.0, 0.0))
    )

    assert_true(hit.is_hit())
    assert_true(hit.prim == 0)
    assert_almost_equal(hit.t, 2.0)


def _test_triangle_bvh_matches_bruteforce[
    width: SIMDLength,
    method: CpuBvhBuildMethod,
]() raises:
    var n = 3 * Int(width) + 1
    var verts = _make_strip[.WORLD](n)
    var blases = build_cpu_triangle_blas_set[width, width, method, .WORLD](
        [verts.copy()]
    )

    for i in range(n):
        _assert_triangle_blas_matches_bruteforce[.WORLD, width](
            blases,
            verts,
            _triangle_center_xy(verts, i),
            check_shadow=i == 0,
        )

    for i in range(8):
        _assert_triangle_blas_matches_bruteforce[.WORLD, width](
            blases,
            verts,
            Point3W(100.0 + Float32(i), 100.0, 0.0),
            check_shadow=i == 0,
        )


def test_triangle_bvh_matches_bruteforce() raises:
    comptime for w in [2, 16]:
        comptime for method in [
            CpuBvhBuildMethod.MEDIAN,
            CpuBvhBuildMethod.SAH,
            CpuBvhBuildMethod.LBVH,
            CpuBvhBuildMethod.HPLOC,
        ]:
            _test_triangle_bvh_matches_bruteforce[w, method]()


def _test_triangle_bvh16_leaf_width[
    leaf_width: SIMDLength,
    method: CpuBvhBuildMethod,
]() raises:
    var n = 48
    var verts = _make_strip[.WORLD](n)
    var blases = build_cpu_triangle_blas_set[16, leaf_width, method, .WORLD](
        [verts.copy()]
    )
    var desc = BlasDesc.load(blases.descs.unsafe_ptr(), UInt32(0))
    assert_true(desc.prim_count == UInt32(n))
    assert_true(desc.node_count > 0)
    assert_true(desc.leaf_block_count > 0)

    for i in range(n):
        _assert_triangle_blas_matches_bruteforce[.WORLD, 16, leaf_width](
            blases,
            verts,
            _triangle_center_xy(verts, i),
        )

    assert_true(
        trace_blas_set[16, leaf_width, .ANY_HIT, .WORLD](
            blases, UInt32(0), _z_ray(_triangle_center_xy(verts, 0))
        ).is_occluded()
    )
    assert_true(
        not trace_blas_set[16, leaf_width, .ANY_HIT, .WORLD](
            blases,
            UInt32(0),
            _z_ray(Point3W(100.0, 100.0, 0.0)),
        ).is_occluded()
    )


def test_triangle_bvh16_decoupled_leaf_widths() raises:
    comptime for leaf_width in [2, 16]:
        comptime for method in [CpuBvhBuildMethod.SAH, CpuBvhBuildMethod.HPLOC]:
            _test_triangle_bvh16_leaf_width[leaf_width, method]()


def test_triangle_bvh16_greedy_lbvh_collapse_matches_bruteforce() raises:
    var n = 257
    var verts = _make_strip[.WORLD](n)
    var greedy = build_cpu_triangle_blas_set[16, 16, .LBVH, .WORLD, 0, False](
        [verts.copy()]
    )
    for i in range(n):
        _assert_triangle_blas_matches_bruteforce[.WORLD, 16, 16](
            greedy,
            verts,
            _triangle_center_xy(verts, i),
        )
    assert_true(
        not trace_blas_set[16, 16, .ANY_HIT, .WORLD](
            greedy,
            UInt32(0),
            _z_ray(Point3W(1000.0, 1000.0, 0.0)),
        ).is_occluded()
    )


def test_large_triangle_bvh16_parallel_emit_matches_known_rays() raises:
    # Cross the parallel wide-emission node threshold in the production
    # single-BLAS path and validate both a camera-space hit and miss.
    var tri_count = 131073
    var target_prim = 65536
    var verts = _make_strip[.WORLD](tri_count)
    var blases = build_cpu_triangle_blas_set[16, 16, .LBVH, .WORLD](
        [verts.copy()]
    )
    var desc = BlasDesc.load(blases.descs.unsafe_ptr(), UInt32(0))
    assert_true(desc.prim_count == UInt32(tri_count))
    assert_true(desc.node_count > UInt32(0))

    var hit = trace_blas_set[16, 16, .CLOSEST_HIT, .WORLD](
        blases,
        UInt32(0),
        _z_ray(_triangle_center_xy(verts, target_prim)),
    )
    assert_true(hit.is_hit())
    assert_true(hit.prim == UInt32(target_prim))
    assert_almost_equal(hit.t, 2.0)
    assert_true(
        not trace_blas_set[16, 16, .ANY_HIT, .WORLD](
            blases,
            UInt32(0),
            _z_ray(Point3W(0.0, 100.0, 0.0)),
        ).is_occluded()
    )


def test_large_lbvh_radix_scratch_matches_known_rays() raises:
    # Cross the production single-allocation radix threshold on a
    # non-power-of-two primitive count.
    var tri_count = 131073
    var target_prim = 65536
    var verts = _make_strip[.WORLD](tri_count)
    var blases = build_cpu_triangle_blas_set[16, 16, .LBVH, .WORLD](
        [verts.copy()]
    )
    var hit = trace_blas_set[16, 16, .CLOSEST_HIT, .WORLD](
        blases,
        UInt32(0),
        _z_ray(_triangle_center_xy(verts, target_prim)),
    )
    assert_true(hit.is_hit())
    assert_true(hit.prim == UInt32(target_prim))
    assert_almost_equal(hit.t, 2.0)
    assert_true(
        not trace_blas_set[16, 16, .ANY_HIT, .WORLD](
            blases,
            UInt32(0),
            _z_ray(Point3W(0.0, 100.0, 0.0)),
        ).is_occluded()
    )


def _assert_packet_hits_equal[
    length: SIMDLength
](actual: Hit[.WORLD, length], expected: Hit[.WORLD, length],) raises:
    for lane in range(length):
        assert_true(actual.prim[lane] == expected.prim[lane])
        assert_true(actual.inst[lane] == expected.inst[lane])
        assert_true(actual.t[lane] == expected.t[lane])
        assert_true(actual.u[lane] == expected.u[lane])
        assert_true(actual.v[lane] == expected.v[lane])
        assert_true(actual.normal.x[lane] == expected.normal.x[lane])
        assert_true(actual.normal.y[lane] == expected.normal.y[lane])
        assert_true(actual.normal.z[lane] == expected.normal.z[lane])


def _test_triangle_packet_paths_match[length: SIMDLength]() raises:
    var verts = _make_strip[.WORLD](64)
    var blases = build_cpu_triangle_blas_set[16, 16, .SAH, .WORLD](
        [verts.copy()]
    )
    var ox = SIMD[.float32, length](0.0)
    var oy = SIMD[.float32, length](0.0)
    for lane in range(length):
        if lane % 4 == 0:
            ox[lane] = 1000.0 + Float32(lane)
            oy[lane] = 1000.0
        else:
            var center = _triangle_center_xy(verts, (7 * lane) % 64)
            ox[lane] = center.x
            oy[lane] = center.y

    var packet = Ray[.float32, .WORLD, length](
        Point3[.float32, .WORLD, length](ox, oy, 0.0),
        Vec3[.float32, .WORLD, length](0.0, 0.0, 1.0),
    )
    var valid = SIMD[.bool, length](fill=True)
    var production = trace_blas_set_packet[16, 16, length, False, .WORLD](
        blases, UInt32(0), packet, valid
    )
    var common_octant = trace_blas_set_packet[16, 16, length, True, .WORLD](
        blases, UInt32(0), packet, valid
    )
    _assert_packet_hits_equal(common_octant, production)

    # Keep the ray signs runtime values: one traversal must handle every octant,
    # parallel axes (including negative zero), masked lanes and short intervals.
    for octant in range(12):
        var direction = Vec3W(
            Float32(0.25) if octant & 1 else Float32(-0.25),
            Float32(0.125) if octant & 2 else Float32(-0.125),
            Float32(1.0) if octant & 4 else Float32(-1.0),
        )
        if octant == 8 or octant == 9:
            direction.x = Float32(0.0) if octant == 8 else -Float32(0.0)
        elif octant == 10 or octant == 11:
            direction.y = Float32(0.0) if octant == 10 else -Float32(0.0)
        var oz = SIMD[.float32, length](2.0 - 2.0 * direction.z[0])
        var limit = SIMD[.float32, length](10.0)
        for lane in range(Int(length)):
            var target = _triangle_center_xy(verts, (7 * lane) % 64)
            if lane % 4 == 0:
                target = Point3W(1000.0 + Float32(lane), 1000.0, 0.0)
            ox[lane] = target.x[0] - 2.0 * direction.x[0]
            oy[lane] = target.y[0] - 2.0 * direction.y[0]
            valid[lane] = lane % 5 != 4
            if lane % 6 == 1:
                limit[lane] = 1.0
        packet = Ray[.float32, .WORLD, length](
            Point3[.float32, .WORLD, length](ox, oy, oz),
            direction.broadcast[length](),
            1e-4,
            limit,
        )
        production = trace_blas_set_packet[16, 16, length, False, .WORLD](
            blases, UInt32(0), packet, valid
        )
        common_octant = trace_blas_set_packet[16, 16, length, True, .WORLD](
            blases, UInt32(0), packet, valid
        )
        _assert_packet_hits_equal(common_octant, production)
        var occluded = trace_blas_set_packet_any_hit[
            16, 16, length, True, .WORLD
        ](blases, UInt32(0), packet, valid)
        for lane in range(Int(length)):
            var ray = Rayf32[.WORLD](
                Point3W(ox[lane], oy[lane], oz[lane]),
                direction,
                1e-4,
                limit[lane],
            )
            var expected = _brute_triangle_trace(verts, ray.o, ray.d)
            var should_hit = expected.is_hit() and expected.t < limit[lane]
            var expected_prim = expected.prim if should_hit else UInt32(
                EMPTY_LANE
            )
            var scalar = trace_blas_set[16, 16, .CLOSEST_HIT, .WORLD](
                blases, UInt32(0), ray
            )
            assert_equal(scalar.prim, expected_prim)
            assert_equal(
                trace_blas_set[16, 16, .ANY_HIT, .WORLD](
                    blases, UInt32(0), ray
                ).is_occluded(),
                should_hit,
            )
            assert_equal(occluded[lane], valid[lane] and should_hit)
            assert_equal(
                common_octant.prim[lane],
                expected_prim if valid[lane] else UInt32(EMPTY_LANE),
            )
            if should_hit:
                assert_almost_equal(scalar.t, expected.t, atol=1e-5)
                if valid[lane]:
                    assert_almost_equal(
                        common_octant.t[lane], expected.t, atol=1e-5
                    )


def test_triangle_packet_paths_match() raises:
    _test_triangle_packet_paths_match[4]()
    _test_triangle_packet_paths_match[16]()


def _test_triangle_packet_any_hit_matches_scalar[length: SIMDLength]() raises:
    var verts = _make_strip[.WORLD](64)
    var blases = build_cpu_triangle_blas_set[16, 16, .SAH, .WORLD](
        [verts.copy()]
    )
    var ox = SIMD[.float32, length](0.0)
    var oy = SIMD[.float32, length](0.0)
    for lane in range(length):
        if lane % 4 == 0:
            ox[lane] = 1000.0 + Float32(lane)
            oy[lane] = 1000.0
        else:
            var center = _triangle_center_xy(verts, (7 * lane) % 64)
            ox[lane] = center.x
            oy[lane] = center.y

    var packet = Ray[.float32, .WORLD, length](
        Point3[.float32, .WORLD, length](ox, oy, 0.0),
        Vec3[.float32, .WORLD, length](0.0, 0.0, 1.0),
    )
    var valid = SIMD[.bool, length](fill=True)
    valid[length - 1] = False
    var packet_occluded = trace_blas_set_packet_any_hit[
        16, 16, length, False, .WORLD
    ](blases, UInt32(0), packet, valid)
    var coherent_occluded = trace_blas_set_packet_any_hit[
        16, 16, length, True, .WORLD
    ](blases, UInt32(0), packet, valid)

    for lane in range(length):
        var scalar_occluded = False
        if valid[lane]:
            scalar_occluded = trace_blas_set[16, 16, .ANY_HIT, .WORLD](
                blases,
                UInt32(0),
                Rayf32[.WORLD](
                    Point3f32[.WORLD](ox[lane], oy[lane], 0.0),
                    Vec3f32[.WORLD](0.0, 0.0, 1.0),
                ),
            ).is_occluded()
        assert_true(packet_occluded[lane] == scalar_occluded)
        assert_true(coherent_occluded[lane] == scalar_occluded)


def test_triangle_packet_any_hit_matches_scalar() raises:
    _test_triangle_packet_any_hit_matches_scalar[4]()
    _test_triangle_packet_any_hit_matches_scalar[16]()


struct _AdaptiveStreamTestSink(AdaptiveStreamHitSink):
    var prims: List[UInt32]
    var distances: List[Float32]

    def __init__(out self, count: Int):
        self.prims = List[UInt32](length=count, fill=EMPTY_LANE)
        self.distances = List[Float32](length=count, fill=f32_max)

    def write[
        length: SIMDLength,
        frame: Frame,
    ](mut self, base: Int, hit: Hit[frame, length]):
        for lane in range(length):
            self.prims[base + lane] = hit.prim[lane]
            self.distances[base + lane] = hit.t[lane]


def _test_adaptive_stream_matches_scalar[
    size_sequence: Int,
]() raises:
    var verts = _make_strip[.WORLD](64)
    var blases = build_cpu_triangle_blas_set[16, 16, .SAH, .WORLD](
        [verts.copy()]
    )
    var rays = List[Rayf32[.WORLD]](capacity=37)
    for i in range(37):
        var center = _triangle_center_xy(verts, (7 * i) % 64)
        var dx = Float32(0.001)
        var dy = Float32(0.001)
        if i % 11 == 7:
            dx = -0.001
        if i % 13 == 9:
            dy = -0.001
        if i % 10 == 0:
            center = Point3W(1000.0, 1000.0, 0.0)
        rays.append(Rayf32[.WORLD](center, Vec3f32[.WORLD](dx, dy, 1.0)))

    var sink = _AdaptiveStreamTestSink(len(rays))
    comptime match size_sequence:
        case 0:
            trace_blas_set_adaptive_stream[16, 16, 16, 8](
                blases, UInt32(0), rays, sink
            )
        case 1:
            trace_blas_set_adaptive_stream[16, 16, 16, 8, 4](
                blases, UInt32(0), rays, sink
            )
        case _:
            trace_blas_set_adaptive_stream[16, 16, 8, 4](
                blases, UInt32(0), rays, sink
            )
    for i in range(len(rays)):
        var expected = trace_blas_set[16, 16, .CLOSEST_HIT, .WORLD](
            blases, UInt32(0), rays[i]
        )
        assert_true(sink.prims[i] == expected.prim)
        assert_true(sink.distances[i] == expected.t)


def test_adaptive_stream_matches_scalar() raises:
    _test_adaptive_stream_matches_scalar[0]()
    _test_adaptive_stream_matches_scalar[1]()
    _test_adaptive_stream_matches_scalar[2]()


def _check_packed_triangle_packet[
    length: SIMDLength
](host: CpuBlasSet[.TRIANGLE, 16]) raises:
    var ox = SIMD[.float32, length](0.0)
    var oy = SIMD[.float32, length](0.0)
    for lane in range(length):
        if lane % 4 == 0:
            ox[lane] = 1000.0
            oy[lane] = 1000.0
        else:
            ox[lane] = Float32(lane)
            oy[lane] = 0.25
    var rays = Ray[.float32, .WORLD, length](
        Point3[.float32, .WORLD, length](ox, oy, 0.0),
        Vec3[.float32, .WORLD, length](0.0, 0.0, 1.0),
    )
    var valid = SIMD[.bool, length](fill=True)
    valid[length - 1] = False
    var packet = trace_blas_set_packet[16, 16, length, False, .WORLD](
        host, UInt32(0), rays, valid
    )
    var coherent = trace_blas_set_packet[16, 16, length, True, .WORLD](
        host, UInt32(0), rays, valid
    )
    var fixed = trace_blas_set_packet_selected[
        16, 16, length, CpuTraversalMode.FIXED_PACKET, .WORLD
    ](host, UInt32(0), rays, valid)
    var automatic = trace_blas_set_packet_selected[
        16, 16, length, CpuTraversalMode.AUTO_COHERENT, .WORLD
    ](host, UInt32(0), rays, valid)
    var adaptive_168 = trace_blas_set_packet_adaptive[
        16, 16, length, 16, 8, frame=.WORLD
    ](host, UInt32(0), rays, valid)
    var adaptive_1684 = trace_blas_set_packet_adaptive[
        16, 16, length, 16, 8, 4, frame=.WORLD
    ](host, UInt32(0), rays, valid)
    var adaptive_84 = trace_blas_set_packet_adaptive[
        16, 16, length, 8, 4, frame=.WORLD
    ](host, UInt32(0), rays, valid)
    _assert_packet_hits_equal(fixed, packet)
    _assert_packet_hits_equal(automatic, packet)
    _assert_packet_hits_equal(adaptive_168, packet)
    _assert_packet_hits_equal(adaptive_1684, packet)
    _assert_packet_hits_equal(adaptive_84, packet)
    for lane in range(length):
        if valid[lane]:
            var scalar = trace_blas_set[16, 16, .CLOSEST_HIT, .WORLD](
                host,
                UInt32(0),
                Rayf32[.WORLD](
                    Point3f32[.WORLD](ox[lane], oy[lane], 0.0),
                    Vec3f32[.WORLD](0.0, 0.0, 1.0),
                ),
            )
            assert_true(packet.prim[lane] == scalar.prim[0])
            assert_true(packet.t[lane] == scalar.t[0])
            assert_true(coherent.prim[lane] == scalar.prim[0])
            assert_true(coherent.t[lane] == scalar.t[0])
        else:
            assert_true(not packet.is_hit()[lane])
            assert_true(not coherent.is_hit()[lane])


def test_packed_triangle_packet_matches_scalar_widths() raises:
    var verts = _make_strip[.WORLD](64)
    var host = build_cpu_triangle_blas_set[16, 16, .SAH, .WORLD]([verts^])
    _check_packed_triangle_packet[4](host)
    _check_packed_triangle_packet[16](host)


def _check_packed_sphere_packet[
    length: SIMDLength
](host: CpuBlasSet[.SPHERE, 16]) raises:
    var ox = SIMD[.float32, length](0.0)
    for lane in range(length):
        if lane % 3 == 0:
            ox[lane] = 100.0
    var rays = Ray[.float32, .WORLD, length](
        Point3[.float32, .WORLD, length](ox, 0.0, 0.0),
        Vec3[.float32, .WORLD, length](0.0, 0.0, 1.0),
    )
    var valid = SIMD[.bool, length](fill=True)
    valid[length - 1] = False
    var packet = trace_blas_set_packet[16, 16, length, Frame.WORLD](
        host, UInt32(0), rays, valid
    )
    for lane in range(length):
        if valid[lane]:
            var scalar = trace_blas_set[16, 16, .CLOSEST_HIT, .WORLD](
                host,
                UInt32(0),
                Rayf32[.WORLD](
                    Point3f32[.WORLD](ox[lane], 0.0, 0.0),
                    Vec3f32[.WORLD](0.0, 0.0, 1.0),
                ),
            )
            assert_true(packet.prim[lane] == scalar.prim[0])
            assert_true(packet.t[lane] == scalar.t[0])
        else:
            assert_true(not packet.is_hit()[lane])


def test_packed_sphere_packet_matches_scalar_widths() raises:
    var spheres: List = [Sphere[.WORLD](Point3f32[.WORLD](0.0, 0.0, 2.0), 1.0)]
    var host = build_cpu_sphere_blas_set[16, .SAH, .WORLD]([spheres^])
    _check_packed_sphere_packet[4](host)
    _check_packed_sphere_packet[16](host)


def _test_coherent_packet_frustum_is_conservative[
    positive_x: Bool,
    positive_y: Bool,
    positive_z: Bool,
]() raises:
    comptime length = 8
    var sign_x = Float32(1.0)
    var sign_y = Float32(1.0)
    var sign_z = Float32(1.0)
    comptime if not positive_x:
        sign_x = -1.0
    comptime if not positive_y:
        sign_y = -1.0
    comptime if not positive_z:
        sign_z = -1.0

    var ox = SIMD[.float32, length](0.0)
    var oy = SIMD[.float32, length](0.0)
    var oz = SIMD[.float32, length](0.0)
    var dx = SIMD[.float32, length](0.0)
    var dy = SIMD[.float32, length](0.0)
    var dz = SIMD[.float32, length](0.0)
    for lane in range(length):
        ox[lane] = -0.7 + 0.2 * Float32(lane)
        oy[lane] = 0.5 - 0.15 * Float32(lane)
        oz[lane] = -0.3 + 0.1 * Float32(lane)
        dx[lane] = sign_x * (0.3 + 0.04 * Float32(lane))
        dy[lane] = sign_y * (0.2 + 0.03 * Float32(lane))
        dz[lane] = sign_z * (0.8 + 0.05 * Float32(lane))

    var rays = Ray[.float32, .WORLD, length](
        Point3[.float32, .WORLD, length](ox, oy, oz),
        Vec3[.float32, .WORLD, length](dx, dy, dz),
    )
    var valid = SIMD[.bool, length](fill=True)
    valid[length - 1] = False
    var reciprocal_direction = rays.reciprocal_direction()
    var frustum = _coherent_packet_frustum[
        .WORLD, length, positive_x, positive_y, positive_z
    ](rays, valid, reciprocal_direction)

    var bounds_min = Point3[.float32, .WORLD, length](0.0)
    var bounds_max = Point3[.float32, .WORLD, length](0.0)
    for child in range(length):
        var distance = 2.0 + Float32(child)
        var center_x = sign_x * distance * 0.4
        var center_y = sign_y * distance * 0.3
        var center_z = sign_z * distance
        if child >= 6:
            center_x += sign_x * 20.0
        bounds_min.x[child] = center_x - 1.0
        bounds_min.y[child] = center_y - 1.0
        bounds_min.z[child] = center_z - 1.0
        bounds_max.x[child] = center_x + 1.0
        bounds_max.y[child] = center_y + 1.0
        bounds_max.z[child] = center_z + 1.0

    var frustum_mask = _intersect_coherent_packet_frustum[
        .WORLD, length, positive_x, positive_y, positive_z
    ](bounds_min, bounds_max, frustum, Float32(f32_max))
    var exact_child_hits = 0
    for child in range(length):
        var exact = intersect_ray_aabb_rcp(
            rays.o,
            reciprocal_direction,
            Point3[.float32, .WORLD, length](
                bounds_min.x[child],
                bounds_min.y[child],
                bounds_min.z[child],
            ),
            Point3[.float32, .WORLD, length](
                bounds_max.x[child],
                bounds_max.y[child],
                bounds_max.z[child],
            ),
            rays.t_max,
        )
        if (valid & exact.mask).reduce_or():
            exact_child_hits += 1
            assert_true(frustum_mask[child])
    assert_true(exact_child_hits > 0)


def test_coherent_packet_frustum_is_conservative() raises:
    _test_coherent_packet_frustum_is_conservative[True, True, True]()
    _test_coherent_packet_frustum_is_conservative[True, True, False]()
    _test_coherent_packet_frustum_is_conservative[True, False, True]()
    _test_coherent_packet_frustum_is_conservative[True, False, False]()
    _test_coherent_packet_frustum_is_conservative[False, True, True]()
    _test_coherent_packet_frustum_is_conservative[False, True, False]()
    _test_coherent_packet_frustum_is_conservative[False, False, True]()
    _test_coherent_packet_frustum_is_conservative[False, False, False]()


def test_sphere_bounds() raises:
    var s = Sphere(Point3f32[.WORLD](1.0, 2.0, 3.0), 2.0)
    var b = s.bounds()

    assert_almost_equal(b._min.x, -1.0)
    assert_almost_equal(b._min.y, 0.0)
    assert_almost_equal(b._min.z, 1.0)

    assert_almost_equal(b._max.x, 3.0)
    assert_almost_equal(b._max.y, 4.0)
    assert_almost_equal(b._max.z, 5.0)


def test_sphere_bvh4_single_leaf_layout_and_hit() raises:
    var spheres = _make_spheres[.WORLD]()
    var blases = build_cpu_sphere_blas_set[4, .SAH, .WORLD]([spheres^])
    var desc = BlasDesc.load(blases.descs.unsafe_ptr(), UInt32(0))
    assert_true(desc.node_count == 1)
    assert_true(desc.leaf_block_count == 1)
    assert_true(desc.prim_count == 4)

    var hit = trace_blas_set[4, 4, .CLOSEST_HIT, .WORLD](
        blases, UInt32(0), _z_ray(Point3W(0.0, 0.0, 0.0))
    )

    assert_true(hit.is_hit())
    assert_true(hit.prim == 0)
    assert_almost_equal(hit.t, 1.0)


def _test_sphere_bvh_matches_bruteforce[
    width: SIMDLength,
    method: CpuBvhBuildMethod,
]() raises:
    var spheres = _make_spheres[.WORLD]()
    var blases = build_cpu_sphere_blas_set[width, method, .WORLD](
        [spheres.copy()]
    )

    _assert_sphere_blas_matches_bruteforce[.WORLD, width](
        blases,
        spheres,
        Point3W(0.0, 0.0, 0.0),
        check_shadow=True,
    )
    _assert_sphere_blas_matches_bruteforce[.WORLD, width](
        blases,
        spheres,
        Point3W(4.0, 0.0, 0.0),
    )
    _assert_sphere_blas_matches_bruteforce[.WORLD, width](
        blases,
        spheres,
        Point3W(-4.0, 0.0, 0.0),
    )
    _assert_sphere_blas_matches_bruteforce[.WORLD, width](
        blases,
        spheres,
        Point3W(100.0, 0.0, 0.0),
        check_shadow=True,
    )


def test_sphere_bvh_matches_bruteforce() raises:
    comptime for w in [2, 16]:
        comptime for method in [
            CpuBvhBuildMethod.MEDIAN,
            CpuBvhBuildMethod.SAH,
            CpuBvhBuildMethod.LBVH,
            CpuBvhBuildMethod.HPLOC,
        ]:
            _test_sphere_bvh_matches_bruteforce[w, method]()


def test_segmented_triangle_blases_allow_empty_segments() raises:
    var empty = List[Point3f32[.WORLD]]()
    var vertices = _make_strip[.WORLD](2)
    var blases = build_cpu_triangle_blas_set[4, 4, .SAH, .WORLD](
        [empty^, vertices^]
    )
    var empty_desc = BlasDesc.load(blases.descs.unsafe_ptr(), UInt32(0))
    var filled_desc = BlasDesc.load(blases.descs.unsafe_ptr(), UInt32(1))
    assert_true(empty_desc.node_count == 0)
    assert_true(empty_desc.leaf_block_count == 0)
    assert_true(empty_desc.prim_count == 0)
    assert_true(filled_desc.prim_count == 2)
    assert_true(
        len(blases.nodes)
        == Int(filled_desc.node_count) * 4 * WideNode.CHILD_STRIDE
    )
    assert_true(
        len(blases.leaves)
        == Int(filled_desc.leaf_block_count) * 4 * CPU_TRI_LEAF_PACKED_STRIDE
    )
    assert_true(filled_desc.node_f32_base == 0)
    assert_true(filled_desc.leaf_f32_base == 0)

    var ray = _z_ray(Point3W(0.0, 0.0, 0.0))
    assert_true(
        not trace_blas_set[4, 4, .CLOSEST_HIT, .WORLD](
            blases, UInt32(0), ray
        ).is_hit()
    )
    assert_true(
        trace_blas_set[4, 4, .CLOSEST_HIT, .WORLD](
            blases, UInt32(1), ray
        ).is_hit()
    )
    var rays = Ray[.float32, .WORLD, 4](
        Point3[.float32, .WORLD, 4](0.0, 0.0, 0.0),
        Vec3[.float32, .WORLD, 4](0.0, 0.0, 1.0),
    )
    assert_true(
        not trace_blas_set_packet[4, 4, 4, False, .WORLD](
            blases, UInt32(0), rays
        )
        .is_hit()
        .reduce_or()
    )


def test_segmented_sphere_blases_allow_empty_segments() raises:
    var empty = List[Sphere[.WORLD]]()
    var spheres: List = [Sphere[.WORLD](Point3f32[.WORLD](0.0, 0.0, 2.0), 1.0)]
    var blases = build_cpu_sphere_blas_set[4, .SAH, .WORLD]([empty^, spheres^])
    var empty_desc = BlasDesc.load(blases.descs.unsafe_ptr(), UInt32(0))
    var filled_desc = BlasDesc.load(blases.descs.unsafe_ptr(), UInt32(1))
    assert_true(empty_desc.node_count == 0)
    assert_true(empty_desc.leaf_block_count == 0)
    assert_true(empty_desc.prim_count == 0)
    assert_true(filled_desc.prim_count == 1)
    assert_true(
        len(blases.nodes)
        == Int(filled_desc.node_count) * 4 * WideNode.CHILD_STRIDE
    )
    assert_true(
        len(blases.leaves)
        == Int(filled_desc.leaf_block_count) * 4 * SPHERE_LEAF_PACKED_STRIDE
    )
    assert_true(filled_desc.node_f32_base == 0)
    assert_true(filled_desc.leaf_f32_base == 0)

    var ray = _z_ray(Point3W(0.0, 0.0, 0.0))
    assert_true(
        not trace_blas_set[4, 4, .CLOSEST_HIT, .WORLD](
            blases, UInt32(0), ray
        ).is_hit()
    )
    assert_true(
        trace_blas_set[4, 4, .CLOSEST_HIT, .WORLD](
            blases, UInt32(1), ray
        ).is_hit()
    )
    var rays = Ray[.float32, .WORLD, 4](
        Point3[.float32, .WORLD, 4](0.0, 0.0, 0.0),
        Vec3[.float32, .WORLD, 4](0.0, 0.0, 1.0),
    )
    assert_true(
        not trace_blas_set_packet[4, 4, 4, Frame.WORLD](blases, UInt32(0), rays)
        .is_hit()
        .reduce_or()
    )


def run_tests[_discovery: Bool = True]() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()


def test_packet_range_simd_keeps_unselected_hit_lanes_and_octants() raises:
    from bajo.bvh.cpu.blas_set import (
        _store_hit_range,
        _packet_range_has_common_octant,
    )
    from std.math import iota

    comptime for width in [8, 16, 32]:
        comptime for count in [4, 8]:
            for base in range(width - count + 1):
                var target = Hit[.WORLD, width].miss(100)
                var source = Hit[.WORLD, count].miss(10)
                source.u = iota[.float32, count]() + 1
                source.v = source.u + 11
                source.prim = iota[.uint32, count]() + 1000
                source.inst = source.prim + 1000
                source.normal.x = source.u + 22
                source.normal.y = source.u + 33
                source.normal.z = source.u + 44
                _store_hit_range(target, source, base)
                for lane in range(width):
                    if lane >= base and lane < base + count:
                        var j = lane - base
                        assert_equal(target.u[lane], source.u[j])
                        assert_equal(target.v[lane], source.v[j])
                        assert_equal(target.prim[lane], source.prim[j])
                        assert_equal(target.inst[lane], source.inst[j])
                        assert_equal(target.normal.x[lane], source.normal.x[j])
                        assert_equal(target.normal.y[lane], source.normal.y[j])
                        assert_equal(target.normal.z[lane], source.normal.z[j])
                        assert_equal(target.t[lane], source.t[j])
                    else:
                        assert_equal(target.t[lane], Float32(100))
                        assert_equal(target.prim[lane], UInt32(0xFFFFFFFF))
                var rays = Ray[.float32, .WORLD, width](
                    Point3[.float32, .WORLD, width](0),
                    Vec3[.float32, .WORLD, width](1),
                )
                var active = SIMD[.bool, width](fill=True)
                assert_true(
                    _packet_range_has_common_octant[.WORLD, width, count](
                        rays, active, base
                    )
                )
                for lane in range(width):
                    active[lane] = False
                    assert_equal(
                        _packet_range_has_common_octant[.WORLD, width, count](
                            rays, active, base
                        ),
                        lane < base or lane >= base + count,
                    )
                    active[lane] = True
                    rays.d.z[lane] = -1
                    assert_equal(
                        _packet_range_has_common_octant[.WORLD, width, count](
                            rays, active, base
                        ),
                        lane < base or lane >= base + count,
                    )
                    rays.d.z[lane] = 1
