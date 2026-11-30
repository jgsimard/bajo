from std.testing import TestSuite, assert_true, assert_almost_equal
from std.memory import bitcast

from bajo.bvh.constants import PrimitiveKind
from bajo.bvh.types import Instance, Hit
from bajo.core.geometry import Sphere
from bajo.bvh.cpu import build_cpu_sphere_blas_set, build_cpu_triangle_blas_set
from bajo.bvh.cpu.tlas import CpuTlas, _packet_lane_array
from bajo.core import (
    AABB,
    Affine3f32,
    Vec3f32,
    Point3f32,
    Vec3W,
    Point3W,
    Rayf32,
    Ray,
    Point3,
    Vec3,
)


def test_instance_derives_inverse_from_transform() raises:
    var transform = Affine3f32[.LOCAL, .WORLD].from_scale(
        Vec3f32[.LOCAL](2.0, 4.0, 5.0)
    )
    var bounds = AABB[.LOCAL](Point3f32[.LOCAL](-1.0), Point3f32[.LOCAL](1.0))
    var instance = Instance(transform, UInt32(0), bounds, .SPHERE)
    var local_point = Point3f32[.LOCAL](1.5, -2.0, 3.0)
    var round_trip = instance.inv_transform.point(
        instance.transform.point(local_point)
    )
    for axis in range(3):
        assert_almost_equal(round_trip[axis], local_point[axis])


def test_packet_lane_storage_preserves_float_bits_and_boolean_values() raises:
    var patterns = SIMD[.uint32, 4](0, 0x80000000, 0x7FC12345, 0x3FA00000)
    var values = _packet_lane_array(bitcast[.float32](patterns))
    var mask = SIMD[.bool, 4](True, False, False, True)
    var flags = _packet_lane_array(mask)
    for lane in range(4):
        assert_true(bitcast[.uint32](values[lane]) == patterns[lane])
        assert_true(flags[lane] == mask[lane])


def _triangle_vertices() -> List[Point3f32[.LOCAL]]:
    return [
        Point3f32[.LOCAL](-1.0, -1.0, 2.0),
        Point3f32[.LOCAL](1.0, -1.0, 2.0),
        Point3f32[.LOCAL](0.0, 1.0, 2.0),
    ]


def _triangle_bounds(
    vertices: List[Point3f32[.LOCAL]],
) -> AABB[.LOCAL]:
    return AABB(vertices[0], vertices[1], vertices[2])


def _sphere_values() -> List[Sphere[.LOCAL]]:
    return [Sphere(Point3f32[.LOCAL](0.0, 0.0, 2.0), 1.0)]


def _instance(
    kind: PrimitiveKind,
    blas_idx: UInt32,
    bounds: AABB[.LOCAL],
    tx: Float32,
    ty: Float32 = 0.0,
    tz: Float32 = 0.0,
) -> Instance:
    return Instance(
        Affine3f32[.LOCAL, .WORLD].from_translation(
            Vec3f32[.WORLD](tx, ty, tz)
        ),
        blas_idx,
        bounds,
        kind,
    )


def _ray(x: Float32 = 0.0) -> Rayf32[.WORLD]:
    return Rayf32[.WORLD](Point3W(x, 0.0, 0.0), Vec3W(0.0, 0.0, 1.0))


def _assert_hit(hit: Hit, inst: UInt32, t: Float32) raises:
    assert_true(hit.inst == inst)
    assert_true(hit.prim == 0)
    assert_almost_equal(hit.t, t)


def test_tlas_triangle_single_instance_cases() raises:
    var vertices = _triangle_vertices()
    var bounds = _triangle_bounds(vertices)
    var blases = build_cpu_triangle_blas_set[4]([vertices^])
    var identity = CpuTlas[4]([_instance(.TRIANGLE, 0, bounds, 0.0)])
    var hit = identity.trace_blases[4, 4, .CLOSEST_HIT](_ray(), blases)
    _assert_hit(hit, 0, 2.0)
    assert_almost_equal(hit.normal.z, 1.0)

    var translated = CpuTlas[4]([_instance(.TRIANGLE, 0, bounds, 5.0)])
    _assert_hit(
        translated.trace_blases[4, 4, .CLOSEST_HIT](_ray(5.0), blases),
        0,
        2.0,
    )
    assert_true(
        not translated.trace_blases[4, 4, .CLOSEST_HIT](_ray(), blases).is_hit()
    )

    assert_true(
        translated.trace_blases[4, 4, .ANY_HIT](_ray(5.0), blases).is_occluded()
    )
    assert_true(
        not translated.trace_blases[4, 4, .ANY_HIT](
            _ray(), blases
        ).is_occluded()
    )


def test_tlas_triangle_two_instance_cases() raises:
    var first = _triangle_vertices()
    var bounds = _triangle_bounds(first)
    var blases = build_cpu_triangle_blas_set[4]([first^, _triangle_vertices()])
    var near_far = CpuTlas[4](
        [
            _instance(.TRIANGLE, 0, bounds, 0.0),
            _instance(.TRIANGLE, 1, bounds, 0.0, tz=6.0),
        ]
    )
    _assert_hit(
        near_far.trace_blases[4, 4, .CLOSEST_HIT](_ray(), blases),
        0,
        2.0,
    )
    var left_right = CpuTlas[4](
        [
            _instance(.TRIANGLE, 0, bounds, -5.0),
            _instance(.TRIANGLE, 1, bounds, 5.0),
        ]
    )
    _assert_hit(
        left_right.trace_blases[4, 4, .CLOSEST_HIT](_ray(5.0), blases),
        1,
        2.0,
    )


def test_tlas_refit_updates_instances_and_hierarchy() raises:
    var vertices = _triangle_vertices()
    var bounds = _triangle_bounds(vertices)
    var blases = build_cpu_triangle_blas_set[4]([vertices^])
    var initial = List[Instance](capacity=12)
    var moved = List[Instance](capacity=12)
    for i in range(12):
        initial.append(_instance(.TRIANGLE, 0, bounds, Float32(i) * 4.0))
        moved.append(_instance(.TRIANGLE, 0, bounds, 100.0 + Float32(i) * 4.0))
    var tlas = CpuTlas[4, 1](initial)

    assert_true(tlas.trace_blases(_ray(0.0), blases).is_hit())
    assert_true(not tlas.trace_blases(_ray(100.0), blases).is_hit())

    tlas.refit(moved)
    assert_true(not tlas.trace_blases(_ray(0.0), blases).is_hit())
    _assert_hit(tlas.trace_blases(_ray(100.0), blases), 0, 2.0)
    assert_almost_equal(tlas.bounds()._min.x, 99.0)
    assert_almost_equal(tlas.bounds()._max.x, 145.0)


def test_tlas_triangle_packet_matches_scalar() raises:
    var vertices = _triangle_vertices()
    var bounds = _triangle_bounds(vertices)
    var blases = build_cpu_triangle_blas_set[4]([vertices^])
    var tlas = CpuTlas[4, 1](
        [
            _instance(.TRIANGLE, 0, bounds, -5.0),
            _instance(.TRIANGLE, 0, bounds, 5.0),
            _instance(.TRIANGLE, 0, bounds, 10.0),
        ]
    )
    var rays = Ray[.float32, .WORLD, 4](
        Point3[.float32, .WORLD, 4](
            SIMD[.float32, 4](-5.0, 5.0, 0.0, 10.0),
            0.0,
            0.0,
        ),
        Vec3[.float32, .WORLD, 4](0.0, 0.0, 1.0),
    )
    var packet_hit = tlas.trace_blases_packet[4, 4, 4, True](rays, blases)
    var scalar_normal_hit = tlas.trace_blases_packet[4, 4, 4, False](
        rays, blases
    )
    var scalar_x = SIMD[.float32, 4](-5.0, 5.0, 0.0, 10.0)
    for lane in range(4):
        var scalar_hit = tlas.trace_blases[4, 4, .CLOSEST_HIT](
            _ray(scalar_x[lane]), blases
        )
        assert_true(packet_hit.is_hit()[lane] == scalar_hit.is_hit())
        assert_true(scalar_normal_hit.is_hit()[lane] == scalar_hit.is_hit())
        if scalar_hit.is_hit():
            assert_true(packet_hit.inst[lane] == scalar_hit.inst)
            assert_true(packet_hit.prim[lane] == scalar_hit.prim)
            assert_almost_equal(packet_hit.t[lane], scalar_hit.t)
            for axis in range(3):
                assert_almost_equal(
                    packet_hit.normal[axis][lane], scalar_hit.normal[axis]
                )
                assert_almost_equal(
                    scalar_normal_hit.normal[axis][lane],
                    packet_hit.normal[axis][lane],
                )

    var valid = SIMD[.bool, 4](True, True, False, True)
    var packet_occluded = tlas.trace_blases_packet_any_hit[4, 4, 4](
        rays, blases, valid
    )
    for lane in range(4):
        var scalar_occluded = False
        if valid[lane]:
            scalar_occluded = tlas.trace_blases[4, 4, .ANY_HIT](
                _ray(scalar_x[lane]), blases
            ).is_occluded()
        assert_true(packet_occluded[lane] == scalar_occluded)


def test_tlas_triangle_packet_skips_empty_blas() raises:
    var empty_vertices = List[Point3f32[.LOCAL]]()
    var blases = build_cpu_triangle_blas_set[4]([empty_vertices^])
    var bounds = _triangle_bounds(_triangle_vertices())
    var tlas = CpuTlas[4, 1]([_instance(.TRIANGLE, 0, bounds, 0.0)])
    var rays = Ray[.float32, .WORLD, 4](
        Point3[.float32, .WORLD, 4](0.0, 0.0, 0.0),
        Vec3[.float32, .WORLD, 4](0.0, 0.0, 1.0),
    )

    var packet_hit = tlas.trace_blases_packet[4, 4, 4](rays, blases)
    var packet_occluded = tlas.trace_blases_packet_any_hit[4, 4, 4](
        rays, blases
    )
    for lane in range(4):
        assert_true(not packet_hit.is_hit()[lane])
        assert_true(not packet_occluded[lane])


def _check_masked_normal_gather[length: SIMDLength](all_misses: Bool) raises:
    var vertices = _triangle_vertices()
    var bounds = _triangle_bounds(vertices)
    var blases = build_cpu_triangle_blas_set[4]([vertices^])
    var first = Affine3f32[.LOCAL, .WORLD].from_scale(
        Vec3f32[.LOCAL](1.5, 2.0, 0.8)
    )
    first.m01 = 0.1
    first.m02 = 0.25
    first.m10 = 0.2
    first.m12 = -0.3
    first.m20 = 0.4
    first.m21 = -0.2
    first.tx = -3
    var second = Affine3f32[.LOCAL, .WORLD].from_scale(
        Vec3f32[.LOCAL](-1.2, 1.1, 1.7)
    )
    second.m12 = 0.2
    second.m20 = -0.3
    second.tx = 3
    var tlas = CpuTlas[4, 1](
        [
            Instance(first, 0, bounds, .TRIANGLE),
            Instance(second, 0, bounds, .TRIANGLE),
        ]
    )
    var origins = Point3[.float32, .WORLD, length](0)
    var directions = Vec3[.float32, .WORLD, length](0)
    var valid = SIMD[.bool, length](fill=True)
    var limits = SIMD[.float32, length](0)
    for lane in range(Int(length)):
        var transform = first.copy() if lane % 2 == 0 else second.copy()
        var missed = all_misses or lane % 4 == 2
        var local_origin = Point3f32[.LOCAL](
            Float32(0.9) if missed else Float32(0.0),
            Float32(0.9) if missed else Float32(0.0),
            -1,
        )
        var origin = transform.point(local_origin)
        var direction = transform.vector(Vec3f32[.LOCAL](0, 0, 1))
        for axis in range(3):
            origins[axis][lane] = origin[axis]
            directions[axis][lane] = direction[axis]
        valid[lane] = all_misses or lane % 4 != 3
        limits[lane] = Float32(10 + lane)
    var rays = Ray[.float32, .WORLD, length](origins, directions, 0.0, limits)
    var actual = tlas.trace_blases_packet[4, 4, length, True](
        rays, blases, valid
    )
    for lane in range(Int(length)):
        var expected = Hit[.WORLD].miss(limits[lane])
        if valid[lane]:
            expected = tlas.trace_blases[4, 4, .CLOSEST_HIT](
                Rayf32[.WORLD](
                    Point3W(origins.x[lane], origins.y[lane], origins.z[lane]),
                    Vec3W(
                        directions.x[lane],
                        directions.y[lane],
                        directions.z[lane],
                    ),
                    0.0,
                    limits[lane],
                ),
                blases,
            )
        assert_true(expected.is_hit() == (not all_misses and lane % 4 < 2))
        assert_true(actual.inst[lane] == expected.inst)
        assert_true(actual.prim[lane] == expected.prim)
        assert_almost_equal(actual.t[lane], expected.t)
        assert_almost_equal(actual.u[lane], expected.u)
        assert_almost_equal(actual.v[lane], expected.v)
        for axis in range(3):
            assert_almost_equal(
                actual.normal[axis][lane], expected.normal[axis], atol=1e-6
            )


def test_tlas_masked_normal_gathers_preserve_misses_and_inactive_lanes() raises:
    _check_masked_normal_gather[4](False)
    _check_masked_normal_gather[16](False)
    _check_masked_normal_gather[16](True)


def test_tlas_packet_candidate_queue_overflow_matches_scalar() raises:
    var vertices = _triangle_vertices()
    var bounds = _triangle_bounds(vertices)
    var blases = build_cpu_triangle_blas_set[4]([vertices^])
    var instances = List[Instance](capacity=20)
    for inst_idx in range(20):
        instances.append(
            _instance(
                .TRIANGLE,
                0,
                bounds,
                0.0,
                tz=Float32(inst_idx) * 4.0,
            )
        )
    var tlas = CpuTlas[4, 1](instances)
    var rays = Ray[.float32, .WORLD, 4](
        Point3[.float32, .WORLD, 4](0.0, 0.0, 0.0),
        Vec3[.float32, .WORLD, 4](0.0, 0.0, 1.0),
    )

    var packet_hit = tlas.trace_blases_packet[4, 4, 4](rays, blases)
    var packet_occluded = tlas.trace_blases_packet_any_hit[4, 4, 4](
        rays, blases
    )
    for lane in range(4):
        var scalar_hit = tlas.trace_blases[4, 4, .CLOSEST_HIT](_ray(), blases)
        var scalar_occluded = tlas.trace_blases[4, 4, .ANY_HIT](
            _ray(), blases
        ).is_occluded()
        assert_true(packet_hit.is_hit()[lane] == scalar_hit.is_hit())
        assert_true(packet_hit.inst[lane] == scalar_hit.inst)
        assert_true(packet_hit.prim[lane] == scalar_hit.prim)
        assert_almost_equal(packet_hit.t[lane], scalar_hit.t)
        assert_true(packet_occluded[lane] == scalar_occluded)


def _test_tlas_triangle_leaf_width[leaf_width: SIMDLength]() raises:
    var vertices = _triangle_vertices()
    var bounds = _triangle_bounds(vertices)
    var blases = build_cpu_triangle_blas_set[4]([vertices^])
    var tlas = CpuTlas[4, leaf_width](
        [
            _instance(.TRIANGLE, 0, bounds, -5.0),
            _instance(.TRIANGLE, 0, bounds, 5.0),
            _instance(.TRIANGLE, 0, bounds, 10.0),
        ]
    )
    _assert_hit(
        tlas.trace_blases[4, 4, .CLOSEST_HIT](_ray(5.0), blases),
        1,
        2.0,
    )
    assert_true(
        tlas.trace_blases[4, 4, .ANY_HIT](_ray(5.0), blases).is_occluded()
    )


def test_tlas_triangle_decoupled_leaf_widths() raises:
    _test_tlas_triangle_leaf_width[1]()
    _test_tlas_triangle_leaf_width[2]()


def test_tlas_leaf_instance_bounds_filter_missed_blas() raises:
    var vertices = _triangle_vertices()
    var bounds = _triangle_bounds(vertices)
    var blases = build_cpu_triangle_blas_set[4]([vertices^])
    var tlas = CpuTlas[4, 4](
        [
            _instance(.TRIANGLE, 99, bounds, -5.0),
            _instance(.TRIANGLE, 0, bounds, 5.0),
        ]
    )
    _assert_hit(
        tlas.trace_blases[4, 4, .CLOSEST_HIT](_ray(5.0), blases),
        1,
        2.0,
    )


def test_tlas_sphere_single_instance_cases() raises:
    var spheres = _sphere_values()
    var bounds = spheres[0].bounds()
    var blases = build_cpu_sphere_blas_set[4]([spheres^])
    var identity = CpuTlas[4]([_instance(.SPHERE, 0, bounds, 0.0)])
    var hit = identity.trace_blases[4, 4, .CLOSEST_HIT](_ray(), blases)
    _assert_hit(hit, 0, 1.0)
    assert_almost_equal(hit.normal.z, -1.0)

    var translated = CpuTlas[4]([_instance(.SPHERE, 0, bounds, 5.0)])
    _assert_hit(
        translated.trace_blases[4, 4, .CLOSEST_HIT](_ray(5.0), blases),
        0,
        1.0,
    )
    assert_true(
        not translated.trace_blases[4, 4, .CLOSEST_HIT](_ray(), blases).is_hit()
    )

    assert_true(
        translated.trace_blases[4, 4, .ANY_HIT](_ray(5.0), blases).is_occluded()
    )
    assert_true(
        not translated.trace_blases[4, 4, .ANY_HIT](
            _ray(), blases
        ).is_occluded()
    )


def test_tlas_sphere_two_instance_cases() raises:
    var first = _sphere_values()
    var bounds = first[0].bounds()
    var blases = build_cpu_sphere_blas_set[4]([first^, _sphere_values()])
    var near_far = CpuTlas[4](
        [
            _instance(.SPHERE, 0, bounds, 0.0),
            _instance(.SPHERE, 1, bounds, 0.0, tz=6.0),
        ]
    )
    _assert_hit(
        near_far.trace_blases[4, 4, .CLOSEST_HIT](_ray(), blases),
        0,
        1.0,
    )
    var left_right = CpuTlas[4](
        [
            _instance(.SPHERE, 0, bounds, -5.0),
            _instance(.SPHERE, 1, bounds, 5.0),
        ]
    )
    _assert_hit(
        left_right.trace_blases[4, 4, .CLOSEST_HIT](_ray(5.0), blases),
        1,
        1.0,
    )


def test_tlas_sphere_nonuniform_scale_normal() raises:
    var spheres = _sphere_values()
    var bounds = spheres[0].bounds()
    var blases = build_cpu_sphere_blas_set[4]([spheres^])
    var transform = Affine3f32[.LOCAL, .WORLD].from_scale(
        Vec3f32[.LOCAL](2.0, 1.0, 1.0)
    )
    var tlas = CpuTlas[4]([Instance(transform, UInt32(0), bounds, .SPHERE)])
    var hit = tlas.trace_blases[4, 4, .CLOSEST_HIT](_ray(1.0), blases)
    _assert_hit(hit, 0, 1.1339746)
    assert_almost_equal(hit.normal.x, 0.2773501, atol=1.0e-5)
    assert_almost_equal(hit.normal.z, -0.9607689, atol=1.0e-5)


def test_parallel_tlas_refit_matches_serial() raises:
    var bounds = AABB[.LOCAL](Point3f32[.LOCAL](-1.0), Point3f32[.LOCAL](1.0))
    var initial = List[Instance](capacity=32768)
    var moved = List[Instance](capacity=32768)
    for i in range(32768):
        initial.append(
            _instance(
                .TRIANGLE,
                0,
                bounds,
                Float32(i % 256) * 4.0,
                Float32(i // 256) * 4.0,
            )
        )
        moved.append(
            _instance(
                .TRIANGLE,
                UInt32(i % 3),
                bounds,
                Float32(i % 256) * 7.0 + 100.0,
                Float32(i // 256) * 5.0,
            )
        )
    moved[32767] = Instance(
        Affine3f32[.LOCAL, .WORLD].from_scale(Vec3f32[.LOCAL](2.0, 3.0, 4.0)),
        0,
        bounds,
        .TRIANGLE,
    )
    comptime for width in [2, 4, 16]:
        var actual = CpuTlas[width, 1](initial)
        var expected = CpuTlas[width, 1](initial)
        actual.refit[True](moved)
        expected.refit[False](moved)
        assert_true(not actual.all_translation_only)
        for i in range(len(actual.hot_instances)):
            assert_true(
                actual.hot_instances[i].blas_idx
                == expected.hot_instances[i].blas_idx
            )
            assert_true(
                actual.hot_instances[i].translation_only
                == expected.hot_instances[i].translation_only
            )
        for i in range(len(actual.tree.nodes)):
            for lane in range(width):
                assert_almost_equal(
                    actual.tree.nodes[i].aabb._min.x[lane],
                    expected.tree.nodes[i].aabb._min.x[lane],
                )
                assert_almost_equal(
                    actual.tree.nodes[i].aabb._min.y[lane],
                    expected.tree.nodes[i].aabb._min.y[lane],
                )
                assert_almost_equal(
                    actual.tree.nodes[i].aabb._min.z[lane],
                    expected.tree.nodes[i].aabb._min.z[lane],
                )
                assert_almost_equal(
                    actual.tree.nodes[i].aabb._max.x[lane],
                    expected.tree.nodes[i].aabb._max.x[lane],
                )
                assert_almost_equal(
                    actual.tree.nodes[i].aabb._max.y[lane],
                    expected.tree.nodes[i].aabb._max.y[lane],
                )
                assert_almost_equal(
                    actual.tree.nodes[i].aabb._max.z[lane],
                    expected.tree.nodes[i].aabb._max.z[lane],
                )


def run_tests[_discovery: Bool = True]() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
