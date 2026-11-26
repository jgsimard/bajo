from std.testing import (
    TestSuite,
    assert_almost_equal,
    assert_equal,
    assert_true,
)

from bajo.core.aabb import compute_bounds
from bajo.core import Point3W, Point3f32, Affine3f32, cross, dot, length
from bajo.rt import Color, SceneBuilder
from bajo.rt.gpu.dispatch import gpu_rt_scene_kind


def test_box_has_closed_outward_faces_bounds_and_surfaces() raises:
    var builder = SceneBuilder()
    _ = builder.add_lambertian(Color(0.1))
    var surface = builder.add_lambertian(Color(0.8))
    var minimum = Point3W(-2.0, 1.0, -4.0)
    var maximum = Point3W(3.0, 3.0, -1.0)
    builder.add_box(minimum, maximum, surface)
    var scene = builder^.finish()
    ref vertices = scene.triangle_vertices()
    assert_equal(len(vertices), 36)
    assert_equal(len(scene.triangle_surfaces()), 12)
    var bounds = compute_bounds(vertices)
    var center = bounds.centroid()
    for axis in range(3):
        assert_equal(bounds._min[axis], minimum[axis])
        assert_equal(bounds._max[axis], maximum[axis])
    var area = Float32(0.0)
    for triangle in range(12):
        ref a = vertices[3 * triangle]
        ref b = vertices[3 * triangle + 1]
        ref c = vertices[3 * triangle + 2]
        var normal = cross(b - a, c - a)
        assert_true(dot(normal, a - center) > 0.0)
        # Every triangle lies on one of the six axis-aligned boundary planes.
        var boundary_face = False
        for axis in range(3):
            boundary_face |= (
                a[axis] == b[axis]
                and b[axis] == c[axis]
                and (a[axis] == minimum[axis] or a[axis] == maximum[axis])
            )
        assert_true(boundary_face)
        area += length(normal) * 0.5
        assert_equal(scene.triangle_surfaces()[triangle].value, surface.value)
    assert_almost_equal(area, Float32(2 * (5 * 2 + 5 * 3 + 2 * 3)))


def test_automatic_gpu_scene_selection_covers_all_geometry_combinations() raises:
    for bits in range(1, 8):
        var builder = SceneBuilder()
        var material = builder.add_lambertian(Color(0.5))
        if bits & 1:
            builder.add_sphere(Point3W(0, 0, -2), 0.5, material)
        if bits & 2:
            builder.add_triangle(
                Point3W(-1, -1, -2),
                Point3W(1, -1, -2),
                Point3W(0, 1, -2),
                material,
            )
        if bits & 4:
            var mesh: List[Point3f32[.LOCAL]] = [
                Point3f32[.LOCAL](-1, -1, -2),
                Point3f32[.LOCAL](1, -1, -2),
                Point3f32[.LOCAL](0, 1, -2),
            ]
            _ = builder.add_triangle_mesh_instance(
                mesh,
                Affine3f32[.LOCAL, .WORLD].identity(),
                compute_bounds(mesh),
                material,
            )
        var data = builder^.finish()
        assert_equal(Int(gpu_rt_scene_kind(data)), bits)


def run_tests[_discovery: Bool = True]() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
