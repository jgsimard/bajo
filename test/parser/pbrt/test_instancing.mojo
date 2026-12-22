"""PBRT object sharing, definition-time bindings and named transforms."""

comptime TEST_FUNCTIONS = __functions_in_module()

from bajo.rt.texture_footprint import TextureRayContext
from std.math import abs
from std.tempfile import TemporaryDirectory
from std.testing import assert_equal, assert_true, assert_almost_equal
from bajo.core import Point3f32, Vec3f32, Rayf32
from bajo.parser import MemoryAssetLoader
from bajo.parser.asset_loader import AssetLoader
from bajo.parser.ply import PlyMesh
from bajo.parser.pbrt import parse_pbrt, read_pbrt, read_pbrt_camera, PbrtError
from bajo.rt import CpuScene, ImageTexture
from bajo.rt.material_types import PrimitiveId
from bajo.rt.media import SceneMedia
from bajo.rt.cpu.rgb import render_wavefront
from test.parser.pbrt_fixtures import _triangle_ply
from test.parser.instancing_fixtures import object_scene, expanded_scene


struct _CountingPlyLoader[origin: MutOrigin](AssetLoader):
    var source: MemoryAssetLoader
    var calls: MutSpan[Int, Self.origin]

    def __init__(
        out self,
        var source: MemoryAssetLoader,
        calls: MutSpan[Int, Self.origin],
    ):
        self.source = source^
        self.calls = calls

    def read_text(self, path: String) raises -> String:
        return self.source.read_text(path)

    def read_ply_mesh(self, path: String) raises -> PlyMesh:
        self.calls[0] += 1
        return self.source.read_ply_mesh(path)

    def read_image_texture(self, path: String) raises -> ImageTexture:
        return self.source.read_image_texture(path)


def test_inline_object_shares_geometry_and_captures_definition_material_and_transform() raises:
    var scene = parse_pbrt(
        """WorldBegin
Material "diffuse" "rgb reflectance" [.8 .1 .1]
Translate 1 0 0
ObjectBegin "patch"
    Translate 2 0 0
    Material "diffuse" "rgb reflectance" [.1 .8 .1]
    Shape "trianglemesh" "point3 P" [0 0 0 1 0 0 0 1 0]
ObjectEnd
Shape "sphere" "float radius" .1
CoordSysTransform "world"
ObjectInstance "patch"
Translate 5 0 0
Material "diffuse" "rgb reflectance" [.1 .1 .8]
ObjectInstance "patch"
"""
    )
    assert_equal(len(scene.data.triangle_meshes()), 1)
    assert_equal(len(scene.data.triangle_vertices()), 0)
    assert_equal(len(scene.data.triangle_instances()), 2)
    assert_equal(len(scene.data.spheres()), 1)
    assert_almost_equal(scene.data.spheres()[0].center.x, 1)
    for index in range(2):
        ref instance = scene.data.triangle_instances()[index]
        assert_equal(instance.blas_idx, UInt32(0))
        assert_almost_equal(instance.transform.tx, Float32(3 + 5 * index))
        var surface = scene.data.triangle_instance_surfaces()[index].copy()
        var color = (
            scene.data.surfaces().lambertians[Int(surface.index())].albedo
        )
        assert_almost_equal(color.y, 0.8)
    var sphere_surface = scene.data.sphere_surfaces()[0].copy()
    assert_almost_equal(
        scene.data.surfaces().lambertians[Int(sphere_surface.index())].albedo.x,
        0.8,
    )
    var world = CpuScene[16, 16](scene^.take_data())
    for x in [Float32(3.25), 8.25]:
        var hit = world.trace_surface(
            Rayf32[.world](
                Point3f32[.world](x, 0.25, 1), Vec3f32[.world](0, 0, -1)
            ),
            texture_context=TextureRayContext[
                type_of(
                    Rayf32[.world](
                        Point3f32[.world](x, 0.25, 1), Vec3f32[.world](0, 0, -1)
                    )
                ).length,
                _,
            ](),
        )
        assert_true(hit.hit[0])
        assert_almost_equal(hit.t, 1)


def test_objects_preserve_uvs_and_normals_under_mirrored_nonuniform_mesh_transforms() raises:
    var scene = parse_pbrt(
        """WorldBegin
ObjectBegin "patch"
    Translate 1 2 0
    ReverseOrientation
    Shape "trianglemesh" "point3 P" [0 0 0 1 0 0 0 1 0]
      "normal N" [.6 0 .8 .6 0 .8 .6 0 .8]
      "point2 uv" [0 0 1 0 0 1]
ObjectEnd
Translate 10 0 0
Scale -2 3 1
ObjectInstance "patch"
"""
    )
    assert_equal(len(scene.data.triangle_mesh_normals()[0]), 9)
    assert_equal(len(scene.data.triangle_mesh_texcoords()[0]), 6)
    assert_almost_equal(scene.data.triangle_instances()[0].bounds._min.x, 6)
    assert_almost_equal(scene.data.triangle_instances()[0].bounds._max.y, 9)
    var world = CpuScene[16, 16](scene^.take_data())
    var hit = world.trace_surface(
        Rayf32[.world](
            Point3f32[.world](7.5, 6.75, 2), Vec3f32[.world](0, 0, -1)
        ),
        texture_context=TextureRayContext[
            type_of(
                Rayf32[.world](
                    Point3f32[.world](7.5, 6.75, 2), Vec3f32[.world](0, 0, -1)
                )
            ).length,
            _,
        ](),
    )
    assert_true(hit.hit[0])
    assert_almost_equal(hit.uv_u, 0.25)
    assert_almost_equal(hit.uv_v, 0.25)
    assert_almost_equal(abs(hit.normal.x), 0.35112344, atol=1e-6)
    assert_almost_equal(abs(hit.normal.z), 0.93632918, atol=1e-6)


def test_multi_shape_sphere_object_and_unused_definitions_do_not_add_world_geometry() raises:
    var scene = parse_pbrt(
        """WorldBegin
ObjectBegin "unused"
    Translate 100 0 0
    Shape "sphere"
ObjectEnd
ObjectBegin "pair"
    Translate 1 0 0
    Shape "sphere" "float radius" .5
    Translate 2 0 0
    ReverseOrientation
    Shape "sphere" "float radius" .5
ObjectEnd
Scale 2 2 2
ObjectInstance "pair"
"""
    )
    assert_equal(len(scene.data.spheres()), 2)
    assert_almost_equal(scene.data.spheres()[0].center.x, 2)
    assert_almost_equal(scene.data.spheres()[1].center.x, 6)
    assert_almost_equal(scene.data.spheres()[0].radius, 1)
    assert_almost_equal(scene.data.spheres()[1].radius, -1)


def test_object_instances_retain_opacity_emission_and_medium_bindings() raises:
    var scene = parse_pbrt(
        """WorldBegin
MakeNamedMedium "fog" "string type" "homogeneous" "rgb sigma_a" [.2 .3 .4]
ObjectBegin "lamp"
    Material "diffuse" "rgb reflectance" [.2 .4 .6]
    AreaLightSource "diffuse" "rgb L" [2 3 4] "bool twosided" true
    MediumInterface "fog" ""
    Shape "sphere" "float alpha" .3
    Shape "trianglemesh" "point3 P" [0 0 2 1 0 2 0 1 2] "float alpha" .4
ObjectEnd
ObjectInstance "lamp"
Translate 4 0 0
ObjectInstance "lamp"
Translate 4 0 0
Shape "sphere"
"""
    )
    assert_equal(len(scene.data.spheres()), 3)
    assert_equal(len(scene.data.triangle_instances()), 2)
    assert_equal(len(scene.data.opacity().records), 4)
    assert_equal(len(scene.data.emission().records), 4)
    assert_equal(len(scene.data.lights().records), 4)
    for index in range(2):
        var sphere = PrimitiveId(.sphere, UInt32(index + 1))
        var mesh = PrimitiveId(.triangle_instance, UInt32(index))
        assert_almost_equal(
            scene.data.opacity().records[sphere.value].scale, 0.3
        )
        assert_almost_equal(scene.data.opacity().records[mesh.value].scale, 0.4)
        assert_almost_equal(
            scene.data.emission().records[sphere.value].radiance.z, 4
        )
        assert_true(scene.data.emission().records[mesh.value].two_sided)
        assert_equal(
            SceneMedia.boundary(scene.data.media().spheres, index + 1),
            UInt32(1),
        )
        assert_equal(
            SceneMedia.boundary(scene.data.media().instances, index), UInt32(1)
        )
    assert_equal(SceneMedia.boundary(scene.data.media().spheres, 0), UInt32(0))


def test_forward_object_reference_and_empty_object_are_supported() raises:
    var scene = parse_pbrt(
        """WorldBegin
Translate 3 0 0
ObjectInstance "sphere"
Identity
ObjectBegin "empty"
ObjectEnd
ObjectInstance "empty"
ObjectBegin "sphere"
    Shape "sphere"
ObjectEnd
"""
    )
    assert_equal(len(scene.data.spheres()), 1)
    assert_almost_equal(scene.data.spheres()[0].center.x, 3)


def test_included_objects_and_coordinate_systems_share_a_cached_ply_asset() raises:
    var memory = MemoryAssetLoader()
    memory.add_file(
        "scene/main.pbrt",
        """WorldBegin
Include "parts/object.pbrt"
CoordSysTransform "anchor"
ObjectInstance "mesh"
Translate 4 0 0
ObjectInstance "mesh"
""",
    )
    memory.add_file(
        "scene/parts/object.pbrt",
        """AttributeBegin
Translate 1 0 0
CoordinateSystem "anchor"
ObjectBegin "mesh"
    Shape "plymesh" "string filename" "triangle.ply"
ObjectEnd
AttributeEnd
""",
    )
    memory.add_ply_file("scene/parts/triangle.ply", _triangle_ply())
    var calls = List[Int](length=1, fill=0)
    var loader = _CountingPlyLoader(memory^, calls)
    var scene = read_pbrt("scene/main.pbrt", loader)
    assert_equal(calls[0], 1)
    assert_equal(len(scene.data.triangle_meshes()), 1)
    assert_equal(len(scene.data.triangle_instances()), 2)
    assert_almost_equal(scene.data.triangle_instances()[0].bounds._min.x, 2)
    assert_almost_equal(scene.data.triangle_instances()[1].bounds._min.x, 6)


def test_deferred_filesystem_ply_object_bounds_are_rebuilt_for_each_placement() raises:
    with TemporaryDirectory() as directory:
        with open(directory + "/triangle.ply", "w") as output:
            output.write_bytes(_triangle_ply())
        with open(directory + "/scene.pbrt", "w") as output:
            output.write(
                """WorldBegin
ObjectBegin "mesh"
    Shape "plymesh" "string filename" "triangle.ply"
ObjectEnd
ObjectInstance "mesh"
Translate 4 0 0
ObjectInstance "mesh"
"""
            )
        var scene = read_pbrt(directory + "/scene.pbrt")
        assert_equal(len(scene.data.triangle_meshes()), 1)
        assert_almost_equal(scene.data.triangle_instances()[0].bounds._max.x, 1)
        assert_almost_equal(scene.data.triangle_instances()[1].bounds._min.x, 4)
        assert_almost_equal(scene.data.triangle_instances()[1].bounds._max.x, 5)


def test_named_coordinate_systems_are_global_snapshots_and_can_be_redefined() raises:
    var scene = parse_pbrt(
        """WorldBegin
Translate 1 0 0
CoordinateSystem "saved"
AttributeBegin
    Translate 2 0 0
    CoordinateSystem "saved"
AttributeEnd
Translate 10 0 0
CoordSysTransform "saved"
Shape "sphere"
CoordSysTransform "world"
Shape "sphere"
"""
    )
    assert_equal(len(scene.data.spheres()), 2)
    assert_almost_equal(scene.data.spheres()[0].center.x, 3)
    assert_almost_equal(scene.data.spheres()[1].center.x, 0)


def test_named_camera_system_matches_full_and_camera_only_readers() raises:
    var loader = MemoryAssetLoader()
    loader.add_file(
        "scene/main.pbrt",
        """Translate 2 3 4
CoordinateSystem "view"
Identity
Include "camera.pbrt"
WorldBegin
CoordSysTransform "camera"
Shape "sphere"
""",
    )
    loader.add_file(
        "scene/camera.pbrt", 'CoordSysTransform "view"\nCamera "perspective"'
    )
    var scene = read_pbrt("scene/main.pbrt", loader)
    var camera = read_pbrt_camera("scene/main.pbrt", loader)
    assert_almost_equal(scene.camera.origin.x, -2)
    assert_almost_equal(scene.camera.origin.y, -3)
    assert_almost_equal(scene.camera.origin.z, -4)
    assert_almost_equal(camera.origin.x, scene.camera.origin.x)
    assert_almost_equal(camera.origin.y, scene.camera.origin.y)
    assert_almost_equal(camera.origin.z, scene.camera.origin.z)
    assert_almost_equal(scene.data.spheres()[0].center.x, -2)
    assert_almost_equal(scene.data.spheres()[0].center.y, -3)
    assert_almost_equal(scene.data.spheres()[0].center.z, -4)


def test_declared_camera_and_its_named_system_are_unchanged_by_later_look_at() raises:
    var loader = MemoryAssetLoader()
    loader.add_file(
        "scene.pbrt",
        """LookAt 0 0 5 0 0 0 0 1 0
Camera "perspective"
LookAt 0 0 10 0 0 0 0 1 0
WorldBegin
CoordSysTransform "camera"
Shape "sphere"
""",
    )
    var scene = read_pbrt("scene.pbrt", loader)
    var camera = read_pbrt_camera("scene.pbrt", loader)
    assert_almost_equal(scene.camera.origin.z, 5)
    assert_almost_equal(camera.origin.z, 5)
    assert_almost_equal(scene.data.spheres()[0].center.z, 5)


def test_invalid_object_and_coordinate_directives_report_typed_source_locations() raises:
    for text, directive, line in [
        (String('ObjectBegin "x"'), String("ObjectBegin"), 1),
        ('ObjectInstance "x"', "ObjectInstance", 1),
        ("WorldBegin\nObjectEnd", "ObjectEnd", 2),
        ('WorldBegin\nObjectBegin "x"', "ObjectBegin", 2),
        ('WorldBegin\nObjectBegin "x"\nObjectBegin "y"', "ObjectBegin", 3),
        (
            'WorldBegin\nObjectBegin "x"\nObjectEnd\nObjectBegin "x"',
            "ObjectBegin",
            4,
        ),
        (
            'WorldBegin\nObjectBegin "x"\nObjectInstance "x"',
            "ObjectInstance",
            3,
        ),
        ('WorldBegin\nObjectInstance "missing"', "ObjectInstance", 2),
        (
            'WorldBegin\nObjectBegin "x"\nAttributeBegin\nObjectEnd',
            "ObjectEnd",
            4,
        ),
        ('WorldBegin\nObjectBegin "x"\nAttributeEnd', "AttributeEnd", 3),
        (
            "WorldBegin\nAttributeBegin\nTransformBegin\nAttributeEnd",
            "AttributeEnd",
            4,
        ),
        ("WorldBegin\nObjectBegin x", "ObjectBegin", 2),
        ("CoordinateSystem x", "CoordinateSystem", 1),
        ('WorldBegin\nCoordSysTransform "missing"', "CoordSysTransform", 2),
        (
            (
                'WorldBegin\nObjectBegin "x"\nShape "sphere"\nObjectEnd\nScale'
                ' 0 1 1\nObjectInstance "x"'
            ),
            "ObjectInstance",
            6,
        ),
    ]:
        var caught = False
        try:
            _ = parse_pbrt(text, "objects.pbrt")
        except PbrtError as error:
            caught = True
            assert_true(error.kind == .invalid_input, String(error))
            assert_equal(error.path, "objects.pbrt")
            assert_equal(error.directive, directive)
            assert_equal(error.line, line)
        assert_true(caught, text)


def test_unknown_object_in_include_retains_its_instance_source() raises:
    var loader = MemoryAssetLoader()
    loader.add_file("scene/main.pbrt", 'WorldBegin\nInclude "objects.pbrt"')
    loader.add_file(
        "scene/objects.pbrt", '# missing object\nObjectInstance "missing"'
    )
    var caught = False
    try:
        _ = read_pbrt("scene/main.pbrt", loader)
    except PbrtError as error:
        caught = True
        assert_true(error.kind == .invalid_input)
        assert_equal(error.path, "scene/objects.pbrt")
        assert_equal(error.line, 2)
        assert_equal(error.directive, "ObjectInstance")
    assert_true(caught)


def test_nonuniform_sphere_object_placements_fail_explicitly() raises:
    for transform in [
        String("Scale 1 2 1"),
        "Transform [1 0 0 0 .6 .8 0 0 0 0 1 0 0 0 0 1]",
    ]:
        var caught = False
        try:
            _ = parse_pbrt(
                String(
                    t'WorldBegin\nObjectBegin "sphere"\nShape'
                    t' "sphere"\nObjectEnd\n{transform}\nObjectInstance'
                    t' "sphere"'
                ),
                "sphere.pbrt",
            )
        except PbrtError as error:
            caught = True
            assert_true(error.kind == .unsupported_feature)
            assert_equal(error.directive, "ObjectInstance")
            assert_equal(error.line, 6)
        assert_true(caught)


def test_shared_object_render_matches_explicit_mesh_placements_on_cpu() raises:
    var parsed = parse_pbrt(object_scene)
    var explicit = parse_pbrt(expanded_scene)
    assert_equal(len(parsed.data.triangle_meshes()), 1)
    assert_equal(len(parsed.data.triangle_instances()), 2)
    var settings = parsed.settings.copy()
    var camera = parsed.camera
    var world = CpuScene[16, 16](parsed^.take_data())
    var expected_world = CpuScene[16, 16](explicit^.take_data())
    comptime for width in [1, 4]:
        var actual = render_wavefront[.normals, width, 64, False](
            settings, camera, world
        )
        var expected = render_wavefront[.normals, width, 64, False](
            settings, camera, expected_world
        )
        var energy: Float32 = 0
        for index in range(len(actual.pixels)):
            for channel in range(3):
                assert_almost_equal(
                    actual.pixels[index][channel],
                    expected.pixels[index][channel],
                    atol=1e-6,
                )
            energy += actual.pixels[index].max_component()
        assert_true(energy > 0)
