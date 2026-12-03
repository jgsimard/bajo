"""Small analytic scenes, textured instances, and a shared camera."""

from bajo.core.camera import Camera
from bajo.core.aabb import compute_bounds
from bajo.core import Affine3f32, Point3f32, Vec3f32
from bajo.rt.cpu import CpuScene
from bajo.core.color import Color
from bajo.core.texture_filter import TextureSampling
from bajo.rt.material_types import ImageTexture, SurfaceId
from bajo.rt.scene_data import SceneBuilder, SceneData


def _sphere_scene_data() raises -> SceneData:
    var builder = SceneBuilder()
    var matte = builder.add_lambertian(Color(0.5, 0.6, 0.7))
    builder.add_sphere(
        Point3f32[.WORLD](0.0, 0.0, -1.0),
        0.5,
        matte,
    )
    builder.add_sphere(
        Point3f32[.WORLD](0.0, -100.5, -1.0),
        100.0,
        matte,
    )
    return builder^.finish()


def _triangle_scene_data() raises -> SceneData:
    var builder = SceneBuilder()
    var matte = builder.add_lambertian(Color(0.35, 0.65, 0.25))
    builder.add_triangle(
        Point3f32[.WORLD](-1.5, -1.0, -1.0),
        Point3f32[.WORLD](1.5, -1.0, -1.0),
        Point3f32[.WORLD](1.5, 1.0, -1.0),
        matte,
    )
    builder.add_triangle(
        Point3f32[.WORLD](-1.5, -1.0, -1.0),
        Point3f32[.WORLD](1.5, 1.0, -1.0),
        Point3f32[.WORLD](-1.5, 1.0, -1.0),
        matte,
    )
    return builder^.finish()


def _textured_instance_world[
    coated: Bool = False
](sampling: TextureSampling = TextureSampling()) raises -> CpuScene[16, 16]:
    var builder = SceneBuilder()
    var pixels: List[Float32] = [
        0.9,
        0.1,
        0.1,
        0.1,
        0.9,
        0.1,
        0.1,
        0.1,
        0.9,
        0.9,
        0.9,
        0.1,
    ]
    var texture_idx = builder.surfaces.add_image_texture(
        ImageTexture(2, 2, pixels^, sampling=sampling)
    )
    var matte: SurfaceId[1]
    comptime if coated:
        matte = builder.surfaces.add_coated_diffuse(
            Color(0.8, 0.7, 0.6), 0.2, 1.5, texture_idx
        )
    else:
        matte = builder.surfaces.add_lambertian(
            Color(0.8, 0.7, 0.6), texture_idx
        )
    var mesh: List[Point3f32[.LOCAL]] = [
        Point3f32[.LOCAL](-1.25, -1.0, -1.0),
        Point3f32[.LOCAL](1.25, -1.0, -1.0),
        Point3f32[.LOCAL](0.0, 1.0, -1.0),
    ]
    var mesh_idx = builder.add_triangle_mesh_instance(
        mesh,
        Affine3f32[.LOCAL, .WORLD].identity(),
        compute_bounds(mesh),
        matte,
    )
    var normals: List[Float32] = [
        -0.2,
        0.0,
        0.98,
        0.2,
        0.0,
        0.98,
        0.0,
        0.2,
        0.98,
    ]
    var texcoords: List[Float32] = [0.0, 0.0, 1.0, 0.0, 0.5, 1.0]
    builder.triangle_mesh_normals[Int(mesh_idx)] = normals^
    builder.triangle_mesh_texcoords[Int(mesh_idx)] = texcoords^
    return CpuScene[16, 16](builder^.finish())


def _camera() -> Camera:
    return Camera.from_vfov(
        Point3f32[.WORLD](0.0, 0.0, 0.0),
        Point3f32[.WORLD](0.0, 0.0, -1.0),
        Vec3f32[.WORLD](0.0, 1.0, 0.0),
        90.0,
    )
