"""Minified image scenes with independently known spatial averages."""

from bajo.core import AABB, Affine3f32, Point3f32, Vec3f32
from bajo.core.camera import Camera
from bajo.core.color import Color
from bajo.core.image import ImageTexture
from bajo.core.texture_filter import TextureSampling, TextureFilter
from bajo.rt.scene_data import SceneBuilder, SceneData
from bajo.rt.material_types import (
    Environment,
    PrimitiveId,
    NO_TEXTURE,
    MaterialKind,
)
from bajo.bvh.constants import PrimitiveKind
from bajo.rt.opacity import Opacity


def texture_camera() -> Camera:
    return Camera.from_vfov(
        Point3f32[.WORLD](0, 0, 2),
        Point3f32[.WORLD](0),
        Vec3f32[.WORLD](0, 1, 0),
        90,
    )


def make_texture_plane(
    checker: Bool,
    filter: TextureFilter = .ewa,
    opacity: Bool = False,
    material: MaterialKind = .LAMBERTIAN,
    shape: PrimitiveKind = .TRIANGLE_INSTANCE,
) raises -> SceneData:
    var builder = SceneBuilder()
    var pixels = List[Float32]()
    var side = 128 if shape == .TRIANGLE_INSTANCE else 512
    for y in range(side):
        for x in range(side):
            var value = Float32((x + y) & 1) if checker else Float32(0.5)
            pixels.extend([value, value, value])
    var texture = builder.surfaces.add_image_texture(
        ImageTexture(side, side, pixels^, sampling=TextureSampling(filter))
    )
    var texture_index = NO_TEXTURE if opacity else texture
    var matte = builder.surfaces.add_lambertian(Color(1), texture_index)
    if material == .METAL:
        matte = builder.surfaces.add_metal(Color(1), 0, texture_index)
    elif material == .COATED_DIFFUSE:
        matte = builder.surfaces.add_coated_diffuse(
            Color(1), 0.15, 1.5, texture_index=texture_index
        )
    if shape == .SPHERE:
        builder.add_sphere(Point3f32[.WORLD](0), 1, matte)
    elif shape == .TRIANGLE:
        builder.add_triangle(
            Point3f32[.WORLD](-10, -10, 0),
            Point3f32[.WORLD](10, -10, 0),
            Point3f32[.WORLD](0, 10, 0),
            matte,
        )
    else:
        var vertices = List[Point3f32[.LOCAL]](
            [
                Point3f32[.LOCAL](-100, -100, 0),
                Point3f32[.LOCAL](100, -100, 0),
                Point3f32[.LOCAL](0, 100, 0),
            ]
        )
        var bounds = AABB[.LOCAL].invalid()
        for point in vertices:
            bounds.grow(point)
        _ = builder.add_owned_triangle_mesh_instance(
            vertices^,
            List[Float32](),
            List[Float32]([Float32(-25), -25, 25, -25, 0, 25]),
            Affine3f32[.LOCAL, .WORLD].identity(),
            bounds,
            matte,
        )
    if opacity:
        builder.opacity.records[PrimitiveId(shape, 0).value] = Opacity(
            1, texture, 1, 1
        )
    builder.environment = Environment.uniform(Color(1))
    return builder^.finish()


def make_texture_environment(
    checker: Bool, filter: TextureFilter = .ewa
) raises -> SceneData:
    var builder = SceneBuilder()
    var pixels = List[Float32]()
    for y in range(256):
        for x in range(256):
            var value = Float32((x + y) & 1) if checker else Float32(0.5)
            pixels.extend([value, value, value])
    var texture = builder.surfaces.add_image_texture(
        ImageTexture(256, 256, pixels^, sampling=TextureSampling(filter))
    )
    builder.environment = Environment.image(
        texture,
        Color(1),
        Affine3f32[.WORLD, .LOCAL].identity(),
        Affine3f32[.LOCAL, .WORLD].identity(),
    )
    var matte = builder.add_lambertian(Color(0.5))
    # Retain a real scene kind while leaving every camera ray unobstructed.
    builder.add_sphere(Point3f32[.WORLD](100, 0, 0), 1, matte)
    return builder^.finish()
