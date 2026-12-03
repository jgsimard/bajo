"""Optical paths and attributed meshes for specular footprint regressions."""

from bajo.core import AABB, Affine3f32, Point3f32, Vec3f32
from bajo.core.camera import Camera
from bajo.core.image import ImageTexture
from bajo.core.color import Color
from bajo.core.texture_filter import TextureSampling
from bajo.rt import SceneBuilder, SceneData
from bajo.rt.material_types import Environment
from bajo.rt.spectrum_sources import SpectrumSource


def specular_camera() -> Camera:
    return Camera.from_vfov(
        Point3f32[.WORLD](0, 0, 3),
        Point3f32[.WORLD](0),
        Vec3f32[.WORLD](0, 1, 0),
        95,
    )


def reflected_camera() -> Camera:
    var camera = specular_camera()
    camera.origin.z = -camera.origin.z
    camera.forward.z = -camera.forward.z
    camera.right.z = -camera.right.z
    camera.up.z = -camera.up.z
    camera.defocus_disk_u.z = -camera.defocus_disk_u.z
    camera.defocus_disk_v.z = -camera.defocus_disk_v.z
    return camera


def specular_scene(
    glass: Bool,
    checker: Bool = False,
    curved: Bool = False,
    reference: Bool = False,
    noise: Bool = False,
    normal_map: Bool = False,
) raises -> SceneData:
    var builder = SceneBuilder()
    var pixels = List[Float32]()
    var width = 64 if noise else 512
    var height = width // 2
    for y in range(height):
        for x in range(width):
            var value = Float32((x + y) & 1) if checker else Float32(0.5)
            if noise:
                value = (
                    Float32(((x * 1367) ^ (y * 257) ^ (x * y * 7)) % 127) / 126
                )
            pixels.extend([value, value * 0.8, value * 0.6])
    var texture = builder.surfaces.add_image_texture(
        ImageTexture(width, height, pixels^, sampling=TextureSampling(.ewa))
    )
    builder.environment = Environment.image(
        texture,
        Color(1),
        Affine3f32[.WORLD, .LOCAL].identity(),
        Affine3f32[.LOCAL, .WORLD].identity(),
    )
    var material = builder.add_dielectric(1.5) if glass else builder.add_metal(
        Color(1), 0
    )
    if not glass:
        var source = UInt32(len(builder.surfaces.spectrum_sources))
        builder.surfaces.spectrum_sources.append(SpectrumSource.constant(1))
        builder.surfaces.albedo_spectra[material.value[0]] = source
    if normal_map:
        var normals = List[Float32]()
        for y in range(16):
            for x in range(16):
                normals.extend(
                    [
                        Float32(0.5) + 0.1 * Float32(x) / 15,
                        0.5 + 0.1 * Float32(y) / 15,
                        1,
                    ]
                )
        var normal_texture = builder.surfaces.add_image_texture(
            ImageTexture(16, 16, normals^)
        )
        builder.surfaces.normal_maps[material.value[0]] = normal_texture
    if curved:
        builder.add_sphere(Point3f32[.WORLD](0), 1, material)
    else:
        var offset = Float32(1000) if reference else Float32(0)
        builder.add_triangle(
            Point3f32[.WORLD](-100 + offset, -100, 0),
            Point3f32[.WORLD](100 + offset, -100, 0),
            Point3f32[.WORLD](offset, 100, 0),
            material,
        )
    return builder^.finish()


def attributed_specular_mesh(
    mirrored: Bool, normal_map: Bool = False
) raises -> SceneData:
    var builder = SceneBuilder()
    var material = builder.add_metal(Color(1), 0)
    _ = builder.surfaces.add_image_texture(
        ImageTexture(2, 2, List[Float32](length=12, fill=0.5))
    )
    if normal_map:
        var pixels: List[Float32] = [
            0.45,
            0.5,
            1,
            0.6,
            0.5,
            1,
            0.45,
            0.6,
            1,
            0.6,
            0.6,
            1,
        ]
        var normal_texture = builder.surfaces.add_image_texture(
            ImageTexture(2, 2, pixels^)
        )
        builder.surfaces.normal_maps[material.value[0]] = normal_texture
    var vertices: List[Point3f32[.LOCAL]] = [
        Point3f32[.LOCAL](-2, -2, 0),
        Point3f32[.LOCAL](2, -2, 0),
        Point3f32[.LOCAL](0, 2, 0),
    ]
    var normals: List[Float32] = [-0.2, 0, 1, 0.3, 0.1, 1, 0, 0.4, 1]
    # A rank-one UV chart must not erase the normal's second spatial gradient.
    var uv: List[Float32] = [0, 0, 1, 0, 0, 0]
    var bounds = AABB[.LOCAL].invalid()
    for point in vertices:
        bounds.grow(point)
    var transform = Affine3f32[.LOCAL, .WORLD].identity()
    transform.m00 = -2 if mirrored else 2
    transform.m01 = 0.3
    transform.m11 = 0.7
    transform.m22 = 1.3
    _ = builder.add_owned_triangle_mesh_instance(
        vertices^, normals^, uv^, transform, bounds, material
    )
    builder.environment = Environment.uniform(Color(1))
    return builder^.finish()
