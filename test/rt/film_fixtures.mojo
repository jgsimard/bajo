"""Film response scenes with complete paths and varying samples."""

from bajo.core import Point3f32, Vec3f32, Affine3f32
from bajo.core.camera import Camera
from bajo.core.color import Color
from bajo.rt import CpuScene, SceneBuilder
from bajo.rt.material_types import Environment, ImageTexture, Integrator
from bajo.rt.scene_description import SceneDescription
from bajo.parser.pbrt import parse_pbrt


def make_film_path() raises -> SceneDescription:
    return parse_pbrt(
        """Film "rgb" "integer xresolution" 3 "integer yresolution" 2
 "float iso" 200 "float maxcomponentvalue" 20
Sampler "halton" "integer pixelsamples" 5
Integrator "path" "integer maxdepth" 2
LookAt 0 0 3 0 0 0 0 1 0
Camera "perspective" "float fov" 5
WorldBegin
LightSource "infinite" "rgb L" [12 0 6]
Material "dielectric" "float eta" 1
AreaLightSource "diffuse" "rgb L" [12 3 6]
Shape "trianglemesh" "point3 P" [-20 -20 2 20 -20 2 0 20 2]
 "point2 uv" [0 0 1 0 .5 1]
AreaLightSource "diffuse" "rgb L" [12 9 0]
Shape "trianglemesh" "point3 P" [-20 -20 1 20 -20 1 0 20 1]
 "point2 uv" [0 0 1 0 .5 1]
"""
    )


def make_varying_film_world() raises -> CpuScene[16, 16]:
    var builder = SceneBuilder()
    var black = builder.add_lambertian(Color(0))
    builder.add_sphere(Point3f32[.WORLD](1000, 0, 0), 1, black)
    var texels: List[Float32] = [
        100,
        2,
        1,
        1,
        2,
        3,
        50,
        20,
        5,
        0.1,
        0.2,
        0.3,
        1,
        2,
        3,
        200,
        10,
        30,
        0.1,
        0.2,
        0.3,
        100,
        30,
        2,
    ]
    var image = builder.surfaces.add_image_texture(ImageTexture(4, 2, texels^))
    builder.set_environment(
        Environment.image(
            image,
            Color(1),
            Affine3f32[.WORLD, .LOCAL].identity(),
            Affine3f32[.LOCAL, .WORLD].identity(),
        )
    )
    return CpuScene[16, 16](builder^.finish())


def film_camera() -> Camera:
    return Camera.from_vfov(
        Point3f32[.WORLD](0),
        Point3f32[.WORLD](0, 0, -1),
        Vec3f32[.WORLD](0, 1, 0),
        120,
    )
