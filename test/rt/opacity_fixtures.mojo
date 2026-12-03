"""Textured opacity and emitter scenes for host/device checks."""

from bajo.rt.scene_data import SceneData


def _coplanar_textured_source(two_triangles: Bool = True) -> String:
    var source = """WorldBegin
Texture "alpha" "float" "imagemap" "string filename" "alpha.png"
Shape "trianglemesh" "texture alpha" "alpha"
 "point3 P" [0 0 0 1 0 0 0 1 0"""
    source += " 0 0 0 1 0 0 0 1 0]\n" if two_triangles else "]\n"
    source += ' "point2 uv" [.25 .5 .25 .5 .25 .5'
    source += " .75 .5 .75 .5 .75 .5]\n" if two_triangles else "]\n"
    return source


def _textured_emitter_source(uv_u: String, mirrored: Bool = False) -> String:
    var source = """Film "rgb" "integer xresolution" 4 "integer yresolution" 3
Sampler "halton" "integer pixelsamples" 16
Integrator "path" "integer maxdepth" 3
LookAt 0 0 1.8 0 0 0 0 1 0
Camera "perspective" "float fov" 10
WorldBegin
Material "diffuse" "rgb reflectance" [.7 .4 .2]
Shape "trianglemesh" "point3 P" [-10 -10 0 10 -10 0 0 10 0]
 "point2 uv" [0 0 1 0 0 1]
Texture "alpha" "float" "imagemap" "string filename" "alpha.png"
AreaLightSource "diffuse" "rgb L" [4 4 4]
"""
    if mirrored:
        source += "Scale -1 1 1\n"
    source += (
        """Shape "trianglemesh" "texture alpha" "alpha"
 "point3 P" [-1 -1 2 0 1 2 1 -1 2]
 "point2 uv" ["""
        + uv_u
        + " .5 "
        + uv_u
        + " .5 "
        + uv_u
        + " .5]\n"
    )
    return source


def make_filtered_opacity_scene() raises -> SceneData:
    from bajo.rt.scene_data import SceneBuilder
    from bajo.core import Point3f32
    from bajo.core.image import ImageTexture
    from bajo.core.color import Color
    from bajo.core.texture_filter import (
        TextureFilter,
        TextureWrap,
        TextureSampling,
    )
    from bajo.rt.opacity import Opacity
    from bajo.rt.material_types import PrimitiveId, NO_TEXTURE

    var builder = SceneBuilder()
    var matte = builder.add_lambertian(Color(0.5))
    for index in range(6):
        var rgb = List[Float32]()
        var alpha = List[Float32]()
        for y in range(5):
            for x in range(7):
                rgb.extend(
                    [Float32(x & 1), Float32(y & 1), Float32((x + y) & 1)]
                )
                if index < 3:
                    alpha.append(Float32((x + y) & 1))
        var image = ImageTexture(
            7,
            5,
            rgb^,
            alpha^,
            TextureSampling(
                TextureFilter(UInt32(index % 4)),
                TextureWrap(UInt32(index % 3)),
                16,
            ),
        )
        var texture = builder.surfaces.add_image_texture(image^)
        # Two shapes sharing a map must share its uploaded scalar pyramid.
        for copy in range(2):
            var primitive = UInt32(2 * index + copy)
            builder.add_sphere(
                Point3f32[.WORLD](Float32(3 * primitive), 0, 0), 1, matte
            )
            builder.opacity.records[
                PrimitiveId(.SPHERE, primitive).value
            ] = Opacity(0.75, texture, 2, 0.5)
    builder.add_sphere(Point3f32[.WORLD](100, 0, 0), 1, matte)
    builder.opacity.records[PrimitiveId(.SPHERE, 12).value] = Opacity(
        0.4, NO_TEXTURE, 1, 1
    )
    return builder^.finish()
