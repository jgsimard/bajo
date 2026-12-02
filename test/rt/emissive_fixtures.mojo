"""Emissive planes and analytic depth-limit scenes."""

from bajo.core.color import Color
from bajo.parser.pbrt import parse_pbrt
from bajo.rt.scene_description import SceneDescription
from bajo.rt.material_types import Integrator


def make_emissive_plane(
    two_sided: Bool = False, back: Bool = False, model: String = "diffuse"
) raises -> SceneDescription:
    var source = """Film "rgb" "integer xresolution" 4 "integer yresolution" 3
Sampler "halton" "integer pixelsamples" 32
Integrator "path" "integer maxdepth" 3
"""
    source += (
        "LookAt 0 0 -1 0 0 0 0 1 0\n" if back else "LookAt 0 0 1 0 0 0 0 1 0\n"
    )
    source += """Camera "perspective" "float fov" 10
WorldBegin
LightSource "infinite" "rgb L" [.4 .2 .1]
"""
    if model == "dielectric":
        source += (
            'Material "dielectric" "float eta" 1.5 "float roughness" .15\n'
        )
    else:
        source += 'Material "' + model + '" "rgb reflectance" [.25 .5 .75]\n'
    source += """
AreaLightSource "diffuse" "rgb L" [.1 .2 .3] "bool twosided" """
    source += '"true"\n' if two_sided else '"false"\n'
    source += """Shape "trianglemesh" "point3 P" [-2 -2 0 2 -2 0 0 2 0]
 "point2 uv" [0 0 1 0 .5 1]
"""
    return parse_pbrt(source)


def make_depth_scene(
    diffuse: Bool = False, miss: Bool = False
) raises -> SceneDescription:
    var source = """Film "rgb" "integer xresolution" 3 "integer yresolution" 2
Sampler "halton" "integer pixelsamples" 8
LookAt 0 0 3 0 0 0 0 1 0
Camera "perspective" "float fov" 5
WorldBegin
LightSource "infinite" "rgb L" [.7 .8 .9]
"""
    if miss:
        source += "Translate 100 0 0\n"
    source += (
        'Material "diffuse" "rgb reflectance" [.25 .5 .75]\n' if diffuse else 'Material "dielectric" "float eta" 1 "float roughness" 0\n'
    )
    source += """AreaLightSource "diffuse" "rgb L" [.1 .2 .3]
Shape "trianglemesh" "point3 P" [-20 -20 2 20 -20 2 0 20 2]
 "point2 uv" [0 0 1 0 .5 1]
"""
    if not diffuse:
        source += """AreaLightSource "diffuse" "rgb L" [.4 .5 .6]
Shape "trianglemesh" "point3 P" [-20 -20 1 20 -20 1 0 20 1]
 "point2 uv" [0 0 1 0 .5 1]
"""
    return parse_pbrt(source)


def depth_scene_expected(depth: Int, diffuse: Bool, miss: Bool) -> Color:
    if miss:
        return Color(0.7, 0.8, 0.9)
    var expected = Color(0.1, 0.2, 0.3)
    if depth > 0 and not diffuse:
        expected += Color(0.4, 0.5, 0.6)
        if depth > 1:
            expected += Color(0.7, 0.8, 0.9)
    return expected
