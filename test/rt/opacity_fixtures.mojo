"""Textured opacity and emitter scenes for host/device checks."""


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
