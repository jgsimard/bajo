"""Subpixel light edge for reconstruction filter regressions."""

from bajo.rt.material_types import Integrator
from bajo.core.random import Sampler
from bajo.parser.pbrt import parse_pbrt
from bajo.rt.scene_description import SceneDescription


def make_filter_edge() raises -> SceneDescription:
    return parse_pbrt(
        """Film "rgb" "integer xresolution" 1 "integer yresolution" 1
Sampler "halton" "integer pixelsamples" 4096
Integrator "path" "integer maxdepth" 0
LookAt 0 0 1 0 0 0 0 1 0
Camera "perspective" "float fov" 90
WorldBegin
Material "diffuse" "rgb reflectance" [0 0 0]
AreaLightSource "diffuse" "rgb L" [1 1 1]
Shape "trianglemesh" "point3 P" [1.4 -100 0 100 -100 0 100 100 0 1.4 100 0]
 "integer indices" [0 1 2 0 2 3]
"""
    )
