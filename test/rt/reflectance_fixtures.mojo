"""Textured coated-conductor scenes for RGB and spectral tests."""

from bajo.parser import MemoryAssetLoader
from bajo.parser.pbrt import read_pbrt
from bajo.rt.scene_description import SceneDescription
from test.parser.png_fixtures import _encode


def make_reflectance_scene(
    interface_eta: String = "1.5",
) raises -> SceneDescription:
    var loader = MemoryAssetLoader()
    loader.add_file(
        "main.pbrt",
        """Film "rgb" "integer xresolution" 4 "integer yresolution" 3
Sampler "halton" "integer pixelsamples" 64
Integrator "path" "integer maxdepth" 5
LookAt 0 0 3 0 0 0 0 1 0
Camera "perspective" "float fov" 10
WorldBegin
LightSource "infinite" "rgb L" [1 .8 .6]
Texture "r" "spectrum" "imagemap" "string filename" "r.png"
Material "coatedconductor" "texture reflectance" "r"
 "float conductor.roughness" .15 "float interface.roughness" .1
 "float interface.eta" """
        + interface_eta
        + """
Shape "trianglemesh" "point3 P" [-5 -5 0 5 -5 0 0 5 0]
 "point2 uv" [0 0 1 0 .5 1]
""",
    )
    loader.add_image_file(
        "r.png", _encode([UInt8(0), 64, 128, 192, 192, 128, 64], 2, 1, color=2)
    )
    return read_pbrt("main.pbrt", loader)
