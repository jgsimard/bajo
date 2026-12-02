"""In-memory loader checking normal maps use linear data decoding."""

from bajo.parser import AssetLoader
from bajo.parser.ply import PlyMesh
from bajo.rt.material_types import ImageTexture


struct _NormalMapLoader(AssetLoader):
    var source: String

    def __init__(out self, source: String):
        self.source = source

    def read_text(self, path: String) raises -> String:
        return self.source

    def read_ply_mesh(self, path: String) raises -> PlyMesh:
        raise Error("unexpected normal-map fixture mesh read")

    def read_image_texture(self, path: String) raises -> ImageTexture:
        raise Error("normal-map fixture must use linear data decoding")

    def read_data_texture(self, path: String) raises -> ImageTexture:
        if path != "scene/normal.png":
            raise Error("incorrect normal-map path: " + path)
        return ImageTexture(1, 1, [0.75, 0.5, 1.0])
