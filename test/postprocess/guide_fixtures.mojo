"""Cutout geometry used by host and device denoise guide tests."""

from bajo.core import Point3W
from bajo.core.image import ImageTexture
from bajo.rt import SceneBuilder, CpuScene, Color
from bajo.rt.material_types import PrimitiveId, NO_TEXTURE
from bajo.rt.opacity import Opacity


def cutout_world() raises -> CpuScene[16, 16]:
    var builder = SceneBuilder()
    var front = builder.add_lambertian(Color(1, 0, 0))
    var back = builder.add_lambertian(Color(0.2, 0.4, 0.8))
    var normal = builder.surfaces.add_image_texture(
        ImageTexture(1, 1, [0.7, 0.5, 1])
    )
    builder.surfaces.normal_maps[back.value[0]] = normal
    builder.add_sphere(Point3W(0), 1, front)
    builder.add_sphere(Point3W(0, 0, -3), 1, back)
    builder.opacity.records[PrimitiveId(.SPHERE, 0).value] = Opacity(
        0, NO_TEXTURE, 1, 1
    )
    return CpuScene[16, 16](builder^.finish())
