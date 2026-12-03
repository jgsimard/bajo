"""Small scenes with an independently known delta-light irradiance."""

from std.math import pi
from bajo.core import Point3f32, Vec3f32
from bajo.core.color import Color
from bajo.core.camera import Camera
from bajo.rt import SceneBuilder, SceneData, DeltaLight, LightKind, Environment


def delta_camera() -> Camera:
    return Camera.from_vfov(
        Point3f32[.WORLD](0, 0, 3),
        Point3f32[.WORLD](0),
        Vec3f32[.WORLD](0, 1, 0),
        0.001,
    )


def delta_scene(kind: LightKind) raises -> SceneData:
    var light: DeltaLight
    if kind == .point:
        light = DeltaLight.point(Point3f32[.WORLD](0, 0, 2), Color(4 * pi))
    elif kind == .spot:
        light = DeltaLight.spot(
            Point3f32[.WORLD](0, 0, 2), Vec3f32[.WORLD](0, 0, -1), Color(4 * pi)
        )
    else:
        light = DeltaLight.distant(Vec3f32[.WORLD](0, 0, 1), Color(pi))
    var builder = SceneBuilder()
    var matte = builder.add_lambertian(Color(0.8, 0.6, 0.4))
    builder.add_triangle(
        Point3f32[.WORLD](-20, -20, 0),
        Point3f32[.WORLD](20, -20, 0),
        Point3f32[.WORLD](0, 20, 0),
        matte,
    )
    builder.delta_lights.append(light^)
    builder.environment = Environment.black()
    return builder^.finish()


def unit_spectral_scene(point_light: Bool) raises -> SceneData:
    from bajo.rt.spectrum_sources import SpectrumSource

    var builder = SceneBuilder()
    builder.surfaces.spectrum_sources.append(SpectrumSource.constant(1))
    builder.surfaces.spectrum_sources.append(SpectrumSource.constant(4 * pi))
    builder.surfaces.spectrum_sources.append(SpectrumSource.product(0, 1))
    var matte = builder.add_lambertian(Color(1))
    builder.surfaces.albedo_spectra[matte.value[0]] = 0
    builder.add_triangle(
        Point3f32[.WORLD](-20, -20, 0),
        Point3f32[.WORLD](20, -20, 0),
        Point3f32[.WORLD](0, 20, 0),
        matte,
    )
    if point_light:
        builder.delta_lights.append(
            DeltaLight.point(Point3f32[.WORLD](0, 0, 2), Color(0), 2)
        )
        builder.environment = Environment.black()
    else:
        builder.environment = Environment.uniform(Color(1))
        builder.environment.spectrum = 0
    return builder^.finish()
