"""Independent environment components with known summed radiance."""

from std.math import pi
from bajo.core import Point3f32, Affine3f32
from bajo.core.color import Color
from bajo.core.image import ImageTexture
from bajo.core.texture_filter import TextureSampling, TextureFilter
from bajo.rt import SceneBuilder, SceneData, Environment, DeltaLight
from bajo.rt.spectrum_sources import SpectrumSource


def uniform_environments(
    split: Bool, spectral: Bool = False
) raises -> SceneData:
    var builder = SceneBuilder()
    var matte = builder.add_lambertian(Color(1))
    builder.add_triangle(
        Point3f32[.WORLD](-20, -20, 0),
        Point3f32[.WORLD](20, -20, 0),
        Point3f32[.WORLD](0, 20, 0),
        matte,
    )
    builder.surfaces.spectrum_sources.append(SpectrumSource.constant(1))
    if spectral:
        builder.surfaces.albedo_spectra[matte.value[0]] = 0
    builder.set_environment(Environment.black())
    for index in range(3 if split else 1):
        var scale = Float32(1)
        if split:
            scale = Float32(0.2 if index == 0 else 0.3 if index == 1 else 0.5)
        var environment = Environment.uniform(Color(0 if spectral else scale))
        if spectral:
            var constant = UInt32(len(builder.surfaces.spectrum_sources))
            builder.surfaces.spectrum_sources.append(
                SpectrumSource.constant(scale)
            )
            environment.spectrum = constant + 1
            builder.surfaces.spectrum_sources.append(
                SpectrumSource.product(0, constant)
            )
        if index == 0:
            builder.set_environment(environment)
        else:
            builder.add_environment(environment)
    return builder^.finish()


def image_environments(
    filtered: Bool = False, floor: Bool = False, finite: Bool = False
) raises -> SceneData:
    var builder = SceneBuilder()
    var matte = builder.add_lambertian(Color(1))
    if floor:
        builder.add_triangle(
            Point3f32[.WORLD](-20, -20, 0),
            Point3f32[.WORLD](20, -20, 0),
            Point3f32[.WORLD](0, 20, 0),
            matte,
        )
    else:
        builder.add_sphere(Point3f32[.WORLD](100, 0, 0), 1, matte)
    builder.set_environment(Environment.black())
    if finite:
        builder.delta_lights.append(
            DeltaLight.point(Point3f32[.WORLD](0, 0, 2), Color(pi))
        )
    builder.add_environment(Environment.uniform(Color(0.25, 0.5, 0.75)))
    var first = List[Float32]()
    for i in range(8):
        first.extend(
            [Float32(2 if i % 2 == 0 else 0), Float32(i % 2), Float32(0)]
        )
    var second = List[Float32]()
    for i in range(6):
        second.extend(
            [Float32(i % 2), Float32(i % 2), Float32(3 if i % 2 == 0 else 1)]
        )
    var sampling = TextureSampling(
        TextureFilter.ewa if filtered else TextureFilter.point
    )
    var a = builder.surfaces.add_image_texture(
        ImageTexture(4, 2, first^, sampling=sampling)
    )
    var b = builder.surfaces.add_image_texture(
        ImageTexture(2, 3, second^, sampling=sampling)
    )
    var a_to_world = Affine3f32[.LOCAL, .WORLD](
        0, -1, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0
    )
    var a_to_light = Affine3f32[.WORLD, .LOCAL](
        0, 1, 0, 0, -1, 0, 0, 0, 0, 0, 1, 0
    )
    var b_to_world = Affine3f32[.LOCAL, .WORLD](
        1, 0, 0, 0, 0, 0, -1, 0, 0, 1, 0, 0
    )
    var b_to_light = Affine3f32[.WORLD, .LOCAL](
        1, 0, 0, 0, 0, 0, 1, 0, 0, -1, 0, 0
    )
    builder.add_environment(
        Environment.image(a, Color(0.5, 1, 1), a_to_light, a_to_world)
    )
    builder.add_environment(
        Environment.image(b, Color(1, 0.5, 0.25), b_to_light, b_to_world)
    )
    return builder^.finish()


def blackbody_environments() raises -> SceneData:
    from bajo.parser.pbrt import parse_pbrt

    var parsed = parse_pbrt(
        """WorldBegin
LightSource "infinite" "blackbody L" 3000
LightSource "infinite" "blackbody L" 10000 "float scale" 2
Translate 100 0 0
Shape "sphere"
"""
    )
    return parsed^.take_data()


def normalized_planck(nm: Float64, temperature: Float64) -> Float64:
    """Independent double-precision Planck reference; normalization cancels units.
    """
    from std.math import exp
    from bajo.core.sampled_spectrum import cie_xyz

    var total = Float64(0)
    for wavelength in range(360, 831):
        var w = Float64(wavelength)
        total += Float64(cie_xyz(Float32(wavelength)).y) / (
            w * w * w * w * w * (exp(1.438776877e7 / (w * temperature)) - 1)
        )
    return 1 / (
        nm
        * nm
        * nm
        * nm
        * nm
        * (exp(1.438776877e7 / (nm * temperature)) - 1)
        * total
    )
