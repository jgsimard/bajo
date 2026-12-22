"""Spectral authoring, physical sensors and complete CPU transport."""

comptime TEST_FUNCTIONS = __functions_in_module()

from bajo.rt.texture_path_state import TexturePathView
from bajo.rt.filter import FilterView
from std.builtin.globals import global_constant
from std.math import abs
from std.testing import (
    assert_equal,
    assert_true,
    assert_almost_equal,
    assert_raises,
)
from bajo.core import Vec3, Point3f32, Affine3f32, dot
from bajo.core.camera import Camera
from bajo.core.image import ImageTexture
from bajo.core.color import Color
from bajo.core.sampled_spectrum import (
    SampledSpectrum,
    SampledWavelengths,
    cie_xyz,
)
from bajo.core.rgb_spectrum import RgbSpectrumView
from bajo.core.optics import fresnel_conductor
from bajo.parser.pbrt import parse_pbrt
from bajo.rt.cpu.scene import CpuScene
from bajo.rt.cpu.wavefront import (
    render_wavefront,
    render_wavefront_configured,
    CpuWavefrontWorkspace,
)
from bajo.rt.cpu.spectral_resources import CpuSpectralResources
from bajo.rt.render_types import RenderSettings
from bajo.rt.scene_data import SceneBuilder
from bajo.rt.material_types import Environment, Integrator
from bajo.rt.film import FilmResponse
from bajo.rt.sensor import sensor_to_xyz, canon_sensor_sample
from bajo.rt.spectrum_sources import blackbody_spectrum, SpectrumSource

# Independent NumPy references computed from the original PBRT sources.
# Original spectrum.cpp SHA-256: 4c907c7655ad5431bd2797692b963ac34bc6a533c7a053a16e6988aea03c750b
# Original film.cpp SHA-256: 745740d09fe985eba62874712df982746eb132b0e3a76ade72310b6bb790192c
comptime SENSOR_REFERENCE_TEMPERATURES: Array[Float32, 3] = [3200, 6500, 9000]
comptime SENSOR_REFERENCE_MATRICES: Array[Array[Float64, 9], 3] = [
    [
        1.15905727171846,
        0.158794873070181,
        0.433626412785519,
        0.26949683883968,
        1.32111079632277,
        -0.516104029635075,
        0.138457570445982,
        -1.13128503548223,
        4.6556286197457,
    ],
    [
        1.88637526748162,
        -0.0690457916557337,
        0.248101644982663,
        0.744239312163809,
        0.967555885355727,
        -0.400997738799006,
        0.178473417622179,
        -0.582058265487783,
        2.06636051444375,
    ],
    [
        2.12237400141953,
        -0.123481317692531,
        0.218666541002477,
        0.908458359710631,
        0.882968372122977,
        -0.36244346512294,
        0.164383137965073,
        -0.472991190629949,
        1.65277381629226,
    ],
]
comptime CANON_REFERENCE_SAMPLE = Color(
    0.844700267604, 3.53093047806, 3.36564651765
)

comptime ANALYTICAL_DISPERSIVE_ABSORPTION = Color(
    0.562153081528, 0.533530727064, 0.634357256217
)
comptime ANALYTICAL_CONDUCTOR_FRESNEL = SIMD[.float32, 4](
    0.940831565476, 0.850699950995, 0.237057430566, 0.139974757253
)


def test_spectral_conductor_fresnel_matches_independent_complex_reference() raises:
    comptime for width in [1, 4, 16]:
        var fresnel = fresnel_conductor(
            SIMD[.float32, width](0.6),
            SampledSpectrum[width](0.18, 0.35, 1.4, 1.8),
            SampledSpectrum[width](3.4, 2.8, 1.1, 0.5),
        )
        for channel in range(4):
            for lane in range(width):
                assert_almost_equal(
                    fresnel[channel][lane],
                    ANALYTICAL_CONDUCTOR_FRESNEL[channel],
                    atol=1e-6,
                )


def test_measured_canon_sensor_and_calibration_match_original_source_references() raises:
    ref temperatures = global_constant[SENSOR_REFERENCE_TEMPERATURES]()
    ref matrices = global_constant[SENSOR_REFERENCE_MATRICES]()
    for index in range(3):
        var matrix = sensor_to_xyz(.canon_eos_5d_mkiv, temperatures[index])
        for row in range(3):
            for column in range(3):
                assert_almost_equal(
                    matrix[row][column],
                    matrices[index][3 * row + column],
                    atol=2e-5,
                )
    comptime for width in [1, 4, 16]:
        var wavelengths = SampledWavelengths[width](
            SampledSpectrum[width](360, 460.3, 550.7, 830),
            SampledSpectrum[width](0.1, 0.2, 0.3, 0.4),
        )
        var response = canon_sensor_sample(
            SampledSpectrum[width](2, 3, 5, 7), wavelengths
        )
        for lane in range(width):
            for channel in range(3):
                assert_almost_equal(
                    response[channel][lane],
                    CANON_REFERENCE_SAMPLE[channel],
                    atol=2e-6,
                )
        wavelengths.pdf = SampledSpectrum[width]()
        assert_equal(
            canon_sensor_sample(
                SampledSpectrum[width](1), wavelengths
            ).max_component()[0],
            Float32(0),
        )


def test_eos_100d_uses_its_measured_response_and_extends_endpoints() raises:
    # Original PBRT measurements, including the interpolated 385 nm midpoint.
    # fmt: off
    comptime wavelengths_nm: Array[Float32, 6] = [359, 360, 385, 520, 830, 831]
    comptime responses: Array[Color, 6] = [
        Color(0),
        Color(0.0010345341, 0.0013633471, 0.0011342563),
        Color(0.00101388115, 0.0012130233, 0.00160826935),
        Color(0.1005428337, 1, 0.2620715353),
        Color(0.0014271278),
        Color(0),
    ]
    # fmt: on
    var nm = materialize[wavelengths_nm]()
    var expected = materialize[responses]()
    comptime for width in [1, 4, 16]:
        for index in range(len(nm)):
            var wavelengths = SampledWavelengths[width](
                SampledSpectrum[width](nm[index], 0, 0, 0),
                SampledSpectrum[width](1),
            )
            var response = canon_sensor_sample(
                SampledSpectrum[width](4, 0, 0, 0), wavelengths, .canon_eos_100d
            )
            for lane in range(width):
                for channel in range(3):
                    assert_almost_equal(
                        response[channel][lane],
                        expected[index][channel],
                        atol=1e-7,
                    )
            wavelengths.pdf = SampledSpectrum[width]()
            assert_equal(
                canon_sensor_sample(
                    SampledSpectrum[width](1), wavelengths, .canon_eos_100d
                ).max_component()[0],
                Float32(0),
            )


def test_complete_sample_uses_final_hero_pdf_before_sensor_clamping() raises:
    var film = FilmResponse(2, max_component_value=3)
    film.use_cie1931()
    var wavelengths = SampledWavelengths[1].visible(0.3)
    var old_pdf = wavelengths.pdf.s0
    var earlier = SampledSpectrum[1](100, 20, 30, 40)
    wavelengths.terminate_secondary(True)
    wavelengths.terminate_secondary(True)
    var complete = earlier + SampledSpectrum[1](2, 0, 0, 0)
    var rgb = film.apply_spectral_sample(complete, wavelengths)
    var sensor = cie_xyz(wavelengths.lambda_nm.s0) * (102 * 2 / old_pdf)
    sensor = sensor * (3 / sensor.max_component())
    var expected = Color(
        dot(film.xyz_red, sensor),
        dot(film.xyz_green, sensor),
        dot(film.xyz_blue, sensor),
    )
    for channel in range(3):
        assert_almost_equal(rgb[channel], expected[channel], atol=2e-6)


def test_authored_spectral_products_and_blackbodies_are_retained() raises:
    var parsed = parse_pbrt(
        'Texture "a" "spectrum" "constant" "rgb value" [.2 .4 .8] Texture "b"'
        ' "spectrum" "constant" "spectrum value" [360 .1 830 .9] Texture "ab"'
        ' "spectrum" "scale" "texture tex" "a" "texture scale" "b" WorldBegin'
        ' Material "diffuse" "texture reflectance" "ab" Shape "sphere"'
    )
    var resources = CpuSpectralResources(parsed.data.surfaces())
    ref surfaces = parsed.data.surfaces()
    var source = surfaces.albedo_spectra[
        parsed.data.sphere_surfaces()[0].value[0]
    ]
    assert_true(
        surfaces.spectrum_sources[Int(source)].kind == SpectrumSource.PRODUCT
    )
    var wavelengths = SampledWavelengths[1](
        SampledSpectrum[1](400, 500, 600, 700), SampledSpectrum[1](1)
    )
    var value = resources.view().sample(
        source, wavelengths, RgbSpectrumView.ALBEDO
    )
    var rgb = resources.rgb.view().sample(
        Color(0.2, 0.4, 0.8), wavelengths, RgbSpectrumView.ALBEDO
    )
    for channel in range(4):
        var curve = 0.1 + 0.8 * (wavelengths.lambda_nm[channel] - 360) / 470
        assert_almost_equal(value[channel], rgb[channel] * curve, atol=1e-6)
    var peak = Float32(2.8977721e6 / 6500)
    wavelengths.lambda_nm = SampledSpectrum[1](peak)
    assert_almost_equal(
        blackbody_spectrum(SIMD[.float32, 1](6500), wavelengths).s0,
        Float32(1),
        atol=2e-5,
    )
    _ = resources^


def test_spectral_scattering_between_legacy_wavelengths_is_rejected() raises:
    with assert_raises(contains="scattering"):
        _ = parse_pbrt(
            'WorldBegin MakeNamedMedium "bad" "string type" "homogeneous"'
            ' "spectrum sigma_s" [400 0 405 1 410 0] Shape "sphere"'
        )
    with assert_raises(contains="constant"):
        _ = parse_pbrt(
            'WorldBegin Material "coateddiffuse" "spectrum eta" [360 1.6 830'
            ' 1.4] Shape "sphere"'
        )


def test_reused_workspace_refreshes_bindings_for_replaced_scene() raises:
    var workspace = CpuWavefrontWorkspace[4, .mis]()
    for iteration in range(2):
        var light = String("360 .8 830 .2") if iteration == 0 else String(
            "360 .2 830 .9"
        )
        var scene = parse_pbrt(
            'Film "rgb" "integer xresolution" [2] "integer yresolution" [2]'
            ' Sampler "zsobol" "integer pixelsamples" [64] WorldBegin'
            ' LightSource "infinite" "spectrum L" ['
            + light
            + '] Translate 100 0 0 Shape "sphere"'
        )
        var settings = scene.settings.copy()
        settings.color_mode = .spectral
        settings.max_depth = 0
        var camera = scene.camera
        var world = CpuScene[16, 16](scene^.take_data())
        var reused = render_wavefront_configured[
            .auto_coherent,
            .mis,
            4,
            1024,
            False,
            .task_partitions,
            16,
            16,
            16,
            8,
            4,
        ](settings, camera, world, workspace)
        var fresh = render_wavefront[.mis, 4, PARALLEL=False](
            settings, camera, world
        )
        for channel in range(3):
            assert_almost_equal(
                reused.pixels[0][channel], fresh.pixels[0][channel], atol=1e-6
            )
        var invalid = SceneBuilder()
        var material = invalid.add_lambertian(Color(1))
        invalid.add_sphere(Point3f32[.world](100, 0, 0), 1, material)
        invalid.surfaces.spectrum_sources.append(SpectrumSource.product(99, 99))
        var invalid_world = CpuScene[16, 16](invalid^.finish())
        with assert_raises(contains="earlier sources"):
            _ = render_wavefront_configured[
                .auto_coherent,
                .mis,
                4,
                1024,
                False,
                .task_partitions,
                16,
                16,
                16,
                8,
                4,
            ](settings, camera, invalid_world, workspace)
        var recovered = render_wavefront_configured[
            .auto_coherent,
            .mis,
            4,
            1024,
            False,
            .task_partitions,
            16,
            16,
            16,
            8,
            4,
        ](settings, camera, world, workspace)
        for channel in range(3):
            assert_almost_equal(
                recovered.pixels[0][channel],
                fresh.pixels[0][channel],
                atol=1e-6,
            )


def test_spectral_cpu_width_chunk_batch_and_mode_invariance() raises:
    var scene = parse_pbrt(
        'Film "rgb" "integer xresolution" [5] "integer yresolution" [3] Sampler'
        ' "zsobol" "integer pixelsamples" [32] WorldBegin LightSource'
        ' "infinite" "rgb L" [.8 .6 .4] Material "diffuse" "spectrum'
        ' reflectance" [360 .2 830 .8] Translate 0 0 3 Shape "sphere"'
    )
    var camera = scene.camera
    var settings = scene.settings.copy()
    settings.max_depth = 3
    settings.color_mode = .spectral
    var world = CpuScene[16, 16](scene^.take_data())
    var scalar = render_wavefront[.mis, 1, CHUNK_PATHS=32, PARALLEL=False](
        settings, camera, world
    )
    var wide = render_wavefront[.mis, 4, CHUNK_PATHS=96, PARALLEL=False](
        settings, camera, world
    )
    for pixel in range(len(scalar.pixels)):
        assert_true(wide.pixels[pixel].is_finite()[0])
        for channel in range(3):
            assert_almost_equal(
                scalar.pixels[pixel][channel],
                wide.pixels[pixel][channel],
                atol=1e-4,
            )
    var first = settings.copy()
    first.samples_per_pixel = 16
    var second = first.copy()
    second.sample_offset = 16
    var a = render_wavefront[.mis, 4, PARALLEL=False](first, camera, world)
    var b = render_wavefront[.mis, 4, PARALLEL=False](second, camera, world)
    for pixel in range(len(wide.pixels)):
        for channel in range(3):
            assert_almost_equal(
                wide.pixels[pixel][channel],
                (a.pixels[pixel][channel] + b.pixels[pixel][channel]) * 0.5,
                atol=1e-5,
            )
    settings.color_mode = .rgb
    var rgb = render_wavefront[.mis, 4, PARALLEL=False](settings, camera, world)
    assert_true(rgb.pixels[0].is_finite()[0])


def test_narrow_spectral_emission_has_visible_sampling_support() raises:
    var scene = parse_pbrt(
        'Film "rgb" "integer xresolution" [4] "integer yresolution" [4] Sampler'
        ' "zsobol" "integer pixelsamples" [256] LookAt 0 0 0 0 0 1 0 1 0 Camera'
        ' "perspective" WorldBegin AreaLightSource "diffuse" "spectrum L" [399'
        ' 0 400 1 401 0] Translate 0 0 101 Shape "sphere" "float radius" [100]'
    )
    assert_true(scene.data.total_light_weight() > 0)
    var settings = scene.settings.copy()
    settings.color_mode = .spectral
    settings.max_depth = 0
    var camera = scene.camera
    var world = CpuScene[16, 16](scene^.take_data())
    var image = render_wavefront[.mis, 4, PARALLEL=False](
        settings, camera, world
    )
    var blue = Float32(0)
    for pixel in image.pixels:
        assert_true(pixel.is_finite()[0])
        blue += pixel.z
    assert_true(blue > 0)


def test_programmatic_environment_preserves_spectral_texture_product() raises:
    var builder = SceneBuilder()
    var material = builder.add_lambertian(Color(1))
    builder.add_sphere(Point3f32[.world](100, 0, 0), 1, material)
    var texture = builder.surfaces.add_image_texture(
        ImageTexture(1, 1, [Float32(0), Float32(1), Float32(0)])
    )
    builder.set_environment(
        Environment.image(
            texture,
            Color(1, 0, 0),
            Affine3f32[.world, .local].identity(),
            Affine3f32[.local, .world].identity(),
        )
    )
    var settings = RenderSettings(2, 2, 256, 0)
    settings.max_depth = 0
    settings.color_mode = .spectral
    var camera = Camera(
        Point3f32[.world](0),
        Point3f32[.world](0, 0, 1),
        Vec3[.float32, .world](0, 1, 0),
        1,
    )
    var world = CpuScene[16, 16](builder^.finish())
    var workspace = CpuWavefrontWorkspace[4, .mis]()
    var image = render_wavefront_configured[
        .auto_coherent, .mis, 4, 1024, False, .task_partitions, 16, 16, 16, 8, 4
    ](settings, camera, world, workspace)
    var energy = Float32(0)
    for pixel in image.pixels:
        assert_true(pixel.is_finite()[0])
        energy += pixel.y
    assert_true(energy > 0)


def test_partial_dielectric_curve_extends_endpoints_in_spectral_mode() raises:
    var scene = parse_pbrt(
        'WorldBegin Material "dielectric" "spectrum eta" [400 1.6 700 1.4]'
        ' Shape "sphere"'
    )
    var resources = CpuSpectralResources(scene.data.surfaces())
    var source = UInt32(0)
    for entry in scene.data.surfaces().dielectric_eta_sources.items():
        source = entry.value
    var wavelengths = SampledWavelengths[1](
        SampledSpectrum[1](360, 400, 700, 830), SampledSpectrum[1](1)
    )
    var eta = resources.view().sample(
        source, wavelengths, RgbSpectrumView.UNBOUNDED
    )
    assert_almost_equal(eta.s0, Float32(1.6), atol=1e-6)
    assert_almost_equal(eta.s3, Float32(1.4), atol=1e-6)
    _ = resources^


def test_dispersive_absorbing_sphere_matches_independent_analytic_series() raises:
    var scene = parse_pbrt(
        'Film "rgb" "integer xresolution" [1] "integer yresolution" [1] Sampler'
        ' "zsobol" "integer pixelsamples" [32768] PixelFilter "box" LookAt 0 0'
        ' 3 0 0 0 0 1 0 Camera "perspective" "float fov" [.000001] WorldBegin'
        ' LightSource "infinite" "spectrum L" [360 1 830 1] MakeNamedMedium "a"'
        ' "string type" "homogeneous" "spectrum sigma_a" [360 .1 830 .6] "rgb'
        ' sigma_s" [0 0 0] MediumInterface "a" "" Material "dielectric"'
        ' "spectrum eta" [360 1.65 830 1.4] Shape "sphere"'
    )
    var camera = scene.camera
    var settings = scene.settings.copy()
    settings.color_mode = .spectral
    settings.max_depth = 4
    var world = CpuScene[16, 16](scene^.take_data())
    var total = Color(0)
    for seed in range(8):
        settings.rng_seed = UInt64(seed)
        var image = render_wavefront[.mis, 4, PARALLEL=False](
            settings, camera, world
        )
        total += image.pixels[0] / 8
    for channel in range(3):
        assert_almost_equal(
            total[channel], ANALYTICAL_DISPERSIVE_ABSORPTION[channel], atol=0.01
        )


def _spectral_estimator_total[
    integrator: Integrator
](
    settings: RenderSettings, camera: Camera, world: CpuScene[16, 16]
) raises -> Color:
    var scalar = render_wavefront[
        integrator, 1, CHUNK_PATHS=32, PARALLEL=False
    ](settings, camera, world)
    var wide = render_wavefront[integrator, 4, CHUNK_PATHS=96, PARALLEL=False](
        settings, camera, world
    )
    var total = Color(0)
    for pixel in range(len(scalar.pixels)):
        assert_true(wide.pixels[pixel].is_finite()[0])
        for channel in range(3):
            assert_almost_equal(
                scalar.pixels[pixel][channel],
                wide.pixels[pixel][channel],
                atol=1e-4,
            )
        total += wide.pixels[pixel]
    return total


def test_spectral_nee_and_mis_keep_distinct_weights_across_packet_widths() raises:
    var scene = parse_pbrt(
        'Film "rgb" "integer xresolution" [5] "integer yresolution" [3] Sampler'
        ' "zsobol" "integer pixelsamples" [32] WorldBegin LightSource'
        ' "infinite" "rgb L" [.8 .6 .4] Material "diffuse" "spectrum'
        ' reflectance" [360 .2 830 .8] Translate 0 0 3 Shape "sphere"'
    )
    var camera = scene.camera
    var settings = scene.settings.copy()
    settings.max_depth = 3
    settings.color_mode = .spectral
    var world = CpuScene[16, 16](scene^.take_data())
    var nee = _spectral_estimator_total[.nee](settings, camera, world)
    var mis = _spectral_estimator_total[.mis](settings, camera, world)
    var difference = Float32(0)
    for channel in range(3):
        difference += abs(nee[channel] - mis[channel])
    # The estimators use different weights for this finite sample sequence.
    # Accidentally routing both policies through MIS must not pass this test.
    assert_true(difference > 1e-4)


def _spectral_continuation_contract[width: SIMDLength]() raises:
    from bajo.rt.spectral_continuation import finish_spectral_continuation
    from bajo.rt.spectral_shading_types import SpectralBsdfSample
    from bajo.rt.common import path_stage_rng
    from bajo.rt.render_types import SamplingConfig
    from bajo.rt.wavefront_contract import wavefront_rng_roulette_stage

    var sampling = SamplingConfig(
        2026,
        .independent,
        1,
        0,
        1,
        32,
        filter=FilterView(),
        textures=TexturePathView(),
    )
    var ids = SIMD[.uint32, width](0)
    var active = SIMD[.bool, width](fill=True)
    for lane in range(Int(width)):
        ids[lane] = UInt32(lane + 3)
        active[lane] = lane % 3 != 2
    var wavelengths = SampledWavelengths[width](
        SampledSpectrum[width](550), SampledSpectrum[width](0.25, 0, 0, 0)
    )
    # Terminated secondary channels must not influence roulette importance.
    var beta = SampledSpectrum[width](0.2, 1000, 2000, 3000)
    var normal = Vec3[.float32, .world, width](0, 0, 1)
    var yes = SIMD[.bool, width](fill=True)
    var sample = SpectralBsdfSample[width](
        -normal, SampledSpectrum[width](1), 1, yes, yes
    )
    var early = finish_spectral_continuation[.dielectric, width](
        sampling,
        ids,
        4,
        beta,
        wavelengths,
        sample,
        1,
        1.5,
        yes,
        normal,
        -normal,
        active,
    )
    var late = finish_spectral_continuation[.dielectric, width](
        sampling,
        ids,
        5,
        beta,
        wavelengths,
        sample,
        1,
        1.5,
        yes,
        normal,
        -normal,
        active,
    )
    var roulette = path_stage_rng(
        sampling, ids, wavefront_rng_roulette_stage(4)
    )
    var draw = roulette.f32()
    var returned = finish_spectral_continuation[.dielectric, width](
        sampling,
        ids,
        4,
        beta,
        wavelengths,
        sample,
        early.eta_scale,
        1.5,
        SIMD[.bool, width](fill=False),
        normal,
        -normal,
        active,
    )
    for lane in range(Int(width)):
        assert_equal(early.active[lane], active[lane])
        assert_almost_equal(
            early.eta_scale[lane],
            Float32(2.25 if active[lane] else 1.0),
            atol=1e-6,
        )
        assert_almost_equal(returned.eta_scale[lane], Float32(1), atol=1e-6)
        var survived = active[lane] and draw[lane] < Float32(0.45)
        assert_equal(late.active[lane], survived)
        assert_almost_equal(
            late.throughput.s0[lane],
            Float32(0.2 / 0.45 if survived else 0.2),
            atol=1e-6,
        )


def test_spectral_continuation_preserves_eta_and_uses_only_live_wavelengths() raises:
    comptime for width in [1, 4, 16]:
        _spectral_continuation_contract[width]()


def _spectral_attenuation_contract[width: SIMDLength]() raises:
    from std.math import exp
    from std.memory import bitcast
    from bajo.rt.spectral_radiometry import spectral_medium_transmittance

    var distance = SIMD[.float32, width](2)
    var active = SIMD[.bool, width](fill=True)
    for lane in range(Int(width)):
        if lane % 4 == 1:
            distance[lane] = bitcast[.float32](UInt32(0x7F800000))
        elif lane % 4 == 2:
            distance[lane] = 0
        elif lane % 4 == 3:
            distance[lane] = bitcast[.float32](UInt32(0x7FC00000))
            active[lane] = False
    var sigma = SampledSpectrum[width](0, 0.25, 40, -1)
    var value = spectral_medium_transmittance(sigma, distance, active)
    for lane in range(Int(width)):
        assert_equal(value.s0[lane], Float32(1))
        assert_equal(value.s3[lane], Float32(1))
        var expected = Float32(1)
        if lane % 4 == 0:
            expected = Float32(exp(Float64(-0.5)))
        elif lane % 4 == 1:
            expected = 0
        assert_almost_equal(value.s1[lane], expected, atol=1e-6)
        assert_equal(value.s2[lane], Float32(0 if lane % 4 < 2 else 1))


def test_spectral_attenuation_handles_vacuum_infinity_cutoff_and_masks() raises:
    comptime for width in [1, 4, 16]:
        _spectral_attenuation_contract[width]()


def test_spectral_eta_bindings_preserve_source_precedence_and_dispersion() raises:
    from bajo.core.spectrum import PiecewiseLinearSpectrum
    from bajo.rt.material_types import SurfaceStore
    from bajo.rt.cpu.spectral_bsdf import load_spectral_material

    var surfaces = SurfaceStore()
    surfaces.optical_spectra.append(
        PiecewiseLinearSpectrum([360, 1.9, 830, 1.9])
    )
    surfaces.optical_spectra.append(
        PiecewiseLinearSpectrum([360, 1.3, 830, 1.3])
    )
    surfaces.spectrum_sources.append(SpectrumSource.constant(1.7))
    surfaces.spectrum_sources.append(SpectrumSource.curve(1))
    for index in range(3):
        var surface = surfaces.add_dielectric(1.5)
        surfaces.dielectrics[index].eta_spectrum = 0
        if index != 1:
            surfaces.dielectric_eta_sources[surface.value[0]] = UInt32(
                0 if index == 0 else 1
            )
    var resources = CpuSpectralResources(surfaces)
    var fields = List[Float32]()
    comptime for width in [1, 4, 16]:
        for pattern in range(3):
            var indices = SIMD[.uint32, width](UInt32.max)
            var active = SIMD[.bool, width](fill=True)
            for lane in range(Int(width)):
                active[lane] = lane % 4 != 3
                if active[lane]:
                    indices[lane] = UInt32((lane + pattern) % 3)
            var wavelengths = SampledWavelengths[width].uniform(
                SIMD[.float32, width](0.37)
            )
            var original_pdf = wavelengths.pdf
            var material = load_spectral_material[.dielectric, width](
                surfaces,
                resources.view(),
                indices,
                0,
                0,
                active,
                wavelengths,
                fields,
            )
            for lane in range(Int(width)):
                var expected = Float32(1)
                if active[lane]:
                    expected = Float32(
                        1.7 if indices[lane]
                        == 0 else 1.9 if indices[lane]
                        == 1 else 1.3
                    )
                assert_almost_equal(
                    material.parameter[lane], expected, atol=1e-6
                )
                var terminated = active[lane] and indices[lane] != 0
                assert_almost_equal(
                    wavelengths.pdf.s0[lane],
                    original_pdf.s0[lane] / Float32(4 if terminated else 1),
                    atol=1e-7,
                )
                for channel in range(1, 4):
                    assert_equal(
                        wavelengths.pdf[channel][lane],
                        Float32(0) if terminated else original_pdf[channel][
                            lane
                        ],
                    )
