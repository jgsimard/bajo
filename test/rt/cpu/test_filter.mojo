"""PBRT Gaussian sampling, reconstruction footprints, and film/filter order."""

comptime TEST_FUNCTIONS = __functions_in_module()

from max.gpu.host import DeviceContext
from test.rt.filter_fixtures import make_filter_edge

from std.memory import bitcast
from std.testing import (
    assert_almost_equal,
    assert_equal,
    assert_true,
    assert_raises,
)
from bajo.rt.filter import ReconstructionFilter, FilterSampler
from bajo.gpu.buffers import _device_span
from bajo.rt.cpu.rgb import render_wavefront
from bajo.rt import CpuScene
from bajo.rt.material_types import Integrator
from bajo.rt.render_types import RenderSettings, SamplingConfig
from bajo.core.random import Sampler
from bajo.rt.camera_sampling import sample_camera
from std.math import iota
from bajo.parser.pbrt import parse_pbrt

from test.rt.film_fixtures import make_film_path
from bajo.core.color import Color


def test_gaussian_sampler_matches_reference_quantiles_and_table_mass() raises:
    var sampler = FilterSampler(
        DeviceContext.cpu(), ReconstructionFilter.gaussian()
    )
    assert_equal(sampler.nx, Int32(48))
    assert_equal(sampler.ny, Int32(48))
    # Independent Float32 implementation of PBRT's Gaussian/PiecewiseConstant2D.
    var u: Array[Float32, 5] = [0.01, 0.125, 0.5, 0.8, 0.999]
    var v: Array[Float32, 5] = [0.99, 0.9, 0.5, 0.2, 0.001]
    var x: Array[Float32, 5] = [
        -0.590743542,
        -0.060583591,
        0.499999940,
        0.912225842,
        1.839033604,
    ]
    var y: Array[Float32, 5] = [
        1.590743542,
        1.123264790,
        0.499999940,
        0.087773800,
        -0.839037061,
    ]
    var view = sampler.view()
    for i in range(5):
        var sample = view.sample(
            SIMD[.float32, 1](u[i]), SIMD[.float32, 1](v[i])
        )
        assert_almost_equal(sample.pixel_u, x[i], atol=6e-6)
        assert_almost_equal(sample.pixel_v, y[i], atol=6e-6)
        assert_almost_equal(sample.weight, Float32(0.942309558), atol=1e-6)
    assert_almost_equal(
        _device_span[mut=False](sampler.data.value())[0],
        Float32(0.942309558),
        atol=1e-6,
    )
    var rectangular = FilterSampler(
        DeviceContext.cpu(), ReconstructionFilter.gaussian(2.25, 0.75, 0.35)
    )
    assert_equal(rectangular.nx, Int32(72))
    assert_equal(rectangular.ny, Int32(24))
    var filter = ReconstructionFilter.gaussian()
    assert_equal(filter.evaluate(1.5, 0), Float32(0))
    assert_equal(filter.evaluate(2, 0), Float32(0))


def test_filter_sampling_widths_boundaries_and_analytic_filters() raises:
    for config in [
        ReconstructionFilter(),
        ReconstructionFilter(x_radius=1.2, y_radius=0.75),
        ReconstructionFilter.triangle(),
        ReconstructionFilter.gaussian(),
    ]:
        var owner = FilterSampler(DeviceContext.cpu(), config)
        var view = owner.view()
        comptime for width in [1, 4, 16]:
            var u = SIMD[.float32, width](0)
            var v = SIMD[.float32, width](0)
            for lane in range(width):
                u[lane] = Float32(lane) / Float32(width)
                v[lane] = Float32(width - lane - 1) / Float32(width)
            var packet = view.sample(u, v)
            for lane in range(width):
                var scalar = view.sample(
                    SIMD[.float32, 1](u[lane]), SIMD[.float32, 1](v[lane])
                )
                assert_almost_equal(
                    packet.pixel_u[lane], scalar.pixel_u, atol=1e-6
                )
                assert_almost_equal(
                    packet.pixel_v[lane], scalar.pixel_v, atol=1e-6
                )
                assert_true(
                    packet.pixel_u[lane] >= 0.5 - config.x_radius - 1e-6
                    and packet.pixel_u[lane] <= 0.5 + config.x_radius + 1e-6
                )
                assert_true(packet.weight[lane] > 0)
        _ = owner^
    var triangle = FilterSampler(
        DeviceContext.cpu(), ReconstructionFilter.triangle(2, 1)
    )
    var tent = triangle.view().sample(
        SIMD[.float32, 1](0.125), SIMD[.float32, 1](0.875)
    )
    assert_almost_equal(tent.pixel_u, Float32(-0.5))
    assert_almost_equal(tent.pixel_v, Float32(1))
    assert_equal(tent.weight, Float32(1))


def test_filter_parser_defaults_parameters_and_invalid_values() raises:
    var implicit = parse_pbrt('WorldBegin\nShape "sphere"')
    assert_equal(implicit.settings.filter.kind, ReconstructionFilter.GAUSSIAN)
    assert_equal(implicit.settings.filter.x_radius, Float32(1.5))
    assert_equal(implicit.settings.filter.sigma, Float32(0.5))
    var explicit = parse_pbrt(
        'PixelFilter "gaussian" "float xradius" 2.25 "float yradius" .75 "float'
        ' sigma" .35\nWorldBegin\nShape "sphere"'
    )
    assert_equal(explicit.settings.filter.y_radius, Float32(0.75))
    assert_equal(explicit.settings.filter.sigma, Float32(0.35))
    var box = parse_pbrt('PixelFilter "box"\nWorldBegin\nShape "sphere"')
    assert_equal(box.settings.filter.kind, ReconstructionFilter.BOX)
    var triangle = parse_pbrt(
        'PixelFilter "triangle"\nWorldBegin\nShape "sphere"'
    )
    assert_equal(triangle.settings.filter.x_radius, Float32(2))
    for invalid in [
        ReconstructionFilter(x_radius=-1),
        ReconstructionFilter(y_radius=bitcast[.float32](UInt32(0x7FC00000))),
        ReconstructionFilter.gaussian(sigma=0),
        ReconstructionFilter.gaussian(x_radius=0.001),
        ReconstructionFilter(kind=99),
    ]:
        with assert_raises():
            _ = FilterSampler(DeviceContext.cpu(), invalid)
    with assert_raises():
        _ = parse_pbrt('PixelFilter "missing"\nWorldBegin\nShape "sphere"')


def test_gaussian_reconstructs_light_outside_the_nominal_pixel() raises:
    var parsed = make_filter_edge()
    var settings = parsed.settings.copy()
    var camera = parsed.camera
    var world = CpuScene[16, 16](parsed^.take_data())
    var box = settings.copy()
    box.filter = ReconstructionFilter()
    var unfiltered = render_wavefront[.PATH, 4](box, camera, world)
    assert_equal(unfiltered.pixels[0].x, Float32(0))
    comptime for integrator in [
        Integrator.PATH,
        Integrator.NEE,
        Integrator.MIS,
    ]:
        comptime for width in [1, 4, 16]:
            var result = render_wavefront[integrator, width](
                settings, camera, world
            )
            # Exact integral of the reference 48-cell 1D step distribution
            # above film offset 0.7; the emitter starts at world x=1.4.
            assert_almost_equal(
                result.pixels[0].x, Float32(0.074630116), atol=0.003
            )


def test_filter_weight_is_applied_after_sample_clamping() raises:
    var parsed = make_film_path()
    var settings = parsed.settings.copy()
    var camera = parsed.camera
    var world = CpuScene[16, 16](parsed^.take_data())
    var expected = settings.film.apply_sample(Color(36, 12, 12))
    comptime for integrator in [
        Integrator.PATH,
        Integrator.NEE,
        Integrator.MIS,
    ]:
        var result = render_wavefront[integrator, 4](settings, camera, world)
        for pixel in result.pixels:
            for channel in range(3):
                assert_almost_equal(
                    pixel[channel], expected[channel], atol=1e-5
                )


def test_pinhole_shortcut_keeps_filter_samples_and_rng_dimensions() raises:
    for config in [
        ReconstructionFilter(),
        ReconstructionFilter.gaussian(),
        ReconstructionFilter.triangle(),
    ]:
        var filter = FilterSampler(DeviceContext.cpu(), config)
        for sampler in range(7):
            var settings = RenderSettings(8, 4, 16, 2026, 1, Sampler(sampler))
            var sampling = SamplingConfig.from_settings(settings)
            sampling.filter = filter.view()
            var ids = iota[.uint32, 4]() + UInt32(37)
            var expected = sample_camera(sampling, ids)
            var actual = sample_camera(sampling, ids, True)
            assert_equal(actual.lens_u, SIMD[.float32, 4](0))
            assert_equal(actual.lens_v, SIMD[.float32, 4](0))
            for lane in range(4):
                assert_equal(
                    bitcast[.uint32](actual.pixel_u[lane]),
                    bitcast[.uint32](expected.pixel_u[lane]),
                )
                assert_equal(
                    bitcast[.uint32](actual.pixel_v[lane]),
                    bitcast[.uint32](expected.pixel_v[lane]),
                )
                assert_equal(
                    bitcast[.uint32](actual.filter_weight[lane]),
                    bitcast[.uint32](expected.filter_weight[lane]),
                )
        _ = filter^


def test_gaussian_packet_cdf_ties_zero_rows_and_adjacent_quantiles() raises:
    for config in [
        ReconstructionFilter.gaussian(0.03125, 0.03125, 0.5),
        ReconstructionFilter.gaussian(0.1, 0.22, 0.3),
        ReconstructionFilter.gaussian(),
        ReconstructionFilter.gaussian(1.5, 1.1, 0.02),
    ]:
        var owner = FilterSampler(DeviceContext.cpu(), config)
        var view = owner.view()
        var nx = Int(owner.nx)
        var ny = Int(owner.ny)
        var conditional = 2 * ny + 2
        comptime for width in [2, 4, 8, 16, 32]:
            for block in range(33):
                var u = SIMD[.float32, width](0)
                var v = SIMD[.float32, width](0)
                for lane in range(width):
                    var cell = (block * width + lane) % (nx + 1)
                    var row = (block + lane) % ny
                    var ub = bitcast[.uint32](
                        _device_span[mut=False](owner.data.value())[
                            conditional + row * (nx + 1) + cell
                        ]
                    )
                    var vb = bitcast[.uint32](
                        _device_span[mut=False](owner.data.value())[
                            1 + (block + lane) % (ny + 1)
                        ]
                    )
                    var offset = Int(block % 3) - 1
                    u[lane] = bitcast[.float32](UInt32(Int(ub) + offset))
                    v[lane] = bitcast[.float32](UInt32(Int(vb) + offset))
                var packet = view.sample(u, v)
                for lane in range(width):
                    var scalar = view.sample(u[lane], v[lane])
                    assert_equal(
                        bitcast[.uint32](packet.pixel_u[lane]),
                        bitcast[.uint32](scalar.pixel_u),
                    )
                    assert_equal(
                        bitcast[.uint32](packet.pixel_v[lane]),
                        bitcast[.uint32](scalar.pixel_v),
                    )
                    assert_equal(
                        bitcast[.uint32](packet.weight[lane]),
                        bitcast[.uint32](scalar.weight),
                    )


def test_filter_update_reuses_matching_tables_and_changes_configuration() raises:
    var ctx = DeviceContext.cpu()
    var config = ReconstructionFilter.gaussian()
    var sampler = FilterSampler(ctx, config)
    var address = Int(sampler.data.value().unsafe_ptr())
    sampler.update(ctx, config)
    assert_equal(Int(sampler.data.value().unsafe_ptr()), address)
    var triangle = ReconstructionFilter.triangle(2, 1)
    sampler.update(ctx, triangle)
    assert_true(sampler.config.matches(triangle))
    assert_true(not sampler.data)
    assert_equal(sampler.nx, Int32(0))
    assert_equal(sampler.ny, Int32(0))
