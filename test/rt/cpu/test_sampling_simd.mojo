"""Packet sampling preserves streams, distributions, UV addressing and masks."""

comptime TEST_FUNCTIONS = __functions_in_module()

from bajo.rt.texture_footprint import TextureRayContext
from bajo.rt.texture_path_state import TexturePathView
from bajo.rt.filter import FilterView
from std.math import floor
from std.memory import bitcast
from std.random import Random
from std.testing import assert_equal, assert_almost_equal, assert_true
from bajo.core import Affine3f32, Point3, Point3f32, Vec3, Vec3f32, Rayf32
from bajo.core.random import Rng, Sampler
from bajo.rt.common import path_stage_rng
from bajo.core.color import Color
from bajo.rt.render_types import SamplingConfig, RenderSettings
from bajo.rt.material_types import (
    Environment,
    MaterialKind,
    ImageTexture,
    SurfaceId,
    SurfaceStore,
)
from bajo.rt.scene_data import SceneBuilder
from bajo.rt.cpu import CpuScene
from bajo.rt.cpu.lighting import _sample_direct_light_candidate
from bajo.rt.shading_types import ShadingPoint
from bajo.core.sampling import (
    draw_alias_column,
    resolve_alias_draw,
    build_alias_distribution,
)
from bajo.rt.lighting import (
    _emissive_hit_light_pdf,
    _emissive_hit_weight_from_pdf,
)
from bajo.rt.cpu.bsdf import _MaterialParameters, sample_bsdf


def _streams[length: SIMDLength]() raises:
    var ids = SIMD[.uint64, length](0)
    for lane in range(Int(length)):
        ids[lane] = UInt64(lane) * 0x1234567887654321
    for seed in [UInt64(0), UInt64(2026), UInt64.max]:
        var rng = Rng[length](seed, ids)
        var expected = List[Float32]()
        for lane in range(Int(length)):
            var reference = Random[10](seed=seed, subsequence=ids[lane])
            for _ in range(5):
                var values = reference.step_uniform()
                for dim in range(4):
                    expected.append(values[dim])
        for dim in range(20):
            var values = rng.f32()
            for lane in range(Int(length)):
                assert_equal(values[lane], expected[lane * 20 + dim])
    for sampler in range(7):
        for stage in [
            UInt32(0),
            UInt32(9),
            UInt32(0x40000009),
            UInt32(0x80000009),
            UInt32(0xC0000009),
        ]:
            var config = SamplingConfig(
                2026,
                Sampler(sampler),
                7,
                100,
                1024,
                320,
                filter=FilterView(),
                textures=TexturePathView(),
            )
            var paths = ids.cast[.uint32]()
            var expected = List[Float32]()
            for lane in range(Int(length)):
                var scalar = path_stage_rng(config, paths[lane], stage)
                for _ in range(20):
                    expected.append(scalar.f32())
            var wide = path_stage_rng(config, paths, stage)
            for dim in range(20):
                var values = wide.f32()
                for lane in range(Int(length)):
                    assert_equal(values[lane], expected[lane * 20 + dim])


def test_zsobol_odd_sequence_preserves_streams_across_partial_batches() raises:
    var full = SamplingConfig(
        RenderSettings(9, 73, 5, UInt64(97), 4, .z_sobol, 0, 5)
    )
    var first = SamplingConfig(
        RenderSettings(9, 73, 2, UInt64(97), 4, .z_sobol, 0, 5)
    )
    var second = SamplingConfig(
        RenderSettings(9, 73, 3, UInt64(97), 4, .z_sobol, 2, 5)
    )
    for pixel in [0, 8, 9, 656]:
        for sample in range(5):
            for stage in [
                UInt32(0),
                UInt32(9),
                UInt32(0x40000009),
                UInt32(0x80000009),
                UInt32(0xC0000009),
            ]:
                var expected = path_stage_rng(
                    full, UInt32(pixel * 5 + sample), stage
                )
                var actual = path_stage_rng(
                    first if sample < 2 else second,
                    UInt32(
                        pixel * 2 + sample if sample
                        < 2 else pixel * 3 + sample - 2
                    ),
                    stage,
                )
                for _ in range(12):
                    assert_equal(
                        bitcast[.uint32](actual.f32()),
                        bitcast[.uint32](expected.f32()),
                    )


def test_packet_random_streams_match_philox_and_all_samplers() raises:
    _streams[1]()
    _streams[16]()


def _textures[length: SIMDLength]() raises:
    var surfaces = SurfaceStore()
    var image = surfaces.add_image_texture(
        ImageTexture(2, 2, [0, 0, 0, 2, 1, 0.5, 0.2, 0.4, 0.6, 1, 1, 1])
    )
    var constant = surfaces.add_image_texture(
        ImageTexture(1, 1, [0.1, 0.3, 0.7])
    )
    var matte = surfaces.add_lambertian(Color(0.75), image)
    var metal = surfaces.add_metal(Color(0.4), 0.2, constant)
    var coat = surfaces.add_coated_diffuse(
        Color(0.6), 0.2, 1.5, image, image, 0.25, 2.0, 0.5
    )
    surfaces.coated_diffuses[0].roughness_texture_index = image
    surfaces.coated_diffuses[0].roughness_scale = 0.3
    var glass = surfaces.add_dielectric(1.5)
    surfaces.dielectrics[0].displacement_texture_index = constant
    surfaces.dielectrics[0].displacement_scale = 0.2
    var bare = surfaces.add_lambertian(Color(0.8))
    var choices = [
        matte.value[0],
        metal.value[0],
        coat.value[0],
        glass.value[0],
        bare.value[0],
    ]
    for offset in range(9):
        var ids = SIMD[.uint32, length](0)
        var u = SIMD[.float32, length](0)
        var v = u
        var active = SIMD[.bool, length](fill=True)
        var normal = Vec3[.float32, .world, length](0.0, 0.0, 1.0)
        for lane in range(Int(length)):
            ids[lane] = choices[(lane + offset) % 5]
            u[lane] = Float32(lane - offset) * 0.25
            v[lane] = Float32(lane + offset) * -0.13
            active[lane] = (lane + offset) % 4 != 0
            if not active[lane]:
                ids[lane] = UInt32.max
                u[lane] = bitcast[.float32](UInt32(0x7FC00000))
                v[lane] = bitcast[.float32](UInt32(0x7F800000))
        var albedo = surfaces.sample_albedo(
            SurfaceId[length](ids), u, v, active
        )
        var bumped = surfaces.shading_normal(
            SurfaceId[length](ids), normal, u, v, active
        )
        var coated = active & ids.eq(coat.value[0])
        var roughness = surfaces.sample_conductor_roughness(
            SurfaceId[length](ids), u, v, coated
        )
        for lane in range(Int(length)):
            if not active[lane]:
                assert_equal(albedo.x[lane], Float32(0))
                assert_equal(bumped.z[lane], Float32(1))
                continue
            var surface = SurfaceId.from_raw(ids[lane])
            var scalar = surfaces.sample_albedo(surface, u[lane], v[lane])
            assert_equal(albedo.x[lane], scalar.x[0])
            assert_equal(albedo.y[lane], scalar.y[0])
            assert_equal(albedo.z[lane], scalar.z[0])
            var expected = surfaces.shading_normal(
                surface, Vec3[.float32, .world, 1](0, 0, 1), u[lane], v[lane]
            )
            assert_almost_equal(bumped.x[lane], expected.x[0], atol=1e-6)
            assert_almost_equal(bumped.y[lane], expected.y[0], atol=1e-6)
            assert_almost_equal(bumped.z[lane], expected.z[0], atol=1e-6)
            if coated[lane]:
                assert_equal(
                    roughness[lane],
                    surfaces.sample_conductor_roughness(
                        surface, u[lane], v[lane]
                    ),
                )
    # Independent reference for repeat addressing at UV seams and negatives.
    for n in range(-64, 65):
        var u = Float32(n) / 16.0
        var v = Float32(n * 3) / 17.0
        var x = min(Int((u - floor(u)) * 2), 1)
        var y = min(Int((1 - (v - floor(v))) * 2), 1)
        var sampled = surfaces.image_textures[0].sample(u, v)
        assert_equal(
            sampled.x[0], surfaces.image_textures[0].pixels[3 * (2 * y + x)]
        )


def test_packet_texture_and_bump_masks_and_mixed_images() raises:
    _textures[1]()
    _textures[4]()
    _textures[8]()
    _textures[16]()


def _roughness_metadata_packets[width: SIMDLength]() raises:
    from bajo.rt.texture_math import roughness_from_scalar

    var surfaces = SurfaceStore()
    var texture = surfaces.add_image_texture(
        ImageTexture(2, 2, [0, 0, 0, 1, 0.5, 0.25, 0.25, 0.5, 1, 1, 1, 1])
    )
    for index in range(8):
        _ = surfaces.add_coated_diffuse(Color(0.6), 0.2, 1.5)
        ref material = surfaces.coated_diffuses[index]
        material.conductor_roughness = Float32(index + 1) * 0.05
        material.roughness_texture_index = (
            texture if index % 3 != 0 else UInt32.max
        )
        material.roughness_scale = Float32(index + 1) * 0.1
        material.roughness_u_scale = Float32(index + 1) * 0.7
        material.roughness_v_scale = Float32(index + 1) * 0.3
        material.remap_roughness = index % 2 == 0
    for batch in range(9):
        var ids = SIMD[.uint32, width](0)
        var u = SIMD[.float32, width](0)
        var v = u
        var active = SIMD[.bool, width](fill=False)
        for lane in range(Int(width)):
            active[lane] = batch != 0 and (lane + batch) % 3 != 0
            ids[lane] = SurfaceId(
                .coated_diffuse, UInt32((lane + batch) % 8)
            ).value[0] if active[lane] else UInt32.max
            u[lane] = Float32(lane - batch) * 0.25 if active[lane] else bitcast[
                .float32
            ](UInt32(0x7FC00000))
            v[lane] = Float32(lane + batch) * -0.13 if active[
                lane
            ] else bitcast[.float32](UInt32(0x7F800000))
        var actual = surfaces.sample_conductor_roughness(
            SurfaceId[width](ids), u, v, active
        )
        for lane in range(Int(width)):
            var expected = Float32(0)
            if active[lane]:
                ref material = surfaces.coated_diffuses[(lane + batch) % 8]
                expected = material.conductor_roughness
                if material.roughness_texture_index != UInt32.max:
                    expected = roughness_from_scalar(
                        surfaces.image_textures[
                            Int(material.roughness_texture_index)
                        ].sample_scalar_bilinear(
                            u[lane] * material.roughness_u_scale,
                            v[lane] * material.roughness_v_scale,
                        ),
                        material.roughness_scale,
                        material.remap_roughness,
                    )
            assert_almost_equal(actual[lane], expected, atol=2e-6)
    var empty = SurfaceStore()
    var missing = empty.sample_conductor_roughness(
        SurfaceId[width](SIMD[.uint32, width](UInt32.max)),
        SIMD[.float32, width](bitcast[.float32](UInt32(0x7FC00000))),
        SIMD[.float32, width](bitcast[.float32](UInt32(0x7F800000))),
        SIMD[.bool, width](fill=False),
    )
    assert_true(missing.eq(0).reduce_and())


def test_conductor_roughness_packets_gather_distinct_fields_and_mask_empty_storage() raises:
    comptime for width in [1, 2, 4, 8, 16, 32]:
        _roughness_metadata_packets[width]()


def test_alias_distribution_preserves_sparse_hdr_weights_and_zero_boundary() raises:
    var weights: List[Float32] = [0, 1e-10, 1, 10000, 0, 3]
    var total = Float64(0)
    for weight in weights:
        total += Float64(weight)
    var probabilities = List[Float32]()
    var indices = List[UInt32]()
    build_alias_distribution(weights, total, probabilities, indices)
    var reconstructed = List[Float64](length=len(weights), fill=0)
    for column in range(len(weights)):
        assert_true(probabilities[column] >= 0 and probabilities[column] <= 1)
        assert_true(Int(indices[column]) < len(weights))
        reconstructed[column] += Float64(probabilities[column]) / Float64(
            len(weights)
        )
        reconstructed[Int(indices[column])] += (
            1 - Float64(probabilities[column])
        ) / Float64(len(weights))
    for i in range(len(weights)):
        assert_almost_equal(
            reconstructed[i], Float64(weights[i]) / total, atol=1e-8
        )
    var draw = draw_alias_column(Float32(0), len(weights))
    assert_true(resolve_alias_draw(draw, probabilities[0], indices[0]) != 0)
    draw = draw_alias_column(Float32(1), len(weights))
    assert_equal(Int(draw.column), len(weights) - 1)
    var zeros = List[Float32](length=3, fill=0)
    build_alias_distribution(zeros, 0, probabilities, indices)
    assert_equal(len(probabilities), 0)
    assert_equal(len(indices), 0)


def _direct_lights[length: SIMDLength](image_environment: Bool) raises:
    var builder = SceneBuilder()
    var emitter = builder.add_emissive(Color(3, 2, 1))
    builder.add_sphere(Point3f32[.world](0, 3, 0), 1, emitter)
    builder.add_triangle(
        Point3f32[.world](-3, 4, -3),
        Point3f32[.world](3, 4, -3),
        Point3f32[.world](0, 4, 3),
        builder.add_emissive(Color(0.5, 4, 2)),
    )
    if image_environment:
        var texture = builder.surfaces.add_image_texture(
            ImageTexture(2, 1, [0, 0, 0, 3, 2, 1])
        )
        builder.set_environment(
            Environment.image(
                texture,
                Color(1),
                Affine3f32[.world, .local].identity(),
                Affine3f32[.local, .world].identity(),
            )
        )
    else:
        builder.set_environment(Environment.uniform(Color(0.25)))
    var world = CpuScene[4, 4](builder^.finish())
    var point = ShadingPoint[length](
        Point3[.float32, .world, length](0),
        Vec3[.float32, .world, length](0, 1, 0),
        SIMD[.bool, length](fill=True),
    )
    for sampler in range(7):
        var config = SamplingConfig(
            2026,
            Sampler(sampler),
            7,
            100,
            1024,
            320,
            filter=FilterView(),
            textures=TexturePathView(),
        )
        for packet in range(20):
            var ids = SIMD[.uint32, length](0)
            var active = SIMD[.bool, length](fill=True)
            for lane in range(Int(length)):
                ids[lane] = UInt32(packet * Int(length) + lane)
                active[lane] = (packet + lane) % 5 != 0
            var rng = path_stage_rng(config, ids, UInt32(0x80000001))
            var sampled = _sample_direct_light_candidate(
                world,
                point,
                rng,
                active,
                environment_context=TextureRayContext[
                    type_of(point).length, _
                ](),
            )
            for lane in range(Int(length)):
                var scalar_rng = path_stage_rng(
                    config, ids[lane], UInt32(0x80000001)
                )
                var scalar_point = ShadingPoint[1](
                    Point3f32[.world](0),
                    Vec3[.float32, .world, 1](0, 1, 0),
                    True,
                )
                var expected = _sample_direct_light_candidate(
                    world,
                    scalar_point,
                    scalar_rng,
                    environment_context=TextureRayContext[
                        type_of(scalar_point).length, _
                    ](),
                )
                assert_equal(
                    sampled.valid[lane], expected.valid[0] and active[lane]
                )
                if sampled.valid[lane]:
                    assert_equal(
                        sampled.is_environment[lane], expected.is_environment[0]
                    )
                    assert_equal(sampled.light_id[lane], expected.light_id[0])
                    assert_equal(sampled.primitive[lane], expected.primitive[0])
                    assert_almost_equal(
                        sampled.direction.x[lane],
                        expected.direction.x[0],
                        atol=2e-6,
                    )
                    assert_almost_equal(
                        sampled.direction.y[lane],
                        expected.direction.y[0],
                        atol=2e-6,
                    )
                    assert_almost_equal(
                        sampled.direction.z[lane],
                        expected.direction.z[0],
                        atol=2e-6,
                    )
                    assert_almost_equal(
                        sampled.light_pdf[lane],
                        expected.light_pdf[0],
                        atol=2e-5,
                        rtol=1e-5,
                    )
                    assert_equal(
                        sampled.emission.x[lane], expected.emission.x[0]
                    )


def test_packet_direct_lights_match_scalar_with_mixed_emitter_kinds() raises:
    _direct_lights[1](False)
    _direct_lights[4](False)
    _direct_lights[8](True)
    _direct_lights[16](True)


def _emission_packets[width: SIMDLength]() raises:
    var surfaces = SurfaceStore()
    var first = surfaces.add_emissive(Color(2.0))
    var second = surfaces.add_emissive(Color(4.0))
    var matte = surfaces.add_lambertian(Color(0.5))
    for offset in range(6):
        var ids = SIMD[.uint32, width](UInt32.max)
        var front = SIMD[.bool, width](fill=True)
        var active = SIMD[.bool, width](fill=True)
        var delta = SIMD[.bool, width](fill=False)
        for lane in range(Int(width)):
            var scenario = (offset + lane) % 6
            ids[lane] = (
                first.value[0] if scenario == 0
                or scenario == 2 else second.value[0] if scenario == 1
                or scenario
                == 5 else matte.value[0] if scenario
                == 3 else UInt32.max
            )
            front[lane] = scenario != 2
            active[lane] = scenario < 4
            delta[lane] = scenario % 2 == 1
        var emission = surfaces.emitted_radiance(
            SurfaceId[width](ids), front, active
        )
        var pdf = _emissive_hit_light_pdf(
            Vec3[.float32, .world, width](0, 0, -2),
            SIMD[.float32, width](3),
            Vec3[.float32, .world, width](0, 0, 1),
            emission,
            4.0,
        )
        var mis = _emissive_hit_weight_from_pdf[.mis](
            UInt32(1), delta, SIMD[.float32, width](6), pdf
        )
        var nee = _emissive_hit_weight_from_pdf[.nee](
            UInt32(1), delta, SIMD[.float32, width](6), pdf
        )
        var primary = _emissive_hit_weight_from_pdf[.mis](
            UInt32(0), delta, SIMD[.float32, width](6), pdf
        )
        for lane in range(Int(width)):
            var scenario = (offset + lane) % 6
            var value = Float32(
                2 if scenario == 0 else 4 if scenario == 1 else 0
            )
            assert_equal(emission.x[lane], value)
            assert_equal(emission.y[lane], value)
            assert_equal(emission.z[lane], value)
            var expected_pdf = value * 9.0
            assert_almost_equal(pdf[lane], expected_pdf)
            assert_almost_equal(
                mis[lane],
                Float32(1) if delta[lane] else 36.0
                / (36.0 + expected_pdf * expected_pdf),
                atol=1e-6,
            )
            assert_equal(nee[lane], Float32(1 if delta[lane] else 0))
            assert_equal(primary[lane], Float32(1))
    var empty = SurfaceStore()
    var ignored = empty.emitted_radiance(
        SurfaceId[width](SIMD[.uint32, width](UInt32.max)),
        SIMD[.bool, width](fill=True),
        SIMD[.bool, width](fill=False),
    )
    assert_equal(ignored.x.reduce_add(), Float32(0))


def test_emission_packets_preserve_masks_primary_delta_and_mis_weights() raises:
    comptime for width in [1, 4, 8, 16]:
        _emission_packets[width]()


def test_scalar_bsdf_setup_preserves_rng_draw_counts_for_all_samplers() raises:
    var surfaces = SurfaceStore()
    var matte = surfaces.add_lambertian(Color(0.5))
    var smooth = surfaces.add_metal(Color(0.5), 0.0)
    var rough = surfaces.add_metal(Color(0.5), 0.3)
    var glass = surfaces.add_dielectric(1.5)
    var coated = surfaces.add_coated_diffuse(Color(0.5), 0.3, 1.5, max_depth=2)
    var light = surfaces.add_emissive(Color(2.0))
    var mixed_smooth = surfaces.add_mix(smooth, matte, 0.0)
    var mixed_matte = surfaces.add_mix(smooth, matte, 1.0)
    var ids: List[UInt32] = [
        matte.value[0],
        smooth.value[0],
        rough.value[0],
        glass.value[0],
        glass.value[0],
        coated.value[0],
        light.value[0],
        mixed_smooth.value[0],
        mixed_matte.value[0],
    ]
    var draws: List[Int] = [2, 0, 2, 1, 0, 2, 0, 1, 3]
    for sampler_id in range(7):
        var sampler = Sampler(sampler_id)
        for scenario in range(len(ids)):
            var rng = Rng[1](UInt64(2026), UInt64(17), sampler=sampler)
            var expected = Rng[1](UInt64(2026), UInt64(17), sampler=sampler)
            for _ in range(draws[scenario]):
                _ = expected.f32()
            var point = ShadingPoint[1](
                Point3f32[.world](0), Vec3f32[.world](0, 0, 1), scenario != 4
            )
            var direction = Vec3f32[.world](
                0.9, 0, -0.1
            ) if scenario == 4 else Vec3f32[.world](0, 0, -1)
            _ = sample_bsdf(
                SurfaceId.from_raw(ids[scenario]),
                surfaces,
                Rayf32[.world](Point3f32[.world](0), direction),
                point,
                rng,
            )
            for _ in range(4):
                assert_equal(
                    bitcast[.uint32](rng.f32()),
                    bitcast[.uint32](expected.f32()),
                )


def _packet_bsdf_draws[kind: MaterialKind, width: SIMDLength]() raises:
    var surfaces = SurfaceStore()
    _ = surfaces.add_metal(Color(0.5), 0.0)
    _ = surfaces.add_metal(Color(0.5), 0.3)
    _ = surfaces.add_dielectric(1.5)
    for pattern in range(4):
        var indices = SIMD[.uint32, width](UInt32.max)
        var path_ids = SIMD[.uint64, width](0)
        var active = SIMD[.bool, width](fill=False)
        var front = SIMD[.bool, width](fill=True)
        var eligible = False
        for lane in range(Int(width)):
            path_ids[lane] = UInt64(17 + lane)
            active[lane] = pattern != 0 and (
                pattern != 3 or lane == Int(width) - 1
            )
            if active[lane]:
                comptime if kind == .metal:
                    indices[lane] = UInt32(
                        1 if pattern >= 2 and lane % 2 == 0 else 0
                    )
                    eligible |= indices[lane] == 1
                else:
                    indices[lane] = 0
                    front[lane] = pattern != 2
                    eligible |= front[lane]
        var material = _MaterialParameters[width]()
        material.load[kind](surfaces, indices, 0.0, 0.0, active)
        var rng = Rng[width](UInt64(2026), path_ids)
        var expected = Rng[width](UInt64(2026), path_ids)
        var draws = 0
        if eligible:
            draws = 2 if kind == .metal else 1
        for _ in range(draws):
            _ = expected.f32()
        var sampled = material.sample[kind](
            Vec3[.float32, .world, width](0.9, 0, -0.1),
            Vec3[.float32, .world, width](0, 0, 1),
            front,
            rng,
            active=active,
        )
        for lane in range(Int(width)):
            if not active[lane]:
                assert_equal(sampled.ok[lane], False)
        for _ in range(4):
            var actual_draw = rng.f32()
            var expected_draw = expected.f32()
            for lane in range(Int(width)):
                assert_equal(
                    bitcast[.uint32](actual_draw[lane]),
                    bitcast[.uint32](expected_draw[lane]),
                )


def test_packet_bsdf_setup_preserves_draws_for_masks_smooth_metals_and_tir() raises:
    comptime for width in [1, 4, 8, 16]:
        _packet_bsdf_draws[.metal, width]()
        _packet_bsdf_draws[.dielectric, width]()
