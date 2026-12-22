"""Host/device-safe path tracing helpers shared by CPU and GPU integrators."""

from bajo.rt.texture_path_state import TexturePathView
from bajo.rt.filter import FilterView
from bajo.core.mappings import equal_area_sphere_to_square

from std.math import pi

from bajo.core import Vec3, normalize
from bajo.core.random import Rng, _mix32
from bajo.core.color import Color
from bajo.rt.render_types import SamplingConfig
from bajo.rt.material_types import Environment, SurfaceStore
from bajo.rt.lighting_types import _light_importance
from bajo.rt.wavefront_contract import (
    wavefront_rng_roulette_stage,
    wavefront_rng_subsequence,
)
from bajo.rt.environment_footprint import environment_texture_coordinates
from bajo.rt.texture_footprint import TextureRayContext


comptime RUSSIAN_ROULETTE_START_DEPTH = UInt32(5)
comptime RUSSIAN_ROULETTE_MIN_SURVIVAL = Float32(0.05)
comptime RUSSIAN_ROULETTE_MAX_SURVIVAL = Float32(0.95)


@fieldwise_init
struct RussianRouletteResult[length: SIMDLength = 1](Copyable, Writable):
    var survived: SIMD[.bool, Self.length]
    var throughput: Vec3[.float32, .world, Self.length]


def sky_color[
    length: SIMDLength
](direction: Vec3[.float32, .world, length]) -> Vec3[.float32, .world, length]:
    var unit_direction = normalize(direction)
    var a = 0.5 * (unit_direction.y + 1.0)
    return (1.0 - a) * Vec3[.float32, .world, length](1.0) + a * Vec3[
        .float32, .world, length
    ](0.5, 0.7, 1.0)


def environment_radiance[
    length: SIMDLength
](
    environment: Environment,
    surfaces: SurfaceStore,
    direction: Vec3[.float32, .world, length],
) -> Vec3[.float32, .world, length]:
    """Evaluate scene-owned miss radiance on the CPU."""
    match environment.kind:
        case .black:
            return Vec3[.float32, .world, length](0.0)
        case .procedural:
            return sky_color(direction)
        case .uniform:
            return Vec3[.float32, .world, length](
                environment.scale.x[0],
                environment.scale.y[0],
                environment.scale.z[0],
            )
        case .image:
            pass
    ref transform = environment.world_to_light
    var light_direction = Vec3[.float32, .local, length](
        transform.m00[0] * direction.x
        + transform.m01[0] * direction.y
        + transform.m02[0] * direction.z,
        transform.m10[0] * direction.x
        + transform.m11[0] * direction.y
        + transform.m12[0] * direction.z,
        transform.m20[0] * direction.x
        + transform.m21[0] * direction.y
        + transform.m22[0] * direction.z,
    )
    var uv = equal_area_sphere_to_square(light_direction)
    var sampled = surfaces.image_textures[
        Int(environment.texture_index)
    ].sample_environment(uv.u, uv.v)
    return sampled * Vec3[.float32, .world, length](
        environment.scale.x, environment.scale.y, environment.scale.z
    )


def filtered_environment_radiance[
    length: SIMDLength
](
    environment: Environment,
    surfaces: SurfaceStore,
    direction: Vec3[.float32, .world, length],
    context: TextureRayContext[length, _],
) -> Vec3[.float32, .world, length]:
    if environment.kind != .image:
        return environment_radiance(environment, surfaces, direction)
    var uv, footprint = environment_texture_coordinates(
        environment.world_to_light, direction, context=context
    )
    return (
        surfaces.image_textures[
            Int(environment.texture_index)
        ].sample_environment_filtered(uv.u, uv.v, footprint)
        * environment.scale.broadcast[length]()
    )


def environment_light_pdf[
    length: SIMDLength
](
    environment: Environment,
    surfaces: SurfaceStore,
    environment_weight: Float32,
    total_light_weight: Float32,
    direction: Vec3[.float32, .world, length],
) -> SIMD[.float32, length]:
    """Environment sampling density in world-space solid-angle measure."""
    if environment_weight <= 0.0 or total_light_weight <= 0.0:
        return 0.0
    match environment.kind:
        case .black | .procedural | .uniform:
            return environment_weight / (4.0 * pi * total_light_weight)
        case .image:
            pass

    return environment_pdf_from_radiance(
        environment,
        environment_weight,
        total_light_weight,
        environment_radiance(environment, surfaces, direction),
    )


def environment_pdf_from_radiance[
    length: SIMDLength
](
    environment: Environment,
    environment_weight: Float32,
    total_light_weight: Float32,
    emission: Vec3[.float32, .world, length],
) -> SIMD[.float32, length]:
    """Density from an unfiltered base texel, never from filtered radiance."""
    if environment_weight <= 0.0 or total_light_weight <= 0.0:
        return 0.0
    if environment.kind != .image:
        return environment_weight / (4.0 * pi * total_light_weight)
    # A uniform half keeps every direction sampleable when filtering spreads
    # energy beyond bright base texels. The image alias table stays unchanged.
    return (
        0.5
        * (_light_importance(emission) + environment_weight / (4 * pi))
        / total_light_weight
    )


def path_stage_rng(seed: UInt64, path_id: UInt32, stage: UInt32) -> Rng[1]:
    """Create the deterministic Philox stream owned by one path stage."""
    return path_stage_rng(
        SamplingConfig(
            seed,
            .independent,
            1,
            0,
            1,
            1,
            filter=FilterView(),
            textures=TexturePathView(),
        ),
        path_id,
        stage,
    )


def path_stage_rng[
    length: SIMDLength = 1
](
    sampling: SamplingConfig[_, _, _],
    path_id: SIMD[.uint32, length],
    stage: UInt32,
) -> Rng[length]:
    """Create a batch-invariant stream for one pixel sample and path stage."""
    var batch_spp = sampling.samples_per_pixel
    var pixel_id = path_id / batch_spp
    var sample_index = sampling.sample_offset + path_id % batch_spp
    var sampler = sampling.sampler
    match sampler:
        case .independent:
            var canonical_path_id = (
                pixel_id * sampling.sequence_length + sample_index
            )
            return Rng[length](
                seed=sampling.seed,
                id=wavefront_rng_subsequence(canonical_path_id, stage),
            )
        case .halton | .r2 | .owen_sobol | .sz | .stbn | .z_sobol:
            pass
    return Rng[length](
        seed=sampling.seed,
        id=wavefront_rng_subsequence(pixel_id, stage),
        sampler=sampler,
        sample_index=sample_index.cast[.uint64](),
        pixel_id=pixel_id,
        image_width=sampling.image_width,
        stage=stage,
        sequence_length=sampling.sequence_length,
        image_height=sampling.image_height,
    )


def path_stage_seed[
    length: SIMDLength = 1
](
    sampling: SamplingConfig[_, _, _],
    path_id: SIMD[.uint32, length],
    stage: UInt32,
) -> SIMD[.uint32, length]:
    """Hash an integer pixel/sample/stage identity for internal estimators.

    Absolute sample indices preserve sample-batch and queue-chunk invariance.
    Floating-point directions must not choose estimator random streams: small
    CPU/GPU rounding differences would otherwise change every internal draw.
    """
    var pixel_id = path_id / sampling.samples_per_pixel
    var sample_index = (
        sampling.sample_offset + path_id % sampling.samples_per_pixel
    )
    var seed = _mix32(UInt32(sampling.seed))
    seed = _mix32(seed ^ UInt32(sampling.seed >> UInt64(32)))
    var path_seed = _mix32(seed ^ pixel_id)
    path_seed = _mix32(path_seed ^ sample_index)
    return _mix32(path_seed ^ stage)


def russian_roulette(
    seed: UInt64,
    path_id: UInt32,
    depth: UInt32,
    throughput: Color,
) -> RussianRouletteResult[1]:
    """Unbiased continuation using a stream separate from BSDF sampling."""
    return russian_roulette(
        SamplingConfig(
            seed,
            .independent,
            1,
            0,
            1,
            1,
            filter=FilterView(),
            textures=TexturePathView(),
        ),
        path_id,
        depth,
        throughput,
    )


def russian_roulette[
    length: SIMDLength = 1
](
    sampling: SamplingConfig[_, _, _],
    path_id: SIMD[.uint32, length],
    depth: UInt32,
    throughput: Vec3[.float32, .world, length],
) -> RussianRouletteResult[length]:
    """Batch-invariant continuation using the configured sample sequence."""
    if depth < RUSSIAN_ROULETTE_START_DEPTH:
        return RussianRouletteResult[length](
            SIMD[.bool, length](fill=True), throughput
        )
    var maximum = throughput.max_component()
    var eligible = maximum.gt(0.0)
    var survival = maximum.clamp(
        RUSSIAN_ROULETTE_MIN_SURVIVAL,
        RUSSIAN_ROULETTE_MAX_SURVIVAL,
    )
    if not eligible.reduce_or():
        return RussianRouletteResult[length](eligible, throughput)
    var rng = path_stage_rng(
        sampling, path_id, wavefront_rng_roulette_stage(depth - UInt32(1))
    )
    var survived = eligible & rng.f32().lt(survival)
    return RussianRouletteResult[length](
        survived, throughput / survived.select(survival, 1.0)
    )
