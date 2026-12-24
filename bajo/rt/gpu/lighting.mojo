"""Prepared GPU light tables and device-safe direct-light sampling."""

from layout import TileTensor, Coord, Idx, row_major
from std.memory import bitcast
from max.gpu.host import DeviceBuffer, DeviceContext
from bajo.bvh.constants import PrimitiveKind
from bajo.core import Rayf32, Vec3f32
from bajo.rt.common import path_stage_seed
from bajo.rt.lighting import (
    _direct_light_scale,
    _emissive_hit_weight_from_pdf,
    _DirectLightGeometrySample,
)
from bajo.rt.shading import (
    METAL_DELTA_FUZZ_THRESHOLD,
    _evaluate_coated_diffuse,
    _evaluate_material,
)
from bajo.core.color import Color
from bajo.rt.render_types import SamplingConfig
from bajo.rt.material_types import Integrator, SurfaceId
from bajo.rt.scene_data import SceneData
from bajo.rt.wavefront_contract import DeviceWavePath, wavefront_rng_stage
from bajo.rt.gpu.views import GpuRtSceneView
from bajo.rt.gpu.upload import _upload_nonempty
from bajo.rt.delta_lights import LightKind
from bajo.rt.gpu.material_layout import GpuMetalLayout, GpuDielectricLayout
from bajo.rt.gpu.textures import (
    _sample_gpu_lambertian,
    _sample_gpu_metal,
    _sample_gpu_coated_albedo,
    _sample_gpu_coated_parameters,
)
from bajo.rt.gpu.light_layout import GPU_RT_LIGHT
from bajo.rt.gpu.light_sampling import sample_gpu_light


struct GpuRtLights:
    """Compact device light records matching the CPU power distribution."""

    var kinds: DeviceBuffer[.uint32]
    var fields: DeviceBuffer[.float32]
    var count: Int
    var total_weight: Float32
    var environment_weight: Float32
    var environment_alias_probabilities: DeviceBuffer[.float32]
    var environment_alias_indices: DeviceBuffer[.uint32]
    var environment_alias_count: Int
    var uniform_sampling_kind: PrimitiveKind
    var environment_metadata: DeviceBuffer[.uint32]
    var environment_fields: DeviceBuffer[.float32]
    var environment_components: Int
    var image_environment: Bool

    def __init__(
        out self,
        mut ctx: DeviceContext,
        world: SceneData,
    ) raises:
        var kinds = List[UInt32](capacity=len(world.lights().records))
        var fields = List[Float32](
            capacity=len(world.lights().records) * (GPU_RT_LIGHT.STRIDE + 1)
        )
        debug_assert["safe", _use_compiler_assume=True](
            len(world.lights().records) < (1 << 28),
            "GPU RT alias table supports fewer than 2^28 lights",
        )
        fields.extend(Span(world.lights().alias_probabilities))
        fields.resize(
            unsafe_uninit_length=len(world.lights().records)
            * (GPU_RT_LIGHT.STRIDE + 1)
        )
        var records = TileTensor(
            ptr=fields.unsafe_ptr().unsafe_offset(len(world.lights().records)),
            layout=row_major(
                Coord(len(world.lights().records), Idx[GPU_RT_LIGHT.STRIDE])
            ),
        )
        var uniform_kind = PrimitiveKind.unknown
        var homogeneous = True
        for light_idx, light in enumerate(world.lights().records):
            var kind = light.primitive.kind()
            var sampling_kind = (
                PrimitiveKind.unknown if light.kind()
                != .area else PrimitiveKind.sphere if kind
                == PrimitiveKind.sphere else PrimitiveKind.triangle
            )
            if light_idx == 0:
                uniform_kind = sampling_kind
            elif sampling_kind != uniform_kind:
                homogeneous = False
            var radiance = light.radiance
            kinds.append(
                (world.lights().alias_indices[light_idx] << UInt32(4))
                | (kind.value() & UInt32(15))
            )
            var record = records[light_idx, :]
            comptime for axis in range(3):
                record[GPU_RT_LIGHT.P0_X + axis] = light.p0[axis]
                record[GPU_RT_LIGHT.P1_X + axis] = light.p1[axis]
                record[GPU_RT_LIGHT.P2_X + axis] = light.p2[axis]
                record[GPU_RT_LIGHT.E_X + axis] = radiance[axis]
            record[GPU_RT_LIGHT.RADIUS] = light.radius
            record[
                GPU_RT_LIGHT.ALIAS_PROBABILITY
            ] = world.lights().alias_probabilities[light_idx]
            record[GPU_RT_LIGHT.UV0] = light.uv0_u
            record[GPU_RT_LIGHT.UV0 + 1] = light.uv0_v
            record[GPU_RT_LIGHT.UV0 + 2] = light.uv1_u
            record[GPU_RT_LIGHT.UV0 + 3] = light.uv1_v
            record[GPU_RT_LIGHT.UV0 + 4] = light.uv2_u
            record[GPU_RT_LIGHT.UV0 + 5] = light.uv2_v
            record[GPU_RT_LIGHT.PRIMITIVE] = bitcast[.float32](
                light.primitive.value
            )
            record[GPU_RT_LIGHT.FLAGS] = bitcast[.float32](light.flags)
            record[GPU_RT_LIGHT.spectrum] = bitcast[.float32](
                world.lights().spectrum_ids[light_idx]
            )
            record[GPU_RT_LIGHT.selection_weight] = light.weight
            comptime for row in range(3):
                comptime for column in range(3):
                    record[
                        GPU_RT_LIGHT.spot_inverse + row * 3 + column
                    ] = Pointer(to=light.spot_inverse.m00).unsafe_offset(
                        row * 4 + column
                    )[]
        self.kinds = _upload_nonempty(ctx, kinds)
        self.fields = _upload_nonempty(ctx, fields)
        self.count = len(world.lights().records)
        self.total_weight = world.total_light_weight()
        self.environment_weight = world.environment_weight()
        self.environment_alias_count = len(
            world.environment_alias_probabilities()
        )
        if self.environment_alias_count > Int(Int32.max):
            raise Error("GPU environment table exceeds Int32 indexing")
        var probabilities = List[Float32]()
        var aliases = List[UInt32]()
        var metadata = List[UInt32]()
        var environment_fields = List[Float32]()
        for index in range(world.environment_count()):
            ref environment = world.environment(index)
            metadata.extend(
                [
                    environment.kind.value(),
                    environment.texture_index,
                    environment.spectrum,
                    UInt32(len(probabilities)),
                    UInt32(len(world.environment_alias_probabilities(index))),
                ]
            )
            environment_fields.extend(
                [
                    environment.scale.x,
                    environment.scale.y,
                    environment.scale.z,
                    world.environment_component_weight(index),
                ]
            )
            comptime for field in range(12):
                environment_fields.append(
                    Pointer(to=environment.world_to_light.m00).unsafe_offset(
                        field
                    )[]
                )
            comptime for field in range(12):
                environment_fields.append(
                    Pointer(to=environment.light_to_world.m00).unsafe_offset(
                        field
                    )[]
                )
            probabilities.extend(
                Span(world.environment_alias_probabilities(index))
            )
            aliases.extend(Span(world.environment_alias_indices(index)))
        if len(probabilities) > Int(Int32.max):
            raise Error("combined GPU environment tables exceed Int32 indexing")
        self.environment_alias_probabilities = _upload_nonempty(
            ctx, probabilities
        )
        self.environment_alias_indices = _upload_nonempty(ctx, aliases)
        self.environment_metadata = _upload_nonempty(ctx, metadata)
        self.environment_fields = _upload_nonempty(ctx, environment_fields)
        self.environment_components = world.environment_count()
        self.image_environment = world.has_image_environment()
        self.uniform_sampling_kind = (
            uniform_kind if homogeneous
            and self.environment_weight <= 0.0 else PrimitiveKind.unknown
        )


@fieldwise_init
struct GpuDirectLightSample(TrivialRegisterPassable):
    var valid: Bool
    var direction: Vec3f32[.world]
    var contribution: Color
    var shadow_t_max: Float32
    var light_id: UInt32

    @staticmethod
    def make_empty() -> Self:
        return Self(False, Vec3f32[.world](0.0), Color(0.0), 0.0, UInt32(0))


@inline(.always)
def _sample_direct_light_candidate[
    integrator: Integrator,
    light_kind: PrimitiveKind = .unknown,
    coated_pass: Bool = False,
](
    path: DeviceWavePath,
    incoming_ray: Rayf32[.world],
    hit_t: Float32,
    normal: Vec3f32[.world],
    uv_u: Float32,
    uv_v: Float32,
    surface_value: UInt32,
    scene: GpuRtSceneView,
    sampling: SamplingConfig[_, _, _],
    bounce: UInt32,
    front_face: Bool = True,
    use_mis: Bool = integrator == .mis,
) -> GpuDirectLightSample:
    comptime assert Integrator.uses_direct_lighting[integrator]
    comptime assert light_kind in (
        PrimitiveKind.unknown,
        PrimitiveKind.sphere,
        PrimitiveKind.triangle,
    )
    if scene.total_light_weight <= 0.0:
        return GpuDirectLightSample.make_empty()

    var surface_kind = SurfaceId.kind_from_raw(surface_value)
    comptime if coated_pass:
        if surface_kind != .coated_diffuse:
            return GpuDirectLightSample.make_empty()
    else:
        if surface_kind == .coated_diffuse:
            return GpuDirectLightSample.make_empty()
    if surface_kind == .emissive:
        return GpuDirectLightSample.make_empty()
    if surface_kind == .dielectric:
        var index = Int(SurfaceId.index_from_raw(surface_value))
        var material = TileTensor(
            ptr=scene.dielectrics,
            layout=row_major(Coord(index + 1, Idx[GpuDielectricLayout.STRIDE])),
        )
        if (
            material.load[invariant=False](
                (index, GpuDielectricLayout.ROUGHNESS)
            )
            < 1.0e-3
            or material.load[invariant=False]((index, GpuDielectricLayout.ETA))
            == 1.0
        ):
            return GpuDirectLightSample.make_empty()

    comptime if not coated_pass:
        if surface_kind == .metal:
            # Delta mirrors cannot contribute to a sampled direct-light ray.
            var index = Int(SurfaceId.index_from_raw(surface_value))
            var material = TileTensor(
                ptr=scene.metals,
                layout=row_major(Coord(index + 1, Idx[GpuMetalLayout.STRIDE])),
            )
            if (
                material.load[invariant=False]((index, GpuMetalLayout.FUZZ))
                <= METAL_DELTA_FUZZ_THRESHOLD
            ):
                return GpuDirectLightSample.make_empty()

    var candidate = sample_gpu_light[spectral=False, light_kind=light_kind](
        path,
        incoming_ray,
        hit_t,
        normal,
        surface_value,
        scene,
        sampling,
        bounce,
    )
    var geometry = _DirectLightGeometrySample[1](
        candidate.valid,
        candidate.direction,
        candidate.surface_cosine,
        candidate.light_pdf,
        candidate.shadow_t_max,
    )
    var emission = candidate.emission
    var light_id = candidate.light_id
    if not geometry.valid:
        return GpuDirectLightSample.make_empty()
    var material_idx = Int(SurfaceId.index_from_raw(surface_value))
    var value: Color
    var bsdf_pdf: Float32
    match surface_kind:
        case .dielectric:
            var material = TileTensor(
                ptr=scene.dielectrics,
                layout=row_major(
                    Coord(material_idx + 1, Idx[GpuDielectricLayout.STRIDE])
                ),
            )
            var evaluation = _evaluate_material[.dielectric, 1](
                incoming_ray.d,
                normal,
                Color(0.0),
                material.load[invariant=False](
                    (material_idx, GpuDielectricLayout.ETA)
                ),
                geometry.direction,
                material.load[invariant=False](
                    (material_idx, GpuDielectricLayout.ROUGHNESS)
                ),
                front_face,
            )
            value = evaluation.value
            bsdf_pdf = evaluation.pdf
        case .lambertian:
            comptime if not coated_pass:
                var evaluation = _evaluate_material[.lambertian, 1](
                    incoming_ray.d,
                    normal,
                    _sample_gpu_lambertian(
                        surface_value,
                        uv_u,
                        uv_v,
                        scene.lambertians,
                        scene.lambertian_texture_indices,
                        scene.texture_descs,
                        scene.texture_pixels,
                        sampling.textures.footprint(
                            path.path_id, SIMD[.bool, 1](True)
                        ),
                    ),
                    1.0,
                    geometry.direction,
                )
                value = evaluation.value
                bsdf_pdf = evaluation.pdf
            else:
                return GpuDirectLightSample.make_empty()
        case .metal:
            comptime if not coated_pass:
                var material = TileTensor(
                    ptr=scene.metals,
                    layout=row_major(
                        Coord(material_idx + 1, Idx[GpuMetalLayout.STRIDE])
                    ),
                )
                var evaluation = _evaluate_material[.metal, 1](
                    incoming_ray.d,
                    normal,
                    _sample_gpu_metal(
                        surface_value,
                        uv_u,
                        uv_v,
                        scene.metals,
                        scene.texture_descs,
                        scene.texture_pixels,
                        sampling.textures.footprint(
                            path.path_id, SIMD[.bool, 1](True)
                        ),
                    ),
                    material.load[invariant=False](
                        (material_idx, GpuMetalLayout.FUZZ)
                    ),
                    geometry.direction,
                )
                value = evaluation.value
                bsdf_pdf = evaluation.pdf
            else:
                return GpuDirectLightSample.make_empty()
        case .coated_diffuse:
            comptime if coated_pass:
                var coated = _sample_gpu_coated_parameters(
                    scene.coated_diffuses,
                    material_idx,
                    uv_u,
                    uv_v,
                    scene.coated_diffuse_texture_indices,
                    scene.texture_descs,
                    scene.texture_pixels,
                    sampling.textures.footprint(
                        path.path_id, SIMD[.bool, 1](True)
                    ),
                )
                var evaluation = _evaluate_coated_diffuse(
                    incoming_ray.d,
                    normal,
                    _sample_gpu_coated_albedo(
                        surface_value,
                        uv_u,
                        uv_v,
                        scene.coated_diffuses,
                        scene.coated_diffuse_texture_indices,
                        scene.texture_descs,
                        scene.texture_pixels,
                        sampling.textures.footprint(
                            path.path_id, SIMD[.bool, 1](True)
                        ),
                    ),
                    coated,
                    geometry.direction,
                    estimator_seed=path_stage_seed(
                        sampling, path.path_id, wavefront_rng_stage(bounce)
                    ),
                )
                value = evaluation.value
                bsdf_pdf = evaluation.pdf
            else:
                return GpuDirectLightSample.make_empty()
        case _:
            return GpuDirectLightSample.make_empty()
    var scale = _direct_light_scale[1](
        Integrator.mis if use_mis else Integrator.nee,
        geometry.surface_cosine,
        geometry.light_pdf,
        bsdf_pdf,
        True,
        candidate.is_delta,
    )
    return GpuDirectLightSample(
        scale > 0.0,
        geometry.direction,
        Color(path.tx, path.ty, path.tz) * value * emission * scale,
        geometry.shadow_t_max,
        light_id,
    )


@inline(.always)
def _sample_direct_light_by_kind[
    integrator: Integrator,
](
    path: DeviceWavePath,
    incoming_ray: Rayf32[.world],
    hit_t: Float32,
    normal: Vec3f32[.world],
    uv_u: Float32,
    uv_v: Float32,
    surface_value: UInt32,
    scene: GpuRtSceneView,
    sampling: SamplingConfig[_, _, _],
    bounce: UInt32,
    uniform_sampling_kind: UInt32,
    front_face: Bool = True,
    use_mis: Bool = integrator == .mis,
) -> GpuDirectLightSample:
    """Keep MIS light specialization inside lighting, not traversal kernels."""
    if use_mis:
        if uniform_sampling_kind == PrimitiveKind.sphere.value():
            return _sample_direct_light_candidate[integrator, .sphere](
                path,
                incoming_ray,
                hit_t,
                normal,
                uv_u,
                uv_v,
                surface_value,
                scene,
                sampling,
                bounce,
                front_face,
                True,
            )
        if uniform_sampling_kind == PrimitiveKind.triangle.value():
            return _sample_direct_light_candidate[integrator, .triangle](
                path,
                incoming_ray,
                hit_t,
                normal,
                uv_u,
                uv_v,
                surface_value,
                scene,
                sampling,
                bounce,
                front_face,
                True,
            )
    return _sample_direct_light_candidate[integrator](
        path,
        incoming_ray,
        hit_t,
        normal,
        uv_u,
        uv_v,
        surface_value,
        scene,
        sampling,
        bounce,
        front_face,
        use_mis,
    )


@inline(.always)
def _gpu_emissive_hit_weight[
    integrator: Integrator
](
    bounce: UInt32,
    previous_delta: Bool,
    previous_bsdf_pdf: Float32,
    light_pdf: Float32,
    use_mis: Bool,
) -> Float32:
    """Choose the direct estimator without specializing traversal."""
    var estimator = integrator
    comptime if Integrator.uses_direct_lighting[integrator]:
        estimator = Integrator.mis if use_mis else Integrator.nee
    return _emissive_hit_weight_from_pdf[1](
        estimator, bounce, previous_delta, previous_bsdf_pdf, light_pdf
    )
