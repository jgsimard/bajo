"""CPU scalar and packet BSDF setup over shared host/device shading."""

from layout import TileTensor, Coord, Idx, col_major, row_major
from bajo.core import Vec3, Vec3f32, Rayf32, dot
from bajo.core.tensor_gather import gather_record_vec3
from bajo.core.random import Rng
from bajo.core.optics import conductor_k_from_reflectance
from bajo.rt.material_parameters import CoatedParameters
from bajo.rt.material_storage import load_coated_parameters, CoatedDiffuseLayout
from bajo.rt.shading import (
    _evaluate_coated_diffuse,
    _evaluate_material,
    _sample_coated_diffuse,
    _sample_material,
)
from bajo.core.color import Color
from bajo.core.texture_filter import TextureFootprint
from bajo.rt.bsdf_sampling import draw_bsdf_samples
from bajo.rt.material_types import (
    MaterialKind,
    NO_TEXTURE,
    SurfaceId,
    SurfaceStore,
    SURFACE_INDEX_MASK,
    gather_material_field,
)
from bajo.rt.shading_types import BsdfEvaluation, BsdfSample, ShadingPoint


struct _MaterialParameters[length: SIMDLength]:
    var albedo: Vec3[.float32, .world, Self.length]
    # Fuzz/roughness, or the dielectric refraction index.
    var parameter: SIMD[.float32, Self.length]
    var roughness: SIMD[.float32, Self.length]
    var coated: CoatedParameters[Self.length]

    def __init__(out self):
        self.albedo = Vec3[.float32, .world, Self.length](0.0)
        self.parameter = SIMD[.float32, Self.length](1.0)
        self.roughness = 0.0
        self.coated = {}

    def gather[
        kind: MaterialKind
    ](
        mut self,
        surfaces: SurfaceStore,
        indices: SIMD[.uint32, Self.length],
        active: SIMD[.bool, Self.length],
    ):
        comptime if kind == .metal or kind == .dielectric:
            if not active.reduce_or():
                return
            var ids = active.select(indices, 0)
            comptime if kind == .metal:
                self.parameter = active.select(
                    gather_material_field[.float32, "fuzz"](
                        surfaces.metals, ids
                    ),
                    1,
                )
            else:
                self.parameter = active.select(
                    gather_material_field[.float32, "refraction_index"](
                        surfaces.dielectrics, ids
                    ),
                    1,
                )
                self.roughness = active.select(
                    gather_material_field[.float32, "roughness"](
                        surfaces.dielectrics, ids
                    ),
                    0,
                )

    def load[
        kind: MaterialKind,
        LOAD_ALBEDO: Bool = True,
        LOAD_CONDUCTOR: Bool = True,
    ](
        mut self,
        surfaces: SurfaceStore,
        indices: SIMD[.uint32, Self.length],
        u: SIMD[.float32, Self.length],
        v: SIMD[.float32, Self.length],
        active: SIMD[.bool, Self.length],
        coated_fields: Optional[ImmSpan[Float32, _]] = Optional[
            ImmSpan[Float32, ImmStaticOrigin]
        ](),
        footprint: TextureFootprint[Self.length] = TextureFootprint[
            Self.length
        ].point(),
    ):
        """Load one material group from authoring records or prepared tables."""
        if not active.reduce_or():
            return
        var surface = SurfaceId[Self.length](
            SurfaceId.pack_raw(kind, 0) | indices
        )
        var texture_albedo = True
        var texture_roughness = True
        var albedo = self.albedo
        comptime if kind == .coated_diffuse:
            if coated_fields and len(coated_fields.value()) > 0:
                var first = 0
                while not active[first]:
                    first += 1
                var ids = active.select(indices, indices[first])
                var uniform = ids.eq(ids[first]).reduce_and()
                var records = TileTensor(
                    ptr=coated_fields.value().unsafe_ptr(),
                    layout=col_major(
                        Coord(
                            len(surfaces.coated_diffuses),
                            Idx[CoatedDiffuseLayout.STRIDE],
                        )
                    ),
                )
                self.coated = load_coated_parameters(records, ids, uniform)
                comptime if LOAD_ALBEDO:
                    albedo = gather_record_vec3[
                        .world, CoatedDiffuseLayout.ALBEDO
                    ](records, ids, uniform)
                if uniform:
                    ref source = surfaces.coated_diffuses[Int(ids[first])]
                    texture_albedo = source.texture_index != NO_TEXTURE
                    texture_roughness = (
                        source.roughness_texture_index != NO_TEXTURE
                    )
            else:
                for lane in range(Self.length):
                    if active[lane]:
                        self.coated.set_lane(
                            lane,
                            CoatedParameters[1].from_material(
                                surfaces.coated_diffuses[Int(indices[lane])]
                            ),
                        )
            if texture_roughness:
                self.coated.conductor_roughness = (
                    surfaces.sample_conductor_roughness(
                        surface, u, v, active, footprint
                    )
                )
        else:
            self.gather[kind](surfaces, indices, active)
        comptime if LOAD_ALBEDO and kind in [
            MaterialKind.lambertian,
            MaterialKind.metal,
            MaterialKind.coated_diffuse,
        ]:
            if texture_albedo:
                albedo = surfaces.sample_albedo(
                    surface, u, v, active, footprint
                )
            self.albedo = Vec3.select(active, albedo, self.albedo)
        comptime if kind == .coated_diffuse and LOAD_CONDUCTOR:
            var from_reflectance = active & gather_material_field[
                .uint8, "conductor_reflectance"
            ](surfaces.coated_diffuses, active.select(indices, 0)).ne(0)
            if from_reflectance.reduce_or():
                var r: Vec3[.float32, .world, Self.length]
                comptime if LOAD_ALBEDO:
                    r = self.albedo
                else:
                    r = surfaces.sample_albedo(
                        surface, u, v, from_reflectance, footprint
                    )
                self.coated.conductor_eta = Vec3.select(
                    from_reflectance,
                    Vec3[.float32, .world, Self.length](1.0) / self.coated.eta,
                    self.coated.conductor_eta,
                )
                self.coated.conductor_k = Vec3.select(
                    from_reflectance,
                    conductor_k_from_reflectance(r) / self.coated.eta,
                    self.coated.conductor_k,
                )

    def evaluate[
        kind: MaterialKind
    ](
        self,
        direction: Vec3[.float32, .world, Self.length],
        normal: Vec3[.float32, .world, Self.length],
        outgoing: Vec3[.float32, .world, Self.length],
        estimator_seed: SIMD[.uint32, Self.length] = 0,
        active: SIMD[.bool, Self.length] = SIMD[.bool, Self.length](fill=True),
        front_face: SIMD[.bool, Self.length] = SIMD[.bool, Self.length](
            fill=True
        ),
    ) -> BsdfEvaluation[Self.length]:
        comptime if kind == .coated_diffuse:
            return _evaluate_coated_diffuse(
                direction,
                normal,
                self.albedo,
                self.coated,
                outgoing,
                active=active,
                estimator_seed=estimator_seed,
            )
        else:
            return _evaluate_material[kind, Self.length](
                direction,
                normal,
                self.albedo,
                self.parameter,
                outgoing,
                self.roughness,
                front_face,
            )

    def sample[
        kind: MaterialKind
    ](
        self,
        direction: Vec3[.float32, .world, Self.length],
        normal: Vec3[.float32, .world, Self.length],
        front_face: SIMD[.bool, Self.length],
        mut rng: Rng[Self.length],
        estimator_seed: SIMD[.uint32, Self.length] = 0,
        active: SIMD[.bool, Self.length] = SIMD[.bool, Self.length](fill=True),
    ) -> BsdfSample[Self.length]:
        """Consume the same draws for scalar and packet material sampling."""
        comptime assert MaterialKind.has_bsdf[kind]
        var draws = draw_bsdf_samples[kind, Self.length](
            direction,
            normal,
            self.parameter,
            self.roughness,
            front_face,
            rng,
            active,
        )
        var sampled: BsdfSample[Self.length]
        comptime if kind == .coated_diffuse:
            sampled = _sample_coated_diffuse(
                direction,
                normal,
                self.albedo,
                self.coated,
                draws.u,
                draws.v,
                active=active,
                estimator_seed=estimator_seed,
            )
        else:
            sampled = _sample_material[kind, Self.length](
                direction,
                normal,
                self.albedo,
                self.parameter,
                front_face,
                draws.u,
                draws.v,
                self.roughness,
                draws.w,
            )
        sampled.ok &= active
        return sampled^


def _evaluate_surface[
    kind: MaterialKind
](
    surface: SurfaceId[1],
    surfaces: SurfaceStore,
    ray: Rayf32[.world],
    hit: ShadingPoint[1],
    outgoing: Vec3f32[.world],
    estimator_seed: UInt32,
) -> BsdfEvaluation[1]:
    var material = _MaterialParameters[1]()
    comptime if kind != MaterialKind.emissive:
        material.load[kind](
            surfaces,
            surface.value & SURFACE_INDEX_MASK,
            hit.uv_u,
            hit.uv_v,
            True,
            footprint=hit.footprint,
        )
    return material.evaluate[kind](
        ray.d, hit.normal, outgoing, estimator_seed, front_face=hit.front_face
    )


def _sample_surface[
    kind: MaterialKind
](
    surface: SurfaceId[1],
    surfaces: SurfaceStore,
    ray: Rayf32[.world],
    hit: ShadingPoint[1],
    mut rng: Rng[1],
    estimator_seed: UInt32,
) -> BsdfSample[1]:
    var material = _MaterialParameters[1]()
    material.load[kind](
        surfaces,
        surface.value & SURFACE_INDEX_MASK,
        hit.uv_u,
        hit.uv_v,
        True,
        footprint=hit.footprint,
    )
    return material.sample[kind](
        ray.d, hit.normal, hit.front_face, rng, estimator_seed
    )


def evaluate_bsdf(
    surface: SurfaceId[1],
    surfaces: SurfaceStore,
    ray: Rayf32[.world],
    hit: ShadingPoint[1],
    out_direction: Vec3f32[.world],
    estimator_seed: UInt32 = 0,
) -> BsdfEvaluation[1]:
    match surface.kind():
        case .lambertian:
            return _evaluate_surface[.lambertian](
                surface, surfaces, ray, hit, out_direction, estimator_seed
            )
        case .metal:
            return _evaluate_surface[.metal](
                surface, surfaces, ray, hit, out_direction, estimator_seed
            )
        case .coated_diffuse:
            return _evaluate_surface[.coated_diffuse](
                surface, surfaces, ray, hit, out_direction, estimator_seed
            )
        case .dielectric:
            return _evaluate_surface[.dielectric](
                surface, surfaces, ray, hit, out_direction, estimator_seed
            )
        case .emissive:
            return _evaluate_surface[.emissive](
                surface, surfaces, ray, hit, out_direction, estimator_seed
            )
        case .mix:
            var index = Int(surface.index())
            var children = TileTensor(
                surfaces.mix_surfaces,
                row_major(Coord(len(surfaces.mix_surfaces) // 2, Idx[2])),
            )
            var first = evaluate_bsdf(
                SurfaceId.from_raw(children[index, 0]),
                surfaces,
                ray,
                hit,
                out_direction,
                estimator_seed,
            )
            var second = evaluate_bsdf(
                SurfaceId.from_raw(children[index, 1]),
                surfaces,
                ray,
                hit,
                out_direction,
                estimator_seed,
            )
            var amount = surfaces.sample_mix_amount(
                index, hit.uv_u[0], hit.uv_v[0], hit.footprint
            )
            return BsdfEvaluation[1](
                first.value * (1.0 - amount) + second.value * amount,
                first.pdf * (1.0 - amount) + second.pdf * amount,
                first.delta & second.delta,
            )


def sample_bsdf(
    surface: SurfaceId[1],
    surfaces: SurfaceStore,
    ray: Rayf32[.world],
    hit: ShadingPoint[1],
    mut rng: Rng[1],
    estimator_seed: UInt32 = 0,
) -> BsdfSample[1]:
    match surface.kind():
        case .lambertian:
            return _sample_surface[.lambertian](
                surface, surfaces, ray, hit, rng, estimator_seed
            )
        case .metal:
            return _sample_surface[.metal](
                surface, surfaces, ray, hit, rng, estimator_seed
            )
        case .coated_diffuse:
            return _sample_surface[.coated_diffuse](
                surface, surfaces, ray, hit, rng, estimator_seed
            )
        case .dielectric:
            return _sample_surface[.dielectric](
                surface, surfaces, ray, hit, rng, estimator_seed
            )
        case .emissive:
            return BsdfSample(
                hit.normal,
                Color(0.0),
                0.0,
                False,
                False,
            )
        case .mix:
            var index = Int(surface.index())
            var amount = surfaces.sample_mix_amount(
                index, hit.uv_u[0], hit.uv_v[0], hit.footprint
            )
            var choose_second = rng.f32() < amount
            var children = TileTensor(
                surfaces.mix_surfaces,
                row_major(Coord(len(surfaces.mix_surfaces) // 2, Idx[2])),
            )
            var selected = SurfaceId.from_raw(
                children[index, 1 if choose_second else 0]
            )
            var sampled = sample_bsdf(
                selected, surfaces, ray, hit, rng, estimator_seed
            )
            if sampled.ok[0]:
                if sampled.delta[0]:
                    sampled.pdf *= amount if choose_second else (1.0 - amount)
                else:
                    var evaluated = evaluate_bsdf(
                        surface,
                        surfaces,
                        ray,
                        hit,
                        sampled.direction,
                        estimator_seed,
                    )
                    sampled.pdf = evaluated.pdf
                    sampled.weight = evaluated.value * (
                        max(dot(hit.normal, sampled.direction), 0.0)
                        / max(evaluated.pdf, 1.0e-20)
                    )
            return sampled^
