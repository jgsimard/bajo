"""CPU-prepared scene ownership and traversal."""

from layout import TileTensor, Coord, Idx, row_major
from std.utils.numerics import max_finite
from std.sys.info import size_of
from std.math import pi

from std.bit import count_trailing_zeros
from std.memory import pack_bits
from std.memory import ArcPointer

from bajo.bvh.constants import EMPTY_LANE, PrimitiveKind
from bajo.core.geometry import (
    Sphere,
    orient_surface_normal,
    interpolate_triangle_attribute,
    triangle_uv_derivatives,
    triangle_uv_gradients,
    triangle_barycentric_gradients,
    sphere_uv_derivatives,
)
from bajo.bvh.cpu import (
    CpuBlasSet,
    CpuBvhBuildMethod,
    CpuTraversalMode,
    CpuTlas,
    build_cpu_sphere_blas_set,
    build_cpu_triangle_blas_set,
    trace_blas_set,
    trace_blas_set_packet,
    trace_blas_set_packet_any_hit,
    trace_blas_set_packet_adaptive,
    trace_blas_set_packet_selected,
)
from bajo.bvh.types import Hit
from bajo.core import (
    Affine3,
    Frame,
    GeoKind,
    Point3,
    Point3f32,
    Ray,
    Rayf32,
    Vec3,
    Vec3f32,
    dot,
)

from bajo.rt.material_types import (
    PrimitiveId,
    SurfaceId,
    NO_TEXTURE,
    PRIMITIVE_INDEX_BITS,
)
from bajo.rt.shading_types import HitRecord, SurfaceHit
from bajo.rt.texture_footprint import (
    TextureRayContext,
    filter_sphere_pole,
    ShadingDifferentials,
    normalized_derivative,
)
from bajo.rt.texture_chart import _world_gradient
from bajo.core.texture_filter import TextureFootprint
from bajo.rt.scene_data import SceneData
from bajo.rt.media import SceneMedia
from bajo.rt.cpu.opacity import (
    point_opacity_visibility,
    trace_opacity_triangles,
    trace_opacity_instances,
    trace_opacity_spheres,
    trace_opacity_triangles_packet,
    trace_opacity_instances_packet,
)
from bajo.rt.material_storage import pack_coated_materials
from bajo.rt.opacity import (
    opacity_sphere_uv,
)


@inline(.always)
def _coherent_triangle_instance_shading[
    length: SIMDLength = 1
](
    data: SceneData,
    instance_idx: SIMD[.uint32, length],
    triangle_idx: SIMD[.uint32, length],
    hit_u: SIMD[.float32, length],
    hit_v: SIMD[.float32, length],
    geometric_normal: Vec3[.float32, .world, length],
    active: SIMD[.bool, length] = SIMD[.bool, length](fill=True),
    first: Int = 0,
) -> Tuple[
    Vec3[.float32, .world, length],
    SIMD[.float32, length],
    SIMD[.float32, length],
]:
    var outward_normal = geometric_normal
    var texture_u = active.select(hit_u + hit_v, 0.0)
    var texture_v = active.select(hit_v, 0.0)
    ref instance = data.triangle_instances()[Int(instance_idx[first])]
    var mesh_idx = Int(instance.blas_idx)
    # Inactive lanes may contain miss sentinels, never valid gather indices.
    var triangles = active.select(triangle_idx, UInt32(0)).cast[.int64]()
    ref normals = data.triangle_mesh_normals()[mesh_idx]
    if len(normals) != 0:
        var records = TileTensor(
            ptr=normals.unsafe_ptr(),
            layout=row_major(Coord(len(normals) // 9, Idx[9])),
        )
        var local_normal = Vec3[.float32, .local, length](
            interpolate_triangle_attribute[3, 0](
                records, triangles, hit_u, hit_v
            ),
            interpolate_triangle_attribute[3, 1](
                records, triangles, hit_u, hit_v
            ),
            interpolate_triangle_attribute[3, 2](
                records, triangles, hit_u, hit_v
            ),
        ).unsafe_convert[new_kind=GeoKind.normal]()
        ref inverse = instance.inv_transform
        var wide_inverse = Affine3[.float32, .world, .local, length](
            inverse.m00,
            inverse.m01,
            inverse.m02,
            0.0,
            inverse.m10,
            inverse.m11,
            inverse.m12,
            0.0,
            inverse.m20,
            inverse.m21,
            inverse.m22,
            0.0,
        )
        var transformed = (
            Affine3[.float32, .local, .world, length]
            .normal_from_inverse(local_normal, wide_inverse)
            .unsafe_convert[new_kind=GeoKind.vector]()
        )
        transformed = Vec3.select(
            dot(transformed, geometric_normal).lt(0.0),
            -transformed,
            transformed,
        )
        outward_normal = Vec3.select(active, transformed, outward_normal)
    ref texcoords = data.triangle_mesh_texcoords()[mesh_idx]
    if len(texcoords) != 0:
        var records = TileTensor(
            ptr=texcoords.unsafe_ptr(),
            layout=row_major(Coord(len(texcoords) // 6, Idx[6])),
        )
        texture_u = active.select(
            interpolate_triangle_attribute[2, 0](
                records, triangles, hit_u, hit_v
            ),
            0.0,
        )
        texture_v = active.select(
            interpolate_triangle_attribute[2, 1](
                records, triangles, hit_u, hit_v
            ),
            0.0,
        )
    return (outward_normal, texture_u, texture_v)


@inline(.always)
def _triangle_instance_shading[
    length: SIMDLength = 1
](
    data: SceneData,
    instance_idx: SIMD[.uint32, length],
    triangle_idx: SIMD[.uint32, length],
    hit_u: SIMD[.float32, length],
    hit_v: SIMD[.float32, length],
    geometric_normal: Vec3[.float32, .world, length],
    active: SIMD[.bool, length] = SIMD[.bool, length](fill=True),
) -> Tuple[
    Vec3[.float32, .world, length],
    SIMD[.float32, length],
    SIMD[.float32, length],
]:
    """Interpolate attributes across rays, sharing the scalar width-one math."""
    var outward_normal = geometric_normal
    var texture_u = active.select(hit_u + hit_v, 0.0)
    var texture_v = active.select(hit_v, 0.0)
    if not active.reduce_or():
        return (outward_normal, texture_u, texture_v)
    var first = 0
    comptime if length > 1:
        var bits = UInt64(pack_bits(active))
        first = Int(count_trailing_zeros(bits))
        # Coherent packets share attribute buffers and one inverse transform.
        # Mixed packets retain SIMD interpolation within each instance group.
        if (
            bits.is_power_of_two()
            or not (~active | instance_idx.eq(instance_idx[first])).reduce_and()
        ):
            var pending = active
            while pending.reduce_or():
                var lane = Int(count_trailing_zeros(pack_bits(pending)))
                var group = pending & instance_idx.eq(instance_idx[lane])
                var peers = group
                peers[lane] = False
                if not peers.reduce_or():
                    var shading = _triangle_instance_shading(
                        data,
                        instance_idx[lane],
                        triangle_idx[lane],
                        hit_u[lane],
                        hit_v[lane],
                        Vec3f32[.world](
                            geometric_normal.x[lane],
                            geometric_normal.y[lane],
                            geometric_normal.z[lane],
                        ),
                    )
                    outward_normal.x[lane] = shading[0].x
                    outward_normal.y[lane] = shading[0].y
                    outward_normal.z[lane] = shading[0].z
                    texture_u[lane] = shading[1]
                    texture_v[lane] = shading[2]
                else:
                    var shading = _coherent_triangle_instance_shading(
                        data,
                        instance_idx,
                        triangle_idx,
                        hit_u,
                        hit_v,
                        geometric_normal,
                        group,
                        lane,
                    )
                    outward_normal = Vec3.select(
                        group, shading[0], outward_normal
                    )
                    texture_u = group.select(shading[1], texture_u)
                    texture_v = group.select(shading[2], texture_v)
                pending &= ~group
            return (outward_normal, texture_u, texture_v)
    return _coherent_triangle_instance_shading(
        data,
        instance_idx,
        triangle_idx,
        hit_u,
        hit_v,
        geometric_normal,
        active,
        first,
    )


def _blas_occluded[
    kind: PrimitiveKind, width: SIMDLength, length: SIMDLength
](
    blases: CpuBlasSet[kind, width, width],
    rays: Ray[.float32, .world, length],
    valid: SIMD[.bool, length],
) -> SIMD[.bool, length]:
    """Dispatch BLAS visibility without changing its traversal policy."""
    # Mojo's traversal overloads require a concrete primitive kind here.
    comptime if length == 1:
        var hit: Hit[.world]
        comptime if kind == .sphere:
            hit = trace_blas_set[width, width, .any_hit, .world](
                rebind[CpuBlasSet[.sphere, width, width]](blases),
                UInt32(0),
                rebind[Rayf32[.world]](rays),
            )
        else:
            comptime assert kind == .triangle
            hit = trace_blas_set[width, width, .any_hit, .world](
                rebind[CpuBlasSet[.triangle, width, width]](blases),
                UInt32(0),
                rebind[Rayf32[.world]](rays),
            )
        return SIMD[.bool, length](fill=hit.is_occluded()[0])
    else:
        comptime if kind == .sphere:
            return trace_blas_set_packet_any_hit[
                width, width, length, frame=.world
            ](
                rebind[CpuBlasSet[.sphere, width, width]](blases),
                UInt32(0),
                rays,
                valid,
            )
        else:
            comptime assert kind == .triangle
            return trace_blas_set_packet_any_hit[
                width, width, length, frame=.world
            ](
                rebind[CpuBlasSet[.triangle, width, width]](blases),
                UInt32(0),
                rays,
                valid,
            )


@fieldwise_init
struct _WorldHit(Copyable):
    var primitive: PrimitiveId
    var surface: SurfaceHit[1]

    @staticmethod
    def miss(t: Float32 = max_finite[.float32]()) -> Self:
        return Self(
            PrimitiveId(PrimitiveKind.sphere, UInt32(0)), SurfaceHit[1](t)
        )


def _merge_surface_hit[
    length: SIMDLength
](mut result: SurfaceHit[length], candidate: SurfaceHit[length]):
    """Keep the first hit on equal distances, independently in each lane."""
    var take = candidate.hit & (~result.hit | candidate.t.lt(result.t))
    result.normal = Vec3.select(take, candidate.normal, result.normal)
    result.shading_differentials = ShadingDifferentials[length].select(
        take, candidate.shading_differentials, result.shading_differentials
    )
    result.dpdu = Vec3.select(take, candidate.dpdu, result.dpdu)
    result.dpdv = Vec3.select(take, candidate.dpdv, result.dpdv)
    result.footprint = TextureFootprint[length].select(
        take, candidate.footprint, result.footprint
    )
    result.geometric_normal = Vec3.select(
        take, candidate.geometric_normal, result.geometric_normal
    )
    result.surface.value = take.select(
        candidate.surface.value, result.surface.value
    )
    result.uv_u = take.select(candidate.uv_u, result.uv_u)
    result.uv_v = take.select(candidate.uv_v, result.uv_v)
    result.t = take.select(candidate.t, result.t)
    result.front_face = take.select(candidate.front_face, result.front_face)
    result.medium_boundary = take.select(
        candidate.medium_boundary, result.medium_boundary
    )
    result.emission_visible = take.select(
        candidate.emission_visible, result.emission_visible
    )
    result.emission = Vec3.select(take, candidate.emission, result.emission)
    result.emission_spectrum = take.select(
        candidate.emission_spectrum, result.emission_spectrum
    )
    result.emission_two_sided = take.select(
        candidate.emission_two_sided, result.emission_two_sided
    )
    result.hit |= candidate.hit


struct CpuScene[
    world_bvh_width: SIMDLength,
    instance_bvh_width: SIMDLength,
]:
    """Immutable CPU-prepared snapshot with backend-specific acceleration.

    The input `SceneData` is consumed into this owner. `scene_data()` exposes a
    read-only view; geometry, surfaces, and lights cannot be mutated through the
    public prepared-scene API.
    """

    var sphere_bvh: Optional[CpuBlasSet[.sphere, Self.world_bvh_width]]
    var triangle_bvh: Optional[CpuBlasSet[.triangle, Self.world_bvh_width]]
    var triangle_tlas: Optional[CpuTlas[Self.instance_bvh_width, 1]]
    var triangle_mesh_blases: Optional[
        CpuBlasSet[.triangle, Self.instance_bvh_width]
    ]
    var _scene: SceneData
    var _coated_materials: List[Float32]
    var _has_instance_attributes: Bool
    var _has_displacement: Bool
    var _has_shading_normals: Bool
    var _identity: ArcPointer[UInt8]

    def __init__[
        build_method: CpuBvhBuildMethod = .sah
    ](out self, var scene: SceneData):
        self._identity = ArcPointer[UInt8](UInt8(0))
        self._scene = scene^
        self._has_instance_attributes = False
        self._has_displacement = False
        for material in self._scene.surfaces().coated_diffuses:
            self._has_displacement |= (
                material.displacement_texture_index != NO_TEXTURE
                and material.displacement_scale != 0.0
            )
        for material in self._scene.surfaces().dielectrics:
            self._has_displacement |= (
                material.displacement_texture_index != NO_TEXTURE
                and material.displacement_scale != 0.0
            )
        self._has_shading_normals = (
            self._has_displacement
            or len(self._scene.surfaces().normal_maps) > 0
        )
        for mesh in range(len(self._scene.triangle_meshes())):
            if (
                len(self._scene.triangle_mesh_normals()[mesh]) != 0
                or len(self._scene.triangle_mesh_texcoords()[mesh]) != 0
            ):
                self._has_instance_attributes = True
                break
        self._coated_materials = pack_coated_materials[True](
            self._scene.surfaces()
        )
        self.sphere_bvh = {}
        self.triangle_bvh = {}
        self.triangle_tlas = {}
        self.triangle_mesh_blases = {}
        self._build_acceleration[build_method]()

    def scene_data(self) -> ref[self._scene] SceneData:
        """Return the immutable authoring snapshot used for preparation."""
        return self._scene

    def snapshot_identity(self) -> ArcPointer[UInt8]:
        """A retained identity survives moves and prevents allocator reuse."""
        return self._identity.copy()

    def has_displacement(self) -> Bool:
        return self._has_displacement

    def has_shading_normals(self) -> Bool:
        return self._has_shading_normals

    def coated_materials(self) -> ref[self._coated_materials] List[Float32]:
        """Immutable column-major constants prepared once for SIMD shading."""
        return self._coated_materials

    def take_data(deinit self) -> SceneData:
        """Consume the CPU owner and recover its authoring snapshot."""
        return self._scene^

    def _build_acceleration[build_method: CpuBvhBuildMethod](mut self):
        if len(self._scene.spheres()) > 0:
            var bvh_spheres = List[Sphere[.world]](
                capacity=len(self._scene.spheres())
            )
            for s in self._scene.spheres():
                bvh_spheres.append(s.for_acceleration())

            self.sphere_bvh = Optional[
                CpuBlasSet[.sphere, Self.world_bvh_width]
            ](
                build_cpu_sphere_blas_set[
                    Self.world_bvh_width, build_method, .world
                ]([bvh_spheres^])
            )

        if len(self._scene.triangle_vertices()) > 0:
            self.triangle_bvh = Optional[
                CpuBlasSet[.triangle, Self.world_bvh_width]
            ](
                build_cpu_triangle_blas_set[
                    Self.world_bvh_width,
                    Self.world_bvh_width,
                    build_method,
                    .world,
                ](self._scene.triangle_vertices())
            )

        if len(self._scene.triangle_instances()) > 0:
            self.triangle_mesh_blases = Optional[
                CpuBlasSet[.triangle, Self.instance_bvh_width]
            ](
                build_cpu_triangle_blas_set[
                    Self.instance_bvh_width,
                    Self.instance_bvh_width,
                    build_method,
                    .local,
                ](self._scene.triangle_meshes())
            )

            self.triangle_tlas = Optional[CpuTlas[Self.instance_bvh_width, 1]](
                CpuTlas[Self.instance_bvh_width, 1](
                    self._scene.triangle_instances()
                )
            )

    def occluded[
        length: SIMDLength
    ](
        self,
        rays: Ray[.float32, .world, length],
        valid: SIMD[.bool, length] = SIMD[.bool, length](fill=True),
        *,
        texture_context: TextureRayContext[length, _],
    ) -> SIMD[.bool, length]:
        """Trace visibility in geometry order, skipping already blocked lanes.
        """
        var result = SIMD[.bool, length](fill=False)
        var active = valid
        if not active.reduce_or():
            return result
        if case .some(ref sphere_bvh) = self.sphere_bvh:
            if len(self._scene.opacity().records):
                result |= (
                    trace_opacity_spheres[
                        Self.world_bvh_width, Self.world_bvh_width, .any_hit
                    ](
                        self._scene,
                        sphere_bvh,
                        rays,
                        active,
                        texture_context=texture_context,
                    ).t.eq(
                        0
                    )
                    & active
                )
            else:
                result |= _blas_occluded(sphere_bvh, rays, active)
            active &= ~result
        if not active.reduce_or():
            return result
        if case .some(ref triangle_bvh) = self.triangle_bvh:
            if len(self._scene.opacity().records):
                result |= (
                    trace_opacity_triangles_packet[
                        Self.world_bvh_width,
                        Self.world_bvh_width,
                        .any_hit,
                        length,
                    ](
                        self._scene,
                        triangle_bvh,
                        rays,
                        active,
                        texture_context=texture_context,
                    ).t.eq(
                        0
                    )
                    & active
                )
            else:
                result |= _blas_occluded(triangle_bvh, rays, active)
            active &= ~result
        if (
            active.reduce_or()
            and self.triangle_tlas
            and self.triangle_mesh_blases
        ):
            result |= self._instances_occluded(
                self.triangle_tlas.value(),
                self.triangle_mesh_blases.value(),
                rays,
                active,
                texture_context=texture_context,
            )
        return result

    def _instances_occluded[
        length: SIMDLength
    ](
        self,
        tlas: CpuTlas[Self.instance_bvh_width, 1],
        blases: CpuBlasSet[.triangle, Self.instance_bvh_width],
        rays: Ray[.float32, .world, length],
        valid: SIMD[.bool, length],
        texture_context: TextureRayContext[length, _],
    ) -> SIMD[.bool, length]:
        if len(self._scene.opacity().records):
            return valid & trace_opacity_instances_packet[
                Self.instance_bvh_width,
                Self.instance_bvh_width,
                .any_hit,
                length,
            ](
                self._scene,
                tlas,
                blases,
                rays,
                valid,
                texture_context=texture_context,
            ).t.eq(
                0
            )
        comptime if length == 1:
            var hit = tlas.trace_blases[
                Self.instance_bvh_width,
                Self.instance_bvh_width,
                .any_hit,
            ](rebind[Rayf32[.world]](rays), blases)
            return SIMD[.bool, length](fill=hit.is_occluded()[0])
        else:
            return tlas.trace_blases_packet_any_hit[
                Self.instance_bvh_width,
                Self.instance_bvh_width,
                length,
            ](rays, blases, valid)

    def _trace_closest(
        self,
        ray: Rayf32[.world],
        texture_context: TextureRayContext[1, _],
    ) -> _WorldHit:
        var closest = self._trace_geometry[.sphere](
            ray, texture_context=texture_context
        )
        var triangle_ray = Rayf32[.world](
            ray.o, ray.d, ray.t_min, closest.surface.t
        )
        var triangle_hit = self._trace_geometry[.triangle](
            triangle_ray, texture_context=texture_context
        )
        if triangle_hit.surface.hit and (
            not closest.surface.hit
            or triangle_hit.surface.t < closest.surface.t
        ):
            closest = triangle_hit^

        var instance_ray = Rayf32[.world](
            ray.o, ray.d, ray.t_min, closest.surface.t
        )
        var instance_hit = self._trace_geometry[.triangle_instance](
            instance_ray, texture_context=texture_context
        )
        if instance_hit.surface.hit and (
            not closest.surface.hit
            or instance_hit.surface.t < closest.surface.t
        ):
            closest = instance_hit^
        return closest^

    def trace(self, ray: Rayf32[.world]) -> Optional[HitRecord]:
        var hit = self._trace_closest(
            ray, texture_context=TextureRayContext[1, _]()
        )
        if not hit.surface.hit:
            return None
        return HitRecord(
            hit.primitive.copy(),
            ray.at(hit.surface.t),
            hit.surface.normal,
            hit.surface.surface.copy(),
            hit.surface.t,
            hit.surface.front_face,
        )

    def trace_surface[
        length: SIMDLength
    ](
        self,
        rays: Ray[.float32, .world, length],
        valid: SIMD[.bool, length] = SIMD[.bool, length](fill=True),
        *,
        texture_context: TextureRayContext[length, _],
    ) -> SurfaceHit[length]:
        var result: SurfaceHit[length]
        comptime if length == 1:
            if not valid[0]:
                return SurfaceHit[length](rays.t_max)
            var hit = self._trace_closest(
                rebind[Rayf32[.world]](rays),
                texture_context=texture_context.get(0),
            )
            result = rebind[SurfaceHit[length]](hit.surface).copy()
        else:
            result = self._trace_surface_shared_stack[
                length, CpuTraversalMode.auto_coherent
            ](rays, valid, texture_context=texture_context)
        return result^

    def trace_surface_configured[
        length: SIMDLength,
        traversal_mode: CpuTraversalMode,
        *adaptive_packet_sizes: SIMDLength,
    ](
        self,
        rays: Ray[.float32, .world, length],
        valid: SIMD[.bool, length] = SIMD[.bool, length](fill=True),
        *,
        texture_context: TextureRayContext[length, _],
    ) -> SurfaceHit[length]:
        """Trace using an explicit compile-time traversal configuration."""
        comptime if length == 1:
            return self.trace_surface(
                rays, valid, texture_context=texture_context
            )
        elif traversal_mode == .adaptive:
            var result = self._trace_surface_shared_stack[
                length, traversal_mode, *adaptive_packet_sizes
            ](rays, valid, texture_context=texture_context)
            return result^
        else:
            # Adaptive sizes do not affect fixed or automatic traversal.
            var result = self._trace_surface_shared_stack[
                length, traversal_mode
            ](rays, valid, texture_context=texture_context)
            return result^

    def _trace_world_triangle_packet[
        length: SIMDLength,
        traversal_mode: CpuTraversalMode,
        *adaptive_packet_sizes: SIMDLength,
    ](
        self,
        blases: CpuBlasSet[.triangle, Self.world_bvh_width],
        rays: Ray[.float32, .world, length],
        valid: SIMD[.bool, length],
    ) -> Hit[.world, length]:
        """Instantiate the viewer-selected triangle packet traversal."""
        comptime match traversal_mode:
            case .adaptive:
                comptime assert len(adaptive_packet_sizes) > 0
                return trace_blas_set_packet_adaptive[
                    Self.world_bvh_width,
                    Self.world_bvh_width,
                    length,
                    *adaptive_packet_sizes,
                    frame=.world,
                ](blases, UInt32(0), rays, valid)
            case .fixed_packet | .auto_coherent:
                return trace_blas_set_packet_selected[
                    Self.world_bvh_width,
                    Self.world_bvh_width,
                    length,
                    traversal_mode,
                    .world,
                ](blases, UInt32(0), rays, valid)

    @inline(.always)
    def _surface_from_hit[
        kind: PrimitiveKind, length: SIMDLength
    ](
        self,
        rays: Ray[.float32, .world, length],
        hits: Hit[.world, length],
        active: SIMD[.bool, length] = SIMD[.bool, length](fill=True),
        *,
        texture_context: TextureRayContext[length, _],
    ) -> SurfaceHit[length]:
        return _assemble_surface_hit[kind, length](
            self._scene,
            self._has_instance_attributes,
            rays,
            hits,
            active,
            texture_context=texture_context,
        )

    def _trace_surface_shared_stack[
        length: SIMDLength,
        traversal_mode: CpuTraversalMode,
        *adaptive_packet_sizes: SIMDLength,
    ](
        self,
        rays: Ray[.float32, .world, length],
        valid: SIMD[.bool, length],
        texture_context: TextureRayContext[length, _],
    ) -> SurfaceHit[length]:
        """Trace SIMD packets through world and instance acceleration."""
        comptime assert length > 1
        var result = SurfaceHit[length](rays.t_max)
        if case .some(ref sphere_bvh) = self.sphere_bvh:
            var hits: Hit[.world, length]
            if len(self._scene.opacity().records):
                hits = trace_opacity_spheres[
                    Self.world_bvh_width, Self.world_bvh_width, .closest_hit
                ](
                    self._scene,
                    sphere_bvh,
                    rays,
                    valid,
                    texture_context=texture_context,
                )
            else:
                hits = trace_blas_set_packet[
                    Self.world_bvh_width,
                    Self.world_bvh_width,
                    length,
                    Frame.world,
                ](sphere_bvh, UInt32(0), rays, valid)
            result = self._surface_from_hit[.sphere](
                rays, hits, valid, texture_context=texture_context
            )

        if case .some(ref triangle_bvh) = self.triangle_bvh:
            var bounded_triangles = Ray[.float32, .world, length](
                rays.o, rays.d, rays.t_min, result.t
            )
            var hits: Hit[.world, length]
            if len(self._scene.opacity().records):
                hits = trace_opacity_triangles_packet[
                    Self.world_bvh_width,
                    Self.world_bvh_width,
                    .closest_hit,
                    length,
                ](
                    self._scene,
                    triangle_bvh,
                    bounded_triangles,
                    valid,
                    texture_context=texture_context,
                )
            else:
                hits = self._trace_world_triangle_packet[
                    length, traversal_mode, *adaptive_packet_sizes
                ](triangle_bvh, bounded_triangles, valid)
            _merge_surface_hit(
                result,
                self._surface_from_hit[.triangle](
                    rays,
                    hits,
                    valid & hits.t.lt(result.t),
                    texture_context=texture_context,
                ),
            )

        if self.triangle_tlas and self.triangle_mesh_blases:
            ref tlas = self.triangle_tlas.value()
            ref blases = self.triangle_mesh_blases.value()
            var bounded_rays = Ray[.float32, .world, length](
                rays.o, rays.d, rays.t_min, result.t
            )
            var hits: Hit[.world, length]
            if len(self._scene.opacity().records):
                hits = trace_opacity_instances_packet[
                    Self.instance_bvh_width,
                    Self.instance_bvh_width,
                    .closest_hit,
                    length,
                ](
                    self._scene,
                    tlas,
                    blases,
                    bounded_rays,
                    valid,
                    texture_context=texture_context,
                )
            else:
                hits = tlas.trace_blases_packet[
                    Self.instance_bvh_width, Self.instance_bvh_width, length
                ](bounded_rays, blases, valid)
            _merge_surface_hit(
                result,
                self._surface_from_hit[.triangle_instance](
                    rays,
                    hits,
                    valid & hits.t.lt(result.t),
                    texture_context=texture_context,
                ),
            )
        return result^

    def _trace_geometry[
        kind: PrimitiveKind
    ](
        self,
        ray: Rayf32[.world],
        texture_context: TextureRayContext[1, _],
    ) -> _WorldHit:
        """Use scalar traversal and the same SIMD hit assembly at width one."""
        var hits: Hit[.world]
        comptime if kind == .sphere:
            guard case .some(ref sphere_bvh) = self.sphere_bvh else:
                return _WorldHit.miss(ray.t_max)
            if len(self._scene.opacity().records):
                hits = trace_opacity_spheres[
                    Self.world_bvh_width, Self.world_bvh_width, .closest_hit
                ](self._scene, sphere_bvh, ray, texture_context=texture_context)
            else:
                hits = trace_blas_set[
                    Self.world_bvh_width,
                    Self.world_bvh_width,
                    .closest_hit,
                    .world,
                ](sphere_bvh, UInt32(0), ray)
        elif kind == .triangle:
            guard case .some(ref triangle_bvh) = self.triangle_bvh else:
                return _WorldHit.miss(ray.t_max)
            if len(self._scene.opacity().records):
                hits = trace_opacity_triangles[
                    Self.world_bvh_width, Self.world_bvh_width, .closest_hit
                ](
                    self._scene,
                    triangle_bvh,
                    ray,
                    texture_context=texture_context,
                )
            else:
                hits = trace_blas_set[
                    Self.world_bvh_width,
                    Self.world_bvh_width,
                    .closest_hit,
                    .world,
                ](triangle_bvh, UInt32(0), ray)
        else:
            comptime assert kind == .triangle_instance
            guard case .some(ref tlas) = self.triangle_tlas else:
                return _WorldHit.miss(ray.t_max)
            guard case .some(ref blases) = self.triangle_mesh_blases else:
                return _WorldHit.miss(ray.t_max)
            if len(self._scene.opacity().records):
                hits = trace_opacity_instances[
                    Self.instance_bvh_width,
                    Self.instance_bvh_width,
                    .closest_hit,
                ](
                    self._scene,
                    tlas,
                    blases,
                    ray,
                    texture_context=texture_context,
                )
            else:
                hits = tlas.trace_blases[
                    Self.instance_bvh_width,
                    Self.instance_bvh_width,
                    .closest_hit,
                ](ray, blases)
        var surface = self._surface_from_hit[kind](
            ray, hits, texture_context=texture_context
        )
        if not surface.hit:
            return _WorldHit.miss(ray.t_max)
        var index = hits.inst if kind == .triangle_instance else hits.prim
        return _WorldHit(PrimitiveId(kind, index), surface^)


@inline(.always)
def _assemble_surface_hit[
    kind: PrimitiveKind, length: SIMDLength
](
    scene: SceneData,
    has_instance_attributes: Bool,
    rays: Ray[.float32, .world, length],
    hits: Hit[.world, length],
    active: SIMD[.bool, length] = SIMD[.bool, length](fill=True),
    *,
    texture_context: TextureRayContext[length, _],
) -> SurfaceHit[length]:
    """Assemble shading attributes at every width, including one."""
    var mask = active & hits.is_hit()
    comptime if kind == .triangle_instance:
        mask &= hits.inst.ne(EMPTY_LANE)
    if not mask.reduce_or():
        return SurfaceHit[length](rays.t_max)

    var emission = Vec3[.float32, .world, length](0.0)
    var emission_two_sided = SIMD[.bool, length](fill=False)
    var emission_spectrum = SIMD[.uint32, length](UInt32.max)
    var center = Point3[.float32, .world, length](0.0)
    var radius = SIMD[.float32, length](1.0)
    var labels: Tuple[SIMD[.uint32, length], SIMD[.uint32, length]]
    comptime if kind == .sphere:
        labels = _surface_labels(
            scene.sphere_surfaces(), scene.media().spheres, hits.prim, mask
        )
        comptime assert size_of[Sphere[.world]]() == 4 * size_of[Float32]()
        var fields = scene.spheres().unsafe_ptr().unsafe_bitcast[Float32]()
        var offsets = hits.prim.cast[.int64]() * 4
        center = Point3[.float32, .world, length](
            fields.unsafe_gather(offsets, mask),
            fields.unsafe_gather(offsets + 1, mask),
            fields.unsafe_gather(offsets + 2, mask),
        )
        radius = fields.unsafe_gather(
            offsets + 3, mask, SIMD[.float32, length](1)
        )
    elif kind == .triangle:
        labels = _surface_labels(
            scene.triangle_surfaces(), scene.media().triangles, hits.prim, mask
        )
    else:
        comptime assert kind == .triangle_instance
        labels = _surface_labels(
            scene.triangle_instance_surfaces(),
            scene.media().instances,
            hits.inst,
            mask,
        )
    var surfaces = labels[0]
    var boundaries = labels[1]

    var geometric_normal = hits.normal.unsafe_convert[new_kind=GeoKind.vector]()
    comptime if kind == .sphere:
        geometric_normal = (rays.at(hits.t) - center) * (1.0 / radius)
    var normal = geometric_normal
    var u: SIMD[.float32, length]
    var v: SIMD[.float32, length]
    comptime if kind == .sphere:
        var uv = opacity_sphere_uv(geometric_normal)
        u = uv[0]
        v = uv[1]
    else:
        u = hits.u + hits.v
        v = hits.v
    var dpdu = Vec3[.float32, .world, length](0)
    var dpdv = Vec3[.float32, .world, length](0)
    var u_gradient = Vec3[.float32, .world, length](0)
    var v_gradient = Vec3[.float32, .world, length](0)
    var b1_gradient = Vec3[.float32, .world, length](0)
    var b2_gradient = Vec3[.float32, .world, length](0)
    var normal_b1 = Vec3[.float32, .world, length](0)
    var normal_b2 = Vec3[.float32, .world, length](0)
    comptime if kind == .sphere:
        dpdu, dpdv = sphere_uv_derivatives(geometric_normal, radius)
    else:
        comptime if kind == .triangle_instance:
            if has_instance_attributes:
                var shading = _triangle_instance_shading(
                    scene,
                    hits.inst,
                    hits.prim,
                    hits.u,
                    hits.v,
                    geometric_normal,
                    mask,
                )
                normal = shading[0]
                u = shading[1]
                v = shading[2]
        for lane in range(Int(length)):
            if not mask[lane]:
                continue
            var triangle = Int(hits.prim[lane])
            var vertex = 3 * triangle
            var du: Vec3f32[.world]
            var dv: Vec3f32[.world]
            var gu: Vec3f32[.world]
            var gv: Vec3f32[.world]
            comptime if kind == .triangle:
                ref positions = scene.triangle_vertices()
                du = positions[vertex + 1] - positions[vertex]
                dv = positions[vertex + 2] - positions[vertex + 1]
                var b1, b2 = triangle_barycentric_gradients(
                    positions[vertex],
                    positions[vertex + 1],
                    positions[vertex + 2],
                )
                gu = b1 + b2
                gv = b2
            else:
                ref instance = scene.triangle_instances()[Int(hits.inst[lane])]
                var mesh = Int(instance.blas_idx)
                ref positions = scene.triangle_meshes()[mesh]
                ref uvs = scene.triangle_mesh_texcoords()[mesh]
                var local_du = positions[vertex + 1] - positions[vertex]
                var local_dv = positions[vertex + 2] - positions[vertex + 1]
                var p0 = instance.transform.point(positions[vertex])
                var p1 = instance.transform.point(positions[vertex + 1])
                var p2 = instance.transform.point(positions[vertex + 2])
                var b1, b2 = triangle_barycentric_gradients(p0, p1, p2)
                ref normals = scene.triangle_mesh_normals()[mesh]
                if len(normals):
                    var n0 = _world_gradient(
                        Vec3[.float32, .local](
                            normals.unsafe_ptr().unsafe_offset(9 * triangle)
                        ),
                        instance.inv_transform,
                    )
                    var n1 = _world_gradient(
                        Vec3[.float32, .local](
                            normals.unsafe_ptr().unsafe_offset(9 * triangle + 3)
                        ),
                        instance.inv_transform,
                    )
                    var n2 = _world_gradient(
                        Vec3[.float32, .local](
                            normals.unsafe_ptr().unsafe_offset(9 * triangle + 6)
                        ),
                        instance.inv_transform,
                    )
                    var raw = (
                        n0 * (1 - hits.u[lane] - hits.v[lane])
                        + n1 * hits.u[lane]
                        + n2 * hits.v[lane]
                    )
                    var sign = Float32(-1) if dot(
                        raw,
                        Vec3f32[.world](
                            geometric_normal.x[lane],
                            geometric_normal.y[lane],
                            geometric_normal.z[lane],
                        ),
                    ) < 0 else Float32(1)
                    var dn1 = normalized_derivative(raw, n1 - n0) * sign
                    var dn2 = normalized_derivative(raw, n2 - n0) * sign
                    comptime for channel in range(3):
                        normal_b1[channel][lane] = dn1[channel]
                        normal_b2[channel][lane] = dn2[channel]
                        b1_gradient[channel][lane] = b1[channel]
                        b2_gradient[channel][lane] = b2[channel]
                gu = b1 + b2
                gv = b2
                if len(uvs):
                    var texcoords = TileTensor(
                        uvs, row_major(Coord(len(uvs) // 6, Idx[3], Idx[2]))
                    )
                    local_du, local_dv = triangle_uv_derivatives(
                        positions[vertex],
                        positions[vertex + 1],
                        positions[vertex + 2],
                        texcoords[triangle, :, :],
                    )
                    gu, gv = triangle_uv_gradients(
                        p0, p1, p2, texcoords[triangle, :, :]
                    )
                du = instance.transform.vector(local_du)
                dv = instance.transform.vector(local_dv)
            dpdu.x[lane] = du.x
            dpdu.y[lane] = du.y
            dpdu.z[lane] = du.z
            dpdv.x[lane] = dv.x
            dpdv.y[lane] = dv.y
            dpdv.z[lane] = dv.z
            u_gradient.x[lane] = gu.x
            u_gradient.y[lane] = gu.y
            u_gradient.z[lane] = gu.z
            v_gradient.x[lane] = gv.x
            v_gradient.y[lane] = gv.y
            v_gradient.z[lane] = gv.z
    var oriented = orient_surface_normal(rays.d, normal)
    var geometric = orient_surface_normal(rays.d, geometric_normal)
    var differentials = texture_context.surface(
        rays, mask.select(hits.t, 0), geometric.normal, dpdu, dpdv
    )
    comptime if kind != .sphere:
        differentials = differentials.mapped(u_gradient, v_gradient)
    comptime if kind == .sphere:
        differentials.footprint = filter_sphere_pole(
            differentials.footprint,
            dpdu,
            mask
            & (
                texture_context.rays.valid
                | SIMD[.bool, length](fill=Bool(texture_context.camera))
            ),
        )
    var footprint = differentials.footprint.masked(mask)
    var shading_differentials = ShadingDifferentials[length]()
    var normal_sign = oriented.front_face.select(SIMD[.float32, length](1), -1)
    comptime if kind == .sphere:
        shading_differentials.normal_dx = differentials.position_dx * (
            normal_sign / radius
        )
        shading_differentials.normal_dy = differentials.position_dy * (
            normal_sign / radius
        )
        shading_differentials.tangent_dx = Vec3[.float32, .world, length](
            -differentials.position_dx.y, differentials.position_dx.x, 0
        ) * (2 * pi)
        shading_differentials.tangent_dy = Vec3[.float32, .world, length](
            -differentials.position_dy.y, differentials.position_dy.x, 0
        ) * (2 * pi)
    else:
        shading_differentials.normal_dx = (
            normal_b1 * dot(b1_gradient, differentials.position_dx)
            + normal_b2 * dot(b2_gradient, differentials.position_dx)
        ) * normal_sign
        shading_differentials.normal_dy = (
            normal_b1 * dot(b1_gradient, differentials.position_dy)
            + normal_b2 * dot(b2_gradient, differentials.position_dy)
        ) * normal_sign
    if not len(scene.emission().records):
        emission = scene.surfaces().emitted_radiance(
            SurfaceId[length](surfaces), geometric.front_face, mask
        )
    else:
        for lane in range(Int(length)):
            if mask[lane]:
                var index = (
                    hits.inst[lane] if kind
                    == .triangle_instance else hits.prim[lane]
                )
                var emitter = scene.emitter(
                    PrimitiveId(kind, index).value,
                    SurfaceId.from_raw(surfaces[lane]),
                )
                emission_two_sided[lane] = emitter.two_sided
                emission_spectrum[lane] = emitter.spectrum
                if geometric.front_face[lane] or emitter.two_sided:
                    emission.x[lane] = emitter.radiance.x
                    emission.y[lane] = emitter.radiance.y
                    emission.z[lane] = emitter.radiance.z
    var zero = Vec3[.float32, .world, length](0.0)
    var emission_visible = SIMD[.bool, length](fill=True)
    if len(scene.opacity().records):
        var indices = hits.inst if kind == .triangle_instance else hits.prim
        debug_assert["safe", _use_compiler_assume=True](
            (
                ~mask | indices.lt(UInt32(1) << PRIMITIVE_INDEX_BITS)
            ).reduce_and(),
            "opacity primitive index is out of range",
        )
        var keys = indices | PrimitiveId(kind, UInt32(0)).value
        emission_visible = point_opacity_visibility(
            scene, keys, u, v, rays.at(hits.t), mask, footprint
        )
    return SurfaceHit[length](
        Vec3.select(mask, oriented.normal, zero),
        SurfaceId[length](surfaces),
        u,
        v,
        mask.select(hits.t, rays.t_max),
        mask.select(geometric.front_face, SIMD[.bool, length](fill=True)),
        mask,
        boundaries,
        Vec3.select(mask, geometric.normal, zero),
        dpdu,
        emission_visible,
        emission,
        emission_two_sided,
        emission_spectrum,
        dpdv=dpdv,
        footprint=footprint,
        shading_differentials=shading_differentials,
    )


@inline(.always)
def _surface_labels[
    length: SIMDLength
](
    surfaces: ImmSpan[SurfaceId[1], _],
    boundaries: ImmSpan[UInt32, _],
    indices: SIMD[.uint32, length],
    active: SIMD[.bool, length],
) -> Tuple[SIMD[.uint32, length], SIMD[.uint32, length]]:
    comptime assert size_of[SurfaceId[1]]() == size_of[UInt32]()
    var ids = indices.cast[.int64]()
    return (
        surfaces.unsafe_ptr()
        .unsafe_bitcast[UInt32]()
        .unsafe_gather(ids, active),
        boundaries.unsafe_ptr().unsafe_gather(
            ids, active & ids.lt(Int64(len(boundaries)))
        ),
    )
