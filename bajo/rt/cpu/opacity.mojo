"""Geometry-owned alpha acceptance inside CPU BLAS and TLAS traversal."""

from layout import Coord, Idx, TileTensor, row_major
from bajo.core import Normal3, Affine3, Point3, Ray, Rayf32, Vec3, dot, cross
from bajo.core.geometry import (
    triangle_uv_derivatives,
    sphere_uv_derivatives,
    triangle_uv_gradients,
    triangle_barycentric_gradients,
)
from bajo.core.texture_filter import TextureFootprint
from bajo.rt.texture_footprint import TextureRayContext, filter_sphere_pole
from std.math import sqrt
from std.bit import count_trailing_zeros
from std.memory import pack_bits
from bajo.rt.opacity import (
    opacity_accepts,
    opacity_ray_sample,
    opacity_point_sample,
    opacity_sphere_uv,
)
from bajo.bvh.constants import EMPTY_LANE, TraceMode
from bajo.bvh.filter import TriangleHitFilter
from bajo.bvh.types import BlasDesc, SphereLeafBlock, Hit
from bajo.bvh.cpu.blas_storage import CpuBlasSet
from bajo.bvh.cpu.filtered import (
    trace_filtered_triangle_blas,
    trace_filtered_triangle_blas_packet,
)
from bajo.bvh.cpu.packet import trace_packet_stack_bounds_bvh
from bajo.bvh.cpu.tlas import _transform_world_ray_packet
from bajo.bvh.cpu.tlas import CpuTlas
from bajo.bvh.cpu.trace import trace_bounds_bvh
from bajo.bvh.tlas_common import (
    promote_tlas_local_hit,
    finalize_tlas_hit_normal,
)
from bajo.rt.scene_data import SceneData
from bajo.rt.material_types import NO_TEXTURE, PrimitiveId, PRIMITIVE_INDEX_MASK


def point_opacity_visibility[
    length: SIMDLength = 1
](
    data: SceneData,
    primitives: SIMD[.uint32, length],
    u: SIMD[.float32, length],
    v: SIMD[.float32, length],
    points: Point3[.float32, .world, length],
    active: SIMD[.bool, length],
    footprint: TextureFootprint[length] = TextureFootprint[length].point(),
) -> SIMD[.bool, length]:
    """Share opacity lookups and evaluation within each primitive group."""
    var visible = SIMD[.bool, length](fill=True)
    comptime if length == 1 or length > 64:
        for lane in range(Int(length)):
            if active[lane]:
                if case .some(opacity) = data.opacity().records.get(
                    primitives[lane]
                ):
                    visible[lane] = opacity_accepts(
                        opacity.evaluate(
                            data.surfaces(),
                            u[lane],
                            v[lane],
                            footprint.get(lane),
                        ),
                        opacity_point_sample(
                            Point3[.float32, .world](
                                points.x[lane], points.y[lane], points.z[lane]
                            )
                        ),
                    )
    else:
        var pending = active
        var samples = SIMD[.float32, length](0)
        var samples_ready = False
        while pending.reduce_or():
            var lane = Int(count_trailing_zeros(pack_bits(pending)))
            var group = pending & primitives.eq(primitives[lane])
            if case .some(opacity) = data.opacity().records.get(
                primitives[lane]
            ):
                if UInt64(pack_bits(group)).is_power_of_two():
                    visible[lane] = opacity_accepts(
                        opacity.evaluate(
                            data.surfaces(),
                            u[lane],
                            v[lane],
                            footprint.get(lane),
                        ),
                        opacity_point_sample(
                            Point3[.float32, .world](
                                points.x[lane], points.y[lane], points.z[lane]
                            )
                        ),
                    )
                else:
                    if not samples_ready:
                        samples = opacity_point_sample(points)
                        samples_ready = True
                    var alpha = opacity.evaluate(
                        data.surfaces(),
                        group.select(u, 0),
                        group.select(v, 0),
                        footprint.masked(group),
                    )
                    visible = group.select(
                        opacity_accepts(alpha, samples), visible
                    )
            pending &= ~group
    return visible


def _triangle_footprint[
    width: SIMDLength
](
    data: SceneData,
    shape_key: UInt32,
    mesh: UInt32,
    primitive: UInt32,
    ray: Ray[.float32, .world, width],
    context: TextureRayContext[width, _],
) -> TextureFootprint[width]:
    if not context.rays.valid.reduce_or() and not context.camera:
        return TextureFootprint[width].point()
    var vertex = 3 * Int(primitive)
    var anchor: Point3[.float32, .world]
    var du: Vec3[.float32, .world]
    var dv: Vec3[.float32, .world]
    var normal: Vec3[.float32, .world]
    var gu: Vec3[.float32, .world]
    var gv: Vec3[.float32, .world]
    if mesh == NO_TEXTURE:
        ref positions = data.triangle_vertices()
        anchor = positions[vertex]
        du = positions[vertex + 1] - anchor
        dv = positions[vertex + 2] - positions[vertex + 1]
        normal = cross(du, dv)
        var b1, b2 = triangle_barycentric_gradients(
            anchor, positions[vertex + 1], positions[vertex + 2]
        )
        gu = b1 + b2
        gv = b2
    else:
        ref positions = data.triangle_meshes()[Int(mesh)]
        ref uvs = data.triangle_mesh_texcoords()[Int(mesh)]
        ref instance = data.triangle_instances()[
            Int(shape_key & PRIMITIVE_INDEX_MASK)
        ]
        var local_du = positions[vertex + 1] - positions[vertex]
        var local_dv = positions[vertex + 2] - positions[vertex + 1]
        normal = cross(
            instance.transform.vector(local_du),
            instance.transform.vector(local_dv),
        )
        var p0 = instance.transform.point(positions[vertex])
        var p1 = instance.transform.point(positions[vertex + 1])
        var p2 = instance.transform.point(positions[vertex + 2])
        var b1, b2 = triangle_barycentric_gradients(p0, p1, p2)
        gu = b1 + b2
        gv = b2
        if len(uvs):
            var uv = TileTensor(
                uvs, row_major(Coord(len(uvs) // 6, Idx[3], Idx[2]))
            )
            local_du, local_dv = triangle_uv_derivatives(
                positions[vertex],
                positions[vertex + 1],
                positions[vertex + 2],
                uv[Int(primitive), :, :],
            )
            gu, gv = triangle_uv_gradients(p0, p1, p2, uv[Int(primitive), :, :])
        anchor = instance.transform.point(positions[vertex])
        du = instance.transform.vector(local_du)
        dv = instance.transform.vector(local_dv)
    var n = normal.broadcast[width]()
    var denominator = dot(n, ray.d)
    var t = dot(n, anchor.broadcast[width]() - ray.o) / denominator.ne(
        0
    ).select(denominator, 1)
    return (
        context.surface(ray, t, n, du.broadcast[width](), dv.broadcast[width]())
        .mapped(gu.broadcast[width](), gv.broadcast[width]())
        .footprint
    )


@fieldwise_init
struct _CpuOpacityFilter[
    origin: ImmOrigin, camera_origin: ImmOrigin, length: SIMDLength = 1
](Copyable, TriangleHitFilter):
    var data: ImmPointer[SceneData, Self.origin]
    var shape_key: UInt32
    var mesh: UInt32
    var sample: SIMD[.float32, Self.length]
    var ray: Ray[.float32, .world, Self.length]
    var context: TextureRayContext[Self.length, Self.camera_origin]

    def accept(self, primitive: UInt32, u: Float32, v: Float32) -> Bool:
        ref data = self.data.unsafe_offset(0)[]
        var key = self.shape_key
        if key == UInt32.max:
            key = PrimitiveId(.triangle, primitive).value
        if case .some(opacity) = data.opacity().records.get(key):
            var tu = u + v
            var tv = v
            if self.mesh != NO_TEXTURE:
                ref uv = data.triangle_mesh_texcoords()[Int(self.mesh)]
                if len(uv):
                    var texcoords = TileTensor(
                        uv,
                        row_major(Coord(len(uv) // 6, Idx[3], Idx[2])),
                    )[Int(primitive), :, :]
                    var w = 1.0 - u - v
                    tu = (
                        texcoords[0, 0] * w
                        + texcoords[1, 0] * u
                        + texcoords[2, 0] * v
                    )
                    tv = (
                        texcoords[0, 1] * w
                        + texcoords[1, 1] * u
                        + texcoords[2, 1] * v
                    )
            return opacity_accepts(
                opacity.evaluate(
                    data.surfaces(),
                    tu,
                    tv,
                    _triangle_footprint(
                        data,
                        self.shape_key,
                        self.mesh,
                        primitive,
                        self.ray,
                        self.context,
                    ).get(0),
                ),
                self.sample[0],
            )
        return True

    def accept_packet[
        width: SIMDLength
    ](
        self,
        primitive: UInt32,
        u: SIMD[.float32, width],
        v: SIMD[.float32, width],
        active: SIMD[.bool, width],
    ) -> SIMD[.bool, width]:
        comptime assert width == Self.length
        ref data = self.data.unsafe_offset(0)[]
        var key = self.shape_key
        if key == UInt32.max:
            key = PrimitiveId(.triangle, primitive).value
        if case .some(opacity) = data.opacity().records.get(key):
            var tu = u + v
            var tv = v
            if self.mesh != NO_TEXTURE:
                ref uv = data.triangle_mesh_texcoords()[Int(self.mesh)]
                if len(uv):
                    var texcoords = TileTensor(
                        uv,
                        row_major(Coord(len(uv) // 6, Idx[3], Idx[2])),
                    )[Int(primitive), :, :]
                    var w = 1 - u - v
                    tu = (
                        texcoords[0, 0] * w
                        + texcoords[1, 0] * u
                        + texcoords[2, 0] * v
                    )
                    tv = (
                        texcoords[0, 1] * w
                        + texcoords[1, 1] * u
                        + texcoords[2, 1] * v
                    )
            return active & opacity_accepts(
                opacity.evaluate(
                    data.surfaces(),
                    active.select(tu, 0),
                    active.select(tv, 0),
                    rebind[TextureFootprint[width]](
                        _triangle_footprint(
                            data,
                            self.shape_key,
                            self.mesh,
                            primitive,
                            self.ray,
                            self.context,
                        )
                    ).masked(active),
                ),
                rebind[SIMD[.float32, width]](self.sample),
            )
        return active


def trace_opacity_triangles[
    node_width: SIMDLength, leaf_width: SIMDLength, mode: TraceMode
](
    data: SceneData,
    blases: CpuBlasSet[.triangle, node_width, leaf_width],
    ray: Rayf32[.world],
    texture_context: TextureRayContext[1, _],
) -> Hit[.world]:
    var filter = _CpuOpacityFilter(
        Pointer(to=data),
        UInt32.max,
        NO_TEXTURE,
        opacity_ray_sample(ray),
        ray,
        texture_context,
    )
    return trace_filtered_triangle_blas[.world, node_width, leaf_width, mode](
        blases, 0, ray, filter
    )


def trace_opacity_instances[
    node_width: SIMDLength, blas_width: SIMDLength, mode: TraceMode
](
    data: SceneData,
    tlas: CpuTlas[node_width, 1],
    blases: CpuBlasSet[.triangle, blas_width, blas_width],
    ray: Rayf32[.world],
    texture_context: TextureRayContext[1, _],
) -> Hit[.world]:
    var sample = opacity_ray_sample(ray)

    def leaf_fn(
        world_ray: Rayf32[.world],
        O: Point3[.float32, .world, 1],
        D: Vec3[.float32, .world, 1],
        a: Float32,
        inv_a: Float32,
        block_idx: UInt32,
        mut hit: Hit[.world],
    ) {imm} -> Bool:
        var instance_idx = tlas.leaf_blocks[Int(block_idx)].inst_indices[0]
        if instance_idx == EMPTY_LANE:
            return False
        ref instance = data.triangle_instances()[Int(instance_idx)]
        var local_ray = instance.inv_transform.ray(world_ray, hit.t)
        var filter = _CpuOpacityFilter(
            Pointer(to=data),
            PrimitiveId(.triangle_instance, instance_idx).value,
            instance.blas_idx,
            sample,
            ray,
            texture_context,
        )
        var local = trace_filtered_triangle_blas[
            .local, blas_width, blas_width, mode
        ](blases, instance.blas_idx, local_ray, filter)
        comptime if mode == .any_hit:
            return local.is_occluded()
        else:
            return promote_tlas_local_hit(local, instance_idx, hit)

    var hit = trace_bounds_bvh[.world, node_width, 1, mode](
        tlas.tree, ray, leaf_fn
    )
    comptime if mode == .closest_hit:
        if hit.is_hit():
            finalize_tlas_hit_normal(
                hit, data.triangle_instances()[Int(hit.inst)].inv_transform
            )
    return hit


def trace_opacity_spheres[
    node_width: SIMDLength,
    leaf_width: SIMDLength,
    mode: TraceMode,
    length: SIMDLength = 1,
](
    data: SceneData,
    blases: CpuBlasSet[.sphere, node_width, leaf_width],
    rays: Ray[.float32, .world, length],
    valid: SIMD[.bool, length] = SIMD[.bool, length](fill=True),
    *,
    texture_context: TextureRayContext[length, _],
) -> Hit[.world, length]:
    """Accelerated alpha spheres, testing both roots before hit reduction."""
    var hit = Hit[.world, length].miss(rays.t_max)
    if not valid.reduce_or():
        return hit
    var desc = BlasDesc.load(blases.descs.unsafe_ptr(), UInt32(0))
    var view = blases._view[.world](desc)
    var sample = opacity_ray_sample(rays)
    var a = dot(rays.d, rays.d)

    def leaf_fn(
        active: SIMD[.bool, length],
        block_idx: UInt32,
        mut result: Hit[.world, length],
    ) {imm}:
        var block = SphereLeafBlock[.world, leaf_width].load(
            view.leaves, block_idx
        )
        for lane in range(Int(leaf_width)):
            var primitive = block.prim_indices[lane]
            if primitive == EMPTY_LANE:
                continue
            var center = Point3[.float32, .world, length](
                block.center.x[lane], block.center.y[lane], block.center.z[lane]
            )
            var radius = block.radius[lane]
            var offset = rays.o - center
            var b = dot(offset, rays.d)
            var c = dot(offset, offset) - radius * radius
            var discriminant = b * b - a * c
            var root = sqrt(max(discriminant, SIMD[.float32, length](0)))
            for side in range(2):
                var t = (-b + (root if side else -root)) / a
                var accepted = (
                    active
                    & discriminant.ge(0)
                    & t.gt(rays.t_min)
                    & t.lt(result.t)
                )
                comptime if mode == .any_hit:
                    accepted &= result.t.ne(0)
                if not accepted.reduce_or():
                    continue
                var normal = (rays.at(t) - center) / radius
                var key = PrimitiveId(.sphere, primitive).value
                if case .some(opacity) = data.opacity().records.get(key):
                    var signed_radius = SIMD[.float32, length](
                        data.spheres()[Int(primitive)].radius
                    )
                    var signed_normal = (rays.at(t) - center) / signed_radius
                    var uv = opacity_sphere_uv(signed_normal)
                    var du, dv = sphere_uv_derivatives(
                        signed_normal, signed_radius
                    )
                    var footprint = texture_context.surface(
                        rays, accepted.select(t, 0), signed_normal, du, dv
                    ).footprint.masked(accepted)
                    footprint = filter_sphere_pole(
                        footprint,
                        du,
                        accepted
                        & (
                            texture_context.rays.valid
                            | SIMD[.bool, length](
                                fill=Bool(texture_context.camera)
                            )
                        ),
                    )
                    accepted &= opacity_accepts(
                        opacity.evaluate(
                            data.surfaces(),
                            accepted.select(uv[0], 0),
                            accepted.select(uv[1], 0),
                            footprint,
                        ),
                        sample,
                    )
                comptime if mode == .any_hit:
                    result.t = accepted.select(Float32(0), result.t)
                else:
                    result.t = accepted.select(t, result.t)
                    result.prim = accepted.select(primitive, result.prim)
                    result.normal = Normal3.select(
                        accepted,
                        normal.unsafe_convert[new_kind=.normal](),
                        result.normal,
                    )

    trace_packet_stack_bounds_bvh[
        frame=.world,
        bounds_width=node_width,
        length=length,
        packed_meta=True,
        any_hit=mode == .any_hit,
    ](
        view.nodes,
        rays,
        rays.reciprocal_direction(),
        valid,
        hit,
        leaf_fn,
        lambda (
            _active: SIMD[.bool, length],
            _child: UInt32,
            mut _hit: Hit[.world, length],
        ) -> None: None,
        lambda (_child: UInt32) -> None: None,
    )
    return hit


def trace_opacity_triangles_packet[
    node_width: SIMDLength,
    leaf_width: SIMDLength,
    mode: TraceMode,
    length: SIMDLength,
](
    data: SceneData,
    blases: CpuBlasSet[.triangle, node_width, leaf_width],
    rays: Ray[.float32, .world, length],
    valid: SIMD[.bool, length],
    texture_context: TextureRayContext[length, _],
) -> Hit[.world, length]:
    var filter = _CpuOpacityFilter(
        Pointer(to=data),
        UInt32.max,
        NO_TEXTURE,
        opacity_ray_sample(rays),
        rays,
        texture_context,
    )
    return trace_filtered_triangle_blas_packet[
        .world, node_width, leaf_width, mode, length
    ](blases, 0, rays, filter, valid)


def trace_opacity_instances_packet[
    node_width: SIMDLength,
    blas_width: SIMDLength,
    mode: TraceMode,
    length: SIMDLength,
](
    data: SceneData,
    tlas: CpuTlas[node_width, 1],
    blases: CpuBlasSet[.triangle, blas_width, blas_width],
    rays: Ray[.float32, .world, length],
    valid: SIMD[.bool, length],
    texture_context: TextureRayContext[length, _],
) -> Hit[.world, length]:
    var hit = Hit[.world, length].miss(rays.t_max)
    var sample = opacity_ray_sample(rays)

    def leaf_fn(
        active: SIMD[.bool, length],
        block_idx: UInt32,
        mut result: Hit[.world, length],
    ) {imm}:
        var index = tlas.leaf_blocks[Int(block_idx)].inst_indices[0]
        if index == EMPTY_LANE:
            return
        ref instance = data.triangle_instances()[Int(index)]
        var local_rays = _transform_world_ray_packet(
            instance.inv_transform, rays, result.t
        )
        var filter = _CpuOpacityFilter(
            Pointer(to=data),
            PrimitiveId(.triangle_instance, index).value,
            instance.blas_idx,
            sample,
            rays,
            texture_context,
        )
        var local = trace_filtered_triangle_blas_packet[
            .local, blas_width, blas_width, mode, length
        ](blases, instance.blas_idx, local_rays, filter, active)
        comptime if mode == .any_hit:
            result.t = (active & local.t.eq(0)).select(Float32(0), result.t)
        else:
            var accepted = active & local.is_hit() & local.t.lt(result.t)
            if not accepted.reduce_or():
                return
            ref m = instance.inv_transform
            var inverse = Affine3[.float32, .world, .local, length](
                m.m00,
                m.m01,
                m.m02,
                0,
                m.m10,
                m.m11,
                m.m12,
                0,
                m.m20,
                m.m21,
                m.m22,
                0,
            )
            var normal = Affine3[
                .float32, .local, .world, length
            ].normal_from_inverse(local.normal, inverse)
            result.t = accepted.select(local.t, result.t)
            result.u = accepted.select(local.u, result.u)
            result.v = accepted.select(local.v, result.v)
            result.prim = accepted.select(local.prim, result.prim)
            result.inst = accepted.select(index, result.inst)
            result.normal = Normal3.select(accepted, normal, result.normal)

    trace_packet_stack_bounds_bvh[
        frame=.world,
        bounds_width=node_width,
        length=length,
        any_hit=mode == .any_hit,
    ](
        tlas.tree.nodes,
        rays,
        rays.reciprocal_direction(),
        valid,
        hit,
        leaf_fn,
        lambda (
            _active: SIMD[.bool, length],
            _child: UInt32,
            mut _hit: Hit[.world, length],
        ) -> None: None,
        lambda (_child: UInt32) -> None: None,
    )
    return hit
