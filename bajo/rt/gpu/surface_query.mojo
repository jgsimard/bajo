"""Transport-independent GPU surface traversal and material-hit reconstruction."""

from layout import TileTensor, Coord, Idx, row_major
from bajo.bvh.types import Hit
from bajo.rt.gpu.opacity import (
    trace_gpu_opacity_triangles,
    trace_gpu_opacity_instances,
    trace_gpu_opacity_spheres,
)
from bajo.bvh.gpu.sphere_bvh import _intersect_sphere_leaf
from bajo.bvh.gpu.tlas import _trace_tlas_ray
from bajo.bvh.gpu.trace import trace_bounds_bvh
from bajo.bvh.gpu.triangle_trace import _intersect_triangle_leaf
from bajo.bvh.gpu.blas_trace import trace_gpu_blas
from bajo.core import (
    Affine3f32,
    GeoKind,
    Rayf32,
    Vec3f32,
    dot,
    length,
    normalize,
)
from bajo.rt.common import path_stage_rng
from bajo.core.geometry import (
    orient_surface_normal,
    interpolate_triangle_attribute,
    sphere_uv_derivatives,
)
from bajo.core.texture_filter import TextureFootprint
from bajo.core.camera import Camera
from bajo.rt.render_types import SamplingConfig
from bajo.rt.material_types import (
    PrimitiveId,
    NO_TEXTURE,
    Integrator,
    SurfaceId,
    sample_mix_branch,
)
from bajo.rt.opacity import opacity_sphere_uv

from bajo.rt.gpu.config import (
    _GpuRtKernelFormats,
    GpuRtSceneKind,
)
from bajo.rt.wavefront_contract import wavefront_rng_material_stage
from bajo.rt.gpu.textures import (
    _gpu_normal_map,
    _gpu_normal_map_texture,
    _gpu_coated_shading_normal,
    _gpu_dielectric_shading_normal,
    _GpuImageTextureView,
)
from bajo.rt.gpu.views import GpuRtSceneView
from bajo.rt.shading_types import SurfaceHit
from bajo.rt.texture_chart import TriangleTextureChart, _world_gradient
from bajo.rt.texture_footprint import (
    filter_sphere_pole,
    TextureRayContext,
    ShadingDifferentials,
    normalized_derivative,
)
from std.math import pi
from std.memory import bitcast
from std.utils.numerics import isfinite
from bajo.rt.material_storage import DielectricLayout, CoatedDiffuseLayout
from bajo.rt.gpu.config import GPU_RT_LARGE_QUEUE_MIN_CAPACITY


def _surface_normal(
    scene: GpuRtSceneView,
    surface: UInt32,
    var normal: Vec3f32[.world],
    tangent: Vec3f32[.world],
    u: Float32,
    v: Float32,
    front_face: Bool,
    footprint: TextureFootprint[1],
) -> Vec3f32[.world]:
    normal = _gpu_normal_map(
        surface,
        normal,
        tangent,
        u,
        v,
        front_face,
        scene.normal_maps,
        Int(scene.normal_map_count),
        scene.texture_descs,
        scene.texture_pixels,
        footprint,
    )
    normal = _gpu_coated_shading_normal(
        surface,
        normal,
        u,
        v,
        scene.coated_diffuses,
        scene.coated_diffuse_texture_indices,
        scene.texture_descs,
        scene.texture_pixels,
        footprint,
    )
    if SurfaceId.kind_from_raw(surface) == .dielectric:
        normal = _gpu_dielectric_shading_normal(
            surface,
            normal,
            u,
            v,
            scene.dielectrics,
            scene.texture_descs,
            scene.texture_pixels,
            footprint,
        )
    return normal


def _has_shading_map(scene: GpuRtSceneView, surface: UInt32) -> Bool:
    if (
        _gpu_normal_map_texture(
            surface, scene.normal_maps, Int(scene.normal_map_count)
        )
        != NO_TEXTURE
    ):
        return True
    var index = Int(SurfaceId.index_from_raw(surface))
    if SurfaceId.kind_from_raw(surface) == .dielectric:
        var records = TileTensor(
            ptr=scene.dielectrics,
            layout=row_major(index + 1, DielectricLayout.STRIDE),
        )
        return (
            bitcast[.uint32](
                records[index, DielectricLayout.DISPLACEMENT_TEXTURE]
            )
            != NO_TEXTURE
            and records[index, DielectricLayout.DISPLACEMENT_SCALE] != 0
        )
    if SurfaceId.kind_from_raw(surface) == .coated_diffuse:
        var records = TileTensor(
            ptr=scene.coated_diffuses,
            layout=row_major(index + 1, CoatedDiffuseLayout.STRIDE),
        )
        var textures = TileTensor(
            ptr=scene.coated_diffuse_texture_indices,
            layout=row_major(index + 1, CoatedDiffuseLayout.TEXTURE_STRIDE),
        )
        return (
            textures[index, CoatedDiffuseLayout.DISPLACEMENT_TEXTURE]
            != NO_TEXTURE
            and records[index, CoatedDiffuseLayout.DISPLACEMENT_SCALE] != 0
        )
    return False


@inline(.always)
def gpu_trace_surface[
    integrator: Integrator,
    scene_kind: GpuRtSceneKind,
    Formats: _GpuRtKernelFormats,
](
    scene: GpuRtSceneView,
    ray: Rayf32[.world],
    sampling: SamplingConfig[_, _, _],
    path_id: UInt32,
    bounce: UInt32,
    capacity: Int,
    guide_mix_random: Float32 = -1,
    *,
    guide_context: TextureRayContext[1, _],
) -> Tuple[SurfaceHit[1], UInt32]:
    var texture_descs = scene.texture_descs
    var texture_pixels = scene.texture_pixels
    var medium_boundary = UInt32(0)
    var geometric_outward = Vec3f32[.world](0.0)
    var found = False
    var dpdu = Vec3f32[.world](0)
    var dpdv = Vec3f32[.world](0)
    var u_gradient = Vec3f32[.world](0)
    var v_gradient = Vec3f32[.world](0)
    var mapped_chart = False
    var sphere_radius = Float32(0)
    var b1_gradient = Vec3f32[.world](0)
    var b2_gradient = Vec3f32[.world](0)
    var normal_b1 = Vec3f32[.world](0)
    var normal_b2 = Vec3f32[.world](0)
    var need_chart = scene.has_textures
    comptime camera_origin = origin_of(
        sampling.texture_camera_origin, guide_context.camera_origin
    )
    var path_context = sampling.textures.context(path_id, SIMD[.bool, 1](True))
    var rays = guide_context.rays
    var angular_step = guide_context.angular_step
    var camera = Optional[ImmPointer[Camera, camera_origin]]()
    if sampling.textures.data:
        rays = path_context.rays
        angular_step = path_context.angular_step
        if path_context.camera:
            camera = Optional[ImmPointer[Camera, camera_origin]](
                path_context.camera.value()
            )
    elif guide_context.camera:
        camera = Optional[ImmPointer[Camera, camera_origin]](
            guide_context.camera.value()
        )
    var texture_context = TextureRayContext[1, _](rays, camera, angular_step)
    var closest_t = ray.t_max
    var outward = Vec3f32[.world](0.0)
    var surface_value = UInt32(0)
    var primitive_value = UInt32.max
    var uv_u = Float32(0.0)
    var uv_v = Float32(0.0)

    comptime if scene_kind.has_spheres():
        debug_assert["safe", _use_compiler_assume=True](Bool(scene.spheres))
        var spheres = scene.spheres.unsafe_value()
        var sphere_nodes = spheres.nodes
        var leaf_spheres = spheres.leaves
        var sphere_root = spheres.root
        var sphere_surfaces = spheres.surfaces
        var signed_radii = spheres.signed_radii
        var sphere_hit: Hit[.world]
        if scene.opacity.count > 0:
            sphere_hit = trace_gpu_opacity_spheres[
                Formats.sphere, .closest_hit
            ](scene, ray, texture_context=texture_context)
        else:
            sphere_hit = trace_bounds_bvh[
                .world,
                Formats.sphere.node_width,
                .closest_hit,
                _intersect_sphere_leaf[
                    .world, Formats.sphere.leaf_width, .closest_hit
                ],
                Formats.sphere.node_width == 2,
            ](sphere_nodes, leaf_spheres, sphere_root, ray)
        if sphere_hit.is_hit():
            found = True
            closest_t = sphere_hit.t
            outward = sphere_hit.normal.unsafe_convert[
                new_kind=GeoKind.vector
            ]()
            var sphere_idx = Int(sphere_hit.prim)
            if signed_radii.unsafe_offset(sphere_idx)[] < 0.0:
                outward = -outward
            geometric_outward = outward
            sphere_radius = signed_radii.unsafe_offset(sphere_idx)[]
            if need_chart:
                dpdu, dpdv = sphere_uv_derivatives(
                    outward, signed_radii.unsafe_offset(sphere_idx)[]
                )
            primitive_value = PrimitiveId(.sphere, sphere_hit.prim).value
            var sphere_uv = opacity_sphere_uv(outward)
            uv_u = sphere_uv[0]
            uv_v = sphere_uv[1]
            medium_boundary = scene.sphere_media.unsafe_offset(
                sphere_idx
            )[] if sphere_idx < Int(scene.sphere_media_count) else UInt32(0)
            surface_value = sphere_surfaces.unsafe_offset(sphere_idx)[]

    comptime if scene_kind.has_triangles():
        debug_assert["safe", _use_compiler_assume=True](Bool(scene.triangles))
        var triangles = scene.triangles.unsafe_value()
        var triangle_nodes = triangles.nodes
        var leaf_vertices = triangles.leaves
        var triangle_root = triangles.root
        var triangle_surfaces = triangles.surfaces
        var triangle_ray = Rayf32[.world](ray.o, ray.d, ray.t_min, closest_t)
        # A separate GPU function avoids slow fused traversal/shading code
        # for large static MIS queues, without additional dispatch variants.
        var triangle_hit: Hit[.world]
        if scene.opacity.count > 0:
            triangle_hit = trace_gpu_opacity_triangles[
                Formats.triangle, .closest_hit
            ](scene, triangle_ray, texture_context=texture_context)
        else:
            triangle_hit = trace_gpu_blas[
                .world,
                Formats.triangle.node_width,
                .closest_hit,
                _intersect_triangle_leaf[
                    .world,
                    Formats.triangle.leaf_width,
                    .closest_hit,
                    Formats.triangle.leaf_width > Formats.triangle.node_width
                    or Formats.triangle.leaf_width == 8,
                ],
                Formats.triangle.layout,
                Formats.triangle.node_width == 4,
            ](
                triangle_nodes,
                leaf_vertices,
                triangle_root,
                triangle_ray,
                scene_kind == .triangles
                and integrator == .mis
                and capacity >= GPU_RT_LARGE_QUEUE_MIN_CAPACITY,
            )
        if triangle_hit.is_hit() and triangle_hit.t < closest_t:
            found = True
            closest_t = triangle_hit.t
            outward = triangle_hit.normal.unsafe_convert[
                new_kind=GeoKind.vector
            ]()
            geometric_outward = outward
            var triangle_idx = Int(triangle_hit.prim)
            sphere_radius = 0
            primitive_value = PrimitiveId(.triangle, triangle_hit.prim).value
            uv_u = triangle_hit.u + triangle_hit.v
            uv_v = triangle_hit.v
            if need_chart:
                var chart = TriangleTextureChart[.world].load(
                    triangles.charts, triangle_hit.prim
                )
                dpdu = chart.dpdu
                dpdv = chart.dpdv
                u_gradient = chart.u_gradient
                v_gradient = chart.v_gradient
                mapped_chart = True
            medium_boundary = scene.triangle_media.unsafe_offset(
                triangle_idx
            )[] if triangle_idx < Int(scene.triangle_media_count) else UInt32(0)
            surface_value = triangle_surfaces.unsafe_offset(
                Int(triangle_hit.prim)
            )[]

    comptime if scene_kind.has_instances():
        debug_assert["safe", _use_compiler_assume=True](Bool(scene.instances))
        var instances = scene.instances.unsafe_value()
        var tlas_nodes = instances.tlas_nodes
        var tlas_leaf_instances = instances.tlas_leaf_instances
        var inst_inv_transform = instances.inv_transforms
        var inst_blas_indices = instances.blas_indices
        var blas_descs = instances.blas_descs
        var blas_nodes = instances.blas_nodes
        var blas_leaves = instances.blas_leaves
        var normal_offsets = instances.normal_offsets
        var vertex_normals = instances.normals
        var texcoord_offsets = instances.texcoord_offsets
        var vertex_texcoords = instances.texcoords
        var tlas_root = instances.tlas_root
        var instance_count_i32 = instances.count
        var instance_surfaces = instances.surfaces
        var instance_ray = Rayf32[.world](ray.o, ray.d, ray.t_min, closest_t)
        var instance_hit: Hit[.world]
        if scene.opacity.count > 0:
            instance_hit = trace_gpu_opacity_instances[
                Formats.tlas, Formats.blas, .closest_hit
            ](scene, instance_ray, texture_context=texture_context)
        else:
            instance_hit = _trace_tlas_ray[
                Formats.tlas.node_width,
                Formats.tlas.leaf_width,
                Formats.blas.node_width,
                Formats.blas.leaf_width,
                .closest_hit,
                _intersect_triangle_leaf[
                    .local,
                    Formats.blas.leaf_width,
                    .closest_hit,
                    Formats.blas.leaf_width > Formats.blas.node_width
                    or Formats.blas.leaf_width == 8,
                ],
                Formats.blas.layout,
            ](
                tlas_nodes,
                tlas_leaf_instances,
                inst_inv_transform,
                inst_blas_indices,
                blas_descs,
                blas_nodes,
                blas_leaves,
                Int(instance_count_i32),
                Int(instances.blas_count),
                tlas_root,
                instance_ray,
            )
        if instance_hit.is_hit() and instance_hit.t < closest_t:
            found = True
            closest_t = instance_hit.t
            outward = instance_hit.normal.unsafe_convert[
                new_kind=GeoKind.vector
            ]()
            geometric_outward = outward
            var instance_idx = Int(instance_hit.inst)
            sphere_radius = 0
            normal_b1 = Vec3f32[.world](0)
            normal_b2 = Vec3f32[.world](0)
            primitive_value = PrimitiveId(
                .triangle_instance, instance_hit.inst
            ).value
            uv_u = instance_hit.u + instance_hit.v
            uv_v = instance_hit.v
            medium_boundary = scene.instance_media.unsafe_offset(
                instance_idx
            )[] if instance_idx < Int(scene.instance_media_count) else UInt32(0)
            var mesh_idx = Int(inst_blas_indices.unsafe_offset(instance_idx)[])
            var triangle_idx = Int(instance_hit.prim)
            var inverse_span = Span(
                unsafe_ptr=inst_inv_transform,
                length=Int(instance_count_i32) * Affine3f32.STRIDE,
            )
            var inverse = Affine3f32[.world, .local].load(
                inverse_span, instance_idx * Affine3f32.STRIDE
            )
            if need_chart:
                var chart_index = (
                    instances.chart_offsets.unsafe_offset(mesh_idx)[]
                    + instance_hit.prim
                )
                var chart = (
                    TriangleTextureChart[.local]
                    .load(instances.charts, chart_index)
                    .world(inverse)
                )
                dpdu = chart.dpdu
                dpdv = chart.dpdv
                u_gradient = chart.u_gradient
                v_gradient = chart.v_gradient
                mapped_chart = True
                b1_gradient = chart.b1_gradient
                b2_gradient = chart.b2_gradient
            var texcoord_offset = texcoord_offsets.unsafe_offset(mesh_idx)[]
            if texcoord_offset != UInt32.max:
                var records = TileTensor(
                    ptr=vertex_texcoords.unsafe_offset(Int(texcoord_offset)),
                    layout=row_major(Coord(triangle_idx + 1, Idx[6])),
                )
                uv_u = interpolate_triangle_attribute[2, 0](
                    records,
                    UInt32(triangle_idx),
                    instance_hit.u,
                    instance_hit.v,
                )
                uv_v = interpolate_triangle_attribute[2, 1](
                    records,
                    UInt32(triangle_idx),
                    instance_hit.u,
                    instance_hit.v,
                )
            var normal_offset = normal_offsets.unsafe_offset(mesh_idx)[]
            if normal_offset != UInt32.max:
                var records = TileTensor(
                    ptr=vertex_normals.unsafe_offset(Int(normal_offset)),
                    layout=row_major(Coord(triangle_idx + 1, Idx[9])),
                )
                var local_normal = Vec3f32[.local](
                    interpolate_triangle_attribute[3, 0](
                        records,
                        UInt32(triangle_idx),
                        instance_hit.u,
                        instance_hit.v,
                    ),
                    interpolate_triangle_attribute[3, 1](
                        records,
                        UInt32(triangle_idx),
                        instance_hit.u,
                        instance_hit.v,
                    ),
                    interpolate_triangle_attribute[3, 2](
                        records,
                        UInt32(triangle_idx),
                        instance_hit.u,
                        instance_hit.v,
                    ),
                ).unsafe_convert[new_kind=GeoKind.normal]()
                var shading_normal = (
                    Affine3f32[.local, .world]
                    .normal_from_inverse(local_normal, inverse)
                    .unsafe_convert[new_kind=GeoKind.vector]()
                )
                if need_chart:
                    var n0 = _world_gradient(
                        Vec3f32[.local](
                            records.ptr_at_offset((triangle_idx, 0))
                        ),
                        inverse,
                    )
                    var n1 = _world_gradient(
                        Vec3f32[.local](
                            records.ptr_at_offset((triangle_idx, 3))
                        ),
                        inverse,
                    )
                    var n2 = _world_gradient(
                        Vec3f32[.local](
                            records.ptr_at_offset((triangle_idx, 6))
                        ),
                        inverse,
                    )
                    var raw = (
                        n0 * (1 - instance_hit.u - instance_hit.v)
                        + n1 * instance_hit.u
                        + n2 * instance_hit.v
                    )
                    normal_b1 = normalized_derivative(raw, n1 - n0)
                    normal_b2 = normalized_derivative(raw, n2 - n0)
                if dot(shading_normal, outward) < 0.0:
                    shading_normal = -shading_normal
                    normal_b1 = -normal_b1
                    normal_b2 = -normal_b2
                outward = shading_normal
            surface_value = instance_surfaces.unsafe_offset(instance_idx)[]

    if not found:
        return SurfaceHit[1](ray.t_max), UInt32.max
    var differentials = texture_context.surface(
        ray, closest_t, geometric_outward, dpdu, dpdv
    )
    if mapped_chart:
        differentials = differentials.mapped(u_gradient, v_gradient)
    elif need_chart:
        differentials.footprint = filter_sphere_pole(
            differentials.footprint,
            dpdu,
            texture_context.rays.valid
            | SIMD[.bool, 1](Bool(texture_context.camera)),
        )
    var footprint = differentials.footprint
    if SurfaceId.kind_from_raw(surface_value) == .mix:
        var material_rng = path_stage_rng(
            sampling, path_id, wavefront_rng_material_stage(UInt32(bounce))
        )
        var random = material_rng.f32()
        if guide_mix_random >= 0:
            random = guide_mix_random
        while SurfaceId.kind_from_raw(surface_value) == .mix:
            var index = Int(SurfaceId.index_from_raw(surface_value))
            var scales = TileTensor(
                ptr=scene.mix_uv_scales,
                layout=row_major(Coord(index + 1, Idx[2])),
            )
            var children = TileTensor(
                ptr=scene.mix_surfaces,
                layout=row_major(Coord(index + 1, Idx[2])),
            )
            var amount = scene.mix_amounts.unsafe_offset(index)[]
            var texture_index = scene.mix_texture_indices.unsafe_offset(index)[]
            if texture_index != NO_TEXTURE:
                var value = _GpuImageTextureView.load(
                    texture_index, texture_descs, texture_pixels
                ).sample_scalar_filtered(
                    uv_u * scales.load[invariant=False]((index, 0)),
                    uv_v * scales.load[invariant=False]((index, 1)),
                    footprint.scale(
                        scales.load[invariant=False]((index, 0)),
                        scales.load[invariant=False]((index, 1)),
                    ),
                )
                amount *= value
            var branch = sample_mix_branch(amount.clamp(0.0, 1.0), random)
            surface_value = children.load[invariant=False]((index, branch))
    var geometric = orient_surface_normal(ray.d, geometric_outward)
    var oriented = orient_surface_normal(ray.d, outward)
    var normal = oriented.normal
    var shading_differentials = ShadingDifferentials[1]()
    var sign = Float32(1) if oriented.front_face else Float32(-1)
    if sphere_radius != 0:
        shading_differentials.normal_dx = differentials.position_dx * (
            sign / sphere_radius
        )
        shading_differentials.normal_dy = differentials.position_dy * (
            sign / sphere_radius
        )
        shading_differentials.tangent_dx = Vec3f32[.world](
            -differentials.position_dx.y, differentials.position_dx.x, 0
        ) * (2 * pi)
        shading_differentials.tangent_dy = Vec3f32[.world](
            -differentials.position_dy.y, differentials.position_dy.x, 0
        ) * (2 * pi)
    else:
        shading_differentials.normal_dx = (
            normal_b1 * dot(b1_gradient, differentials.position_dx)
            + normal_b2 * dot(b2_gradient, differentials.position_dx)
        ) * sign
        shading_differentials.normal_dy = (
            normal_b1 * dot(b1_gradient, differentials.position_dy)
            + normal_b2 * dot(b2_gradient, differentials.position_dy)
        ) * sign
    var base_normal = normal
    normal = _surface_normal(
        scene,
        surface_value,
        normal,
        dpdu,
        uv_u,
        uv_v,
        geometric.front_face,
        footprint,
    )
    var material_kind = SurfaceId.kind_from_raw(surface_value)
    if (
        sampling.textures.data
        and material_kind != .lambertian
        and material_kind != .emissive
        and _has_shading_map(scene, surface_value)
    ):
        if not (
            isfinite(footprint.dudx)
            and isfinite(footprint.dvdx)
            and isfinite(footprint.dudy)
            and isfinite(footprint.dvdy)
        ):
            var infinity = Vec3f32[.world](
                bitcast[.float32](UInt32(0x7F800000))
            )
            shading_differentials.normal_dx = infinity
            shading_differentials.normal_dy = infinity
        else:
            comptime step = Float32(0.01)
            comptime for axis in range(2):
                var dn = (
                    shading_differentials.normal_dx if axis
                    == 0 else shading_differentials.normal_dy
                )
                var dt = (
                    shading_differentials.tangent_dx if axis
                    == 0 else shading_differentials.tangent_dy
                )
                var du = footprint.dudx if axis == 0 else footprint.dudy
                var dv = footprint.dvdx if axis == 0 else footprint.dvdy
                var plus = _surface_normal(
                    scene,
                    surface_value,
                    normalize(base_normal + dn * step),
                    dpdu + dt * step,
                    uv_u + du * step,
                    uv_v + dv * step,
                    geometric.front_face,
                    footprint,
                )
                var minus = _surface_normal(
                    scene,
                    surface_value,
                    normalize(base_normal - dn * step),
                    dpdu - dt * step,
                    uv_u - du * step,
                    uv_v - dv * step,
                    geometric.front_face,
                    footprint,
                )
                var derivative = normalized_derivative(
                    normal, (plus - minus) / (2 * step)
                )
                comptime if axis == 0:
                    shading_differentials.normal_dx = derivative
                else:
                    shading_differentials.normal_dy = derivative
    sampling.textures.store_surface(
        path_id, differentials, normal, SIMD[.bool, 1](True)
    )
    sampling.textures.store_shading(
        path_id, normal, shading_differentials, SIMD[.bool, 1](True)
    )
    return (
        SurfaceHit[1](
            normal,
            SurfaceId.from_raw(surface_value),
            uv_u,
            uv_v,
            closest_t,
            geometric.front_face,
            True,
            medium_boundary,
            geometric.normal,
            dpdu,
            dpdv=dpdv,
            footprint=footprint,
            shading_differentials=shading_differentials,
        ),
        primitive_value,
    )
