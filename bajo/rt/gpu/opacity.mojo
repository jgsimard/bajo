"""GPU opacity evaluation and filtered primitive/TLAS traversal."""

from layout import TileTensor, Coord, Idx, row_major
from std.math import min, sqrt
from bajo.core import Affine3f32, GeoKind, Point3f32, Rayf32, dot
from bajo.bvh.constants import EMPTY_LANE, SPHERE_LEAF_PACKED_STRIDE, TraceMode
from bajo.bvh.filter import TriangleHitFilter
from bajo.bvh.types import BlasDesc, Hit
from bajo.bvh.gpu.filtered import trace_gpu_blas_filtered
from bajo.bvh.gpu.trace import trace_bounds_bvh_state
from bajo.bvh.tlas_common import (
    promote_tlas_local_hit,
    finalize_tlas_hit_normal,
)
from bajo.rt.gpu.config import GpuRtBvhFormat
from bajo.rt.gpu.views import (
    GpuOpacityView,
    DeviceGpuOpacityView,
    GpuRtInstanceView,
    GpuRtSceneView,
    GpuRtSphereView,
)
from bajo.rt.material_types import NO_TEXTURE, PrimitiveId
from bajo.rt.opacity import (
    opacity_accepts,
    opacity_ray_sample,
    opacity_sphere_uv,
)
from bajo.rt.gpu.textures import _GpuImageTextureView
from bajo.rt.material_storage import TextureDescLayout
from bajo.core.texture_filter import TextureFootprint
from bajo.core.geometry import sphere_uv_derivatives
from bajo.rt.texture_footprint import TextureRayContext, filter_sphere_pole
from bajo.rt.texture_chart import TriangleTextureChart


def gpu_opacity_value(
    view: GpuOpacityView[_],
    key: UInt32,
    u: Float32,
    v: Float32,
    footprint: TextureFootprint[1] = TextureFootprint[1].point(),
) -> Float32:
    var begin = 0
    var end = Int(view.count)
    while begin < end:
        var middle = (begin + end) // 2
        if view.keys.unsafe_offset(middle)[] < key:
            begin = middle + 1
        else:
            end = middle
    if begin == Int(view.count) or view.keys.unsafe_offset(begin)[] != key:
        return 1.0
    var parameters = TileTensor(
        ptr=view.parameters, layout=row_major(Int(view.count), 3)
    )
    if view.shared:
        var value = parameters[begin, 0]
        var texture_index = view.descriptors.unsafe_offset(begin)[]
        if texture_index != NO_TEXTURE:
            var us = parameters[begin, 1]
            var vs = parameters[begin, 2]
            value *= _GpuImageTextureView.load(
                texture_index, view.texture_descs, view.pixels
            ).sample_scalar_filtered(u * us, v * vs, footprint.scale(us, vs))
        return value.clamp(0, 1)
    var descriptors = TileTensor(
        ptr=view.descriptors,
        layout=row_major(Int(view.count), TextureDescLayout.STRIDE),
    )
    var alpha = parameters[begin, 0]
    if descriptors[begin, TextureDescLayout.PIXEL_OFFSET] != NO_TEXTURE:
        var texture = _GpuImageTextureView.load(
            UInt32(begin), view.descriptors, view.pixels
        )
        var us = parameters[begin, 1]
        var vs = parameters[begin, 2]
        alpha *= texture.sample_filtered(
            u * us, v * vs, footprint.scale(us, vs)
        ).x
    return alpha.clamp(0.0, 1.0)


@fieldwise_init
struct _GpuOpacityFilter[
    opacity_origin: ImmOrigin,
    texcoord_origin: ImmOrigin,
    chart_origin: ImmOrigin,
    camera_origin: ImmOrigin,
](Copyable, TriangleHitFilter):
    var view: GpuOpacityView[Self.opacity_origin]
    var shape_key: UInt32
    var texcoord_offset: UInt32
    var texcoords: ImmPointer[Float32, Self.texcoord_origin]
    var sample: Float32
    var ray: Rayf32[.world]
    var context: TextureRayContext[1, Self.camera_origin]
    var charts: ImmPointer[Float32, Self.chart_origin]
    var chart_first: UInt32
    var inverse: Affine3f32[.world, .local]

    def footprint(self, primitive: UInt32) -> TextureFootprint[1]:
        if not self.context.rays.valid[0] and not self.context.camera:
            return TextureFootprint[1].point()
        var chart: TriangleTextureChart[.world]
        if self.shape_key == UInt32.max:
            chart = TriangleTextureChart[.world].load(
                self.charts, self.chart_first + primitive
            )
        else:
            chart = (
                TriangleTextureChart[.local]
                .load(self.charts, self.chart_first + primitive)
                .world(self.inverse)
            )
        var denominator = dot(chart.normal, self.ray.d)
        var t = dot(chart.normal, chart.anchor - self.ray.o) / (
            denominator if denominator != 0 else Float32(1)
        )
        return (
            self.context.surface(
                self.ray, t, chart.normal, chart.dpdu, chart.dpdv
            )
            .mapped(chart.u_gradient, chart.v_gradient)
            .footprint
        )

    def accept(self, primitive: UInt32, u: Float32, v: Float32) -> Bool:
        var key = self.shape_key
        if key == UInt32.max:
            key = PrimitiveId(.triangle, primitive).value
        var tu = u + v
        var tv = v
        if self.texcoord_offset != NO_TEXTURE:
            var texcoords = TileTensor(
                ptr=self.texcoords.unsafe_offset(Int(self.texcoord_offset)),
                layout=row_major(Int(primitive) + 1, 3, 2),
            )
            var w = 1.0 - u - v
            tu = (
                texcoords[Int(primitive), 0, 0] * w
                + texcoords[Int(primitive), 1, 0] * u
                + texcoords[Int(primitive), 2, 0] * v
            )
            tv = (
                texcoords[Int(primitive), 0, 1] * w
                + texcoords[Int(primitive), 1, 1] * u
                + texcoords[Int(primitive), 2, 1] * v
            )
        return opacity_accepts(
            gpu_opacity_value(
                self.view, key, tu, tv, self.footprint(primitive)
            ),
            self.sample,
        )


def trace_gpu_opacity_triangles[
    format: GpuRtBvhFormat, mode: TraceMode
](
    scene: GpuRtSceneView,
    ray: Rayf32[.world],
    texture_context: TextureRayContext[1, _],
) -> Hit[.world]:
    var triangles = scene.triangles.unsafe_value()
    var filter = _GpuOpacityFilter(
        scene.opacity,
        UInt32.max,
        NO_TEXTURE,
        scene.opacity.pixels,
        opacity_ray_sample(ray),
        ray,
        texture_context,
        triangles.charts,
        0,
        Affine3f32[.world, .local].identity(),
    )
    return trace_gpu_blas_filtered[
        .world, format.node_width, format.leaf_width, mode, format.layout
    ](triangles.nodes, triangles.leaves, triangles.root, ray, filter)


@fieldwise_init
struct _OpacityTlasState[camera_origin: ImmOrigin](Copyable):
    var instances: GpuRtInstanceView
    var opacity: DeviceGpuOpacityView
    var sample: Float32
    var context: TextureRayContext[1, Self.camera_origin]


def _opacity_instance_leaf[
    tlas_width: SIMDLength,
    blas_format: GpuRtBvhFormat,
    mode: TraceMode,
    camera_origin: ImmOrigin,
](
    state: _OpacityTlasState[camera_origin],
    block: UInt32,
    count: UInt32,
    ray: Rayf32[.world],
    mut hit: Hit[.world],
) -> Bool:
    var found = False
    var transforms = ImmSpan(
        unsafe_ptr=state.instances.inv_transforms,
        length=Int(state.instances.count) * Affine3f32.STRIDE,
    )
    for lane in range(min(Int(tlas_width), Int(count))):
        var index = block
        comptime if tlas_width != 1:
            index = state.instances.tlas_leaf_instances.unsafe_offset(
                Int(block) * tlas_width + lane
            )[]
        if index == EMPTY_LANE:
            continue
        var mesh = state.instances.blas_indices.unsafe_offset(Int(index))[]
        var desc = BlasDesc.load(state.instances.blas_descs, mesh)
        if desc.prim_count == 0:
            continue
        var inverse = Affine3f32[.world, .local].load(
            transforms, Int(index) * Affine3f32.STRIDE
        )
        var filter = _GpuOpacityFilter(
            state.opacity,
            PrimitiveId(.triangle_instance, index).value,
            state.instances.texcoord_offsets.unsafe_offset(Int(mesh))[],
            state.instances.texcoords,
            state.sample,
            ray,
            state.context,
            state.instances.charts,
            state.instances.chart_offsets.unsafe_offset(Int(mesh))[],
            inverse.copy(),
        )
        var local = trace_gpu_blas_filtered[
            .local,
            blas_format.node_width,
            blas_format.leaf_width,
            mode,
            blas_format.layout,
        ](
            state.instances.blas_nodes.unsafe_offset(Int(desc.node_f32_base)),
            state.instances.blas_leaves.unsafe_offset(Int(desc.leaf_f32_base)),
            desc.root_idx,
            inverse.ray(ray, hit.t),
            filter,
        )
        comptime if mode == .any_hit:
            if local.is_occluded():
                hit = Hit[.world].shadow_hit()
                return True
        else:
            found |= promote_tlas_local_hit(local, index, hit)
    return found


def trace_gpu_opacity_instances[
    tlas_format: GpuRtBvhFormat, blas_format: GpuRtBvhFormat, mode: TraceMode
](
    scene: GpuRtSceneView,
    ray: Rayf32[.world],
    texture_context: TextureRayContext[1, _],
) -> Hit[.world]:
    var instances = scene.instances.unsafe_value()
    var state = _OpacityTlasState(
        instances, scene.opacity, opacity_ray_sample(ray), texture_context
    )
    var hit = trace_bounds_bvh_state[
        .world,
        tlas_format.node_width,
        mode,
        type_of(state),
        _opacity_instance_leaf[
            tlas_format.leaf_width,
            blas_format,
            mode,
            texture_context.camera_origin,
        ],
        tlas_format.node_width == 2,
    ](instances.tlas_nodes, state, instances.tlas_root, ray)
    comptime if mode == .closest_hit:
        if hit.is_hit():
            var transforms = ImmSpan(
                unsafe_ptr=instances.inv_transforms,
                length=Int(instances.count) * Affine3f32.STRIDE,
            )
            var inverse = Affine3f32[.world, .local].load(
                transforms, Int(hit.inst) * Affine3f32.STRIDE
            )
            finalize_tlas_hit_normal(hit, inverse)
    return hit


@fieldwise_init
struct _OpacitySphereState[camera_origin: ImmOrigin](Copyable):
    var spheres: GpuRtSphereView
    var opacity: DeviceGpuOpacityView
    var sample: Float32
    var context: TextureRayContext[1, Self.camera_origin]


def _opacity_sphere_leaf[
    width: SIMDLength, mode: TraceMode, camera_origin: ImmOrigin
](
    state: _OpacitySphereState[camera_origin],
    block: UInt32,
    count: UInt32,
    ray: Rayf32[.world],
    mut hit: Hit[.world],
) -> Bool:
    var found = False
    var fields = TileTensor(
        ptr=state.spheres.leaves.unsafe_offset(
            Int(block) * SPHERE_LEAF_PACKED_STRIDE * width
        ),
        layout=row_major[SPHERE_LEAF_PACKED_STRIDE, Int(width)](),
    )
    var words = fields.bitcast[.uint32]()
    for lane in range(min(Int(width), Int(count))):
        var primitive = words.load[invariant=False](Coord(4, lane))
        if primitive == EMPTY_LANE:
            continue
        var center = Point3f32[.world](
            fields.load[invariant=False](Coord(0, lane)),
            fields.load[invariant=False](Coord(1, lane)),
            fields.load[invariant=False](Coord(2, lane)),
        )
        var radius = fields.load[invariant=False](Coord(3, lane))
        var offset = ray.o - center
        var a = dot(ray.d, ray.d)
        var b = dot(offset, ray.d)
        var discriminant = b * b - a * (dot(offset, offset) - radius * radius)
        if discriminant < 0.0:
            continue
        var root = sqrt(discriminant)
        for numerator in [-b - root, -b + root]:
            var t = numerator / a
            if t <= ray.t_min or t >= hit.t:
                continue
            var normal = (ray.at(t) - center) / radius
            var signed_normal = (
                normal if state.spheres.signed_radii.unsafe_offset(
                    Int(primitive)
                )[]
                > 0.0 else -normal
            )
            var uv = opacity_sphere_uv(signed_normal)
            var du, dv = sphere_uv_derivatives(
                signed_normal,
                state.spheres.signed_radii.unsafe_offset(Int(primitive))[],
            )
            var footprint = state.context.surface(
                ray, t, signed_normal, du, dv
            ).footprint
            footprint = filter_sphere_pole(
                footprint,
                du,
                state.context.rays.valid
                | SIMD[.bool, 1](Bool(state.context.camera)),
            )
            if not opacity_accepts(
                gpu_opacity_value(
                    state.opacity,
                    PrimitiveId(.sphere, primitive).value,
                    uv[0],
                    uv[1],
                    footprint,
                ),
                state.sample,
            ):
                continue
            comptime if mode == .any_hit:
                hit = Hit[.world].shadow_hit()
                return True
            hit.t = t
            hit.prim = primitive
            hit.normal = normal.unsafe_convert[new_kind=GeoKind.normal]()
            found = True
    return found


def trace_gpu_opacity_spheres[
    format: GpuRtBvhFormat, mode: TraceMode
](
    scene: GpuRtSceneView,
    ray: Rayf32[.world],
    texture_context: TextureRayContext[1, _],
) -> Hit[.world]:
    var spheres = scene.spheres.unsafe_value()
    var state = _OpacitySphereState(
        spheres, scene.opacity, opacity_ray_sample(ray), texture_context
    )
    return trace_bounds_bvh_state[
        .world,
        format.node_width,
        mode,
        type_of(state),
        _opacity_sphere_leaf[
            format.leaf_width, mode, texture_context.camera_origin
        ],
        format.node_width == 2,
    ](spheres.nodes, state, spheres.root, ray)
