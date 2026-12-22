"""Unified compile-time-specialized GPU RT scene ownership."""

from bajo.rt.gpu.views import GpuEnvironmentView
from layout import Coord, Idx, TileTensor, row_major
from max.gpu.host import DeviceBuffer, DeviceContext

from bajo.gpu.buffers import upload_list
from bajo.core.camera import Camera
from bajo.core.geometry import Sphere
from bajo.rt.texture_chart import TriangleTextureChart
from bajo.rt.gpu.upload import _upload_nonempty
from bajo.bvh.gpu import (
    GpuBlasSet,
    GpuBvhBuildMethod,
    GpuSphereBvh,
    GpuTlas,
    build_gpu_sphere_bvh,
    build_gpu_triangle_blas_set,
    build_gpu_tlas,
)

from bajo.core import Affine3f32
from bajo.bvh.gpu.instance_bounds import refine_gpu_instance_bounds
from bajo.rt.gpu.lighting import GpuRtLights
from bajo.rt.gpu.materials import GpuRtMaterials
from bajo.rt.gpu.config import (
    GpuRtBvhFormat,
    GpuRtSceneKind,
    GPU_RT_BVH_CWBVH8,
    GPU_RT_BVH_TLAS4,
    GPU_RT_BVH_WIDE4,
)
from bajo.rt.gpu.resources import GpuRtRenderTarget, upload_surface_ids
from bajo.rt.render_types import RenderSettings
from bajo.rt.material_types import EnvironmentKind
from bajo.rt.gpu.views import (
    GpuRtInstanceView,
    GpuRtSceneView,
    GpuRtSphereView,
    GpuRtTriangleView,
    _immut,
)
from bajo.rt.scene_data import SceneData


@fieldwise_init
struct GpuRtScene[
    kind: GpuRtSceneKind,
    sphere_format: GpuRtBvhFormat = GPU_RT_BVH_WIDE4,
    triangle_format: GpuRtBvhFormat = GPU_RT_BVH_CWBVH8,
    tlas_format: GpuRtBvhFormat = GPU_RT_BVH_TLAS4,
    blas_format: GpuRtBvhFormat = GPU_RT_BVH_CWBVH8,
]:
    """Own exactly the device resources selected by `kind`."""

    var _sphere_bvh: Optional[
        GpuSphereBvh[
            .world,
            Self.sphere_format.node_width,
            Self.sphere_format.leaf_width,
        ]
    ]
    var _sphere_surfaces: Optional[DeviceBuffer[.uint32]]
    var _signed_radii: Optional[DeviceBuffer[.float32]]
    var _triangle_blas: Optional[
        GpuBlasSet[
            .triangle,
            Self.triangle_format.layout,
            Self.triangle_format.node_width,
            Self.triangle_format.leaf_width,
        ]
    ]
    var _triangle_surfaces: Optional[DeviceBuffer[.uint32]]
    var _triangle_charts: Optional[DeviceBuffer[.float32]]
    var _instance_blases: Optional[
        GpuBlasSet[
            .triangle,
            Self.blas_format.layout,
            Self.blas_format.node_width,
            Self.blas_format.leaf_width,
        ]
    ]
    var _tlas: Optional[
        GpuTlas[
            .triangle,
            Self.tlas_format.node_width,
            Self.blas_format.node_width,
            Self.tlas_format.leaf_width,
            Self.blas_format.leaf_width,
            Self.blas_format.layout,
        ]
    ]
    var _instance_surfaces: Optional[DeviceBuffer[.uint32]]
    var _instance_normal_offsets: Optional[DeviceBuffer[.uint32]]
    var _instance_normals: Optional[DeviceBuffer[.float32]]
    var _instance_texcoord_offsets: Optional[DeviceBuffer[.uint32]]
    var _instance_texcoords: Optional[DeviceBuffer[.float32]]
    var _instance_charts: Optional[DeviceBuffer[.float32]]
    var _instance_chart_offsets: Optional[DeviceBuffer[.uint32]]
    var materials: GpuRtMaterials
    var lights: GpuRtLights
    var environment_kind: EnvironmentKind
    var environment_texture_index: UInt32
    var environment_scale_x: Float32
    var environment_scale_y: Float32
    var environment_scale_z: Float32
    var environment_world_to_light: Affine3f32[.world, .local]
    var environment_light_to_world: Affine3f32[.local, .world]

    def preferred_path_capacity(self) -> Int:
        """Recommend a queue budget from measured geometry and shading costs.

        Allocation clamps this budget to the render's sample count and aligns
        it to complete pixels. Callers can override it in make_render_target.
        """
        comptime if Self.kind.has_instances():
            comptime if not Self.kind.has_spheres() and not Self.kind.has_triangles():
                return 4194304
            return 1048576
        elif Self.kind.has_triangles():
            if len(self._triangle_surfaces.value()) >= 4096:
                comptime if not Self.kind.has_spheres():
                    return 8388608
                return 1048576
        if self.materials.stages.coated_diffuse:
            return 1048576
        return 262144

    def make_render_target(
        self,
        mut ctx: DeviceContext,
        settings: RenderSettings,
        camera: Camera,
        path_capacity: Int = 0,
    ) raises -> GpuRtRenderTarget:
        """Allocate scene-sized queues, retaining an explicit caller override.
        """
        var capacity = (
            path_capacity if path_capacity
            > 0 else self.preferred_path_capacity()
        )
        var target = GpuRtRenderTarget(ctx, settings, camera, capacity)
        if len(self.materials.texture_descs) > 1:
            target.ensure_textures(ctx)
        return target^

    def enable_spectral(mut self, mut ctx: DeviceContext) raises:
        self.materials.spectral.enable(ctx)

    def view(self) -> GpuRtSceneView:
        """Borrow the selected owner fields through the common device ABI."""
        var spheres = Optional[GpuRtSphereView]()
        comptime if Self.kind.has_spheres():
            ref bvh = self._sphere_bvh.value()
            ref surfaces = self._sphere_surfaces.value()
            ref signed_radii = self._signed_radii.value()
            spheres = Optional(
                GpuRtSphereView(
                    _immut(bvh.tree.wide_nodes),
                    _immut(bvh.leaf_spheres),
                    bvh.tree.root_idx,
                    _immut(surfaces),
                    _immut(signed_radii),
                )
            )

        var triangles = Optional[GpuRtTriangleView]()
        comptime if Self.kind.has_triangles():
            ref blas = self._triangle_blas.value()
            ref surfaces = self._triangle_surfaces.value()
            triangles = Optional(
                GpuRtTriangleView(
                    _immut(blas.nodes),
                    _immut(blas.leaves),
                    UInt32(0),
                    _immut(surfaces),
                    _immut(self._triangle_charts.value()),
                )
            )

        var instances = Optional[GpuRtInstanceView]()
        comptime if Self.kind.has_instances():
            ref blases = self._instance_blases.value()
            ref tlas = self._tlas.value()
            ref surfaces = self._instance_surfaces.value()
            ref normal_offsets = self._instance_normal_offsets.value()
            ref normals = self._instance_normals.value()
            ref texcoord_offsets = self._instance_texcoord_offsets.value()
            ref texcoords = self._instance_texcoords.value()
            ref charts = self._instance_charts.value()
            ref chart_offsets = self._instance_chart_offsets.value()
            instances = Optional(
                GpuRtInstanceView(
                    _immut(tlas._tree.wide_nodes),
                    _immut(tlas._tree.leaf_block_indices),
                    _immut(tlas._inst_inv_transform),
                    _immut(tlas._inst_blas_indices),
                    _immut(blases.descs),
                    _immut(blases.nodes),
                    _immut(blases.leaves),
                    _immut(normal_offsets),
                    _immut(normals),
                    _immut(texcoord_offsets),
                    _immut(texcoords),
                    _immut(charts),
                    _immut(chart_offsets),
                    tlas._tree.root_idx,
                    Int32(tlas._inst_count),
                    Int32(blases.blas_count),
                    _immut(surfaces),
                )
            )

        return GpuRtSceneView(
            spheres^,
            triangles^,
            instances^,
            _immut(self.materials.emissives),
            _immut(self.materials.lambertians),
            _immut(self.materials.metals),
            _immut(self.materials.dielectrics),
            _immut(self.materials.coated_diffuses),
            _immut(self.materials.lambertian_texture_indices),
            _immut(self.materials.coated_diffuse_texture_indices),
            _immut(self.materials.texture_descs),
            _immut(self.materials.texture_pixels),
            _immut(self.materials.normal_maps),
            self.materials.normal_map_count,
            self.materials.opacity.view().unsafe_device_view(),
            self.materials.emission.view(),
            self.materials.spectra.view(),
            _immut(self.materials.mix_surfaces),
            _immut(self.materials.mix_amounts),
            _immut(self.materials.mix_texture_indices),
            _immut(self.materials.mix_uv_scales),
            _immut(self.materials.medium_absorption),
            _immut(self.materials.sphere_media),
            _immut(self.materials.triangle_media),
            _immut(self.materials.instance_media),
            self.materials.sphere_media_count,
            self.materials.triangle_media_count,
            self.materials.instance_media_count,
            _immut(self.lights.kinds),
            _immut(self.lights.fields),
            Int32(self.lights.count),
            self.lights.total_weight,
            self.lights.environment_weight,
            _immut(self.lights.environment_alias_probabilities),
            _immut(self.lights.environment_alias_indices),
            Int32(self.lights.environment_alias_count),
            self.environment_kind,
            self.environment_texture_index,
            self.environment_scale_x,
            self.environment_scale_y,
            self.environment_scale_z,
            self.environment_world_to_light.copy(),
            self.environment_light_to_world.copy(),
            self.materials.spectral.view(self.materials.spectra.view().curves),
            len(self.materials.texture_descs) > 1,
            GpuEnvironmentView(
                _immut(self.lights.environment_metadata),
                _immut(self.lights.environment_fields),
                self.lights.environment_components,
                self.lights.image_environment,
            ),
        )


def prepare_gpu_scene[
    kind: GpuRtSceneKind,
    sphere_format: GpuRtBvhFormat = GPU_RT_BVH_WIDE4,
    triangle_format: GpuRtBvhFormat = GPU_RT_BVH_CWBVH8,
    tlas_format: GpuRtBvhFormat = GPU_RT_BVH_TLAS4,
    blas_format: GpuRtBvhFormat = GPU_RT_BVH_CWBVH8,
    triangle_build_method: GpuBvhBuildMethod = .hploc,
    tlas_build_method: GpuBvhBuildMethod = .hploc,
    blas_build_method: GpuBvhBuildMethod = .hploc,
](
    mut ctx: DeviceContext,
    data: SceneData,
) raises -> GpuRtScene[
    kind, sphere_format, triangle_format, tlas_format, blas_format
]:
    """Build the typed owner selected by scene shape and ready BVH formats.

    Tighten mixed-axis transformed instance bounds using built BLAS root
    children before building the TLAS.
    """
    comptime assert sphere_format.layout == .wide
    comptime assert tlas_format.layout == .wide
    if not (
        (len(data.spheres()) > 0) == kind.has_spheres()
        and (len(data.triangle_vertices()) > 0) == kind.has_triangles()
        and (len(data.triangle_instances()) > 0) == kind.has_instances()
    ):
        raise Error("GPU RT scene kind does not match the scene geometry")

    var sphere_bvh = Optional[
        GpuSphereBvh[.world, sphere_format.node_width, sphere_format.leaf_width]
    ]()
    var sphere_surfaces = Optional[DeviceBuffer[.uint32]]()
    var signed_radii = Optional[DeviceBuffer[.float32]]()
    comptime if kind.has_spheres():
        var build_spheres = List[Sphere[.world]](capacity=len(data.spheres()))
        var host_signed_radii = List[Float32](capacity=len(data.spheres()))
        for sphere in data.spheres():
            build_spheres.append(sphere.for_acceleration())
            host_signed_radii.append(sphere.radius)
        sphere_bvh = Optional(
            build_gpu_sphere_bvh[
                .world, sphere_format.node_width, sphere_format.leaf_width
            ](ctx, build_spheres)
        )
        sphere_surfaces = Optional(
            upload_surface_ids(ctx, data.sphere_surfaces())
        )
        signed_radii = Optional(upload_list(ctx, host_signed_radii))

    var triangle_blas = Optional[
        GpuBlasSet[
            .triangle,
            triangle_format.layout,
            triangle_format.node_width,
            triangle_format.leaf_width,
        ]
    ]()
    var triangle_surfaces = Optional[DeviceBuffer[.uint32]]()
    var triangle_charts = Optional[DeviceBuffer[.float32]]()
    comptime if kind.has_triangles():
        triangle_blas = Optional(
            build_gpu_triangle_blas_set[
                triangle_format.node_width,
                triangle_format.leaf_width,
                triangle_build_method,
                triangle_format.layout,
                .world,
            ](ctx, data.triangle_vertices())
        )
        triangle_surfaces = Optional(
            upload_surface_ids(ctx, data.triangle_surfaces())
        )
        var charts = List[Float32]()
        if len(data.surfaces().image_textures):
            ref vertices = data.triangle_vertices()
            for vertex in range(0, len(vertices), 3):
                TriangleTextureChart[.world].triangle(
                    vertices[vertex], vertices[vertex + 1], vertices[vertex + 2]
                ).append(charts)
        triangle_charts = _upload_nonempty(ctx, charts)

    var instance_blases = Optional[
        GpuBlasSet[
            .triangle,
            blas_format.layout,
            blas_format.node_width,
            blas_format.leaf_width,
        ]
    ]()
    var tlas = Optional[
        GpuTlas[
            .triangle,
            tlas_format.node_width,
            blas_format.node_width,
            tlas_format.leaf_width,
            blas_format.leaf_width,
            blas_format.layout,
        ]
    ]()
    var instance_surfaces = Optional[DeviceBuffer[.uint32]]()
    var instance_normal_offsets = Optional[DeviceBuffer[.uint32]]()
    var instance_normals = Optional[DeviceBuffer[.float32]]()
    var instance_texcoord_offsets = Optional[DeviceBuffer[.uint32]]()
    var instance_texcoords = Optional[DeviceBuffer[.float32]]()
    var instance_charts = Optional[DeviceBuffer[.float32]]()
    var instance_chart_offsets = Optional[DeviceBuffer[.uint32]]()
    comptime if kind.has_instances():
        instance_blases = Optional(
            build_gpu_triangle_blas_set[
                blas_format.node_width,
                blas_format.leaf_width,
                blas_build_method,
                blas_format.layout,
            ](ctx, data.triangle_meshes())
        )
        comptime build_tlas = build_gpu_tlas[
            .triangle,
            tlas_format.node_width,
            blas_format.node_width,
            tlas_format.leaf_width,
            blas_format.leaf_width,
            tlas_build_method,
            blas_format.layout,
        ]
        var build_instances = refine_gpu_instance_bounds(
            ctx, instance_blases.value(), data.triangle_instances()
        )
        tlas = Optional(build_tlas(ctx, build_instances))
        instance_surfaces = Optional(
            upload_surface_ids(ctx, data.triangle_instance_surfaces())
        )
        var normal_offsets = List[UInt32](capacity=len(data.triangle_meshes()))
        var normals = List[Float32]()
        var texcoord_offsets = List[UInt32](
            capacity=len(data.triangle_meshes())
        )
        var texcoords = List[Float32]()
        var charts = List[Float32]()
        var chart_offsets = List[UInt32]()
        for mesh_idx in range(len(data.triangle_meshes())):
            ref mesh_normals = data.triangle_mesh_normals()[mesh_idx]
            if len(mesh_normals) == 0:
                normal_offsets.append(UInt32.max)
            else:
                normal_offsets.append(UInt32(len(normals)))
                normals.extend(Span(mesh_normals))
            ref mesh_texcoords = data.triangle_mesh_texcoords()[mesh_idx]
            if len(mesh_texcoords) == 0:
                texcoord_offsets.append(UInt32.max)
            else:
                texcoord_offsets.append(UInt32(len(texcoords)))
                texcoords.extend(Span(mesh_texcoords))
            chart_offsets.append(
                UInt32(len(charts) // TriangleTextureChart[.local].stride)
            )
            if len(data.surfaces().image_textures):
                ref vertices = data.triangle_meshes()[mesh_idx]
                for vertex in range(0, len(vertices), 3):
                    var chart = TriangleTextureChart[.local].triangle(
                        vertices[vertex],
                        vertices[vertex + 1],
                        vertices[vertex + 2],
                    )
                    if len(mesh_texcoords):
                        var uv = TileTensor(
                            mesh_texcoords,
                            row_major(
                                Coord(len(vertices) // 3, Idx[3], Idx[2])
                            ),
                        )
                        chart = TriangleTextureChart[.local].with_uv(
                            vertices[vertex],
                            vertices[vertex + 1],
                            vertices[vertex + 2],
                            uv[vertex // 3, :, :],
                        )
                    chart.append(charts)
        if len(normals) == 0:
            normals.append(0.0)
        if len(texcoords) == 0:
            texcoords.append(0.0)
        instance_normal_offsets = Optional(upload_list(ctx, normal_offsets))
        instance_normals = Optional(upload_list(ctx, normals))
        instance_texcoord_offsets = Optional(upload_list(ctx, texcoord_offsets))
        instance_texcoords = Optional(upload_list(ctx, texcoords))
        instance_charts = _upload_nonempty(ctx, charts)
        instance_chart_offsets = _upload_nonempty(ctx, chart_offsets)

    var materials = GpuRtMaterials(ctx, data)
    var lights = GpuRtLights(ctx, data)
    return GpuRtScene[
        kind, sphere_format, triangle_format, tlas_format, blas_format
    ](
        sphere_bvh^,
        sphere_surfaces^,
        signed_radii^,
        triangle_blas^,
        triangle_surfaces^,
        triangle_charts^,
        instance_blases^,
        tlas^,
        instance_surfaces^,
        instance_normal_offsets^,
        instance_normals^,
        instance_texcoord_offsets^,
        instance_texcoords^,
        instance_charts^,
        instance_chart_offsets^,
        materials^,
        lights^,
        data.environment().kind,
        data.environment().texture_index,
        data.environment().scale.x[0],
        data.environment().scale.y[0],
        data.environment().scale.z[0],
        data.environment().world_to_light.copy(),
        data.environment().light_to_world.copy(),
    )
