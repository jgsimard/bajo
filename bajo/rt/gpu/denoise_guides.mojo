"""Deterministic GPU surface guides with no radiance transport or readback."""

from bajo.rt.texture_path_state import TexturePathView
from bajo.rt.filter import FilterView
from .launch import enqueue_rt_function


from layout import TileTensor, Coord, Idx, row_major
from max.gpu import global_idx
from max.gpu.host import DeviceContext, DeviceBuffer
from std.math import ceildiv
from bajo.core.camera import Camera
from bajo.core.color import Color
from bajo.rt.denoise_guides import (
    denoise_guide_ray,
    denoise_guide_context,
    store_denoise_guide,
    denoise_component,
)
from bajo.rt.gpu.config import GpuRtSceneKind, _GpuRtKernelFormats
from bajo.rt.gpu.views import GpuRtSceneView
from bajo.rt.gpu.surface_query import gpu_trace_surface
from bajo.rt.gpu.textures import (
    _sample_gpu_lambertian,
    _sample_gpu_coated_albedo,
    _sample_gpu_metal,
)
from bajo.rt.render_types import SamplingConfig
from bajo.postprocess.gpu import GpuDenoiseGuides
from bajo.postprocess.types import GuideLayout
from bajo.postprocess.samples import DenoiseComponent
from bajo.rt.gpu.emission import gpu_emitter
from bajo.rt.texture_footprint import TextureRayContext


def _guide_kernel[
    kind: GpuRtSceneKind, Formats: _GpuRtKernelFormats
](
    scene: GpuRtSceneView,
    camera_data: ImmPointer[Float32, ImmUnsafeUntrackedOrigin],
    fields: MutPointer[Float32, MutUnsafeUntrackedOrigin],
    surfaces: MutPointer[UInt32, MutUnsafeUntrackedOrigin],
    width: Int32,
    height: Int32,
    sequence_length: UInt32,
):
    var i = global_idx.x
    if i >= Int(width) * Int(height):
        return
    var records = TileTensor(
        ptr=fields,
        layout=row_major(
            Coord(Int(width) * Int(height), Idx[GuideLayout.STRIDE])
        ),
    )
    var camera = Camera(ImmSpan(unsafe_ptr=camera_data, length=Camera.STRIDE))
    var ray = denoise_guide_ray(camera, i, Int(width), Int(height))
    var context = TextureRayContext[1, _]()
    if scene.has_textures:
        context = denoise_guide_context(
            camera, ray, i, Int(width), Int(height), sequence_length
        )
    var sampling = SamplingConfig(
        0,
        .independent,
        1,
        0,
        1,
        UInt32(width),
        image_height=UInt32(height),
        filter=FilterView(),
        textures=TexturePathView(),
    )
    var hit, primitive = gpu_trace_surface[.normals, kind, Formats](
        scene, ray, sampling, UInt32(i), 0, 1, 0.5, guide_context=context
    )
    surfaces.unsafe_offset(i)[] = GuideLayout.MISS
    # Initialize misses too: guide buffers are reused and publicly inspectable.
    for field in range(GuideLayout.STRIDE):
        records[i, field] = 0
    if not hit.hit[0]:
        return
    var surface = hit.surface.value[0]
    var texture_descs = scene.texture_descs
    var texture_pixels = scene.texture_pixels
    var albedo = Color(1)
    if hit.surface.kind() == .lambertian:
        albedo = _sample_gpu_lambertian(
            surface,
            hit.uv_u[0],
            hit.uv_v[0],
            scene.lambertians,
            scene.lambertian_texture_indices,
            texture_descs,
            texture_pixels,
            hit.footprint,
        )
    elif hit.surface.kind() == .coated_diffuse:
        albedo = _sample_gpu_coated_albedo(
            surface,
            hit.uv_u[0],
            hit.uv_v[0],
            scene.coated_diffuses,
            scene.coated_diffuse_texture_indices,
            texture_descs,
            texture_pixels,
            hit.footprint,
        )
    elif hit.surface.kind() == .metal:
        albedo = _sample_gpu_metal(
            surface,
            hit.uv_u[0],
            hit.uv_v[0],
            scene.metals,
            texture_descs,
            texture_pixels,
            hit.footprint,
        )
    surfaces.unsafe_offset(i)[] = surface
    var emitter = gpu_emitter(scene, primitive, surface)
    records[i, GuideLayout.DIFFUSE] = Float32(
        UInt32(
            denoise_component(
                hit.surface.kind(), emitter.radiance.max_component() > 0
            )
            == DenoiseComponent.diffuse
        )
    )
    store_denoise_guide(
        records,
        i,
        ray.at(hit.t),
        hit.normal,
        albedo,
        camera,
        Int(height),
        hit.geometric_normal,
    )


def enqueue_gpu_denoise_guides[
    kind: GpuRtSceneKind, Formats: _GpuRtKernelFormats
](
    ctx: DeviceContext,
    scene: GpuRtSceneView,
    camera: DeviceBuffer[.float32],
    mut guides: GpuDenoiseGuides,
    sequence_length: UInt32 = 1,
) raises:
    enqueue_rt_function[_guide_kernel[kind, Formats]](
        ctx,
        scene,
        camera,
        guides.fields,
        guides.surfaces,
        Int32(guides.width),
        Int32(guides.height),
        sequence_length,
        grid_dim=ceildiv(guides.width * guides.height, 128),
        block_dim=128,
    )
