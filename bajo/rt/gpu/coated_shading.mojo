"""Fixed deferred coated-BSDF stage shared by every GPU scene shape."""

from .launch import enqueue_rt_function


from std.math import ceildiv
from max.gpu import block_dim, global_idx, grid_dim
from max.gpu.host import DeviceContext
from bajo.bvh.constants import PrimitiveKind
from bajo.core import Point3f32, Rayf32, Vec3f32
from bajo.rt.material_types import Integrator, SurfaceId
from bajo.rt.gpu.sampling import GpuRtSamplingConfig
from bajo.rt.wavefront_contract import (
    WAVE_COUNTER,
    load_device_wave_shade,
)
from bajo.rt.gpu.common_kernels import (
    GPU_RT_MAX_BLOCKS,
    gpu_rt_bounce_block_limit,
)
from bajo.rt.gpu.materials import GpuRtMaterials
from bajo.rt.gpu.material_order import (
    enqueue_gpu_rt_material_order,
    gpu_rt_material_order_enabled,
)
from bajo.rt.gpu.material_layout import GpuCoatedDiffuseLayout
from bajo.rt.gpu.lighting import _sample_direct_light_candidate
from bajo.rt.gpu.path_shading import (
    _append_direct_light_shadow,
    _shade_diffuse_inline,
    GPU_RT_SHADE_BLOCK_SIZE,
)
from bajo.rt.gpu.queue_order import (
    GpuRtQueueOrderScratch,
    gpu_rt_queue_order_enabled,
)
from bajo.rt.gpu.queue_layout import gpu_rt_shade_tile
from bajo.rt.gpu.views import GpuRtSceneView, GpuRtTraceQueueView
from bajo.rt.gpu.wavefront_contract import (
    GPU_SHADE_U,
    GPU_SHADE_V,
    GPU_SHADE_TX,
    GPU_SHADE_TY,
    GPU_SHADE_TZ,
    load_gpu_rt_path,
)


def gpu_rt_coated_shade_kernel[
    integrator: Integrator,
    ordered: Bool = False,
    lighting: Bool = True,
    continuation: Bool = True,
](
    scene: GpuRtSceneView,
    queues: GpuRtTraceQueueView,
    sampling_arg: GpuRtSamplingConfig,
    bounce: UInt32,
):
    _gpu_rt_coated_shade_shared_kernel[
        integrator, ordered, lighting, continuation
    ](scene, queues, sampling_arg, bounce, UInt32(integrator == .mis))


@inline(.always)
def _gpu_rt_coated_shade_shared_kernel[
    integrator: Integrator,
    ordered: Bool = False,
    lighting: Bool = True,
    continuation: Bool = True,
](
    scene: GpuRtSceneView,
    queues: GpuRtTraceQueueView,
    sampling_arg: GpuRtSamplingConfig,
    bounce: UInt32,
    use_mis_flag: UInt32,
):
    var sampling = sampling_arg.load()
    var capacity = Int(queues.capacity)
    var counters = queues.counters
    var fields = queues.shade_fields.unsafe_mut_cast[False]()
    var shade_tile = gpu_rt_shade_tile(fields, capacity)
    var work_count = Int(counters[unsafe_offset=WAVE_COUNTER.SHADE])
    var slot = global_idx.x
    var stride = Int(grid_dim.x * block_dim.x)
    while slot < work_count:
        var idx = slot
        comptime if ordered:
            idx = Int(
                GpuRtQueueOrderScratch.from_queues(queues).indices[
                    unsafe_offset=slot
                ]
            )
        var surface_value = queues.shade_surfaces[unsafe_offset=idx]
        if SurfaceId.kind_from_raw(surface_value) == .coated_diffuse:
            var work = load_device_wave_shade(
                queues.shade_path_refs.unsafe_mut_cast[False](),
                queues.shade_surfaces.unsafe_mut_cast[False](),
                fields,
                capacity,
                idx,
            )
            var path = load_gpu_rt_path[integrator](
                queues.src_path_ids,
                queues.src_path_fields,
                capacity,
                Int(work.path_idx),
            )
            path.tx = shade_tile[(GPU_SHADE_TX, idx)]
            path.ty = shade_tile[(GPU_SHADE_TY, idx)]
            path.tz = shade_tile[(GPU_SHADE_TZ, idx)]
            var normal = Vec3f32[.world](work.nx, work.ny, work.nz)
            var ray = Rayf32[.world](
                Point3f32[.world](path.ox, path.oy, path.oz),
                Vec3f32[.world](path.dx, path.dy, path.dz),
                path.t_min,
                path.t_max,
            )
            var uv_u = shade_tile[(GPU_SHADE_U, idx)]
            var uv_v = shade_tile[(GPU_SHADE_V, idx)]
            comptime if lighting and Integrator.uses_direct_lighting[
                integrator
            ]:
                var direct = _sample_direct_light_candidate[
                    integrator, PrimitiveKind.unknown, True
                ](
                    path,
                    ray,
                    work.t,
                    normal,
                    uv_u,
                    uv_v,
                    surface_value,
                    scene,
                    sampling,
                    bounce,
                    use_mis=use_mis_flag != 0,
                )
                _append_direct_light_shadow(
                    direct, path, ray.at(work.t), scene, queues
                )
            comptime if continuation:
                _shade_diffuse_inline[.coated_diffuse, integrator](
                    path,
                    ray.d,
                    normal,
                    uv_u,
                    uv_v,
                    work.t,
                    surface_value,
                    scene.coated_diffuses,
                    scene.coated_diffuse_texture_indices,
                    scene.texture_descs,
                    scene.texture_pixels,
                    queues.dst_path_ids,
                    queues.dst_path_fields,
                    counters,
                    capacity,
                    sampling,
                    bounce,
                )
        slot += stride


def enqueue_coated_shading[
    integrator: Integrator
](
    ctx: DeviceContext,
    materials: GpuRtMaterials,
    scene: GpuRtSceneView,
    queues: GpuRtTraceQueueView,
    sampling: GpuRtSamplingConfig,
    bounce: UInt32,
) raises:
    if not materials.stages.coated_diffuse:
        return
    var blocks = min(
        ceildiv(Int(queues.capacity), GPU_RT_SHADE_BLOCK_SIZE),
        GPU_RT_MAX_BLOCKS,
    )
    blocks = min(
        blocks, gpu_rt_bounce_block_limit(bounce, GPU_RT_SHADE_BLOCK_SIZE)
    )

    # Share NEE/MIS material sampling and queue layout; the direct-light
    # sampler selects their estimator weights with its existing runtime flag.
    comptime transport = Integrator.mis if Integrator.uses_direct_lighting[
        integrator
    ] else integrator

    def enqueue_shade[ordered: Bool]() raises {imm}:
        comptime if Integrator.uses_direct_lighting[integrator]:
            if gpu_rt_queue_order_enabled(Int(queues.capacity), bounce):
                enqueue_rt_function[
                    _gpu_rt_coated_shade_shared_kernel[
                        transport, ordered, True, False
                    ]
                ](
                    ctx,
                    scene,
                    queues,
                    sampling,
                    bounce,
                    UInt32(integrator == .mis),
                    grid_dim=blocks,
                    block_dim=GPU_RT_SHADE_BLOCK_SIZE,
                )
                enqueue_rt_function[
                    _gpu_rt_coated_shade_shared_kernel[
                        transport, ordered, False, True
                    ]
                ](
                    ctx,
                    scene,
                    queues,
                    sampling,
                    bounce,
                    UInt32(integrator == .mis),
                    grid_dim=blocks,
                    block_dim=GPU_RT_SHADE_BLOCK_SIZE,
                )
                return
        enqueue_rt_function[
            _gpu_rt_coated_shade_shared_kernel[transport, ordered]
        ](
            ctx,
            scene,
            queues,
            sampling,
            bounce,
            UInt32(integrator == .mis),
            grid_dim=blocks,
            block_dim=GPU_RT_SHADE_BLOCK_SIZE,
        )

    var coated_count = (
        len(materials.coated_diffuses) // GpuCoatedDiffuseLayout.STRIDE
    )
    if gpu_rt_material_order_enabled(
        Int(queues.capacity), bounce, coated_count
    ):
        enqueue_gpu_rt_material_order(ctx, queues, coated_count)
        enqueue_shade[True]()
    else:
        enqueue_shade[False]()
