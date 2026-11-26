"""Host-side geometry selection shared by automatic GPU entry points."""

from bajo.rt.scene_data import SceneData
from bajo.rt.gpu.config import GpuRtSceneKind


comptime GPU_RT_SCENE_KINDS = (
    GpuRtSceneKind.SPHERES,
    GpuRtSceneKind.TRIANGLES,
    GpuRtSceneKind.SPHERES_TRIANGLES,
    GpuRtSceneKind.INSTANCES,
    GpuRtSceneKind.SPHERES_INSTANCES,
    GpuRtSceneKind.TRIANGLES_INSTANCES,
    GpuRtSceneKind.ALL,
)


def gpu_rt_scene_kind(data: SceneData) raises -> GpuRtSceneKind:
    return GpuRtSceneKind(
        Int(len(data.spheres()) > 0)
        | (Int(len(data.triangle_vertices()) > 0) << 1)
        | (Int(len(data.triangle_instances()) > 0) << 2)
    )
