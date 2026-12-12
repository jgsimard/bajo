"""Shared camera-ray launch ABI for GPU BVH front ends."""

from std.math import ceildiv
from max.gpu.host import DeviceBuffer

from bajo.core.camera import Camera
from bajo.bvh.types import Hit
from bajo.core import Rayf32


def validate_camera_launch(
    d_camera_params: DeviceBuffer[.float32],
    d_hits: DeviceBuffer[.float32],
    ray_count: Int,
    width: Int,
    height: Int,
) raises:
    if (
        ray_count <= 0
        or ray_count > Int(Int32.max)
        or width <= 0
        or width > Int(Int32.max)
        or height <= 0
        or height > Int(Int32.max)
    ):
        raise Error("camera launch dimensions must fit positive Int32 values")
    if (
        ceildiv(ray_count, width * height)
        > len(d_camera_params) // Camera.STRIDE
    ):
        raise Error("camera parameter buffer is too short")
    if ray_count > len(d_hits) // Hit.STRIDE:
        raise Error("hit output buffer is too short")


def _camera_ray[
    single_view: Bool = False
](
    camera_params: ImmPointer[Float32, _],
    ray_count: Int,
    ray_idx: Int,
    width: Int,
    height: Int,
    inv_height: Float32,
) -> Rayf32[.world]:
    comptime if single_view:
        return _camera_ray_single_view(
            camera_params, Int32(ray_idx), Int32(width), inv_height
        )
    else:
        var pixels_per_view = width * height
        var view_idx = ray_idx / pixels_per_view
        var local_idx = ray_idx - view_idx * pixels_per_view
        var camera_span = Span(
            unsafe_ptr=camera_params,
            length=ceildiv(ray_count, pixels_per_view) * Camera.STRIDE,
        )
        var camera = Camera(camera_span, view_idx * Camera.STRIDE)
        return camera.make_ray_raster(
            local_idx % width,
            local_idx / width,
            width,
            inv_height,
        )


def _camera_ray_single_view(
    camera_params: ImmPointer[Float32, _],
    ray_idx: Int32,
    width: Int32,
    inv_height: Float32,
) -> Rayf32[.world]:
    """Generate one raster ray without the generic multi-view index math."""
    var camera = Camera(ImmSpan(unsafe_ptr=camera_params, length=Camera.STRIDE))
    return camera.make_ray_raster(
        Int(ray_idx % width), Int(ray_idx // width), Int(width), inv_height
    )
