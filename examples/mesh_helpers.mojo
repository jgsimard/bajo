from std.math import max
from bajo.core import AABB, Affine3f32, Quat, Vec3f32


def normalized_instance_scale(
    bounds: AABB[.local],
    target_extent: Float32,
    variation: Float32,
) -> Vec3f32[.local]:
    var extent = bounds.extent()
    var local_extent = max(max(extent.x, extent.y), extent.z)
    if local_extent < Float32(1.0e-6):
        local_extent = Float32(1.0)

    return Vec3f32[.local](target_extent / local_extent * variation)


def bottom_centered_transform(
    bounds: AABB[.local],
    rotation: Quat,
    scale: Vec3f32[.local],
    bottom_center: Vec3f32[.world],
) -> Affine3f32[.local, .world]:
    var transform = Affine3f32[.local, .world].from_rotation_scale(
        rotation, scale
    )
    var c = bounds.centroid()
    var local_anchor = Vec3f32[.local](c.x, bounds._min.y, c.z)
    var anchor_delta = transform.vector(local_anchor)
    transform.tx = bottom_center.x - anchor_delta.x
    transform.ty = bottom_center.y - anchor_delta.y
    transform.tz = bottom_center.z - anchor_delta.z
    return transform^
