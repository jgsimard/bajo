"""Directional texture footprints for equal-area environment images."""

from bajo.core import Affine3f32, Vec3, cross, dot, normalize
from bajo.core.mappings import SquareUV, equal_area_sphere_to_square
from bajo.core.texture_filter import TextureFootprint
from bajo.rt.texture_footprint import TextureRayContext


def unfold_environment_uv[
    width: SIMDLength
](center: SquareUV[width], neighbor: SquareUV[width]) -> SquareUV[width]:
    """Choose the nearest copy across the square's spherical edge folds."""
    var u = neighbor.u - center.u
    var v = neighbor.v - center.v
    var distance = u * u + v * v
    comptime for copy in range(8):
        var x = neighbor.u
        var y = neighbor.v
        comptime if copy < 2:
            x = -x if copy == 0 else 2 - x
            y = 1 - y
        elif copy < 4:
            x = 1 - x
            y = -y if copy == 2 else 2 - y
        else:
            comptime if (copy - 4) & 1 == 0:
                x = x - 1
            else:
                x = x + 1
            comptime if (copy - 4) & 2 == 0:
                y = y - 1
            else:
                y = y + 1
        x -= center.u
        y -= center.v
        var candidate = x * x + y * y
        # Equidistant fold copies meet at seams. Preserve their order within
        # Float32 mapping error so host/device rounding cannot rotate an ellipse.
        var closer = candidate.lt(distance * (1 - 1e-5))
        u = closer.select(x, u)
        v = closer.select(y, v)
        distance = closer.select(candidate, distance)
    return SquareUV[width](u, v)


def environment_local_direction[
    width: SIMDLength
](
    transform: Affine3f32[.WORLD, .LOCAL],
    direction: Vec3[.float32, .WORLD, width],
) -> Vec3[.float32, .LOCAL, width]:
    return Vec3[.float32, .LOCAL, width](
        transform.m00 * direction.x
        + transform.m01 * direction.y
        + transform.m02 * direction.z,
        transform.m10 * direction.x
        + transform.m11 * direction.y
        + transform.m12 * direction.z,
        transform.m20 * direction.x
        + transform.m21 * direction.y
        + transform.m22 * direction.z,
    )


def environment_texture_coordinates[
    width: SIMDLength
](
    transform: Affine3f32[.WORLD, .LOCAL],
    direction: Vec3[.float32, .WORLD, width],
    context: TextureRayContext[width] = {},
) -> Tuple[SquareUV[width], TextureFootprint[width]]:
    var uv = equal_area_sphere_to_square(
        environment_local_direction(transform, direction)
    )
    var dx = context.rays.direction_dx
    var dy = context.rays.direction_dy
    var valid = context.rays.valid
    if context.camera:
        ref camera = context.camera.value()[]
        var unit = normalize(direction)
        var forward = camera.forward.broadcast[width]()
        var axis = cross(forward, unit)
        var cosine = dot(forward, unit)
        var right = camera.right.broadcast[width]()
        var up = camera.up.broadcast[width]()
        var denominator = max(cosine + 1, 1e-6)
        var x = (
            right
            + cross(axis, right)
            + cross(axis, cross(axis, right)) / denominator
        )
        var y = (
            up + cross(axis, up) + cross(axis, cross(axis, up)) / denominator
        )
        x = Vec3.select(cosine.lt(-0.9999), -right, x)
        y = Vec3.select(cosine.lt(-0.9999), up, y)
        dx = Vec3.select(valid, dx, x * context.angular_step)
        dy = Vec3.select(valid, dy, y * context.angular_step)
        valid |= SIMD[.bool, width](fill=True)
    var x = equal_area_sphere_to_square(
        environment_local_direction(transform, direction + dx)
    )
    var y = equal_area_sphere_to_square(
        environment_local_direction(transform, direction + dy)
    )
    var delta_x = unfold_environment_uv(uv, x)
    var delta_y = unfold_environment_uv(uv, y)
    return uv, TextureFootprint[width](
        valid.select(delta_x.u, 0),
        valid.select(delta_x.v, 0),
        valid.select(delta_y.u, 0),
        valid.select(delta_y.v, 0),
    )
