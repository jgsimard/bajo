"""Closed tetrahedron geometry for winding and cache tests."""

from bajo.core import Point3f32, Vec3f32


def append_tetra(
    mut points: List[Point3f32[.WORLD]],
    mut indices: List[UInt32],
    origin: Point3f32[.WORLD],
    scale: Float32,
    reverse: Bool = False,
    bad_orientation: Bool = False,
    duplicate_face: Bool = False,
):
    var base = UInt32(len(points))
    points.extend(
        [
            origin,
            origin + Vec3f32[.WORLD](scale, 0.0, 0.0),
            origin + Vec3f32[.WORLD](0.0, scale, 0.0),
            origin + Vec3f32[.WORLD](0.0, 0.0, scale),
        ]
    )
    var faces: List[UInt32] = [0, 2, 1, 0, 1, 3, 0, 3, 2, 1, 2, 3]
    for face in range(4):
        var b = faces[face * 3 + 1]
        var c = faces[face * 3 + 2]
        if reverse or (bad_orientation and face == 0):
            var tmp = b
            b = c
            c = tmp
        indices.extend([base + faces[face * 3], base + b, base + c])
    if duplicate_face:
        indices.extend([base, base + 2, base + 1])
