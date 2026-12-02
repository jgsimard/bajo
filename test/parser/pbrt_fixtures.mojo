"""Synthetic binary PLY triangles and attributes for scene tests."""

from test.parser.fixtures import (
    append_u32_le as _append_ply_u32,
    append_f32_le as _append_ply_f32,
)


def _append_ply_text(mut bytes: List[UInt8], text: String):
    for value in StringSpan(text).as_bytes():
        bytes.append(value)


def _append_ply_vertex(
    mut bytes: List[UInt8], x: Float32, y: Float32, u: Float32, v: Float32
):
    _append_ply_f32(bytes, x)
    _append_ply_f32(bytes, y)
    _append_ply_f32(bytes, 0.0)
    _append_ply_f32(bytes, 0.0)
    _append_ply_f32(bytes, 0.0)
    _append_ply_f32(bytes, 1.0)
    _append_ply_f32(bytes, u)
    _append_ply_f32(bytes, v)


def _triangle_ply() -> List[UInt8]:
    var bytes = List[UInt8]()
    _append_ply_text(
        bytes,
        (
            "ply\nformat binary_little_endian 1.0\n"
            "element vertex 3\n"
            "property float x\nproperty float y\nproperty float z\n"
            "property float nx\nproperty float ny\nproperty float nz\n"
            "property float u\nproperty float v\n"
            "element face 1\n"
            "property list uchar int vertex_indices\nend_header\n"
        ),
    )
    _append_ply_vertex(bytes, 0.0, 0.0, 0.0, 0.0)
    _append_ply_vertex(bytes, 1.0, 0.0, 1.0, 0.0)
    _append_ply_vertex(bytes, 0.0, 1.0, 0.0, 1.0)
    bytes.append(UInt8(3))
    _append_ply_u32(bytes, UInt32(0))
    _append_ply_u32(bytes, UInt32(1))
    _append_ply_u32(bytes, UInt32(2))
    return bytes^
