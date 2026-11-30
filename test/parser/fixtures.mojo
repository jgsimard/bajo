"""Little-endian words for synthetic PLY and EXR fixture bytes."""

from std.memory import bitcast


def append_u32_le(mut bytes: List[UInt8], value: UInt32):
    bytes.append(UInt8(value & UInt32(0xFF)))
    bytes.append(UInt8((value >> UInt32(8)) & UInt32(0xFF)))
    bytes.append(UInt8((value >> UInt32(16)) & UInt32(0xFF)))
    bytes.append(UInt8(value >> UInt32(24)))


def append_f32_le(mut bytes: List[UInt8], value: Float32):
    append_u32_le(bytes, bitcast[.uint32](value))
