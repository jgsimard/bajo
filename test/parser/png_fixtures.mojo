"""Synthetic PNG chunks, metadata, and compressed scanlines."""

from std.ffi import OwnedDLHandle
from std.testing import assert_equal


def _append_u32(mut bytes: List[UInt8], value: UInt32):
    for shift in range(24, -1, -8):
        bytes.append(UInt8((value >> UInt32(shift)) & 255))


def _chunk(mut bytes: List[UInt8], tag: String, payload: List[UInt8]) raises:
    _append_u32(bytes, UInt32(len(payload)))
    var begin = len(bytes)
    for byte in StringSpan(tag).as_bytes():
        bytes.append(byte)
    for byte in payload:
        bytes.append(byte)
    var lib = OwnedDLHandle("libz.so.1")
    var crc = lib.call["crc32", UInt](
        UInt(0),
        bytes.unsafe_ptr().unsafe_offset(begin),
        UInt32(4 + len(payload)),
    )
    _append_u32(bytes, UInt32(crc))


def _encode(
    raw: List[UInt8],
    width: Int,
    height: Int,
    color: UInt8 = 2,
    depth: UInt8 = 8,
    interlace: UInt8 = 0,
    split: Bool = False,
    metadata: String = "",
) raises -> List[UInt8]:
    var bytes: List[UInt8] = [137, 80, 78, 71, 13, 10, 26, 10]
    var header = List[UInt8]()
    _append_u32(header, UInt32(width))
    _append_u32(header, UInt32(height))
    header.extend([depth, color, UInt8(0), UInt8(0), interlace])
    _chunk(bytes, "IHDR", header)
    if color == 3:
        _chunk(bytes, "PLTE", [UInt8(255), 0, 0, 0, 255, 0])
    if metadata == "gAMA":
        var gamma = List[UInt8]()
        _append_u32(gamma, UInt32(100000))
        _chunk(bytes, "gAMA", gamma)
    elif metadata == "tRNS":
        _chunk(bytes, "tRNS", [UInt8(0), 1, 0, 2, 0, 3])
    elif metadata == "sRGB":
        _chunk(bytes, "sRGB", [UInt8(0)])
    var compressed = List[UInt8](length=len(raw) * 2 + 128, fill=0)
    var size = List[UInt](length=1, fill=UInt(len(compressed)))
    var lib = OwnedDLHandle("libz.so.1")
    assert_equal(
        lib.call["compress2", Int32](
            compressed.unsafe_ptr(),
            size.unsafe_ptr(),
            raw.unsafe_ptr(),
            UInt(len(raw)),
            Int32(6),
        ),
        Int32(0),
    )
    compressed.resize(unsafe_uninit_length=Int(size[0]))
    if split:
        _chunk(bytes, "IDAT", [])
        var first = List[UInt8]()
        var second = List[UInt8]()
        for i in range(len(compressed)):
            if i < len(compressed) // 2:
                first.append(compressed[i])
            else:
                second.append(compressed[i])
        _chunk(bytes, "IDAT", first)
        _chunk(bytes, "IDAT", [])
        _chunk(bytes, "IDAT", second)
    else:
        _chunk(bytes, "IDAT", compressed)
    _chunk(bytes, "IEND", [])
    return bytes^
