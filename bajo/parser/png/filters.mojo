"""SIMD reconstruction of noninterlaced, eight-bit RGB PNG scanlines.

Filter definitions: https://www.w3.org/TR/png-3/#9Filters
Rows include their leading filter byte and one accessible padding byte after
the last row. Four-byte pixel loads preserve the overlapping fourth byte.
"""

from std.math import abs, iota
from std.memory import bitcast
from std.sys import simd_width_of
from std.sys.intrinsics import gather, scatter


def _undo_sub(row: MutSpan[UInt8, _]):
    comptime zero = SIMD[.uint8, 16](0)
    var carry = zero
    var end = len(row) // 16 * 16
    for x in range(0, end, 16):
        var ptr = row.unsafe_ptr().unsafe_offset(x)
        var values = ptr.unsafe_load[width=16]()
        # Three interleaved inclusive scans, one per RGB channel.
        values += values.shuffle[
            16, 16, 16, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12
        ](zero)
        values += values.shuffle[
            16, 16, 16, 16, 16, 16, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9
        ](zero)
        values += values.shuffle[
            16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 0, 1, 2, 3
        ](zero)
        values += carry.shuffle[
            13, 14, 15, 13, 14, 15, 13, 14, 15, 13, 14, 15, 13, 14, 15, 13
        ]()
        ptr.unsafe_store[width=16](values)
        carry = values
    for x in range(max(3, end), len(row)):
        row[x] += row[x - 3]


def _undo_up(raw: MutSpan[UInt8, _], first: Int, row_bytes: Int):
    var row = raw[first : first + row_bytes]
    var above = raw.unsafe_ptr().unsafe_offset(first - row_bytes - 1)
    comptime lanes = simd_width_of[UInt8]()
    var end = len(row) // lanes * lanes
    for x in range(0, end, lanes):
        var ptr = row.unsafe_ptr().unsafe_offset(x)
        ptr.unsafe_store[width=lanes](
            ptr.unsafe_load[width=lanes]()
            + above.unsafe_offset(x).unsafe_load[width=lanes]()
        )
    for x in range(end, len(row)):
        row[x] += above.unsafe_offset(x)[]


def _undo_predictive[
    paeth: Bool, first_row: Bool
](raw: MutSpan[UInt8, _], first: Int, row_bytes: Int):
    var row = raw[first : first + row_bytes]
    var left = SIMD[.int16, 4](0)
    var upper_left = SIMD[.int16, 4](0)
    for x in range(0, len(row), 3):
        var ptr = row.unsafe_ptr().unsafe_offset(x)
        var filtered = ptr.unsafe_load[width=4]()
        var up = SIMD[.int16, 4](0)
        comptime if not first_row:
            up = (
                raw.unsafe_ptr()
                .unsafe_offset(first - row_bytes - 1 + x)
                .unsafe_load[width=4]()
                .cast[.int16]()
            )
        var predictor: SIMD[.int16, 4]
        comptime if paeth:
            var a = abs(up - upper_left)
            var b = abs(left - upper_left)
            var c = abs(left + up - 2 * upper_left)
            predictor = (a.le(b) & a.le(c)).select(
                left, b.le(c).select(up, upper_left)
            )
        else:
            predictor = (left + up) >> 1
        var value = filtered + predictor.cast[.uint8]()
        # Lane three overlaps the next pixel (or row's filter byte).
        ptr.unsafe_store[width=4](value.shuffle[0, 1, 2, 7](filtered))
        left = value.cast[.int16]()
        upper_left = up


@inline(.always)
def _predictive_diagonal[
    paeth: Bool, steady: Bool
](
    raw: MutSpan[UInt8, _],
    first_row: Int,
    width: Int,
    diagonal: Int,
    mut left: SIMD[.int16, 16],
    mut upper_left: SIMD[.int16, 16],
):
    var stride = width * 3 + 1
    var base_offset = first_row * stride + 1 + diagonal * 3
    var packed = SIMD[.uint32, 4](0)
    var addresses = SIMD[.int, 4](0)
    var active = SIMD[.bool, 4](fill=False)
    comptime if steady:
        # Four ordinary accesses are faster in the interior on the measured CPU.
        comptime for row in range(4):
            packed[row] = (
                raw.unsafe_ptr()
                .unsafe_offset(base_offset + row * (stride - 3))
                .unsafe_bitcast[UInt32]()
                .unsafe_load[alignment=1]()
            )
    else:
        var rows = iota[.int, 4]()
        var x = SIMD[.int, 4](diagonal) - rows
        active = x.ge(0) & x.lt(width)
        # RGB words are unaligned: use byte addresses rather than word offsets.
        var base = Int(raw.unsafe_ptr()) + base_offset
        addresses = SIMD[.int, 4](base) + rows * (stride - 3)
        packed = gather[alignment=1](addresses, active, SIMD[.uint32, 4](0))
    var above = UInt32(0)
    if steady or diagonal < width:
        above = (
            raw.unsafe_ptr()
            .unsafe_offset(base_offset - stride)
            .unsafe_bitcast[UInt32]()
            .unsafe_load[alignment=1]()
        )
    var top = bitcast[.uint8, 16](SIMD[.uint32, 4](above, 0, 0, 0)).cast[
        .int16
    ]()
    # A diagonal makes both left and up available from the previous step.
    # The four RGB pixels occupy independent four-lane groups (RGB + padding).
    var up = left.shuffle[16, 17, 18, 19, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11](
        top
    )
    var predictor: SIMD[.int16, 16]
    comptime if paeth:
        var a = abs(up - upper_left)
        var b = abs(left - upper_left)
        var c = abs(left + up - 2 * upper_left)
        predictor = (a.le(b) & a.le(c)).select(
            left, b.le(c).select(up, upper_left)
        )
        upper_left = up
    else:
        predictor = (left + up) >> 1
    var value = bitcast[.uint8, 16](packed) + predictor.cast[.uint8]()
    left = value.cast[.int16]()
    var output = (bitcast[.uint32, 4](value) & UInt32(0xFFFFFF)) | (
        packed & UInt32(0xFF000000)
    )
    comptime if steady:
        comptime for row in range(4):
            raw.unsafe_ptr().unsafe_offset(
                base_offset + row * (stride - 3)
            ).unsafe_bitcast[UInt32]().unsafe_store[alignment=1](output[row])
    else:
        scatter[alignment=1](output, addresses, active)
    _ = len(raw)


def _undo_predictive_four[
    paeth: Bool
](raw: MutSpan[UInt8, _], first_row: Int, width: Int):
    var left = SIMD[.int16, 16](0)
    var upper_left = SIMD[.int16, 16](0)
    for diagonal in range(3):
        _predictive_diagonal[paeth, False](
            raw, first_row, width, diagonal, left, upper_left
        )
    for diagonal in range(3, width):
        _predictive_diagonal[paeth, True](
            raw, first_row, width, diagonal, left, upper_left
        )
    for diagonal in range(width, width + 3):
        _predictive_diagonal[paeth, False](
            raw, first_row, width, diagonal, left, upper_left
        )


def _unfilter_row[
    first_row: Bool
](raw: MutSpan[UInt8, _], first: Int, row_bytes: Int, filter: UInt8) raises:
    match filter:
        case 0:
            pass
        case 1:
            _undo_sub(raw[first : first + row_bytes])
        case 2:
            comptime if not first_row:
                _undo_up(raw, first, row_bytes)
        case 3:
            _undo_predictive[False, first_row](raw, first, row_bytes)
        case 4:
            comptime if first_row:
                _undo_sub(raw[first : first + row_bytes])
            else:
                _undo_predictive[True, False](raw, first, row_bytes)
        case _:
            raise Error("invalid PNG filter type")


def _unfilter_rgb(mut raw: List[UInt8], width: Int, height: Int) raises:
    var row_bytes = 3 * width
    var stride = row_bytes + 1
    var data = MutSpan(raw)
    var y = 0
    while y < height:
        var offset = y * stride
        var filter = data[offset]
        if (
            width >= 4
            and y > 0
            and y + 4 <= height
            and (filter == 3 or filter == 4)
        ):
            if (
                data[offset + stride] == filter
                and data[offset + 2 * stride] == filter
                and data[offset + 3 * stride] == filter
            ):
                if filter == 3:
                    _undo_predictive_four[False](data, y, width)
                else:
                    _undo_predictive_four[True](data, y, width)
                y += 4
                continue
        # One tracked buffer covers both disjoint rows and SIMD padding.
        if y == 0:
            _unfilter_row[True](data, offset + 1, row_bytes, filter)
        else:
            _unfilter_row[False](data, offset + 1, row_bytes, filter)
        y += 1
