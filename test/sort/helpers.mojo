"""Sort fixtures, stable byte-pass reference, and payload assertions."""

from std.testing import assert_equal, assert_true
from max.gpu.host import DeviceBuffer


def _byte_pass_keys[pairs: Bool](size: Int) -> List[UInt32]:
    var keys = List[UInt32](capacity=size)
    for i in range(size):
        var key = (i * 17) ^ (i << 13)
        comptime if not pairs:
            key ^= i >> 5
        keys.append(UInt32(key))
    return keys^


def _stable_byte_order(keys: List[UInt32]) -> List[Int]:
    var offsets = List[Int](length=256, fill=0)
    for key in keys:
        offsets[Int(key & 255)] += 1
    var total = 0
    for digit in range(256):
        var count = offsets[digit]
        offsets[digit] = total
        total += count
    var order = List[Int](length=len(keys), fill=0)
    for i, key in enumerate(keys):
        var digit = Int(key & 255)
        order[offsets[digit]] = i
        offsets[digit] += 1
    return order^


def _full_width_key(index: UInt32) -> UInt64:
    if index % UInt32(257) == 0:
        return UInt64.max
    return (UInt64(index % UInt32(11)) << UInt64(32)) | UInt64(
        index * UInt32(37) % UInt32(257)
    )


def _check_sorted_pairs[
    keys_dtype: DType, vals_dtype: DType
](
    keys: DeviceBuffer[keys_dtype], values: DeviceBuffer[vals_dtype], size: Int
) raises:
    with keys.map_to_host() as host, values.map_to_host() as ids:
        for i in range(size):
            var original = UInt32(ids[i])
            assert_true(Int(original) < size)
            assert_equal(
                ids[i],
                Scalar[vals_dtype](
                    (UInt64(0xFEDCBA98) << 32) | UInt64(original)
                ),
            )
            assert_equal(
                host[i],
                Scalar[keys_dtype](_full_width_key(original)),
            )
            if i > 0:
                assert_true(host[i - 1] <= host[i])
                if host[i - 1] == host[i]:
                    assert_true(UInt32(ids[i - 1]) < original)
