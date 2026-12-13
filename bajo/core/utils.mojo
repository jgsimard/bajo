from std.math import pi
from std.builtin._enum import __Enum
from std.sys.info import size_of
from std.bit import count_trailing_zeros
from std.memory import pack_bits


def enum_label[T: __Enum](value: T) -> String:
    comptime names = ParameterList[T._enum_case_names]()
    var discriminant = value._get_enum_discriminant()
    comptime for index in range(len(names)):
        if discriminant == index:
            comptime label = (
                String(StringLiteral[names[index]]()).lower().replace("_", "-")
            )
            return label
    return ""


def print_size_of[type: AnyType]():
    comptime name = reflect[type].name()
    var size_bytes = size_of[type]()
    var size_32 = size_bytes / 4
    print(t"{name}: {size_bytes} bytes, {size_32} x 32 bits")


def degrees_to_radians[
    dtype: DType, size: SIMDLength
](degrees: SIMD[dtype, size]) -> SIMD[dtype, size]:
    return degrees * comptime (pi / 180.0)


def radians_to_degrees[
    dtype: DType, size: Int
](radians: SIMD[dtype, size]) -> SIMD[dtype, size]:
    return radians * comptime (180.0 / pi)


def ns_to_ms(ns: Int) -> Float64:
    return Float64(ns) / 1_000_000.0


def ns_to_mrays_per_s(ns: Int, ray_count: Int) -> Float64:
    var seconds = Float64(ns) * 1.0e-9
    if seconds <= 0.0:
        return 0.0
    return (Float64(ray_count) / seconds) / 1_000_000.0


def min_argmin[
    dtype: DType, width: SIMDLength
](x: SIMD[dtype, width]) -> Tuple[Scalar[dtype], Int]:
    comptime if width == 2:
        var best = x[0]
        var index = 0
        if x[1] < best:
            best = x[1]
            index = 1
        return (best, index)
    else:
        var _min = x.reduce_min()
        var is_min = x.eq(_min)
        var mask = pack_bits(is_min)
        var index = Int(count_trailing_zeros(mask))
        return (_min, index)


@inline(.always)
def fmax[
    dtype: DType, width: SIMDLength
](a: SIMD[dtype, width], b: SIMD[dtype, width]) -> SIMD[dtype, width]:
    return a.gt(b).select(a, b)


@inline(.always)
def fmin[
    dtype: DType, width: SIMDLength
](a: SIMD[dtype, width], b: SIMD[dtype, width]) -> SIMD[dtype, width]:
    return a.lt(b).select(a, b)
