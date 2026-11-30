from bajo.core.sampled_spectrum import SampledSpectrum
from std.math import abs, exp, fma, sqrt
from std.utils.numerics import max_finite

from .frame import Frame
from .vec import Vec3, dot, length2


@inline(.always)
def conductor_k_from_reflectance[
    length: SIMDLength = 1
](reflectance: Vec3[.float32, .WORLD, length]) -> Vec3[
    .float32, .WORLD, length
]:
    """PBRT's eta=1 conductor parameterization from normal reflectance."""
    var r = reflectance.clamp(0.0, 0.9999)
    return Vec3[.float32, .WORLD, length](
        2.0 * sqrt(r.x) / sqrt(1.0 - r.x),
        2.0 * sqrt(r.y) / sqrt(1.0 - r.y),
        2.0 * sqrt(r.z) / sqrt(1.0 - r.z),
    )


def reflect[
    dtype: DType, frame: Frame, length: SIMDLength
](v: Vec3[dtype, frame, length], n: Vec3[dtype, frame, length]) -> Vec3[
    dtype, frame, length
]:
    return v - 2.0 * dot(v, n) * n


def refract[
    dtype: DType, frame: Frame, length: SIMDLength
](
    uv: Vec3[dtype, frame, length],
    n: Vec3[dtype, frame, length],
    etai_over_etat: SIMD[dtype, length],
) -> Vec3[dtype, frame, length]:
    var cos_theta = min(dot(-uv, n), 1.0)
    var r_out_perp = etai_over_etat * (uv + cos_theta * n)
    var r_out_parallel = -sqrt(abs(1.0 - length2(r_out_perp))) * n
    return r_out_perp + r_out_parallel


def fresnel_schlick[
    dtype: DType, length: SIMDLength
](cosine: SIMD[dtype, length], ref_idx: SIMD[dtype, length]) -> SIMD[
    dtype, length
]:
    """Schlick approximation for dielectric Fresnel reflectance."""
    var root = (1.0 - ref_idx) / (1.0 + ref_idx)
    var r2 = root * root
    var x = 1.0 - cosine
    var x2 = x * x
    var x5 = x2 * x2 * x
    return fma(1.0 - r2, x5, r2)


@inline(.always)
def fresnel_dielectric[
    length: SIMDLength = 1
](cosine_in: SIMD[.float32, length], eta: SIMD[.float32, length]) -> SIMD[
    .float32, length
]:
    var cosine = cosine_in.clamp(-1.0, 1.0)
    var relative_eta = cosine.lt(0.0).select(1.0 / eta, eta)
    cosine = abs(cosine)
    var sin2_t = max(1.0 - cosine * cosine, 0.0) / (relative_eta * relative_eta)
    if sin2_t.ge(1.0).reduce_and():
        return SIMD[.float32, length](1.0)
    var cos_t = sqrt(max(1.0 - sin2_t, 0.0))
    var parallel = (relative_eta * cosine - cos_t) / (
        relative_eta * cosine + cos_t
    )
    var perpendicular = (cosine - relative_eta * cos_t) / (
        cosine + relative_eta * cos_t
    )
    return sin2_t.ge(1.0).select(
        SIMD[.float32, length](1.0),
        0.5 * (parallel * parallel + perpendicular * perpendicular),
    )


@inline(.always)
def fresnel_conductor[
    length: SIMDLength = 1
](
    cosine: SIMD[.float32, length],
    eta: Vec3[.float32, .WORLD, length],
    k: Vec3[.float32, .WORLD, length],
) -> Vec3[.float32, .WORLD, length]:
    var c = cosine.join(cosine).join(cosine.join(cosine))
    var eta4 = eta.x.join(eta.y).join(eta.z.join(SIMD[.float32, length](0)))
    var k4 = k.x.join(k.y).join(k.z.join(SIMD[.float32, length](0)))
    var result = _fresnel_conductor_components(c, eta4, k4)
    return Vec3[.float32, .WORLD, length](
        result.slice[length](),
        result.slice[length, offset=Int(length)](),
        result.slice[length, offset=2 * Int(length)](),
    )


@inline(.always)
def fresnel_conductor[
    length: SIMDLength = 1
](
    cosine: SIMD[.float32, length],
    eta: SampledSpectrum[length],
    k: SampledSpectrum[length],
) -> SampledSpectrum[length]:
    var c = cosine.join(cosine).join(cosine.join(cosine))
    return SampledSpectrum[length].from_packed(
        _fresnel_conductor_components(c, eta.packed(), k.packed())
    )


@inline(.always)
def _fresnel_conductor_components[
    width: SIMDLength
](
    cosine: SIMD[.float32, width],
    eta: SIMD[.float32, width],
    k: SIMD[.float32, width],
) -> SIMD[.float32, width]:
    var c = abs(cosine).clamp(0.0, 1.0)
    var c2 = c * c
    var s2 = 1.0 - c2
    var e2 = eta * eta
    var k2 = k * k
    var t = e2 - k2 - s2
    var magnitude = sqrt(t * t + 4.0 * e2 * k2)
    var real = sqrt(max(SIMD[.float32, width](0.0), (magnitude + t) * 0.5))
    var rs = (magnitude + c2 - 2.0 * c * real) / max(
        SIMD[.float32, width](1.0e-20), magnitude + c2 + 2.0 * c * real
    )
    var rp = (
        rs
        * (c2 * magnitude + s2 * s2 - 2.0 * c * real * s2)
        / max(c2 * magnitude + s2 * s2 + 2.0 * c * real * s2, 1.0e-20)
    )
    return ((rs + rp) * 0.5).clamp(0.0, 1.0)


@inline(.always)
def medium_transmittance[
    length: SIMDLength = 1
](
    sigma_a: Vec3[.float32, .WORLD, length],
    distance: SIMD[.float32, length],
) -> Vec3[.float32, .WORLD, length]:
    var sigma = sigma_a.x.join(sigma_a.y).join(
        sigma_a.z.join(SIMD[.float32, length](0))
    )
    var distance4 = distance.join(distance).join(distance.join(distance))
    var depth = sigma * sigma.ne(0.0).select(distance4, 0.0)
    var result = depth.gt(max_finite[.float32]()).select(
        Float32(0), exp(-depth)
    )
    return Vec3[.float32, .WORLD, length](
        result.slice[length](),
        result.slice[length, offset=Int(length)](),
        result.slice[length, offset=2 * Int(length)](),
    )
