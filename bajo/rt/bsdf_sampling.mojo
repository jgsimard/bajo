"""Material-owned RNG draws, shared by RGB/spectral and scalar/SIMD shading."""

from bajo.core import Vec3
from bajo.core.random import Rng
from bajo.rt.material_types import MaterialKind
from bajo.rt.shading import METAL_DELTA_FUZZ_THRESHOLD, dielectric_geometry


@fieldwise_init
struct BsdfRandomSamples[width: SIMDLength](TrivialRegisterPassable):
    var u: SIMD[.float32, Self.width]
    var v: SIMD[.float32, Self.width]
    var w: SIMD[.float32, Self.width]


@inline(.always)
def draw_bsdf_samples[
    kind: MaterialKind, width: SIMDLength
](
    incident: Vec3[.float32, .WORLD, width],
    normal: Vec3[.float32, .WORLD, width],
    parameter: SIMD[.float32, width],
    roughness: SIMD[.float32, width],
    front_face: SIMD[.bool, width],
    mut rng: Rng[width],
    active: SIMD[.bool, width] = SIMD[.bool, width](fill=True),
) -> BsdfRandomSamples[width]:
    """Preserve draw counts for masked lanes, delta metals and dielectric TIR.
    """
    comptime assert MaterialKind.has_bsdf[kind]
    var u = SIMD[.float32, width](0)
    var v = SIMD[.float32, width](0)
    var w = SIMD[.float32, width](0)
    var eligible = active
    comptime if kind == .DIELECTRIC:
        debug_assert["safe", _use_compiler_assume=True](
            (~active | parameter.gt(0)).reduce_and()
        )
        var ri = front_face.select(Float32(1) / parameter, parameter)
        var geometry = dielectric_geometry(incident, normal, ri)
        var rough = active & roughness.ge(1e-3) & parameter.ne(1)
        eligible &= geometry.transmitted_sine.le(1) | rough
        if eligible.reduce_or():
            u = eligible.select(rng.f32(), 0)
        if rough.reduce_or():
            v = rough.select(rng.f32(), 0)
            w = rough.select(rng.f32(), 0)
    else:
        comptime if kind == .METAL:
            debug_assert["safe", _use_compiler_assume=True](
                (~active | (parameter.ge(0) & parameter.le(1))).reduce_and()
            )
            eligible &= parameter.gt(METAL_DELTA_FUZZ_THRESHOLD)
        if eligible.reduce_or():
            u = eligible.select(rng.f32(), 0)
            v = eligible.select(rng.f32(), 0)
    return BsdfRandomSamples[width](u, v, w)
