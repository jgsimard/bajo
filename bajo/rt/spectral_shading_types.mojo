"""Register material parameters used by scalar GPU and SIMD CPU shading."""

from bajo.core import Vec3
from bajo.core.sampled_spectrum import SampledSpectrum


@fieldwise_init
struct SpectralCoatedParameters[length: SIMDLength = 1](
    TrivialRegisterPassable
):
    var roughness: SIMD[.float32, Self.length] = 1.0
    var eta: SIMD[.float32, Self.length] = 1.5
    var thickness: SIMD[.float32, Self.length] = 0.01
    var layer_albedo = SampledSpectrum[Self.length](0.0)
    var g: SIMD[.float32, Self.length] = 0.0
    var max_depth: SIMD[.float32, Self.length] = 10.0
    var n_samples: SIMD[.float32, Self.length] = 1.0
    var conductor_eta = SampledSpectrum[Self.length](0.0)
    var conductor_k = SampledSpectrum[Self.length](0.0)
    var conductor_roughness: SIMD[.float32, Self.length] = 0.0


@fieldwise_init
struct SpectralBsdfSample[length: SIMDLength = 1](Copyable, Writable):
    var direction: Vec3[.float32, .world, Self.length]
    var weight: SampledSpectrum[Self.length]
    var pdf: SIMD[.float32, Self.length]
    var delta: SIMD[.bool, Self.length]
    var ok: SIMD[.bool, Self.length]
    var relative_eta: SIMD[.float32, Self.length] = 1


@fieldwise_init
struct SpectralBsdfEvaluation[length: SIMDLength = 1](Copyable, Writable):
    var value: SampledSpectrum[Self.length]
    var pdf: SIMD[.float32, Self.length]
    var delta: SIMD[.bool, Self.length]
