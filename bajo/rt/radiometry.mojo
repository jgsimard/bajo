"""Fixed-channel values and adapters for the shared coating estimator."""

from bajo.core import Vec3
from bajo.core.sampled_spectrum import SampledSpectrum
from bajo.core.optics import fresnel_conductor
from bajo.core.utils import fmax
from bajo.rt.material_parameters import CoatedParameters
from bajo.rt.spectral_shading_types import (
    SpectralCoatedParameters,
    SpectralBsdfSample,
    SpectralBsdfEvaluation,
)
from bajo.rt.shading_types import BsdfSample, BsdfEvaluation


struct CoatingSpectrum[length: SIMDLength, channels: Int](Copyable):
    """Three or four radiometric components; lanes remain independent paths."""

    var values: Array[SIMD[.float32, Self.length], Self.channels]

    def __init__(out self, value: SIMD[.float32, Self.length] = 0):
        comptime assert Self.channels == 3 or Self.channels == 4
        self.values = Array[SIMD[.float32, Self.length], Self.channels](
            uninitialized=True
        )
        comptime for channel in range(Self.channels):
            self.values[channel] = value

    def __init__(out self, value: Vec3[.float32, .WORLD, Self.length]):
        comptime assert Self.channels == 3
        self = Self()
        self.values[0] = value.x
        self.values[1] = value.y
        self.values[2] = value.z

    def __init__(out self, value: SampledSpectrum[Self.length]):
        comptime assert Self.channels == 4
        self = Self()
        comptime for channel in range(4):
            self.values[channel] = value[channel]

    def rgb(self) -> Vec3[.float32, .WORLD, Self.length]:
        comptime assert Self.channels == 3
        return Vec3[.float32, .WORLD, Self.length](
            self.values[0], self.values[1], self.values[2]
        )

    def spectral(self) -> SampledSpectrum[Self.length]:
        comptime assert Self.channels == 4
        return SampledSpectrum[Self.length](
            self.values[0], self.values[1], self.values[2], self.values[3]
        )

    @inline(.always)
    def packed(self) -> SIMD[.float32, 4 * Self.length]:
        comptime if Self.channels == 4:
            return (
                self.values[0]
                .join(self.values[1])
                .join(self.values[2].join(self.values[3]))
            )
        else:
            return (
                self.values[0]
                .join(self.values[1])
                .join(self.values[2].join(SIMD[.float32, Self.length](0)))
            )

    @staticmethod
    @inline(.always)
    def from_packed(value: SIMD[.float32, 4 * Self.length]) -> Self:
        var result = Self()
        result.values[0] = value.slice[Self.length]()
        result.values[1] = value.slice[Self.length, offset=Int(Self.length)]()
        result.values[2] = value.slice[
            Self.length, offset=2 * Int(Self.length)
        ]()
        comptime if Self.channels == 4:
            result.values[3] = value.slice[
                Self.length, offset=3 * Int(Self.length)
            ]()
        return result^

    def __add__(self, other: Self) -> Self:
        return Self.from_packed(self.packed() + other.packed())

    def __iadd__(mut self, other: Self):
        self = self + other

    def __mul__(self, other: Self) -> Self:
        return Self.from_packed(self.packed() * other.packed())

    def __mul__(self, other: SIMD[.float32, Self.length]) -> Self:
        return Self.from_packed(
            self.packed() * other.join(other).join(other.join(other))
        )

    def __truediv__(self, other: SIMD[.float32, Self.length]) -> Self:
        return Self.from_packed(
            self.packed() / other.join(other).join(other.join(other))
        )

    def __imul__(mut self, other: Self):
        self = self * other

    def __imul__(mut self, other: SIMD[.float32, Self.length]):
        self = self * other

    def __itruediv__(mut self, other: SIMD[.float32, Self.length]):
        self = self / other

    def max_component(self) -> SIMD[.float32, Self.length]:
        comptime if Self.channels == 3:
            return fmax(self.values[0], fmax(self.values[1], self.values[2]))
        else:
            return max(
                max(self.values[0], self.values[1]),
                max(self.values[2], self.values[3]),
            )

    @staticmethod
    def select(mask: SIMD[.bool, Self.length], yes: Self, no: Self) -> Self:
        var mask4 = mask.join(mask).join(mask.join(mask))
        return Self.from_packed(mask4.select(yes.packed(), no.packed()))


@fieldwise_init
struct CoatingParameters[length: SIMDLength, channels: Int](Copyable):
    var roughness: SIMD[.float32, Self.length]
    var eta: SIMD[.float32, Self.length]
    var thickness: SIMD[.float32, Self.length]
    var layer_albedo: CoatingSpectrum[Self.length, Self.channels]
    var g: SIMD[.float32, Self.length]
    var max_depth: SIMD[.float32, Self.length]
    var n_samples: SIMD[.float32, Self.length]
    var conductor_eta: CoatingSpectrum[Self.length, Self.channels]
    var conductor_k: CoatingSpectrum[Self.length, Self.channels]
    var conductor_roughness: SIMD[.float32, Self.length]


@inline(.always)
def rgb_coating_parameters[
    length: SIMDLength
](p: CoatedParameters[length]) -> CoatingParameters[length, 3]:
    return CoatingParameters[length, 3](
        p.roughness,
        p.eta,
        p.thickness,
        CoatingSpectrum[length, 3](p.layer_albedo),
        p.g,
        p.max_depth,
        p.n_samples,
        CoatingSpectrum[length, 3](p.conductor_eta),
        CoatingSpectrum[length, 3](p.conductor_k),
        p.conductor_roughness,
    )


@inline(.always)
def spectral_coating_parameters[
    length: SIMDLength
](p: SpectralCoatedParameters[length]) -> CoatingParameters[length, 4]:
    return CoatingParameters[length, 4](
        p.roughness,
        p.eta,
        p.thickness,
        CoatingSpectrum[length, 4](p.layer_albedo),
        p.g,
        p.max_depth,
        p.n_samples,
        CoatingSpectrum[length, 4](p.conductor_eta),
        CoatingSpectrum[length, 4](p.conductor_k),
        p.conductor_roughness,
    )


@fieldwise_init
struct CoatingSample[length: SIMDLength, channels: Int](Copyable):
    var direction: Vec3[.float32, .WORLD, Self.length]
    var weight: CoatingSpectrum[Self.length, Self.channels]
    var pdf: SIMD[.float32, Self.length]
    var delta: SIMD[.bool, Self.length]
    var ok: SIMD[.bool, Self.length]

    def rgb(self) -> BsdfSample[Self.length]:
        return BsdfSample[Self.length](
            self.direction, self.weight.rgb(), self.pdf, self.delta, self.ok
        )

    def spectral(self) -> SpectralBsdfSample[Self.length]:
        return SpectralBsdfSample[Self.length](
            self.direction,
            self.weight.spectral(),
            self.pdf,
            self.delta,
            self.ok,
        )


@fieldwise_init
struct CoatingEvaluation[length: SIMDLength, channels: Int](Copyable):
    var value: CoatingSpectrum[Self.length, Self.channels]
    var pdf: SIMD[.float32, Self.length]
    var delta: SIMD[.bool, Self.length]

    def rgb(self) -> BsdfEvaluation[Self.length]:
        return BsdfEvaluation[Self.length](
            self.value.rgb(), self.pdf, self.delta
        )

    def spectral(self) -> SpectralBsdfEvaluation[Self.length]:
        return SpectralBsdfEvaluation[Self.length](
            self.value.spectral(), self.pdf, self.delta
        )


@inline(.always)
def coating_fresnel_conductor[
    length: SIMDLength, channels: Int
](
    cosine: SIMD[.float32, length],
    eta: CoatingSpectrum[length, channels],
    k: CoatingSpectrum[length, channels],
) -> CoatingSpectrum[length, channels]:
    comptime if channels == 3:
        return CoatingSpectrum[length, channels](
            fresnel_conductor(cosine, eta.rgb(), k.rgb())
        )
    else:
        return CoatingSpectrum[length, channels](
            fresnel_conductor(cosine, eta.spectral(), k.spectral())
        )
