"""Four sampled wavelengths and spectral arithmetic shared by CPU and GPU.

Sampling conventions follow PBRT v4: four cyclically stratified visible
wavelengths, per-wavelength PDFs, and explicit secondary termination.
"""

from layout import TileTensor, Coord, Idx, row_major
from std.builtin.device_passable import DevicePassable, DeviceTypeEncoder
from std.builtin.globals import global_constant
from std.sys.info import is_gpu
from std.math import atanh, cosh, floor, sqrt, exp
from bajo.core.cie_data import CIE_XYZ
from bajo.core.vec import Vec3
from bajo.core.tensor_gather import gather_record_vec3

comptime SPECTRUM_SAMPLES = 4
comptime LAMBDA_MIN = Float32(360)
comptime LAMBDA_MAX = Float32(830)
comptime CIE_Y_INTEGRAL = Float32(106.856895)


struct SampledSpectrum[width: SIMDLength = 1](
    Copyable, DevicePassable, TrivialRegisterPassable, Writable
):
    """Four spectral components; SIMD lanes represent independent paths."""

    var s0: SIMD[.float32, Self.width]
    var s1: SIMD[.float32, Self.width]
    var s2: SIMD[.float32, Self.width]
    var s3: SIMD[.float32, Self.width]

    def __init__(out self, value: SIMD[.float32, Self.width] = 0):
        self.s0 = value
        self.s1 = value
        self.s2 = value
        self.s3 = value

    def __init__(
        out self,
        s0: SIMD[.float32, Self.width],
        s1: SIMD[.float32, Self.width],
        s2: SIMD[.float32, Self.width],
        s3: SIMD[.float32, Self.width],
    ):
        self.s0 = s0
        self.s1 = s1
        self.s2 = s2
        self.s3 = s3

    comptime device_type: AnyType = Self

    def _to_device_type(
        self, mut encoder: Some[DeviceTypeEncoder], target: MutOpaquePointer[_]
    ):
        encoder.encode(self, target)

    @staticmethod
    def get_type_name() -> String:
        return "SampledSpectrum"

    @inline(.always)
    def __getitem__(self, index: Int) -> SIMD[.float32, Self.width]:
        debug_assert["safe"](
            index >= 0 and index < 4, "spectral index out of range"
        )
        if index == 0:
            return self.s0
        if index == 1:
            return self.s1
        if index == 2:
            return self.s2
        return self.s3

    @inline(.always)
    def __setitem__(mut self, index: Int, value: SIMD[.float32, Self.width]):
        debug_assert["safe"](
            index >= 0 and index < 4, "spectral index out of range"
        )
        if index == 0:
            self.s0 = value
        elif index == 1:
            self.s1 = value
        elif index == 2:
            self.s2 = value
        else:
            self.s3 = value

    @inline(.always)
    def get(self, lane: Int) -> SampledSpectrum[1]:
        return SampledSpectrum[1](
            self.s0[lane], self.s1[lane], self.s2[lane], self.s3[lane]
        )

    @inline(.always)
    def set(mut self, lane: Int, value: SampledSpectrum[1]):
        self.s0[lane] = value.s0
        self.s1[lane] = value.s1
        self.s2[lane] = value.s2
        self.s3[lane] = value.s3

    @inline(.always)
    def __add__(self, other: Self) -> Self:
        return Self(
            self.s0 + other.s0,
            self.s1 + other.s1,
            self.s2 + other.s2,
            self.s3 + other.s3,
        )

    @inline(.always)
    def __sub__(self, other: Self) -> Self:
        return Self(
            self.s0 - other.s0,
            self.s1 - other.s1,
            self.s2 - other.s2,
            self.s3 - other.s3,
        )

    @inline(.always)
    def __neg__(self) -> Self:
        return Self(-self.s0, -self.s1, -self.s2, -self.s3)

    @inline(.always)
    def __mul__(self, other: Self) -> Self:
        return Self(
            self.s0 * other.s0,
            self.s1 * other.s1,
            self.s2 * other.s2,
            self.s3 * other.s3,
        )

    @inline(.always)
    def __mul__(self, scale: SIMD[.float32, Self.width]) -> Self:
        return Self(
            self.s0 * scale, self.s1 * scale, self.s2 * scale, self.s3 * scale
        )

    @inline(.always)
    def __truediv__(self, scale: SIMD[.float32, Self.width]) -> Self:
        return Self(
            self.s0 / scale, self.s1 / scale, self.s2 / scale, self.s3 / scale
        )

    @inline(.always)
    def __truediv__(self, other: Self) -> Self:
        return Self(
            self.s0 / other.s0,
            self.s1 / other.s1,
            self.s2 / other.s2,
            self.s3 / other.s3,
        )

    @inline(.always)
    def __iadd__(mut self, other: Self):
        self = self + other

    @inline(.always)
    def __isub__(mut self, other: Self):
        self = self - other

    @inline(.always)
    def __imul__(mut self, other: Self):
        self = self * other

    @inline(.always)
    def __imul__(mut self, scale: SIMD[.float32, Self.width]):
        self = self * scale

    @inline(.always)
    def __itruediv__(mut self, scale: SIMD[.float32, Self.width]):
        self = self / scale

    @inline(.always)
    def packed(self) -> SIMD[.float32, 4 * Self.width]:
        """Join channel vectors, preserving the path order within each channel.
        """
        return self.s0.join(self.s1).join(self.s2.join(self.s3))

    @staticmethod
    @inline(.always)
    def from_packed(value: SIMD[.float32, 4 * Self.width]) -> Self:
        return Self(
            value.slice[Self.width](),
            value.slice[Self.width, offset=Int(Self.width)](),
            value.slice[Self.width, offset=2 * Int(Self.width)](),
            value.slice[Self.width, offset=3 * Int(Self.width)](),
        )

    @inline(.always)
    def safe_divide(self, other: Self) -> Self:
        comptime if Self.width == 1 and not is_gpu():
            # Scalar sensor consumers benefit from keeping channels separate.
            var result = Self()
            comptime for i in range(4):
                var valid = other[i].ne(0)
                result[i] = valid.select(self[i] / valid.select(other[i], 1), 0)
            return result
        var denominator = other.packed()
        var valid = denominator.ne(0)
        return Self.from_packed(
            valid.select(self.packed() / valid.select(denominator, 1), 0)
        )

    @inline(.always)
    def average(self) -> SIMD[.float32, Self.width]:
        return (self.s0 + self.s1 + self.s2 + self.s3) * 0.25

    @inline(.always)
    def max_component(self) -> SIMD[.float32, Self.width]:
        return max(max(self.s0, self.s1), max(self.s2, self.s3))

    @inline(.always)
    def clamp(self, low: Float32, high: Float32) -> Self:
        return Self(
            self.s0.clamp(low, high),
            self.s1.clamp(low, high),
            self.s2.clamp(low, high),
            self.s3.clamp(low, high),
        )

    @inline(.always)
    def sqrt(self) -> Self:
        return Self(sqrt(self.s0), sqrt(self.s1), sqrt(self.s2), sqrt(self.s3))

    @inline(.always)
    def exp(self) -> Self:
        return Self(exp(self.s0), exp(self.s1), exp(self.s2), exp(self.s3))

    @staticmethod
    @inline(.always)
    def select(mask: SIMD[.bool, Self.width], yes: Self, no: Self) -> Self:
        return Self(
            mask.select(yes.s0, no.s0),
            mask.select(yes.s1, no.s1),
            mask.select(yes.s2, no.s2),
            mask.select(yes.s3, no.s3),
        )


@inline(.always)
def visible_wavelength_pdf[
    width: SIMDLength
](wavelength: SIMD[.float32, width]) -> SIMD[.float32, width]:
    var c = cosh(Float32(0.0072) * (wavelength - 538))
    return (wavelength.ge(LAMBDA_MIN) & wavelength.le(LAMBDA_MAX)).select(
        Float32(0.0039398042) / (c * c), 0
    )


struct SampledWavelengths[width: SIMDLength = 1](
    Copyable, DevicePassable, TrivialRegisterPassable, Writable
):
    var lambda_nm: SampledSpectrum[Self.width]
    var pdf: SampledSpectrum[Self.width]

    def __init__(
        out self,
        lambda_nm: SampledSpectrum[Self.width],
        pdf: SampledSpectrum[Self.width],
    ):
        self.lambda_nm = lambda_nm
        self.pdf = pdf

    comptime device_type: AnyType = Self

    def _to_device_type(
        self, mut encoder: Some[DeviceTypeEncoder], target: MutOpaquePointer[_]
    ):
        encoder.encode(self, target)

    @staticmethod
    def get_type_name() -> String:
        return "SampledWavelengths"

    @inline(.always)
    def get(self, lane: Int) -> SampledWavelengths[1]:
        return SampledWavelengths[1](
            self.lambda_nm.get(lane), self.pdf.get(lane)
        )

    @inline(.always)
    def set(mut self, lane: Int, value: SampledWavelengths[1]):
        self.lambda_nm.set(lane, value.lambda_nm)
        self.pdf.set(lane, value.pdf)

    @staticmethod
    def visible(u: SIMD[.float32, Self.width]) -> Self:
        var sample = (
            u.join(u).join(u.join(u))
            + SampledSpectrum[Self.width](0, 0.25, 0.5, 0.75).packed()
        )
        sample = sample.gt(1).select(sample - 1, sample)
        var nm = 538 - Float32(138.888889) * atanh(
            Float32(0.85691062) - Float32(1.82750197) * sample
        )
        return Self(
            SampledSpectrum[Self.width].from_packed(nm),
            SampledSpectrum[Self.width].from_packed(visible_wavelength_pdf(nm)),
        )

    @staticmethod
    def uniform(u: SIMD[.float32, Self.width]) -> Self:
        var first = LAMBDA_MIN * (1 - u) + LAMBDA_MAX * u
        var nm = (
            first.join(first).join(first.join(first))
            + SampledSpectrum[Self.width](
                0,
                (LAMBDA_MAX - LAMBDA_MIN) * 0.25,
                (LAMBDA_MAX - LAMBDA_MIN) * 0.5,
                (LAMBDA_MAX - LAMBDA_MIN) * 0.75,
            ).packed()
        )
        nm = nm.gt(LAMBDA_MAX).select(nm - (LAMBDA_MAX - LAMBDA_MIN), nm)
        var wavelengths = SampledSpectrum[Self.width].from_packed(nm)
        wavelengths.s0 = first
        return Self(
            wavelengths,
            SampledSpectrum[Self.width](Float32(1) / (LAMBDA_MAX - LAMBDA_MIN)),
        )

    @inline(.always)
    def terminate_secondary(mut self, active: SIMD[.bool, Self.width]):
        var terminated = (
            self.pdf.s1.eq(0) & self.pdf.s2.eq(0) & self.pdf.s3.eq(0)
        )
        var change = active & ~terminated
        self.pdf.s0 = change.select(self.pdf.s0 * 0.25, self.pdf.s0)
        self.pdf.s1 = change.select(Float32(0), self.pdf.s1)
        self.pdf.s2 = change.select(Float32(0), self.pdf.s2)
        self.pdf.s3 = change.select(Float32(0), self.pdf.s3)


@inline(.always)
def cie_xyz[
    width: SIMDLength
](wavelength: SIMD[.float32, width]) -> Vec3[.float32, .WORLD, width]:
    """PBRT dense observer lookup: nearest original integer-nanometer sample."""
    ref table = global_constant[CIE_XYZ]()
    var valid = wavelength.ge(359.5) & wavelength.lt(830.5)
    comptime if width == 1:
        if not valid[0]:
            return Vec3[.float32, .WORLD, width](0)
    var nm = valid.select(wavelength, 360)
    var rounded = floor(nm + 0.5).cast[.int32]()
    valid &= rounded.ge(360) & rounded.le(830)
    var index = valid.select(rounded - 360, 0)
    var records = TileTensor(
        ptr=table.unsafe_ptr().unsafe_bitcast[Float32](),
        layout=row_major(Coord(len(table), Idx[3])),
    )
    return Vec3.select(
        valid,
        gather_record_vec3(records, index),
        Vec3[.float32, .WORLD, width](0),
    )


@inline(.always)
def sampled_sensor_xyz[
    width: SIMDLength
](
    spectrum: SampledSpectrum[width], wavelengths: SampledWavelengths[width]
) -> Vec3[.float32, .WORLD, width]:
    """CIE sensor estimator; photometric light scaling belongs at light setup.
    """
    comptime if is_gpu() or width == 1:
        var weighted = spectrum.safe_divide(wavelengths.pdf)
        var result = Vec3[.float32, .WORLD, width](0)
        comptime for i in range(4):
            result += cie_xyz(wavelengths.lambda_nm[i]) * weighted[i]
        return result * Float32(0.25)
    var weighted = spectrum.safe_divide(wavelengths.pdf)
    var response = cie_xyz(wavelengths.lambda_nm.packed()) * weighted.packed()
    var x = SampledSpectrum[width].from_packed(response.x)
    var y = SampledSpectrum[width].from_packed(response.y)
    var z = SampledSpectrum[width].from_packed(response.z)
    return Vec3[.float32, .WORLD, width](
        ((SIMD[.float32, width](0) + x.s0) + x.s1) + x.s2 + x.s3,
        ((SIMD[.float32, width](0) + y.s0) + y.s1) + y.s2 + y.s3,
        ((SIMD[.float32, width](0) + z.s0) + z.s1) + z.s2 + z.s3,
    ) * Float32(0.25)


@inline(.always)
def spectral_to_xyz[
    width: SIMDLength
](
    spectrum: SampledSpectrum[width], wavelengths: SampledWavelengths[width]
) -> Vec3[.float32, .WORLD, width]:
    """Normalized XYZ colorimetry, distinct from the film sensor estimator."""
    return sampled_sensor_xyz(spectrum, wavelengths) / CIE_Y_INTEGRAL
