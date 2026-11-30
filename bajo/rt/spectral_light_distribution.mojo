"""Photometric light-selection distributions for spectral transport.

RGB sources use the output color space's luminance vector. Explicit spectra
use their retained photometric normalization. These are sampling densities;
actual emitted energy always comes from wavelength-domain evaluation.
"""

from std.builtin.device_passable import DevicePassable, DeviceTypeEncoder
from std.math import pi
from bajo.core import Vec3
from bajo.core.color import Color
from bajo.core.colorimetry import SRGB_TO_XYZ_MATRIX
from bajo.core.rgb_spectrum import RgbSpectrumView, SigmoidPolynomial
from bajo.core.sampled_spectrum import (
    SampledSpectrum,
    SampledWavelengths,
    cie_xyz,
    CIE_Y_INTEGRAL,
)
from bajo.core.sampling import build_alias_distribution
from bajo.rt.scene_data import SceneData
from bajo.rt.material_types import EnvironmentKind
from bajo.rt.spectrum_sources import (
    PackedSpectrumSources,
    SpectrumSourcesView,
    NO_SPECTRUM,
)
from bajo.rt.lighting_types import _light_importance

comptime ENVIRONMENT_SPECTRAL_BINS = 32


def _environment_importance[
    width: SIMDLength
](
    rgb: Vec3[.float32, .WORLD, width],
    table: RgbSpectrumView[_],
    factors: ImmPointer[Float32, _],
) -> SIMD[.float32, width]:
    # Integrate the slowly varying RGB polynomial against bins of the exact
    # illuminant * observer product. Narrow authored emission retains support.
    var scale = 2 * rgb.max_component()
    var polynomial = table.coefficients(rgb / scale.gt(0).select(scale, 1))
    var result = SIMD[.float32, width](0)
    var a = polynomial.a.join(polynomial.a).join(
        polynomial.a.join(polynomial.a)
    )
    var b = polynomial.b.join(polynomial.b).join(
        polynomial.b.join(polynomial.b)
    )
    var c = polynomial.c.join(polynomial.c).join(
        polynomial.c.join(polynomial.c)
    )
    var packed_polynomial = SigmoidPolynomial[4 * width](a, b, c)
    comptime assert ENVIRONMENT_SPECTRAL_BINS % 4 == 0
    comptime for group in range(ENVIRONMENT_SPECTRAL_BINS // 4):
        var nm = SampledSpectrum[width](
            Float32(360)
            + (Float32(group * 4) + 0.5) * (471.0 / ENVIRONMENT_SPECTRAL_BINS),
            Float32(360)
            + (Float32(group * 4 + 1) + 0.5)
            * (471.0 / ENVIRONMENT_SPECTRAL_BINS),
            Float32(360)
            + (Float32(group * 4 + 2) + 0.5)
            * (471.0 / ENVIRONMENT_SPECTRAL_BINS),
            Float32(360)
            + (Float32(group * 4 + 3) + 0.5)
            * (471.0 / ENVIRONMENT_SPECTRAL_BINS),
        )
        var weights = factors.unsafe_load[width=4](group * 4)
        var packed_weights = SampledSpectrum[width](
            weights[0], weights[1], weights[2], weights[3]
        ).packed()
        var values = SampledSpectrum[width].from_packed(
            packed_polynomial.evaluate(nm.packed()) * packed_weights
        )
        # Keep the original integration order for light-selection PDFs.
        result += values.s0
        result += values.s1
        result += values.s2
        result += values.s3
    return max(scale * result, 0)


def _validate_source(index: UInt32, count: UInt32) raises:
    if index != NO_SPECTRUM and index >= count:
        raise Error("scene spectrum source binding is out of range")


@fieldwise_init
struct SpectralLightDistributionView[origin: ImmOrigin = ImmUntrackedOrigin](
    DevicePassable, TrivialRegisterPassable
):
    var weights: ImmPointer[Float32, Self.origin]
    var probabilities: ImmPointer[Float32, Self.origin]
    var aliases: ImmPointer[UInt32, Self.origin]
    var environment_probabilities: ImmPointer[Float32, Self.origin]
    var environment_aliases: ImmPointer[UInt32, Self.origin]
    var source_power: ImmPointer[Float32, Self.origin]
    var luminance: Color
    var environment_count: UInt32
    var environment_weight: Float32
    var total_weight: Float32
    var environment_floor: Float32
    var environment_factors: ImmPointer[Float32, Self.origin]
    var rgb: RgbSpectrumView[Self.origin]

    comptime device_type: AnyType = Self

    def _to_device_type(
        self, mut encoder: Some[DeviceTypeEncoder], target: MutOpaquePointer[_]
    ):
        encoder.encode(self, target)

    @staticmethod
    def get_type_name() -> String:
        return "SpectralLightDistributionView"

    def importance[
        width: SIMDLength
    ](self, rgb: Vec3[.float32, .WORLD, width]) -> SIMD[.float32, width]:
        return max(
            rgb.x * self.luminance.x
            + rgb.y * self.luminance.y
            + rgb.z * self.luminance.z,
            0,
        )

    def emission(self, source: UInt32, rgb: Color) -> Float32:
        return (
            self.importance(rgb) if source
            == NO_SPECTRUM else self.source_power[unsafe_offset=Int(source)]
        )

    def emission_packet[
        width: SIMDLength
    ](
        self,
        sources: SIMD[.uint32, width],
        rgb: Vec3[.float32, .WORLD, width],
        active: SIMD[.bool, width] = SIMD[.bool, width](fill=True),
    ) -> SIMD[.float32, width]:
        var authored = active & sources.ne(NO_SPECTRUM)
        var power = self.source_power.unsafe_gather(
            authored.select(sources, 0).cast[.int64]()
        )
        return active.select(authored.select(power, self.importance(rgb)), 0)

    def environment_pdf[
        width: SIMDLength
    ](
        self, kind: EnvironmentKind, emission: Vec3[.float32, .WORLD, width]
    ) -> SIMD[.float32, width]:
        if self.total_weight <= 0 or self.environment_weight <= 0:
            return 0
        if kind == .IMAGE:
            return (
                max(
                    _environment_importance(
                        emission, self.rgb, self.environment_factors
                    ),
                    self.environment_floor,
                )
                / self.total_weight
            )
        return self.environment_weight / (Float32(4 * pi) * self.total_weight)


struct SpectralLightDistribution:
    var weights: List[Float32]
    var probabilities: List[Float32]
    var aliases: List[UInt32]
    var environment_probabilities: List[Float32]
    var environment_aliases: List[UInt32]
    var source_power: List[Float32]
    var luminance: Color
    var environment_count: UInt32
    var environment_weight: Float32
    var total_weight: Float32
    var environment_floor: Float32
    var environment_factors: List[Float32]
    var light_sources: List[UInt32]
    var light_rgb: List[Color]
    var light_measure: List[Float32]
    var environment_texels: List[Color]
    var environment_kind: EnvironmentKind
    var environment_scale: Color
    var environment_source: UInt32

    def __init__(
        out self, data: SceneData, sources: PackedSpectrumSources
    ) raises:
        for entry in data.surfaces().albedo_spectra.items():
            _validate_source(entry.value, sources.count)
        for entry in data.surfaces().layer_albedo_spectra.items():
            _validate_source(entry.value, sources.count)
        for entry in data.surfaces().dielectric_eta_sources.items():
            _validate_source(entry.value, sources.count)
        for entry in data.emission().records.items():
            _validate_source(entry.value.spectrum, sources.count)
        for source in data.media().spectra:
            _validate_source(source, sources.count)
        _validate_source(data.environment().spectrum, sources.count)
        var matrix = materialize[SRGB_TO_XYZ_MATRIX]()
        self.environment_factors = List[Float32](
            length=ENVIRONMENT_SPECTRAL_BINS, fill=0
        )
        self.light_sources = {}
        self.light_rgb = {}
        self.light_measure = {}
        self.environment_texels = {}
        self.environment_kind = data.environment().kind
        self.environment_scale = data.environment().scale
        self.environment_source = data.environment().spectrum
        self.luminance = Color(
            Float32(matrix[1][0]), Float32(matrix[1][1]), Float32(matrix[1][2])
        )
        self.source_power = List[Float32](
            length=max(1, Int(sources.count)), fill=0
        )
        self.weights = {}
        self.probabilities = {}
        self.aliases = {}
        self.environment_probabilities = {}
        self.environment_aliases = {}
        self.environment_count = 0
        self.environment_weight = 0
        self.environment_floor = 0
        self.total_weight = 0
        for light in data.lights().records:
            self.weights.append(0)
            self.light_sources.append(
                data.emitter(light.primitive.value, light.surface).spectrum
            )
            self.light_rgb.append(light.radiance)
            var old = _light_importance(light.radiance)
            self.light_measure.append(light.weight / old if old > 0 else 0)
        ref environment = data.environment()
        if environment.kind == .IMAGE:
            ref texture = data.surfaces().image_textures[
                Int(environment.texture_index)
            ]
            var count = texture.width * texture.height
            self.environment_texels.reserve(count)
            for index in range(count):
                self.environment_texels.append(
                    Color.load(texture.pixels, 3 * index)
                )
            self.environment_count = UInt32(count)
        elif environment.kind != .BLACK:
            var importance = self._rgb_importance(environment.scale)
            if environment.kind == .PROCEDURAL:
                importance = self._rgb_importance(Color(0.75, 0.85, 1))
            self.environment_weight = Float32(4 * pi) * importance
        if not self.weights:
            self.weights.append(0)
        if not self.probabilities:
            self.probabilities.append(1)
            self.aliases.append(0)
        if not self.environment_probabilities:
            self.environment_probabilities.append(1)
            self.environment_aliases.append(0)

    def _rgb_importance(self, rgb: Color) -> Float32:
        return max(
            rgb.x * self.luminance.x
            + rgb.y * self.luminance.y
            + rgb.z * self.luminance.z,
            0,
        )

    def prepare(mut self, spectra: SpectrumSourcesView[_]):
        """Refine all distributions after the reconstruction table is enabled.
        """
        self.environment_factors.resize(ENVIRONMENT_SPECTRAL_BINS, fill=0)
        for index in range(ENVIRONMENT_SPECTRAL_BINS):
            self.environment_factors[index] = 0
        for source in range(Int(spectra.count)):
            var integral = Float64(0)
            for nm in range(360, 831):
                var wavelengths = SampledWavelengths[1](
                    SampledSpectrum[1](Float32(nm)), SampledSpectrum[1](1)
                )
                integral += Float64(
                    spectra.emission(UInt32(source), wavelengths).s0
                    * cie_xyz(Float32(nm)).y
                )
            self.source_power[source] = Float32(integral)
        var finite_weights = List[Float32]()
        var finite_total = Float64(0)
        for index in range(len(self.light_sources)):
            var source = self.light_sources[index]
            var importance = (
                self._rgb_importance(self.light_rgb[index]) if source
                == NO_SPECTRUM else self.source_power[Int(source)]
            )
            self.weights[index] = importance
            var weight = importance * self.light_measure[index]
            finite_weights.append(weight)
            finite_total += Float64(weight)
        self.probabilities.clear()
        self.aliases.clear()
        build_alias_distribution(
            finite_weights, finite_total, self.probabilities, self.aliases
        )
        if self.environment_kind == .IMAGE:
            for nm in range(360, 831):
                var wavelengths = SampledWavelengths[1](
                    SampledSpectrum[1](Float32(nm)), SampledSpectrum[1](1)
                )
                var light = (
                    spectra.rgb.sample(
                        self.environment_scale,
                        wavelengths,
                        RgbSpectrumView.ILLUMINANT,
                    )
                    / CIE_Y_INTEGRAL
                )
                if self.environment_source != NO_SPECTRUM:
                    light = spectra.emission(
                        self.environment_source, wavelengths
                    )
                var bin = min(
                    (nm - 360) * ENVIRONMENT_SPECTRAL_BINS // 471,
                    ENVIRONMENT_SPECTRAL_BINS - 1,
                )
                self.environment_factors[bin] += (
                    light.s0 * cie_xyz(Float32(nm)).y
                )
            var weights = List[Float32]()
            var total = Float64(0)
            for texel in self.environment_texels:
                var weight = _environment_importance(
                    texel,
                    spectra.rgb,
                    self.environment_factors.unsafe_ptr(),
                )
                weights.append(weight)
                total += Float64(weight)
            self.environment_floor = max(
                Float32(total / Float64(len(weights))) * 1e-4, Float32(1e-8)
            )
            total = 0
            for index in range(len(weights)):
                weights[index] = max(weights[index], self.environment_floor)
                total += Float64(weights[index])
            self.environment_probabilities.clear()
            self.environment_aliases.clear()
            build_alias_distribution(
                weights,
                total,
                self.environment_probabilities,
                self.environment_aliases,
            )
            self.environment_weight = Float32(
                4 * Float64(pi) * total / Float64(len(weights))
            )
        elif (
            self.environment_source != NO_SPECTRUM
            and self.environment_kind != .BLACK
        ):
            self.environment_weight = (
                Float32(4 * pi)
                * self.source_power[Int(self.environment_source)]
            )
        self.total_weight = Float32(finite_total) + self.environment_weight
        if not self.probabilities:
            self.probabilities.append(1)
            self.aliases.append(0)

    def view[
        rgb_origin: ImmOrigin
    ](self, rgb: RgbSpectrumView[rgb_origin]) -> SpectralLightDistributionView[
        origin_of(
            type_of(self.weights.unsafe_ptr()).origin,
            type_of(self.probabilities.unsafe_ptr()).origin,
            type_of(self.aliases.unsafe_ptr()).origin,
            type_of(self.environment_probabilities.unsafe_ptr()).origin,
            type_of(self.environment_aliases.unsafe_ptr()).origin,
            type_of(self.source_power.unsafe_ptr()).origin,
            type_of(self.environment_factors.unsafe_ptr()).origin,
            rgb_origin,
        )
    ]:
        var weights = self.weights.unsafe_ptr()
        var probabilities = self.probabilities.unsafe_ptr()
        var aliases = self.aliases.unsafe_ptr()
        var environment_probabilities = (
            self.environment_probabilities.unsafe_ptr()
        )
        var environment_aliases = self.environment_aliases.unsafe_ptr()
        var source_power = self.source_power.unsafe_ptr()
        var environment_factors = self.environment_factors.unsafe_ptr()
        # The distribution stores no borrowed RGB pointer; each view borrows
        # its tables and the explicitly supplied RGB coefficient buffer.
        comptime origin = origin_of(
            type_of(weights).origin,
            type_of(probabilities).origin,
            type_of(aliases).origin,
            type_of(environment_probabilities).origin,
            type_of(environment_aliases).origin,
            type_of(source_power).origin,
            type_of(environment_factors).origin,
            rgb_origin,
        )
        return SpectralLightDistributionView[origin](
            weights.unsafe_origin_cast[origin](),
            probabilities.unsafe_origin_cast[origin](),
            aliases.unsafe_origin_cast[origin](),
            environment_probabilities.unsafe_origin_cast[origin](),
            environment_aliases.unsafe_origin_cast[origin](),
            source_power.unsafe_origin_cast[origin](),
            self.luminance,
            self.environment_count,
            self.environment_weight,
            self.total_weight,
            self.environment_floor,
            environment_factors.unsafe_origin_cast[origin](),
            RgbSpectrumView[origin](rgb.data.unsafe_origin_cast[origin]()),
        )
