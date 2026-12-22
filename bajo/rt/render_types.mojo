"""Render configuration, sampling, timing, and result value types."""

from std.builtin.device_passable import DevicePassable, DeviceTypeEncoder
from std.memory import MutOpaquePointer


from bajo.core.color import Color
from bajo.postprocess.samples import DenoiseSampleBatch
from bajo.rt.film import FilmResponse
from bajo.rt.filter import ReconstructionFilter, FilterView, DeviceFilterView
from bajo.rt.texture_path_state import TexturePathView, DeviceTexturePathView
from bajo.core.random import Sampler
from bajo.core.zsobol import zsobol_log2_samples


enum RenderColorMode(Writable):
    case rgb
    case spectral


struct RenderSettings(Copyable, Writable):
    var image_width: Int
    var image_height: Int
    var samples_per_pixel: Int
    var rng_seed: UInt64
    # Maximum number of scattering events. The terminal ray still evaluates
    # surface/environment emission, including primary visibility at depth zero.
    var max_depth: Int
    var sampler: Sampler
    var sample_offset: Int
    var sample_sequence_length: Int
    var film: FilmResponse
    var filter: ReconstructionFilter
    var collect_denoise: Bool
    var color_mode: RenderColorMode

    def __init__(
        out self,
        image_width: Int,
        image_height: Int,
        samples_per_pixel: Int,
        rng_seed: UInt64,
        max_depth: Int = 8,
        sampler: Sampler = .independent,
        sample_offset: Int = 0,
        sample_sequence_length: Int = 0,
        film: FilmResponse = {},
        filter: ReconstructionFilter = {},
        color_mode: RenderColorMode = .rgb,
        collect_denoise: Bool = False,
    ):
        debug_assert["safe", _use_compiler_assume=True](
            image_width > 0, "image width must be positive"
        )
        debug_assert["safe", _use_compiler_assume=True](
            image_height > 0, "image height must be positive"
        )
        debug_assert["safe", _use_compiler_assume=True](
            samples_per_pixel > 0, "samples per pixel must be positive"
        )
        debug_assert["safe", _use_compiler_assume=True](
            max_depth >= 0, "max depth must be non-negative"
        )
        var sequence_length = sample_sequence_length
        if sequence_length == 0:
            sequence_length = samples_per_pixel
        debug_assert["safe", _use_compiler_assume=True](
            sample_offset >= 0
            and sample_offset + samples_per_pixel <= sequence_length,
            "sample batch is outside the sample sequence",
        )

        self.image_width = image_width
        self.image_height = image_height
        self.samples_per_pixel = samples_per_pixel
        self.rng_seed = rng_seed
        self.max_depth = max_depth
        self.sampler = sampler
        self.sample_offset = sample_offset
        self.sample_sequence_length = sequence_length
        self.film = film.copy()
        self.filter = filter
        self.color_mode = color_mode
        self.collect_denoise = collect_denoise

    def validate(self) raises:
        """Validate mutable render settings at a host API boundary."""
        self.film.validate()
        self.filter.validate()
        if self.image_width <= 0:
            raise Error("image width must be positive")
        if self.image_height <= 0:
            raise Error("image height must be positive")
        if self.samples_per_pixel <= 0:
            raise Error("samples per pixel must be positive")
        if self.max_depth < 0:
            raise Error("max depth must be non-negative")
        if self.sample_offset < 0:
            raise Error("sample offset must be non-negative")
        if self.sample_sequence_length <= 0:
            raise Error("sample sequence length must be positive")
        if (
            self.sample_offset > self.sample_sequence_length
            or self.samples_per_pixel
            > self.sample_sequence_length - self.sample_offset
        ):
            raise Error("sample batch is outside the sample sequence")

        var u32_max = UInt64(UInt32.max)
        if (
            UInt64(self.image_width) > u32_max
            or UInt64(self.image_height) > u32_max
            or UInt64(self.samples_per_pixel) > u32_max
            or UInt64(self.max_depth) > u32_max
            or UInt64(self.sample_offset) > u32_max
            or UInt64(self.sample_sequence_length) > u32_max
        ):
            raise Error("render settings exceed the 32-bit sampling contract")

        var pixel_count = UInt64(self.image_width) * UInt64(self.image_height)
        if pixel_count > u32_max / UInt64(self.samples_per_pixel):
            raise Error("render requires more than 2^32-1 sample paths")
        if self.sampler == .z_sobol:
            var resolution_bits = zsobol_log2_samples(
                UInt32(max(self.image_width, self.image_height))
            )
            var sample_bits = zsobol_log2_samples(
                UInt32(self.sample_sequence_length)
            )
            if 2 * resolution_bits + sample_bits > 52:
                raise Error("Z-Sobol pixel/sample index exceeds 52 bits")


struct SamplingConfig[
    texture_data_origin: MutOrigin,
    texture_camera_origin: ImmOrigin,
    filter_origin: ImmOrigin,
](DevicePassable, ImplicitlyCopyable, Writable):
    """Compact CPU/GPU description of one batch in a pixel sample sequence."""

    var seed: UInt64
    var sampler: Sampler
    var samples_per_pixel: UInt32
    var sample_offset: UInt32
    var sequence_length: UInt32
    var image_width: UInt32
    var image_height: UInt32
    var filter: FilterView[Self.filter_origin]
    var textures: TexturePathView[
        Self.texture_data_origin, Self.texture_camera_origin
    ]

    def __init__(
        out self: SamplingConfig[
            textures.data_origin, textures.camera_origin, filter.origin
        ],
        seed: UInt64,
        sampler: Sampler,
        samples_per_pixel: UInt32,
        sample_offset: UInt32,
        sequence_length: UInt32,
        image_width: UInt32,
        filter: FilterView[_],
        image_height: UInt32 = 1,
        *,
        textures: TexturePathView[_, _],
    ):
        self.seed = seed
        self.sampler = sampler
        self.samples_per_pixel = samples_per_pixel
        self.sample_offset = sample_offset
        self.sequence_length = sequence_length
        self.image_width = image_width
        self.image_height = image_height
        self.filter = filter
        self.textures = textures

    comptime device_type: AnyType = DeviceSamplingConfig

    def _to_device_type(
        self, mut encoder: Some[DeviceTypeEncoder], target: MutOpaquePointer[_]
    ):
        encoder.encode(self, target)

    @staticmethod
    def get_type_name() -> String:
        return "SamplingConfig"

    def with_textures(
        self, textures: TexturePathView[_, _]
    ) -> SamplingConfig[
        textures.data_origin, textures.camera_origin, Self.filter_origin
    ]:
        return SamplingConfig(
            self.seed,
            self.sampler,
            self.samples_per_pixel,
            self.sample_offset,
            self.sequence_length,
            self.image_width,
            self.filter,
            self.image_height,
            textures=textures,
        )

    def with_filter(
        self, filter: FilterView[_]
    ) -> SamplingConfig[
        Self.texture_data_origin, Self.texture_camera_origin, filter.origin
    ]:
        return SamplingConfig(
            self.seed,
            self.sampler,
            self.samples_per_pixel,
            self.sample_offset,
            self.sequence_length,
            self.image_width,
            filter,
            self.image_height,
            textures=self.textures,
        )

    def unsafe_device_view(self) -> DeviceSamplingConfig:
        """Build the concrete sampling value used at GPU submission boundaries.
        """
        return self.with_textures(
            self.textures.unsafe_device_view()
        ).with_filter(self.filter.unsafe_device_view())

    def __init__(
        out self: UntexturedSamplingConfig[ImmStaticOrigin],
        settings: RenderSettings,
    ):
        self = SamplingConfig(
            settings.rng_seed,
            settings.sampler,
            UInt32(settings.samples_per_pixel),
            UInt32(settings.sample_offset),
            UInt32(settings.sample_sequence_length),
            UInt32(settings.image_width),
            FilterView(settings.filter),
            UInt32(settings.image_height),
            textures=TexturePathView(),
        )


comptime UntexturedSamplingConfig[filter_origin: ImmOrigin] = SamplingConfig[
    MutUnsafeUntrackedOrigin, ImmStaticOrigin, filter_origin
]


comptime DeviceSamplingConfig = SamplingConfig[
    DeviceTexturePathView.data_origin,
    DeviceTexturePathView.camera_origin,
    DeviceFilterView.origin,
]


@fieldwise_init
struct RenderTimings(Copyable, Writable):
    var total_ns: Int
    var init_ns: Int
    var render_ns: Int
    var pixel_count: Int
    var sample_count: Int
    var max_depth: Int


struct RenderResult:
    var pixels: List[Color]
    var timings: RenderTimings
    var denoise_samples: Optional[DenoiseSampleBatch]

    def __init__(
        out self,
        var pixels: List[Color],
        timings: RenderTimings,
        var denoise_samples: Optional[DenoiseSampleBatch] = {},
    ):
        self.pixels = pixels^
        self.timings = timings.copy()
        self.denoise_samples = denoise_samples^
