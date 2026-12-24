"""Reconstruction filters and PBRT's tabulated Gaussian importance sampler.

Algorithm reference: pbrt-v4 filters.h/.cpp and util/sampling.h (Apache-2.0).
The Gaussian table uses the authored radius at int(32 * radius) cells per axis.
"""
from std.memory import MutOpaquePointer

from layout import TileTensor, row_major
from max.gpu.host import DeviceBuffer, DeviceContext
from bajo.gpu.buffers import upload_list
from std.builtin.device_passable import DevicePassable, DeviceTypeEncoder
from std.math import abs, exp, pi, sqrt
from std.utils.numerics import isfinite


struct ReconstructionFilter(
    Copyable, DevicePassable, TrivialRegisterPassable, Writable
):
    comptime BOX = UInt32(0)
    comptime GAUSSIAN = UInt32(1)
    comptime TRIANGLE = UInt32(2)
    var kind: UInt32
    var x_radius: Float32
    var y_radius: Float32
    var sigma: Float32

    def __init__(
        out self,
        kind: UInt32 = 0,
        x_radius: Float32 = 0.5,
        y_radius: Float32 = 0.5,
        sigma: Float32 = 0.5,
    ):
        self.kind = kind
        self.x_radius = x_radius
        self.y_radius = y_radius
        self.sigma = sigma

    @staticmethod
    def gaussian(
        x_radius: Float32 = 1.5, y_radius: Float32 = 1.5, sigma: Float32 = 0.5
    ) -> Self:
        return Self(Self.GAUSSIAN, x_radius, y_radius, sigma)

    @staticmethod
    def triangle(x_radius: Float32 = 2, y_radius: Float32 = 2) -> Self:
        return Self(Self.TRIANGLE, x_radius, y_radius)

    comptime device_type: AnyType = Self

    def _to_device_type(
        self, mut encoder: Some[DeviceTypeEncoder], target: MutOpaquePointer[_]
    ):
        encoder.encode(self, target)

    @staticmethod
    def get_type_name() -> String:
        return "ReconstructionFilter"

    def matches(self, other: Self) -> Bool:
        return (
            self.kind == other.kind
            and self.x_radius == other.x_radius
            and self.y_radius == other.y_radius
            and self.sigma == other.sigma
        )

    def validate(self) raises:
        if self.kind > Self.TRIANGLE:
            raise Error("unsupported reconstruction filter")
        if (
            not isfinite(self.x_radius)
            or not isfinite(self.y_radius)
            or self.x_radius <= 0
            or self.y_radius <= 0
        ):
            raise Error("filter radii must be finite and positive")
        if self.kind == Self.GAUSSIAN:
            if not isfinite(self.sigma) or self.sigma <= 0:
                raise Error("Gaussian sigma must be finite and positive")
            if self.x_radius < 1.0 / 32.0 or self.y_radius < 1.0 / 32.0:
                raise Error(
                    "Gaussian radii must provide at least one PBRT table cell"
                )
            if Float64(self.x_radius) * 32 > Float64(Int32.max) or Float64(
                self.y_radius
            ) * 32 > Float64(Int32.max):
                raise Error("Gaussian table exceeds 32-bit dimensions")

    def evaluate(self, x: Float32, y: Float32) -> Float32:
        if self.kind == Self.BOX:
            return (
                1.0 if abs(x) <= self.x_radius
                and abs(y) <= self.y_radius else 0.0
            )
        if self.kind == Self.TRIANGLE:
            return max(self.x_radius - abs(x), 0) * max(
                self.y_radius - abs(y), 0
            )
        var norm = 1 / (self.sigma * sqrt(Float32(2 * pi)))
        var denominator = 2 * self.sigma * self.sigma
        var gx = norm * (
            exp(-x * x / denominator)
            - exp(-self.x_radius * self.x_radius / denominator)
        )
        var gy = norm * (
            exp(-y * y / denominator)
            - exp(-self.y_radius * self.y_radius / denominator)
        )
        return max(gx, 0) * max(gy, 0)


@fieldwise_init
struct FilterSample[width: SIMDLength](TrivialRegisterPassable):
    # Film positions relative to the lower corner of the requested pixel.
    var pixel_u: SIMD[.float32, Self.width]
    var pixel_v: SIMD[.float32, Self.width]
    var weight: SIMD[.float32, Self.width]


struct FilterView[origin: ImmOrigin](
    DevicePassable, ImplicitlyCopyable, Writable
):
    var config: ReconstructionFilter
    var data: Optional[ImmPointer[Float32, Self.origin]]
    var nx: Int32
    var ny: Int32

    def __init__(
        out self: FilterView[type_of(data.value()).origin],
        config: ReconstructionFilter,
        data: Optional[ImmPointer[Float32, _]],
        nx: Int32,
        ny: Int32,
    ):
        self.config = config
        self.data = data
        self.nx = nx
        self.ny = ny

    def __init__(
        out self: FilterView[ImmStaticOrigin], config: ReconstructionFilter
    ):
        self.config = config
        self.data = None
        self.nx = 0
        self.ny = 0

    def __init__(out self: FilterView[ImmStaticOrigin]):
        self = FilterView(ReconstructionFilter())

    comptime device_type: AnyType = DeviceFilterView

    def _to_device_type(
        self, mut encoder: Some[DeviceTypeEncoder], target: MutOpaquePointer[_]
    ):
        encoder.encode(self, target)

    @staticmethod
    def get_type_name() -> String:
        return "FilterView"

    def unsafe_device_view(self) -> DeviceFilterView:
        """Build a GPU ABI value; retain the table owner until work completes.
        """
        var data = Optional[ImmPointer[Float32, DeviceFilterView.origin]]()
        if self.data:
            data = self.data.value().unsafe_origin_cast[
                DeviceFilterView.origin
            ]()
        return DeviceFilterView(self.config, data, self.nx, self.ny)

    def _cell(
        self, cdf: TileTensor[.float32, _, _], count: Int, u: Float32
    ) -> Int:
        var lo = 0
        var hi = count
        while lo + 1 < hi:
            var mid = (lo + hi) // 2
            if cdf[mid] <= u:
                lo = mid
            else:
                hi = mid
        return lo

    def _position(
        self,
        cdf: TileTensor[.float32, _, _],
        cell: Int,
        count: Int,
        u: Float32,
        radius: Float32,
    ) -> Float32:
        var low = cdf[cell]
        var delta = cdf[cell + 1] - low
        var t = (
            Float32(cell) + (u - low) / (delta if delta > 0 else 1)
        ) / Float32(count)
        return 0.5 + (1 - t) * (-radius) + t * radius

    def _cell_packet[
        width: SIMDLength
    ](
        self,
        data: ImmPointer[Float32, _],
        bases: SIMD[.int, width],
        count: Int,
        u: SIMD[.float32, width],
    ) -> SIMD[.int, width]:
        var lo = SIMD[.int, width](0)
        var hi = SIMD[.int, width](count)
        var active = (lo + 1).lt(hi)
        while active.reduce_or():
            var mid = (lo + hi) >> 1
            var lower = data.unsafe_gather(bases + mid).le(u)
            lo = (active & lower).select(mid, lo)
            hi = (active & ~lower).select(mid, hi)
            active = (lo + 1).lt(hi)
        return lo

    def _position_packet[
        width: SIMDLength
    ](
        self,
        data: ImmPointer[Float32, _],
        bases: SIMD[.int, width],
        cells: SIMD[.int, width],
        count: Int,
        u: SIMD[.float32, width],
        radius: Float32,
    ) -> SIMD[.float32, width]:
        var low = data.unsafe_gather(bases + cells)
        var delta = data.unsafe_gather(bases + cells + 1) - low
        var t = (
            cells.cast[.float32]() + (u - low) / delta.gt(0).select(delta, 1)
        ) / Float32(count)
        return 0.5 + (1 - t) * (-radius) + t * radius

    def _sample_gaussian_packet[
        width: SIMDLength
    ](self, u: SIMD[.float32, width], v: SIMD[.float32, width]) -> FilterSample[
        width
    ]:
        var nx = Int(self.nx)
        var ny = Int(self.ny)
        var rows = ny + 2
        var conditional = rows + ny
        var values = conditional + ny * (nx + 1)
        var data = self.data.value()
        var marginal = SIMD[.int, width](1)
        var y = self._cell_packet(data, marginal, ny, v)
        var row_cdfs = conditional + y * (nx + 1)
        var x = self._cell_packet(data, row_cdfs, nx, u)
        var pixel_u = self._position_packet(
            data, row_cdfs, x, nx, u, self.config.x_radius
        )
        var pixel_v = self._position_packet(
            data, marginal, y, ny, v, self.config.y_radius
        )
        var f = data.unsafe_gather(values + y * nx + x)
        var row = data.unsafe_gather(rows + y)
        var total = SIMD[.float32, width](data.unsafe_offset(0)[])
        var valid = row.gt(0) & total.gt(0)
        var safe_row = valid.select(row, 1)
        var safe_total = valid.select(total, 1)
        var pdf = valid.select((f / safe_row) * (safe_row / safe_total), 0)
        var positive = pdf.gt(0)
        var weight = positive.select(f / positive.select(pdf, 1), 0)
        return FilterSample[width](pixel_u, pixel_v, weight)

    def sample[
        width: SIMDLength
    ](self, u: SIMD[.float32, width], v: SIMD[.float32, width]) -> FilterSample[
        width
    ]:
        var rx = self.config.x_radius
        var ry = self.config.y_radius
        if self.config.kind == ReconstructionFilter.BOX:
            return FilterSample[width](
                u if rx == 0.5 else 0.5 + (1 - u) * (-rx) + u * rx,
                v if ry == 0.5 else 0.5 + (1 - v) * (-ry) + v * ry,
                1,
            )
        if self.config.kind == ReconstructionFilter.TRIANGLE:
            var x = u.lt(0.5).select(sqrt(2 * u) - 1, 1 - sqrt(2 * (1 - u)))
            var y = v.lt(0.5).select(sqrt(2 * v) - 1, 1 - sqrt(2 * (1 - v)))
            return FilterSample[width](0.5 + rx * x, 0.5 + ry * y, 1)
        debug_assert["safe"](
            self.nx > 0 and self.ny > 0,
            "Gaussian sampler tables must be prepared before use",
        )
        comptime if width > 1:
            return self._sample_gaussian_packet(u, v)
        var result = FilterSample[width](0, 0, 0)
        var nx = Int(self.nx)
        var ny = Int(self.ny)
        var rows = 1 + ny + 1
        var conditional = rows + ny
        var values = conditional + ny * (nx + 1)
        var data = self.data.value()
        var marginal = TileTensor(
            ptr=data.unsafe_offset(1), layout=row_major(ny + 1)
        )
        var cdfs = TileTensor(
            ptr=data.unsafe_offset(conditional), layout=row_major(ny, nx + 1)
        )
        var weights = TileTensor(
            ptr=data.unsafe_offset(values), layout=row_major(ny, nx)
        )
        var total = data.unsafe_offset(0)[]
        for lane in range(Int(width)):
            var y = self._cell(marginal, ny, v[lane])
            var cdf = cdfs[y, :]
            var x = self._cell(cdf, nx, u[lane])
            result.pixel_u[lane] = self._position(cdf, x, nx, u[lane], rx)
            result.pixel_v[lane] = self._position(marginal, y, ny, v[lane], ry)
            var f = weights[y, x]
            var row = data.unsafe_offset(rows + y)[]
            var pdf = (f / row) * (row / total) if row > 0 and total > 0 else 0
            result.weight[lane] = f / pdf if pdf > 0 else 0
        return result


struct FilterSampler:
    """Packed filter tables owned by a CPU or GPU device context."""

    var config: ReconstructionFilter
    var data: Optional[DeviceBuffer[.float32]]
    var nx: Int32
    var ny: Int32

    def __init__(
        out self, ctx: DeviceContext[_], config: ReconstructionFilter
    ) raises:
        config.validate()
        self.config = config
        self.nx = 0
        self.ny = 0
        self.data = {}
        if config.kind != ReconstructionFilter.GAUSSIAN:
            return
        var nx = Int(32 * config.x_radius)
        var ny = Int(32 * config.y_radius)
        self.nx = Int32(nx)
        self.ny = Int32(ny)
        var rows = ny + 2
        var conditional = rows + ny
        var values = conditional + ny * (nx + 1)
        var words = List[Float32](length=values + nx * ny, fill=0)
        var data = TileTensor(words, row_major(len(words)))
        var cdfs = TileTensor(
            ptr=data.ptr_at_offset((conditional,)), layout=row_major(ny, nx + 1)
        )
        var weights = TileTensor(
            ptr=data.ptr_at_offset((values,)), layout=row_major(ny, nx)
        )
        for y in range(ny):
            var ty = (Float32(y) + 0.5) / Float32(ny)
            var py = (1 - ty) * (-config.y_radius) + ty * config.y_radius
            for x in range(nx):
                var tx = (Float32(x) + 0.5) / Float32(nx)
                var px = (1 - tx) * (-config.x_radius) + tx * config.x_radius
                var f = config.evaluate(px, py)
                weights[y, x] = f
                cdfs[y, x + 1] = cdfs[y, x] + f * (
                    2 * config.x_radius
                ) / Float32(nx)
            var integral = cdfs[y, nx]
            data[rows + y] = integral
            for x in range(1, nx + 1):
                cdfs[y, x] = cdfs[y, x] / integral if integral > 0 else Float32(
                    x
                ) / Float32(nx)
            data[1 + y + 1] = data[1 + y] + integral * (
                2 * config.y_radius
            ) / Float32(ny)
        data[0] = data[1 + ny]
        if not isfinite(data[0]) or data[0] <= 0:
            raise Error("Gaussian filter has no finite positive table mass")
        for y in range(1, ny + 1):
            data[1 + y] /= data[0]
        self.data = Optional(upload_list(ctx, words))

    def update(
        mut self, ctx: DeviceContext[_], config: ReconstructionFilter
    ) raises:
        if not self.config.matches(config):
            self = Self(ctx, config)

    def view(self) -> FilterView[origin_of(self.data.value())]:
        """Borrow the table while retaining its owner's lifetime."""
        var data = Optional[ImmPointer[Float32, origin_of(self.data.value())]]()
        if self.data:
            data = self.data.value().unsafe_ptr().as_imm()
        return FilterView(self.config, data, self.nx, self.ny)


comptime DeviceFilterView = FilterView[ImmUnsafeUntrackedOrigin]
