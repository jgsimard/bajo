"""Shared CPU/SIMD/device mip filtering in normalized top-left image space."""

from std.math import abs, ceil, exp, floor, log2, sqrt
from std.utils.numerics import isfinite
from bajo.core import Vec3


__enum TextureFilter(Equatable, ImplicitlyCopyable, Writable):
    case point
    case bilinear
    case trilinear
    case ewa

    def value(self) -> UInt32:
        return UInt32(self._get_enum_discriminant())

    def __init__(out self, value: UInt32):
        match Int(value):
            case 0:
                self = Self.point
            case 1:
                self = Self.bilinear
            case 2:
                self = Self.trilinear
            case _:
                self = Self.ewa


__enum TextureWrap(Equatable, ImplicitlyCopyable, Writable):
    case repeat
    case clamp
    case black

    def value(self) -> UInt32:
        return UInt32(self._get_enum_discriminant())

    def __init__(out self, value: UInt32):
        match Int(value):
            case 0:
                self = Self.repeat
            case 1:
                self = Self.clamp
            case _:
                self = Self.black


struct TextureSampling(TrivialRegisterPassable):
    var filter: TextureFilter
    var wrap: TextureWrap
    var max_anisotropy: Float32

    def __init__(
        out self,
        filter: TextureFilter = .bilinear,
        wrap: TextureWrap = .repeat,
        max_anisotropy: Float32 = 8,
    ):
        self.filter = filter
        self.wrap = wrap
        self.max_anisotropy = max_anisotropy

    def validate(self) raises:
        if not isfinite(self.max_anisotropy) or self.max_anisotropy < 1:
            raise Error("texture maxanisotropy must be finite and at least one")

    def coordinates[
        width: SIMDLength
    ](self, u: SIMD[.float32, width], v: SIMD[.float32, width]) -> Tuple[
        SIMD[.float32, width], SIMD[.float32, width]
    ]:
        if self.wrap == .repeat:
            return (u - floor(u), 1 - (v - floor(v)))
        return (u, 1 - v)


@fieldwise_init
struct TextureFootprint[width: SIMDLength = 1](
    TrivialRegisterPassable, Writable
):
    var dudx: SIMD[.float32, Self.width]
    var dvdx: SIMD[.float32, Self.width]
    var dudy: SIMD[.float32, Self.width]
    var dvdy: SIMD[.float32, Self.width]

    @staticmethod
    def point() -> Self:
        return Self(0, 0, 0, 0)

    def scale(self, u: Float32, v: Float32) -> Self:
        return Self(self.dudx * u, self.dvdx * v, self.dudy * u, self.dvdy * v)

    def get(self, lane: Int) -> TextureFootprint[1]:
        return TextureFootprint[1](
            self.dudx[lane], self.dvdx[lane], self.dudy[lane], self.dvdy[lane]
        )

    def set(mut self, lane: Int, value: TextureFootprint[1]):
        self.dudx[lane] = value.dudx
        self.dvdx[lane] = value.dvdx
        self.dudy[lane] = value.dudy
        self.dvdy[lane] = value.dvdy

    @staticmethod
    def select(
        active: SIMD[.bool, Self.width], first: Self, second: Self
    ) -> Self:
        return Self(
            active.select(first.dudx, second.dudx),
            active.select(first.dvdx, second.dvdx),
            active.select(first.dudy, second.dudy),
            active.select(first.dvdy, second.dvdy),
        )

    def masked(self, active: SIMD[.bool, Self.width]) -> Self:
        return Self(
            active.select(self.dudx, 0),
            active.select(self.dvdx, 0),
            active.select(self.dudy, 0),
            active.select(self.dvdy, 0),
        )

    def scale_lanes(
        self, u: SIMD[.float32, Self.width], v: SIMD[.float32, Self.width]
    ) -> Self:
        return Self(self.dudx * u, self.dvdx * v, self.dudy * u, self.dvdy * v)


@fieldwise_init
struct MipDimensions[length: SIMDLength](TrivialRegisterPassable):
    var width: SIMD[.int32, Self.length]
    var height: SIMD[.int32, Self.length]


trait TexturePyramid:
    """Addressing and storage are supplied by the host or device reader."""

    def level_count(self) -> Int:
        ...

    def dimensions[
        width: SIMDLength
    ](self, level: SIMD[.int32, width]) -> MipDimensions[width]:
        ...

    def texel[
        width: SIMDLength
    ](
        self,
        level: SIMD[.int32, width],
        x: SIMD[.int32, width],
        y: SIMD[.int32, width],
    ) -> Vec3[.float32, .WORLD, width]:
        ...


def image_coordinates[
    width: SIMDLength
](
    x: SIMD[.int32, width],
    y: SIMD[.int32, width],
    w: SIMD[.int32, width],
    h: SIMD[.int32, width],
    environment: Bool,
    wrap: TextureWrap = .repeat,
) -> Tuple[SIMD[.int32, width], SIMD[.int32, width]]:
    if environment:
        var px = ((x % (2 * w)) + 2 * w) % (2 * w)
        var sx = px.ge(w).select(2 * w - 1 - px, px)
        var py = px.ge(w).select(h - 1 - y, y)
        py = ((py % (2 * h)) + 2 * h) % (2 * h)
        var sy = py.ge(h).select(2 * h - 1 - py, py)
        sx = py.ge(h).select(w - 1 - sx, sx)
        return (sx, sy)
    if wrap != .repeat:
        return (x.clamp(0, w - 1), y.clamp(0, h - 1))
    return (((x % w) + w) % w, ((y % h) + h) % h)


def _bilinear[
    width: SIMDLength
](
    texture: Some[TexturePyramid],
    level: SIMD[.int32, width],
    u: SIMD[.float32, width],
    v: SIMD[.float32, width],
) -> Vec3[.float32, .WORLD, width]:
    var dimensions = texture.dimensions(level)
    var x = u * dimensions.width.cast[.float32]() - 0.5
    var y = v * dimensions.height.cast[.float32]() - 0.5
    var fx = floor(x)
    var fy = floor(y)
    var dx = x - fx
    var dy = y - fy
    var ix = fx.cast[.int32]()
    var iy = fy.cast[.int32]()
    var top = (
        texture.texel(level, ix, iy) * (1 - dx)
        + texture.texel(level, ix + 1, iy) * dx
    )
    var bottom = (
        texture.texel(level, ix, iy + 1) * (1 - dx)
        + texture.texel(level, ix + 1, iy + 1) * dx
    )
    return top * (1 - dy) + bottom * dy


def _ewa[
    width: SIMDLength
](
    texture: Some[TexturePyramid],
    level: SIMD[.int32, width],
    u: SIMD[.float32, width],
    v: SIMD[.float32, width],
    covariance_x: SIMD[.float32, width],
    covariance_xy: SIMD[.float32, width],
    covariance_y: SIMD[.float32, width],
) -> Vec3[.float32, .WORLD, width]:
    var base = texture.dimensions(SIMD[.int32, width](0))
    var dimensions = texture.dimensions(level)
    var coarse = level.ge(Int32(texture.level_count() - 1))
    var scale_x = (
        dimensions.width.cast[.float32]() / base.width.cast[.float32]()
    )
    var scale_y = (
        dimensions.height.cast[.float32]() / base.height.cast[.float32]()
    )
    var xx = coarse.select(Float32(0), covariance_x * scale_x * scale_x) + 1
    var xy = coarse.select(Float32(0), covariance_xy * scale_x * scale_y)
    var yy = coarse.select(Float32(0), covariance_y * scale_y * scale_y) + 1
    var determinant = xx * yy - xy * xy
    var a = yy / determinant
    var b = -2 * xy / determinant
    var c = xx / determinant
    var center_x = u * dimensions.width.cast[.float32]() - 0.5
    var center_y = v * dimensions.height.cast[.float32]() - 0.5
    var floor_x = floor(center_x)
    var floor_y = floor(center_y)
    var fraction_x = center_x - floor_x
    var fraction_y = center_y - floor_y
    var origin_x = floor_x.cast[.int32]()
    var origin_y = floor_y.cast[.int32]()
    var x0 = ceil(fraction_x - sqrt(xx)).cast[.int32]()
    var x1 = floor(fraction_x + sqrt(xx)).cast[.int32]()
    var y0 = ceil(fraction_y - sqrt(yy)).cast[.int32]()
    var y1 = floor(fraction_y + sqrt(yy)).cast[.int32]()
    var sum = Vec3[.float32, .WORLD, width](0)
    var total = SIMD[.float32, width](0)
    var edge_weight = exp(SIMD[.float32, width](-2))
    for y in range(Int(y0.reduce_min()), Int(y1.reduce_max()) + 1):
        var offset_y = Float32(y) - fraction_y
        for x in range(Int(x0.reduce_min()), Int(x1.reduce_max()) + 1):
            var offset_x = Float32(x) - fraction_x
            var radius2 = (
                a * offset_x * offset_x
                + b * offset_x * offset_y
                + c * offset_y * offset_y
            )
            var active = radius2.lt(1)
            if not active.reduce_or():
                continue
            var weight = active.select(exp(-2 * radius2) - edge_weight, 0)
            sum += (
                texture.texel(level, origin_x + Int32(x), origin_y + Int32(y))
                * weight
            )
            total += weight
    return sum / total.gt(0).select(total, 1)


def sample_texture[
    width: SIMDLength
](
    texture: Some[TexturePyramid],
    u: SIMD[.float32, width],
    v: SIMD[.float32, width],
    footprint: TextureFootprint[width],
    filter: TextureFilter = .ewa,
    max_anisotropy: Float32 = 8,
) -> Vec3[.float32, .WORLD, width]:
    """Filter an addressed image pyramid; derivatives are UV per image pixel.

    EWA clamps the ellipse's minor eigenvalue, preserving its orientation, and
    blends adjacent mip levels. A missing footprint falls back to bilinear.
    Nonfinite footprints conservatively use the coarsest level.
    """
    var valid_uv = isfinite(u) & isfinite(v)
    var safe_u = valid_uv.select(u, 0)
    var safe_v = valid_uv.select(v, 0)
    var level0 = SIMD[.int32, width](0)
    var dimensions = texture.dimensions(level0)
    var result: Vec3[.float32, .WORLD, width]
    if texture.level_count() == 1:
        if filter == .point:
            result = texture.texel(
                level0,
                floor(safe_u * dimensions.width.cast[.float32]()).cast[
                    .int32
                ](),
                floor(safe_v * dimensions.height.cast[.float32]()).cast[
                    .int32
                ](),
            )
        else:
            result = _bilinear(texture, level0, safe_u, safe_v)
    else:
        var dxu = footprint.dudx * dimensions.width.cast[.float32]()
        var dxv = footprint.dvdx * dimensions.height.cast[.float32]()
        var dyu = footprint.dudy * dimensions.width.cast[.float32]()
        var dyv = footprint.dvdy * dimensions.height.cast[.float32]()
        var xx = dxu * dxu + dyu * dyu
        var xy = dxu * dxv + dyu * dyv
        var yy = dxv * dxv + dyv * dyv
        var finite = isfinite(xx) & isfinite(xy) & isfinite(yy)
        xx = finite.select(xx, 0)
        xy = finite.select(xy, 0)
        yy = finite.select(yy, 0)
        var middle = 0.5 * (xx + yy)
        var difference = 0.5 * (xx - yy)
        var radius = sqrt(difference * difference + xy * xy)
        finite &= isfinite(radius) & isfinite(middle)
        var major = max(middle + radius, 0)
        var minor = max(middle - radius, 0)
        var anisotropy = max(max_anisotropy, 1)
        minor = max(minor, major / (anisotropy * anisotropy))
        var safe_radius = radius.gt(0).select(radius, 1)
        var orientation_x = 0.5 + 0.5 * difference / safe_radius
        var orientation_xy = 0.5 * xy / safe_radius
        xx = minor + (major - minor) * orientation_x
        xy = (major - minor) * orientation_xy
        yy = minor + (major - minor) * (1 - orientation_x)
        var length = sqrt(minor)
        if filter != .ewa:
            length = 2 * max(max(abs(dxu), abs(dxv)), max(abs(dyu), abs(dyv)))
        var lod = log2(max(length, 1))
        lod = finite.select(lod, Float32(texture.level_count() - 1))
        lod = lod.clamp(0, Float32(texture.level_count() - 1))
        var low = floor(lod).cast[.int32]()
        var high = min(low + 1, Int32(texture.level_count() - 1))
        var blend = lod - low.cast[.float32]()
        if filter == .point:
            var size = texture.dimensions(low)
            result = texture.texel(
                low,
                floor(safe_u * size.width.cast[.float32]()).cast[.int32](),
                floor(safe_v * size.height.cast[.float32]()).cast[.int32](),
            )
        elif filter == .bilinear:
            result = _bilinear(texture, low, safe_u, safe_v)
        elif filter == .trilinear:
            result = (
                _bilinear(texture, low, safe_u, safe_v) * (1 - blend)
                + _bilinear(texture, high, safe_u, safe_v) * blend
            )
        else:
            # Avoid nonfinite arithmetic even in lanes using the coarsest mip.
            xx = finite.select(xx, 0)
            xy = finite.select(xy, 0)
            yy = finite.select(yy, 0)
            result = (
                _ewa(texture, low, safe_u, safe_v, xx, xy, yy) * (1 - blend)
                + _ewa(texture, high, safe_u, safe_v, xx, xy, yy) * blend
            )
            var degenerate = major.le(1e-12) & finite
            if degenerate.reduce_or():
                result = Vec3.select(
                    degenerate,
                    _bilinear(texture, level0, safe_u, safe_v),
                    result,
                )
    return Vec3.select(valid_uv, result, Vec3[.float32, .WORLD, width](0))
