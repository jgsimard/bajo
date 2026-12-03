import std.os.path
from max.algorithm import parallelize
from std.bit import count_trailing_zeros, pop_count
from std.math import abs, sqrt, pow
from std.utils.numerics import isfinite
from std.memory import pack_bits, bitcast
from std.sys import num_logical_cores, simd_width_of
from .errors import PbrtError, PbrtSource
from .objects import (
    _ObjectBindings,
    _ObjectDefinition,
    _ObjectMesh,
    _ObjectSphere,
    _ObjectUse,
    _sphere_scale,
)
from bajo.core.random import Sampler

from bajo.core.camera import Camera
from bajo.core import AABB, Affine3f32, Point3f32, Vec3f32, Mat, Frame, length
from bajo.core.utils import degrees_to_radians
from bajo.parser.number import (
    parse_f32_fast_at,
    parse_int_f32 as _parse_int_f32,
)
from bajo.parser.ply.pack import (
    _pack_ply_mesh,
    _remove_degenerate_triangles,
    _PackedPlyMesh,
)

from bajo.core.color import Color
from bajo.rt.render_types import RenderSettings
from bajo.core.image import ImageTexture
from bajo.core.color import srgb_to_linear
from bajo.core.texture_filter import TextureFilter, TextureWrap, TextureSampling
from bajo.rt.material_types import (
    PrimitiveId,
    Environment,
    Integrator,
    NO_TEXTURE,
    SurfaceId,
)
from bajo.rt.scene_data import SceneBuilder, SceneData
from bajo.rt.media import SceneMedia
from bajo.rt.opacity import Opacity
from std.builtin.globals import global_constant
from bajo.core.cie_data import CIE_XYZ
from bajo.core.colorimetry import XYZ_TO_SRGB_MATRIX
from bajo.rt.emission import AreaEmitter
from bajo.rt.spectrum_sources import SpectrumSource, NO_SPECTRUM
from bajo.rt.film import FilmResponse
from bajo.rt.delta_lights import DeltaLight
from std.math import cos, pi
from bajo.rt.filter import ReconstructionFilter
from bajo.rt.scene_description import SceneDescription

from bajo.parser.asset_loader import AssetLoader, PathAssetLoader
from bajo.parser.pbrt.spectrum import _named_optical_constant, _blackbody_rgb
from bajo.parser.pbrt.spectrum import _load_named_optical_spectrum
from bajo.core.spectrum import PiecewiseLinearSpectrum


comptime _Transform = Affine3f32[.LOCAL, .WORLD]
comptime _LocalTransform = Affine3f32[.LOCAL, .LOCAL]
comptime _PointL = Point3f32[.LOCAL]
comptime _PointW = Point3f32[.WORLD]
comptime _VecL = Vec3f32[.LOCAL]
comptime _VecW = Vec3f32[.WORLD]


@fieldwise_init
struct _Token[origin: ImmOrigin]:
    var value: StringSpan[Self.origin]
    var quoted: Bool
    var line: Int


struct _Lexer[origin: ImmOrigin]:
    var source: PbrtSource
    var bytes: ImmSpan[UInt8, Self.origin]
    var pos: Int
    var line: Int
    var _block_begin: Int
    var _block_end: Int
    var _delimiters: UInt64
    var _quotes: UInt64
    var _newlines: UInt64

    def __init__(
        out self,
        bytes: ImmSpan[UInt8, Self.origin],
        source: PbrtSource = PbrtSource("", 1, "input"),
    ):
        self.source = source.copy()
        self.bytes = bytes
        self.pos = 0
        self.line = 1
        self._block_begin = 0
        self._block_end = 0
        self._delimiters = 0
        self._quotes = 0
        self._newlines = 0

    def _refill(mut self) -> Bool:
        # Each byte block is classified once, then its masks serve several
        # short tokens. The final partial block uses the scalar scanner.
        comptime width = min(simd_width_of[UInt8](), 64)
        if len(self.bytes) - self.pos < width:
            return False
        var block = (
            self.bytes.unsafe_ptr()
            .unsafe_offset(self.pos)
            .unsafe_load[width=width, alignment=1]()
        )
        var spaces = (
            block.eq(UInt8(9))
            | block.eq(UInt8(10))
            | block.eq(UInt8(13))
            | block.eq(UInt8(32))
        )
        self._delimiters = UInt64(
            pack_bits(
                spaces
                | block.eq(UInt8(35))
                | block.eq(UInt8(91))
                | block.eq(UInt8(93))
            )
        )
        self._quotes = UInt64(pack_bits(block.eq(UInt8(34))))
        self._newlines = UInt64(pack_bits(block.eq(UInt8(10))))
        self._block_begin = self.pos
        self._block_end = self.pos + width
        return True

    @staticmethod
    @inline(.always)
    def _prefix_mask(count: Int) -> UInt64:
        return ~UInt64(0) >> UInt64(64 - count) if count else UInt64(0)

    def _skip_comment(mut self):
        while self.pos < len(self.bytes):
            if self.pos < self._block_end or self._refill():
                var bits = self._newlines >> UInt64(
                    self.pos - self._block_begin
                )
                var count = min(
                    self._block_end - self.pos, Int(count_trailing_zeros(bits))
                )
                self.pos += count
                if self.pos < self._block_end:
                    self.pos += 1
                    self.line += 1
                    return
            else:
                var c = self.bytes.unsafe_get(self.pos)
                self.pos += 1
                if c == UInt8(10):
                    self.line += 1
                    return

    @inline(.always)
    def _scan_token_end(mut self, quoted: Bool):
        while self.pos < len(self.bytes):
            if self.pos < self._block_end or self._refill():
                var offset = UInt64(self.pos - self._block_begin)
                var bits = (
                    self._quotes if quoted else self._delimiters
                ) >> offset
                var count = min(
                    self._block_end - self.pos, Int(count_trailing_zeros(bits))
                )
                if quoted:
                    self.line += Int(
                        pop_count(
                            (self._newlines >> offset)
                            & Self._prefix_mask(count)
                        )
                    )
                self.pos += count
                if self.pos < self._block_end:
                    return
            else:
                var c = self.bytes.unsafe_get(self.pos)
                if quoted:
                    if c == UInt8(34):
                        return
                    if c == UInt8(10):
                        self.line += 1
                elif (
                    c == UInt8(9)
                    or c == UInt8(10)
                    or c == UInt8(13)
                    or c == UInt8(32)
                    or c == UInt8(35)
                    or c == UInt8(91)
                    or c == UInt8(93)
                ):
                    return
                self.pos += 1

    @inline(.always)
    def _skip_space(mut self):
        # Whitespace runs between numeric tokens are usually one byte. Keep
        # that short path cheap; comments and token bodies use the SIMD masks.
        while self.pos < len(self.bytes):
            var c = self.bytes.unsafe_get(self.pos)
            if c == UInt8(35):
                self.pos += 1
                self._skip_comment()
            elif c == UInt8(10):
                self.pos += 1
                self.line += 1
            elif c == UInt8(9) or c == UInt8(13) or c == UInt8(32):
                self.pos += 1
            else:
                break

    def has_next(mut self) -> Bool:
        self._skip_space()
        return self.pos < len(self.bytes)

    def next_is_quoted(mut self) -> Bool:
        self._skip_space()
        return self.pos < len(self.bytes) and self.bytes.unsafe_get(
            self.pos
        ) == UInt8(34)

    @inline(.always)
    def next(mut self) raises PbrtError -> _Token[Self.origin]:
        self._skip_space()
        if self.pos >= len(self.bytes):
            raise PbrtError.invalid_input(
                "unexpected end of PBRT input",
                source=PbrtSource(
                    self.source.path, self.line, self.source.directive
                ),
            )

        var token_line = self.line
        var quoted = self.bytes.unsafe_get(self.pos) == UInt8(34)
        var first_char = self.bytes.unsafe_get(self.pos)
        if first_char == UInt8(91) or first_char == UInt8(93):
            var start = self.pos
            self.pos += 1
            return _Token(
                StringSpan[Self.origin](
                    unsafe_from_utf8=self.bytes[start : self.pos]
                ),
                False,
                token_line,
            )
        if quoted:
            self.pos += 1
            var start = self.pos
            self._scan_token_end(True)
            if self.pos < len(self.bytes):
                var value = StringSpan[Self.origin](
                    unsafe_from_utf8=self.bytes[start : self.pos]
                )
                self.pos += 1
                return _Token(value, True, token_line)
            raise PbrtError.invalid_input(
                t"unterminated PBRT string at line {token_line}",
                source=self.source,
            )

        var start = self.pos
        self._scan_token_end(False)
        return _Token(
            StringSpan[Self.origin](
                unsafe_from_utf8=self.bytes[start : self.pos]
            ),
            False,
            token_line,
        )


@fieldwise_init
struct _Parameter[origin: ImmOrigin](Copyable):
    var declaration: StringSpan[Self.origin]
    var begin: Int
    var count: Int
    var line: Int


struct _Parameters[origin: ImmOrigin]:
    var source: PbrtSource
    # One pool owns all value spans; token contents borrow the source text.
    var entries: List[_Parameter[Self.origin]]
    var tokens: List[StringSpan[Self.origin]]

    def __init__(out self, source: PbrtSource):
        self.source = source.copy()
        self.entries = {}
        self.tokens = {}

    def require_supported(
        self, context: Some[Writable], allowed: ImmSpan[String, _]
    ) raises PbrtError:
        """Reject unused declarations before loading assets or building shapes.
        """
        for index in range(len(self.entries)):
            ref entry = self.entries[index]
            var supported = False
            for declaration in allowed:
                supported |= entry.declaration == declaration
            if not supported:
                raise PbrtError.unsupported(
                    t"unsupported {context} parameter '{entry.declaration}'",
                    String(entry.declaration),
                    source=PbrtSource(
                        self.source.path, entry.line, self.source.directive
                    ),
                )
            for previous in range(index):
                if self.entries[previous].declaration == entry.declaration:
                    raise PbrtError.invalid_input(
                        t"duplicate PBRT parameter: {entry.declaration}",
                        source=PbrtSource(
                            self.source.path, entry.line, self.source.directive
                        ),
                    )
            var count = 1
            if entry.declaration.startswith(
                "rgb "
            ) or entry.declaration.startswith("color "):
                count = 3
            elif entry.declaration == "string materials":
                count = 2
            elif (
                entry.declaration.startswith("spectrum ")
                or entry.declaration.startswith("point")
                or entry.declaration.startswith("normal")
                or entry.declaration == "integer indices"
                or entry.declaration == "float uv"
                or entry.declaration == "float st"
            ):
                continue
            if entry.count != count:
                raise PbrtError.invalid_input(
                    (
                        t"invalid value count for PBRT parameter:"
                        t" {entry.declaration}"
                    ),
                    source=PbrtSource(
                        self.source.path, entry.line, self.source.directive
                    ),
                )
            if entry.declaration.startswith("bool "):
                var value = self.tokens[entry.begin]
                if value != "true" and value != "false":
                    raise PbrtError.invalid_input(
                        "PBRT bool parameter must be true or false",
                        source=PbrtSource(
                            self.source.path, entry.line, self.source.directive
                        ),
                    )

    def has(self, declaration: StringSpan) -> Bool:
        for entry in self.entries:
            if entry.declaration == declaration:
                return True
        return False

    def string(
        self, declaration: StringSpan
    ) -> Optional[StringSpan[Self.origin]]:
        for entry in self.entries:
            if entry.declaration == declaration and entry.count > 0:
                return self.tokens[entry.begin]
        return {}

    def string_or_empty(
        self, declaration: StringSpan
    ) -> StringSpan[Self.origin]:
        return self.string(declaration).or_else(StringSpan[Self.origin]())

    def f32(
        self, declaration: StringSpan, default: Float32
    ) raises PbrtError -> Float32:
        for entry in self.entries:
            if entry.declaration == declaration and entry.count > 0:
                var source = PbrtSource(
                    self.source.path, entry.line, self.source.directive
                )
                return _parse_f32(self.tokens[entry.begin], source=source)
        return default

    def integer(
        self, declaration: StringSpan, default: Int
    ) raises PbrtError -> Int:
        for entry in self.entries:
            if entry.declaration == declaration and entry.count > 0:
                var source = PbrtSource(
                    self.source.path, entry.line, self.source.directive
                )
                return _parse_integer(
                    self.tokens[entry.begin], "PBRT", source=source
                )
        return default

    def color(self, name: StringSpan, default: Color) raises PbrtError -> Color:
        for entry in self.entries:
            var declaration = entry.declaration
            if (
                declaration.startswith("rgb ") and declaration[byte=4:] == name
            ) or (
                declaration.startswith("color ")
                and declaration[byte=6:] == name
            ):
                var source = PbrtSource(
                    self.source.path, entry.line, self.source.directive
                )
                if entry.count != 3:
                    raise PbrtError.invalid_input(
                        "PBRT color parameter requires three values",
                        source=source,
                    )
                return Color(
                    _parse_f32(self.tokens[entry.begin], source=source),
                    _parse_f32(self.tokens[entry.begin + 1], source=source),
                    _parse_f32(self.tokens[entry.begin + 2], source=source),
                )
        return default

    def values(
        self, declaration: StringSpan
    ) -> ImmSpan[StringSpan[Self.origin], origin_of(self)]:
        for entry in self.entries:
            if entry.declaration == declaration:
                # The enclosing parameter set owns each entry's storage.
                return Span(
                    unsafe_ptr=self.tokens.unsafe_ptr()
                    .unsafe_offset(entry.begin)
                    .unsafe_origin_cast[origin_of(self)](),
                    length=entry.count,
                )
        return {}


struct _CameraOptions(Copyable):
    """Camera options shared by full-scene and camera-only parsing."""

    var source: PbrtSource
    var origin: _PointW
    var target: _PointW
    var up: _VecW
    var fov: Float32
    var lens_radius: Float32
    var focal_distance: Float32
    var image_width: Int
    var image_height: Int
    var transform: _Transform
    var camera_transform: _Transform
    var has_camera_transform: Bool
    var camera_declared: Bool
    var coordinate_systems: Dict[String, _Transform]

    def __init__(out self, source: PbrtSource):
        self.source = source.copy()
        self.origin = _PointW(0.0, 0.0, 5.0)
        self.target = _PointW(0.0, 0.0, 0.0)
        self.up = _VecW(0.0, 1.0, 0.0)
        self.fov = 45.0
        self.lens_radius = 0.0
        self.focal_distance = 1.0
        self.image_width = 640
        self.image_height = 480
        self.transform = _Transform.identity()
        self.camera_transform = _Transform.identity()
        self.has_camera_transform = False
        self.camera_declared = False
        self.coordinate_systems = {}

    def parse_look_at(mut self, mut lexer: _Lexer) raises PbrtError:
        self.source = lexer.source.copy()
        var values = _fixed_f32(lexer, 9)
        self.origin = _PointW(values[0], values[1], values[2])
        self.target = _PointW(values[3], values[4], values[5])
        self.up = _VecW(values[6], values[7], values[8])
        self.transform = self.transform.compose(
            _LocalTransform.from_look_at(
                _PointL(values[0], values[1], values[2]),
                _PointL(values[3], values[4], values[5]),
                _VecL(values[6], values[7], values[8]),
            )
        )
        if not self.camera_declared:
            self.camera_transform = self.transform.copy()
            self.has_camera_transform = True

    def parse_camera(mut self, mut lexer: _Lexer) raises PbrtError:
        self.source = lexer.source.copy()
        var kind = lexer.next().value
        if not kind == "perspective":
            raise PbrtError.unsupported(
                "only PBRT perspective cameras are supported",
                source=self.source,
            )
        var params = _parse_params(lexer)
        params.require_supported(
            "perspective camera",
            ["float fov", "float lensradius", "float focaldistance"],
        )
        self.fov = params.f32("float fov", 45.0)
        self.lens_radius = params.f32("float lensradius", 0.0)
        self.focal_distance = params.f32("float focaldistance", 1.0)
        self.camera_transform = self.transform.copy()
        self.has_camera_transform = True
        self.camera_declared = True
        var inverse = self.camera_transform.inverse()
        if not inverse.mask[0] or not inverse.inv.is_finite()[0]:
            raise PbrtError.invalid_input(
                "PBRT camera transform must be finite and invertible",
                source=self.source,
            )
        self.coordinate_systems["camera"] = inverse.inv.unsafe_convert_frames[
            .LOCAL, .WORLD
        ]()
        if not isfinite(self.fov) or self.fov <= 0.0 or self.fov >= 180.0:
            raise PbrtError.invalid_input(
                "perspective fov must be within (0, 180)", source=self.source
            )
        if (
            not isfinite(self.lens_radius)
            or self.lens_radius < 0.0
            or not isfinite(self.focal_distance)
            or self.focal_distance <= 0.0
        ):
            raise PbrtError.invalid_input(
                "camera lens radius and focal distance are invalid",
                source=self.source,
            )

    def coordinate_transform(
        self, name: String, *, source: PbrtSource
    ) raises PbrtError -> _Transform:
        if name not in self.coordinate_systems:
            raise PbrtError.invalid_input(
                t"unknown PBRT coordinate system: '{name}'", source=source
            )
        return _lookup(self.coordinate_systems, name, source=source)

    def to_camera(self) raises PbrtError -> Camera:
        try:
            var camera: Camera
            if self.has_camera_transform:
                # The parser's current-transform storage is relabeled at the
                # format boundary: a declared camera transform maps world to view.
                camera = Camera.from_world_to_camera(
                    self.camera_transform.unsafe_convert_frames[
                        .WORLD, .CAMERA
                    ](),
                    self.fov,
                    self.focal_distance,
                    positive_z_forward=True,
                )
            else:
                camera = Camera.from_vfov(
                    self.origin,
                    self.target,
                    self.up,
                    self.fov,
                    self.focal_distance,
                )
            camera.fit_fov_to_film(self.image_width, self.image_height)
            camera.set_lens_radius(self.lens_radius)
            return camera
        except error:
            raise PbrtError.invalid_input(error, source=self.source)


@fieldwise_init
struct _GraphicsState(Copyable):
    var transform: _Transform
    var surface: SurfaceId[1]
    var area_light: Bool
    var emission: Color
    var emission_two_sided: Bool
    var emission_spectrum: UInt32
    var reverse_orientation: Bool
    var medium_boundary: UInt32


__enum _ScopeKind(Equatable, ImplicitlyCopyable, Writable):
    case attribute
    case transform
    case object


@fieldwise_init
struct _Scope(Copyable):
    var kind: _ScopeKind
    var state: _GraphicsState
    var source: PbrtSource


struct _ImageOptions(Copyable):
    var sampling: TextureSampling
    var encoding: String
    var gamma: Float32

    def __init__(out self):
        self.sampling = TextureSampling()
        self.encoding = ""
        self.gamma = 1

    def load(
        self, loader: Some[AssetLoader], path: String
    ) raises -> ImageTexture:
        # The default loader chooses sRGB for PNG and linear for EXR. Custom
        # loaders may supply already-decoded linear samples through this API.
        var image = loader.read_image_texture(
            path
        ) if self.encoding == "" else loader.read_data_texture(path)
        if self.encoding == "srgb":
            for index in range(len(image.pixels)):
                image.pixels[index] = srgb_to_linear(image.pixels[index])
        elif self.encoding == "gamma":
            for index in range(len(image.pixels)):
                image.pixels[index] = pow(image.pixels[index], self.gamma)
        image.sampling = self.sampling
        return image^


def _imagemap_options(params: _Parameters) raises PbrtError -> _ImageOptions:
    var options = _ImageOptions()
    var filter = params.string_or_empty("string filter")
    match filter:
        case "" | "bilinear":
            options.sampling.filter = .bilinear
        case "point":
            options.sampling.filter = .point
        case "trilinear":
            options.sampling.filter = .trilinear
        case "ewa":
            options.sampling.filter = .ewa
        case _:
            raise PbrtError.unsupported(
                t"unsupported PBRT imagemap filter: {filter}",
                source=params.source,
            )
    var wrap = params.string_or_empty("string wrap")
    match wrap:
        case "" | "repeat":
            options.sampling.wrap = .repeat
        case "clamp":
            options.sampling.wrap = .clamp
        case "black":
            options.sampling.wrap = .black
        case _:
            raise PbrtError.unsupported(
                t"unsupported PBRT imagemap wrap: {wrap}", source=params.source
            )
    options.sampling.max_anisotropy = params.f32("float maxanisotropy", 8)
    try:
        options.sampling.validate()
    except error:
        raise PbrtError.invalid_input(error, source=params.source)
    var encoding = String(params.string_or_empty("string encoding")).lower()
    if encoding == "" or encoding == "linear" or encoding == "srgb":
        options.encoding = encoding
    elif encoding.startswith("gamma "):
        options.encoding = "gamma"
        options.gamma = _parse_f32(
            StringSpan(encoding)[byte=6:], source=params.source
        )
        if not isfinite(options.gamma) or options.gamma <= 0:
            raise PbrtError.invalid_input(
                "PBRT image gamma must be finite and positive",
                source=params.source,
            )
    else:
        raise PbrtError.unsupported(
            t"unsupported PBRT imagemap encoding: {encoding}",
            source=params.source,
        )
    return options^


struct _ColorTexture(Copyable):
    var scale: Color
    var image_index: UInt32
    var spectrum: UInt32

    def __init__(
        out self,
        scale: Color,
        image_index: UInt32,
        spectrum: UInt32 = NO_SPECTRUM,
    ):
        self.scale = scale
        self.image_index = image_index
        self.spectrum = spectrum


@fieldwise_init
struct _FloatTexture(Copyable):
    var scale: Float32
    var image_index: UInt32
    var u_scale: Float32
    var v_scale: Float32


@fieldwise_init
struct _PlyAsset(Copyable):
    var mesh_index: UInt32
    var bounds: AABB[.LOCAL]
    var reverse_orientation: Bool
    var opposite_index: Optional[UInt32]


struct _Builder(
    not Deinitable else "call finish() or abort() to consume the parser"
):
    var source: PbrtSource
    var scene: SceneBuilder
    var named_materials: Dict[String, SurfaceId[1]]
    var named_media: Dict[String, UInt32]
    var color_textures: Dict[String, _ColorTexture]
    var scalar_textures: Dict[String, _FloatTexture]
    var image_paths: List[String]
    var image_options: List[_ImageOptions]
    var image_indices: Dict[String, UInt32]
    var ply_assets: Dict[String, _PlyAsset]
    var ply_paths: List[String]
    var optical_indices: Dict[String, UInt32]
    var state: _GraphicsState
    var scopes: List[_Scope]
    var object_definitions: Dict[String, _ObjectDefinition]
    var object_uses: List[_ObjectUse]
    var object_name: String
    var object_definition: _ObjectDefinition
    var in_world: Bool
    var camera_options: _CameraOptions
    var image_width: Int
    var image_height: Int
    var samples_per_pixel: Int
    var sampler: Sampler
    var rng_seed: UInt64
    var max_depth: Int
    var integrator: Integrator
    var film: FilmResponse
    var output_filename: String
    var film_uses_cie1931: Bool
    var filter: ReconstructionFilter
    var has_environment: Bool

    def __init__(out self, source: PbrtSource):
        self.source = source.copy()
        self.scene = {}
        self.named_materials = {}
        self.named_media = {}
        self.color_textures = {}
        self.scalar_textures = {}
        self.image_paths = {}
        self.image_options = {}
        self.image_indices = {}
        self.ply_assets = {}
        self.ply_paths = {}
        self.optical_indices = {}
        var default_surface = self.scene.surfaces.add_lambertian(Color(0.5))
        self.state = _GraphicsState(
            _Transform.identity(),
            default_surface^,
            False,
            Color(0.0),
            False,
            NO_SPECTRUM,
            False,
            UInt32(0),
        )
        self.scopes = {}
        self.object_definitions = {}
        self.object_uses = {}
        self.object_name = ""
        self.object_definition = {}
        self.in_world = False
        self.camera_options = _CameraOptions(source)
        self.image_width = 640
        self.image_height = 480
        self.samples_per_pixel = 16
        self.sampler = .INDEPENDENT
        self.rng_seed = 2026
        self.max_depth = 5
        # PBRT path/volpath combine light and BSDF sampling with MIS. Bistro
        # has no participating media, so its default uses this surface path.
        self.integrator = .MIS
        self.scene.set_environment(Environment.black())
        self.film = {}
        self.output_filename = ""
        self.film_uses_cie1931 = True
        self.filter = ReconstructionFilter.gaussian()
        self.has_environment = False

    def push_scope(mut self, kind: _ScopeKind):
        self.scopes.append(_Scope(kind, self.state.copy(), self.source.copy()))

    def pop_scope(mut self, kind: _ScopeKind) raises PbrtError:
        if not len(self.scopes):
            raise PbrtError.invalid_input(
                t"PBRT {self.source.directive} without a matching begin",
                source=self.source,
            )
        ref scope = self.scopes[len(self.scopes) - 1]
        if scope.kind != kind:
            raise PbrtError.invalid_input(
                (
                    t"PBRT {self.source.directive} does not close"
                    t" {scope.source.directive}"
                ),
                source=self.source,
            )
        var closed = self.scopes.pop()
        var restored = closed.state.copy()
        if kind == .transform:
            restored = _GraphicsState(
                closed.state.transform.copy(),
                self.state.surface.copy(),
                self.state.area_light,
                self.state.emission,
                self.state.emission_two_sided,
                self.state.emission_spectrum,
                self.state.reverse_orientation,
                self.state.medium_boundary,
            )
        self.state = restored^

    def begin_object(mut self, name: String) raises PbrtError:
        if not self.in_world:
            raise PbrtError.invalid_input(
                "PBRT ObjectBegin requires WorldBegin", source=self.source
            )
        if self.object_name:
            raise PbrtError.invalid_input(
                "nested PBRT ObjectBegin is not allowed", source=self.source
            )
        if not name or name in self.object_definitions:
            raise PbrtError.invalid_input(
                t"invalid or duplicate PBRT object name: '{name}'",
                source=self.source,
            )
        self.push_scope(.object)
        self.object_name = name

    def end_object(mut self) raises PbrtError:
        if not self.object_name:
            raise PbrtError.invalid_input(
                "PBRT ObjectEnd without ObjectBegin", source=self.source
            )
        self.pop_scope(.object)
        self.object_definitions[self.object_name] = self.object_definition^
        self.object_definition = {}
        self.object_name = ""

    def capture_object_shape(
        mut self,
        sphere_begin: Int,
        instance_begin: Int,
        bindings: _ObjectBindings,
    ):
        while len(self.scene.spheres) > sphere_begin:
            self.object_definition.spheres.append(
                _ObjectSphere(self.scene.spheres.pop(), bindings.copy())
            )
            _ = self.scene.sphere_surfaces.pop()
        while len(self.scene.triangle_instances) > instance_begin:
            var instance = self.scene.triangle_instances.pop()
            self.object_definition.meshes.append(
                _ObjectMesh(
                    instance.blas_idx,
                    instance.transform.copy(),
                    bindings.copy(),
                )
            )
            _ = self.scene.triangle_instance_surfaces.pop()

    def finish_object_uses(mut self) raises PbrtError:
        for use in self.object_uses:
            if use.name not in self.object_definitions:
                raise PbrtError.invalid_input(
                    t"unknown PBRT object: '{use.name}'", source=use.source
                )
            try:
                self.object_definitions[use.name].append_to(
                    self.scene, use.transform, source=use.source
                )
            except PbrtError as error:
                raise error^
            except error:
                raise PbrtError.invalid_input(error, source=use.source)

    def image_index(
        mut self,
        path: String,
        data_encoding: Bool = False,
        var options: _ImageOptions = _ImageOptions(),
    ) raises PbrtError -> UInt32:
        if data_encoding:
            options.encoding = "linear"
        var key = String(
            t"{path}:{options.encoding}:{bitcast[.uint32](options.gamma)}:{options.sampling.filter.value()}:{options.sampling.wrap.value()}:{bitcast[.uint32](options.sampling.max_anisotropy)}"
        )
        if case .some(index) = self.image_indices.get(key):
            return index
        var index = UInt32(len(self.image_paths))
        self.image_paths.append(path)
        self.image_options.append(options^)
        self.image_indices[key] = index
        return index

    def _opposite_ply_mesh(
        mut self, mesh_index: UInt32, target: UInt32 = NO_TEXTURE
    ) -> UInt32:
        # Reorder the owned geometry rather than retain or decode the source
        # mesh again. Each orientation has one shared copy of its attributes.
        var vertices = self.scene.triangle_meshes[Int(mesh_index)].copy()
        var normals = self.scene.triangle_mesh_normals[Int(mesh_index)].copy()
        var texcoords = self.scene.triangle_mesh_texcoords[
            Int(mesh_index)
        ].copy()
        for base in range(0, len(vertices), 3):
            vertices.swap_elements(base + 1, base + 2)
            if len(normals):
                for lane in range(3):
                    normals.swap_elements(
                        3 * (base + 1) + lane, 3 * (base + 2) + lane
                    )
            if len(texcoords):
                for lane in range(2):
                    texcoords.swap_elements(
                        2 * (base + 1) + lane, 2 * (base + 2) + lane
                    )
        if target != NO_TEXTURE:
            self.scene.triangle_meshes[Int(target)] = vertices^
            self.scene.triangle_mesh_normals[Int(target)] = normals^
            self.scene.triangle_mesh_texcoords[Int(target)] = texcoords^
            return target
        return self.scene.add_owned_triangle_mesh(
            vertices^, normals^, texcoords^
        )

    def add_ply_mesh[
        Loader: AssetLoader
    ](
        mut self,
        path: String,
        loader: Loader,
        surface: SurfaceId[1],
    ) raises PbrtError:
        comptime if Loader == PathAssetLoader:
            self._queue_ply_mesh(path, surface)
            return
        if path in self.ply_assets:
            var asset = _lookup(self.ply_assets, path, source=self.source)
            var mesh_index = asset.mesh_index
            if self.state.reverse_orientation != asset.reverse_orientation:
                if not asset.opposite_index:
                    asset.opposite_index = self._opposite_ply_mesh(
                        asset.mesh_index
                    )
                    self.ply_assets[path] = asset.copy()
                mesh_index = asset.opposite_index.value()
            self.scene.add_triangle_instance(
                mesh_index, self.state.transform, asset.bounds, surface
            )
            return
        var packed: _PackedPlyMesh
        try:
            var mesh = loader.read_ply_mesh(path)
            _remove_degenerate_triangles(mesh)
            packed = _pack_ply_mesh(
                mesh,
                self.state.reverse_orientation,
                min(num_logical_cores(), 8),
            )
        except error:
            raise PbrtError.invalid_input(error, source=self.source)
        var vertices = List[_PointL]()
        var normals = List[Float32]()
        var texcoords = List[Float32]()
        var bounds = packed^.transfer_to(vertices, normals, texcoords)
        var mesh_index = self.scene.add_owned_triangle_mesh_instance(
            vertices^,
            normals^,
            texcoords^,
            self.state.transform,
            bounds,
            surface,
        )
        self.ply_assets[path] = _PlyAsset(
            mesh_index,
            bounds,
            self.state.reverse_orientation,
            Optional[UInt32](),
        )

    def _empty_ply_mesh(mut self) -> UInt32:
        return self.scene.add_owned_triangle_mesh(
            List[_PointL](), List[Float32](), List[Float32]()
        )

    def _queue_ply_mesh(
        mut self, path: String, surface: SurfaceId[1]
    ) raises PbrtError:
        var empty_bounds = AABB[.LOCAL].point(_PointL(0.0))
        if path not in self.ply_assets:
            var mesh_index = self._empty_ply_mesh()
            self.ply_assets[path] = _PlyAsset(
                mesh_index,
                empty_bounds,
                self.state.reverse_orientation,
                Optional[UInt32](),
            )
            self.ply_paths.append(path)
        var asset = _lookup(self.ply_assets, path, source=self.source)
        var index = asset.mesh_index
        if asset.reverse_orientation != self.state.reverse_orientation:
            if not asset.opposite_index:
                asset.opposite_index = self._empty_ply_mesh()
                self.ply_assets[path] = asset.copy()
            index = asset.opposite_index.value()
        self.scene.add_triangle_instance(
            index, self.state.transform, empty_bounds, surface
        )

    def _finish_ply_assets[
        Loader: AssetLoader
    ](mut self, loader: Loader) raises PbrtError:
        var count = len(self.ply_paths)
        var loaded = List[Optional[_PackedPlyMesh]](
            length=count,
            fill_with=lambda (i: Int) -> Optional[_PackedPlyMesh]: Optional[
                _PackedPlyMesh
            ](),
        )
        var errors = List[String](length=count, fill="")
        var assets = [
            _lookup(self.ply_assets, path, source=self.source)
            for path in self.ply_paths
        ]

        def load(index: Int) {imm, mut loaded, mut errors}:
            try:
                var mesh = loader.read_ply_mesh(self.ply_paths[index])
                _remove_degenerate_triangles(mesh)
                loaded[index] = _pack_ply_mesh(
                    mesh,
                    assets[index].reverse_orientation,
                    min(num_logical_cores(), 8) if count == 1 else 1,
                )
            except error:
                errors[index] = String(error)

        if count > 1:
            parallelize(load, count, min(count, 8))
        elif count == 1:
            load(0)
        for index in range(count):
            if errors[index].byte_length():
                raise PbrtError.invalid_input(
                    (
                        t"failed to load PBRT PLY '{self.ply_paths[index]}':"
                        t" {errors[index]}"
                    ),
                    source=self.source,
                )
            var packed = loaded[index].take()
            var vertices = List[_PointL]()
            var normals = List[Float32]()
            var uv = List[Float32]()
            var bounds = packed^.transfer_to(vertices, normals, uv)
            var asset = assets[index].copy()
            var target = Int(asset.mesh_index)
            self.scene.triangle_meshes[target] = vertices^
            self.scene.triangle_mesh_normals[target] = normals^
            self.scene.triangle_mesh_texcoords[target] = uv^
            asset.bounds = bounds
            self.ply_assets[self.ply_paths[index]] = asset.copy()
            if asset.opposite_index:
                _ = self._opposite_ply_mesh(
                    asset.mesh_index, asset.opposite_index.value()
                )

    def _prepare_finish[
        Loader: AssetLoader
    ](mut self, loader: Loader) raises PbrtError -> Tuple[
        Camera, RenderSettings
    ]:
        if len(self.scopes) != 0:
            raise PbrtError.invalid_input(
                (
                    t"unclosed PBRT"
                    t" {self.scopes[len(self.scopes) - 1].source.directive} scope"
                ),
                source=self.scopes[len(self.scopes) - 1].source,
            )
        self.finish_object_uses()
        if (
            len(self.scene.spheres) == 0
            and len(self.scene.triangle_vertices) == 0
            and len(self.scene.triangle_instances) == 0
        ):
            raise PbrtError.invalid_input(
                "PBRT scene contains no supported shapes", source=self.source
            )
        comptime if Loader == PathAssetLoader:
            self._finish_ply_assets(loader)
        var loaded_images = List[Optional[ImageTexture]](
            length=len(self.image_paths),
            fill_with=lambda (index: Int) -> Optional[ImageTexture]: Optional[
                ImageTexture
            ](),
        )
        var image_errors = List[String](length=len(self.image_paths), fill="")

        def load_image(
            image_idx: Int,
        ) {imm, mut loaded_images, mut image_errors}:
            try:
                var image = self.image_options[image_idx].load(
                    loader, self.image_paths[image_idx]
                )
                loaded_images[image_idx] = image^
            except error:
                image_errors[image_idx] = String(error)

        if len(self.image_paths) > 1:
            parallelize(
                load_image,
                len(self.image_paths),
                min(num_logical_cores(), len(self.image_paths)),
            )
        elif len(self.image_paths) == 1:
            load_image(0)

        for image_idx in range(len(self.image_paths)):
            if image_errors[image_idx].byte_length() != 0:
                raise PbrtError.invalid_input(
                    (
                        t"failed to load PBRT image"
                        t" '{self.image_paths[image_idx]}':"
                        t" {image_errors[image_idx]}"
                    ),
                    source=self.source,
                )
            if not loaded_images[image_idx]:
                raise PbrtError.invalid_input(
                    "PBRT image loader returned no image", source=self.source
                )
            var stored_idx = self.scene.surfaces.add_image_texture(
                loaded_images[image_idx].take()
            )
            debug_assert(stored_idx == UInt32(image_idx))

        self.camera_options.image_width = self.image_width
        if self.film_uses_cie1931:
            self.film.use_cie1931()
        self.camera_options.image_height = self.image_height
        var camera = self.camera_options.to_camera()
        var settings = RenderSettings(
            self.image_width,
            self.image_height,
            self.samples_per_pixel,
            self.rng_seed,
            self.max_depth,
            self.sampler,
        )
        settings.film = self.film.copy()
        settings.filter = self.filter
        return (camera, settings^)

    def finish[
        Loader: AssetLoader
    ](deinit self, loader: Loader) raises PbrtError -> SceneDescription:
        var prepared: Tuple[Camera, RenderSettings]
        try:
            prepared = self._prepare_finish(loader)
        except error:
            self.scene^.abort()
            raise error^
        var data: SceneData
        try:
            data = self.scene^.finish()
        except error:
            raise PbrtError.invalid_input(error, source=self.source)
        return SceneDescription(
            data^,
            prepared[0],
            prepared[1],
            self.integrator,
            self.output_filename,
        )

    def abort(deinit self):
        """Consume and release a partially parsed scene after an error."""
        self.scene^.abort()


def _parse_f32(
    text: StringSpan, *, source: PbrtSource
) raises PbrtError -> Float32:
    try:
        var parsed = parse_f32_fast_at(text.as_bytes(), 0)
        if parsed.pos != text.byte_length():
            raise Error(t"invalid PBRT number: {text}")
        return parsed.value
    except error:
        raise PbrtError.invalid_input(error, source=source)


def _parse_params(
    mut lexer: _Lexer,
) raises PbrtError -> _Parameters[lexer.origin]:
    var params = _Parameters[lexer.origin](lexer.source)
    while lexer.next_is_quoted():
        var declaration_token = lexer.next()
        var declaration = declaration_token.value
        if not lexer.has_next():
            raise PbrtError.invalid_input(
                t"missing value for PBRT parameter {declaration}",
                source=lexer.source,
            )
        var begin = len(params.tokens)
        var first = lexer.next()
        if first.value == "[":
            while True:
                if not lexer.has_next():
                    raise PbrtError.invalid_input(
                        "unterminated PBRT parameter array", source=lexer.source
                    )
                var item = lexer.next()
                if item.value == "]":
                    break
                params.tokens.append(item.value)
        else:
            params.tokens.append(first.value)
        params.entries.append(
            _Parameter(
                declaration,
                begin,
                len(params.tokens) - begin,
                declaration_token.line,
            )
        )
    return params^


def _parse_transform_matrix[
    To: Frame
](
    values: ImmSpan[StringSpan[_], _], *, source: PbrtSource
) raises PbrtError -> Affine3f32[.LOCAL, To]:
    if len(values) != 16:
        raise PbrtError.invalid_input(
            "PBRT transform matrix requires 16 values", source=source
        )
    var matrix = Mat[.float32, 4, 4, .LOCAL](uninitialized=True)
    for row in range(4):
        for column in range(4):
            matrix[row][column] = _parse_f32(
                values[4 * column + row], source=source
            )
    try:
        return Affine3f32[.LOCAL, To].from_matrix(matrix)
    except error:
        raise PbrtError.invalid_input(error, source=source)


def _pbrt_spectral_curve(
    var samples: List[Float32], *, source: PbrtSource
) raises PbrtError -> PiecewiseLinearSpectrum:
    try:
        # PBRT FromInterleaved extends endpoint values across the visible domain.
        # The core curve type retains its general zero-outside-domain convention.
        _ = PiecewiseLinearSpectrum(samples.copy())
        var extended = List[Float32]()
        if samples[0] > 360:
            extended.extend([Float32(359), samples[1]])
        extended.extend(Span(samples))
        if samples[len(samples) - 2] < 830:
            extended.extend([Float32(831), samples[len(samples) - 1]])
        return PiecewiseLinearSpectrum(extended^)

    except error:
        raise PbrtError.invalid_input(error, source=source)


def _append_spectrum(mut builder: _Builder, source: SpectrumSource) -> UInt32:
    var index = UInt32(len(builder.scene.surfaces.spectrum_sources))
    builder.scene.surfaces.spectrum_sources.append(source.copy())
    return index


def _radiometric_parameter(
    mut builder: _Builder, params: _Parameters, name: StringSpan, default: Color
) raises PbrtError -> _ColorTexture:
    if params.has("texture " + name):
        raise PbrtError.unsupported(
            (
                t"texture binding is not supported for radiometric parameter:"
                t" {name}"
            ),
            source=params.source,
        )
    var values = params.values("spectrum " + name)
    var source: SpectrumSource
    var rgb = params.color(name, default)
    if values:
        if len(values) == 1:
            if values[0].startswith("metal-"):
                var curve = _retain_named_optical_spectrum(
                    builder, String(values[0])
                )
                source = SpectrumSource.curve(curve)
                rgb = _named_optical_constant(values[0], source=params.source)
            else:
                var value = _spectrum_scalar(
                    values[0], String(name), source=params.source
                )
                source = SpectrumSource.constant(value)
                rgb = Color(value)
        elif len(values) % 2 == 0:
            var curve = _pbrt_spectral_curve(
                [_parse_f32(v, source=params.source) for v in values],
                source=params.source,
            )
            rgb = Color(
                curve.evaluate(610), curve.evaluate(550), curve.evaluate(460)
            )
            if name == StringSpan("L") or name == StringSpan("I"):
                # Every visible emission curve needs a nonzero legacy sampling
                # proxy, including curves between the former RGB wavelengths.
                ref observer = global_constant[CIE_XYZ]()
                var xyz = Color(0)
                for nm in range(360, 831):
                    xyz += observer[nm - 360] * curve.evaluate(Float32(nm))
                if xyz.y > 0:
                    xyz = xyz / xyz.y
                    var matrix = materialize[XYZ_TO_SRGB_MATRIX]()
                    for channel in range(3):
                        rgb[channel] = max(
                            Float32(matrix[channel][0]) * xyz.x
                            + Float32(matrix[channel][1]) * xyz.y
                            + Float32(matrix[channel][2]) * xyz.z,
                            0,
                        )

            var index = UInt32(len(builder.scene.surfaces.optical_spectra))
            builder.scene.surfaces.optical_spectra.append(curve^)
            source = SpectrumSource.curve(index)
        else:
            raise PbrtError.invalid_input(
                (
                    "spectral parameter requires a named spectrum or"
                    " wavelength/value pairs"
                ),
                source=params.source,
            )
    elif params.has("blackbody " + name):
        var blackbody = params.values("blackbody " + name)
        if len(blackbody) != 1:
            raise PbrtError.invalid_input(
                "PBRT blackbody requires one temperature", source=params.source
            )
        var temperature = _parse_f32(blackbody[0], source=params.source)
        if not isfinite(temperature) or temperature <= 0:
            raise PbrtError.invalid_input(
                "blackbody temperature must be finite and positive",
                source=params.source,
            )
        source = SpectrumSource.blackbody(temperature)
        rgb = _pbrt_blackbody(temperature, source=params.source)
    elif params.has("float " + name):
        var value = params.f32("float " + name, 1)
        source = SpectrumSource.constant(value)
        rgb = Color(value)
    else:
        source = SpectrumSource.rgb(rgb)
    if not rgb.is_finite()[0] or (rgb.x < 0 or rgb.y < 0 or rgb.z < 0):
        raise PbrtError.invalid_input(
            "spectral parameters must be finite and non-negative",
            source=params.source,
        )
    return _ColorTexture(rgb, NO_TEXTURE, _append_spectrum(builder, source))


def _light_point(
    params: _Parameters, name: StringSpan, default: _PointL
) raises PbrtError -> _PointL:
    var values = params.values("point3 " + name)
    if not values:
        values = params.values("point " + name)
    if (
        not values
        and not params.has("point3 " + name)
        and not params.has("point " + name)
    ):
        return default
    if len(values) != 3:
        raise PbrtError.invalid_input(
            t"light '{name}' requires three coordinates", source=params.source
        )
    return _PointL(
        _parse_f32(values[0], source=params.source),
        _parse_f32(values[1], source=params.source),
        _parse_f32(values[2], source=params.source),
    )


def _delta_light(
    mut builder: _Builder, model: StringSpan, params: _Parameters
) raises PbrtError:
    var radiometric = String("L") if model == "distant" else String("I")
    var allowed = _radiometric_declarations(radiometric)
    allowed.extend([String("float scale"), "point3 from", "point from"])
    if model != "point":
        allowed.extend([String("point3 to"), "point to"])
    if model == "spot":
        allowed.extend([String("float coneangle"), "float conedeltaangle"])
    allowed.append("float illuminance" if model == "distant" else "float power")
    params.require_supported(t"{model} light", allowed)
    var source = _radiometric_parameter(builder, params, radiometric, Color(1))
    var from_point = _light_point(params, "from", _PointL(0))
    var to_point = _light_point(
        params, "to", _PointL(0, 0, 1)
    ) if model != "point" else _PointL(0)
    var scale = params.f32("float scale", 1)
    var cone_angle = params.f32("float coneangle", 30)
    var cone_delta = params.f32("float conedeltaangle", 5)
    var target = params.f32(
        "float illuminance" if model == "distant" else "float power", -1
    )
    if not isfinite(scale) or scale < 0 or not isfinite(target):
        raise PbrtError.invalid_input(
            (
                "light scale must be finite and non-negative and"
                " power/illuminance must be finite"
            ),
            source=params.source,
        )
    if target > 0:
        if model == "point":
            scale *= target / (4 * pi)
        elif model == "spot":
            var outer = cos(cone_angle * (pi / 180))
            var inner = cos((cone_angle - cone_delta) * (pi / 180))
            var solid_angle = 2 * pi * ((1 - inner) + (inner - outer) / 2)
            if solid_angle <= 0:
                raise PbrtError.invalid_input(
                    "spot power requires a nonempty cone", source=params.source
                )
            scale *= target / solid_angle
        else:
            scale *= target
    var factor = _append_spectrum(builder, SpectrumSource.constant(scale))
    var spectrum = _append_spectrum(
        builder, SpectrumSource.product(source.spectrum, factor)
    )
    var position = from_point.unsafe_convert[new_frame=.WORLD]()
    var forward = (to_point - from_point).unsafe_convert[new_frame=.WORLD]()
    try:
        var light: DeltaLight
        if model == "point":
            light = DeltaLight.point(position, source.scale * scale, spectrum)
        elif model == "spot":
            light = DeltaLight.spot(
                position,
                forward,
                source.scale * scale,
                cone_angle,
                cone_delta,
                spectrum,
            )
        else:
            light = DeltaLight.distant(-forward, source.scale * scale, spectrum)
        var transformed = light.transformed(
            builder.state.transform.unsafe_convert_frames[.WORLD, .WORLD]()
        )
        transformed.validate()
        builder.scene.delta_lights.append(transformed^)
    except error:
        raise PbrtError.invalid_input(error, source=params.source)


def _color_texture_parameter(
    mut builder: _Builder,
    params: _Parameters,
    name: StringSpan,
    default: Color,
) raises PbrtError -> _ColorTexture:
    var token = params.string_or_empty("texture " + name)
    if token.byte_length() != 0:
        var texture_name = String(token)
        if texture_name not in builder.color_textures:
            raise PbrtError.invalid_input(
                t"unknown PBRT spectrum texture: {texture_name}",
                source=params.source,
            )
        return _lookup(
            builder.color_textures, texture_name, source=params.source
        )
    return _radiometric_parameter(builder, params, name, default)


def _scalar_parameter(
    builder: _Builder,
    params: _Parameters,
    name: StringSpan,
    default: Float32,
) raises PbrtError -> _FloatTexture:
    var token = params.string_or_empty("texture " + name)
    if token.byte_length() != 0:
        var texture_name = String(token)
        if texture_name not in builder.scalar_textures:
            raise PbrtError.invalid_input(
                t"unknown PBRT float texture: {texture_name}",
                source=params.source,
            )
        return _lookup(
            builder.scalar_textures, texture_name, source=params.source
        )
    return _FloatTexture(
        params.f32("float " + name, default), NO_TEXTURE, 1.0, 1.0
    )


def _roughness_to_alpha(roughness: Float32) -> Float32:
    """PBRT v4's Trowbridge-Reitz perceptual roughness mapping."""
    return sqrt(max(roughness, 0.0))


def _texture(
    mut builder: _Builder,
    name: String,
    value_type: StringSpan,
    implementation: StringSpan,
    params: _Parameters,
    source_path: String,
) raises PbrtError:
    var allowed = List[String]()
    if implementation == "constant":
        if value_type == "float":
            allowed.append("float value")
        else:
            allowed.extend(_radiometric_declarations("value"))
    elif implementation == "scale":
        for name in [String("tex"), "scale"]:
            allowed.append("texture " + name)
            if value_type == "float":
                allowed.append("float " + name)
            else:
                allowed.extend(_radiometric_declarations(name))
    elif implementation == "imagemap":
        allowed.extend(
            [
                String("string filename"),
                "string filter",
                "string wrap",
                "float maxanisotropy",
                "string encoding",
                "float scale",
            ]
        )
        if value_type == "float":
            allowed.extend([String("float uscale"), "float vscale"])
    else:
        raise PbrtError.unsupported(
            t"unsupported PBRT texture: {implementation}",
            source=params.source,
        )
    params.require_supported(t"texture '{implementation}'", allowed)
    if value_type == "spectrum" or value_type == "color":
        var value: _ColorTexture
        match implementation:
            case "constant":
                value = _radiometric_parameter(
                    builder, params, "value", Color(1.0)
                )
            case "scale":
                var tex = _color_texture_parameter(
                    builder, params, "tex", Color(1.0)
                )
                var scale = _color_texture_parameter(
                    builder, params, "scale", Color(1.0)
                )
                if (
                    tex.image_index != NO_TEXTURE
                    and scale.image_index != NO_TEXTURE
                ):
                    raise PbrtError.unsupported(
                        "PBRT scale of two image textures is not supported",
                        source=params.source,
                    )
                value = _ColorTexture(
                    tex.scale * scale.scale,
                    tex.image_index,
                    _append_spectrum(
                        builder,
                        SpectrumSource.product(tex.spectrum, scale.spectrum),
                    ),
                )
                if value.image_index == NO_TEXTURE:
                    value.image_index = scale.image_index
            case "imagemap":
                var filename = params.string_or_empty("string filename")
                if filename.byte_length() == 0:
                    raise PbrtError.invalid_input(
                        "PBRT imagemap texture requires a filename",
                        source=params.source,
                    )
                var image_path = std.os.path.join(
                    std.os.path.dirname(source_path), String(filename)
                )
                var image_index = builder.image_index(
                    image_path, options=_imagemap_options(params)
                )
                value = _ColorTexture(
                    Color(params.f32("float scale", 1)),
                    image_index,
                    _append_spectrum(
                        builder,
                        SpectrumSource.constant(params.f32("float scale", 1)),
                    ),
                )
            case _:
                raise PbrtError.unsupported(
                    t"unsupported PBRT spectrum texture: {implementation}",
                    source=params.source,
                )
        builder.color_textures[name] = value^
        return

    if value_type == "float":
        var value: _FloatTexture
        match implementation:
            case "constant":
                value = _FloatTexture(
                    params.f32("float value", 1.0), NO_TEXTURE, 1.0, 1.0
                )
            case "scale":
                var tex = _scalar_parameter(builder, params, "tex", 1.0)
                var scale = _scalar_parameter(builder, params, "scale", 1.0)
                if (
                    tex.image_index != NO_TEXTURE
                    and scale.image_index != NO_TEXTURE
                ):
                    raise PbrtError.unsupported(
                        "PBRT scale of two image textures is not supported",
                        source=params.source,
                    )
                value = _FloatTexture(
                    tex.scale * scale.scale,
                    tex.image_index,
                    tex.u_scale,
                    tex.v_scale,
                )
                if value.image_index == NO_TEXTURE:
                    value.image_index = scale.image_index
                    value.u_scale = scale.u_scale
                    value.v_scale = scale.v_scale
            case "imagemap":
                var filename = params.string_or_empty("string filename")
                if filename.byte_length() == 0:
                    raise PbrtError.invalid_input(
                        "PBRT imagemap texture requires a filename",
                        source=params.source,
                    )
                var image_path = std.os.path.join(
                    std.os.path.dirname(source_path), String(filename)
                )
                var image_index = builder.image_index(
                    image_path, options=_imagemap_options(params)
                )
                value = _FloatTexture(
                    params.f32("float scale", 1.0),
                    image_index,
                    params.f32("float uscale", 1.0),
                    params.f32("float vscale", 1.0),
                )
            case _:
                raise PbrtError.unsupported(
                    t"unsupported PBRT float texture: {implementation}",
                    source=params.source,
                )
        builder.scalar_textures[name] = value^
        return

    raise PbrtError.unsupported(
        t"unsupported PBRT texture value type: {value_type}",
        source=params.source,
    )


def _optical_constant(
    params: _Parameters, name: String, default: Color
) raises PbrtError -> Color:
    var values = params.values("spectrum " + name)
    match values:
        case []:
            if params.has("float " + name):
                return Color(params.f32("float " + name, 1.0))
            return params.color(name, default)
        case [text]:
            if text.startswith("metal-"):
                return _named_optical_constant(text, source=params.source)
            return Color(_spectrum_scalar(text, name, source=params.source))
        case [red, green, blue]:
            return Color(
                _parse_f32(red, source=params.source),
                _parse_f32(green, source=params.source),
                _parse_f32(blue, source=params.source),
            )
        case _ if len(values) >= 4 and len(values) % 2 == 0:
            var samples = [
                _parse_f32(value, source=params.source) for value in values
            ]
            for i in range(0, len(samples), 2):
                if (
                    not isfinite(samples[i])
                    or not isfinite(samples[i + 1])
                    or samples[i] <= 0.0
                    or samples[i + 1] < 0.0
                ):
                    raise PbrtError.invalid_input(
                        "optical spectrum samples must be non-negative",
                        source=params.source,
                    )
                if i > 0 and samples[i] <= samples[i - 2]:
                    raise PbrtError.invalid_input(
                        "optical spectrum wavelengths must increase",
                        source=params.source,
                    )
            var result = Color(0.0)
            for channel in range(3):
                var wavelength = Float32(
                    610 if channel == 0 else 550 if channel == 1 else 460
                )
                var value = samples[1]
                for i in range(2, len(samples), 2):
                    if wavelength >= samples[i]:
                        value = samples[i + 1]
                    elif wavelength > samples[i - 2]:
                        var t = (wavelength - samples[i - 2]) / (
                            samples[i] - samples[i - 2]
                        )
                        value = samples[i - 1] * (1.0 - t) + samples[i + 1] * t
                        break
                    else:
                        break
                result[channel] = value
            return result
        case _:
            raise PbrtError.invalid_input(
                (
                    "PBRT optical constants require a named spectrum or"
                    " wavelength/value pairs"
                ),
                source=params.source,
            )


def _retain_named_optical_spectrum(
    mut builder: _Builder, key: String
) raises PbrtError -> UInt32:
    if case .some(index) = builder.optical_indices.get(key):
        return index
    var spectrum = _load_named_optical_spectrum(key, source=builder.source)
    var index = UInt32(len(builder.scene.surfaces.optical_spectra))
    builder.scene.surfaces.optical_spectra.append(spectrum^)
    builder.optical_indices[key] = index
    return index


def _retain_optical_spectrum(
    mut builder: _Builder, params: _Parameters, name: String
) raises PbrtError -> UInt32:
    """Keep authored spectral data independently of legacy RGB parameters."""
    var values = params.values("spectrum " + name)
    if len(values) == 1 and values[0].startswith("metal-"):
        return _retain_named_optical_spectrum(builder, String(values[0]))
    if len(values) >= 4 and len(values) % 2 == 0:
        var spectrum = _pbrt_spectral_curve(
            [_parse_f32(value, source=params.source) for value in values],
            source=params.source,
        )
        var index = UInt32(len(builder.scene.surfaces.optical_spectra))
        builder.scene.surfaces.optical_spectra.append(spectrum^)
        return index
    return NO_TEXTURE


def _material_roughness(
    params: _Parameters, prefix: String, default: Float32
) raises PbrtError -> Float32:
    var roughness = params.f32("float " + prefix + "roughness", default)
    var u = params.f32("float " + prefix + "uroughness", roughness)
    var v = params.f32("float " + prefix + "vroughness", roughness)
    if u != v:
        raise PbrtError.unsupported(
            "anisotropic material roughness is not supported",
            "float " + prefix + "uroughness",
            source=params.source,
        )
    var alpha = sqrt(max(u, 0.0) * max(v, 0.0)).clamp(0.0, 1.0)
    var remap = params.string("bool remaproughness")
    if not remap or remap.value() != StringSpan("false"):
        alpha = _roughness_to_alpha(alpha)
    return alpha


def _radiometric_declarations(name: String) -> List[String]:
    return [
        "float " + name,
        "rgb " + name,
        "color " + name,
        "spectrum " + name,
        "blackbody " + name,
    ]


def _validate_material(
    model: StringSpan, params: _Parameters, named: Bool
) raises PbrtError:
    var allowed = List[String]()
    if named:
        allowed.append("string type")
    if model == "mix":
        allowed.extend(
            [String("string materials"), "float amount", "texture amount"]
        )
    elif model == "diffuse" or model == "matte":
        allowed.extend(_radiometric_declarations("reflectance"))
        allowed.append("texture reflectance")
    elif model == "coateddiffuse" or model == "coatedconductor":
        allowed.extend(_radiometric_declarations("reflectance"))
        allowed.append("texture reflectance")
        allowed.extend(_radiometric_declarations("albedo"))
        allowed.extend(
            [
                String("float thickness"),
                "float g",
                "integer maxdepth",
                "integer nsamples",
                "bool remaproughness",
            ]
        )
        if model == "coateddiffuse":
            allowed.extend(
                [
                    String("float eta"),
                    "float roughness",
                    "float uroughness",
                    "float vroughness",
                    "float displacement",
                    "texture displacement",
                ]
            )
        else:
            allowed.append("float interface.eta")
            for prefix in [String("interface."), "conductor."]:
                for name in [String("roughness"), "uroughness", "vroughness"]:
                    allowed.append("float " + prefix + name)
            for name in [String("conductor.eta"), "conductor.k"]:
                var optical = _radiometric_declarations(name)
                # Optical constants do not accept blackbody parameterization.
                _ = optical.pop()
                allowed.extend(optical^)
    elif model == "dielectric" or model == "glass":
        allowed.extend(
            [
                String("float roughness"),
                "float uroughness",
                "float vroughness",
                "bool remaproughness",
                "float displacement",
                "texture displacement",
            ]
        )
        var optical = _radiometric_declarations("eta")
        _ = optical.pop()
        allowed.extend(optical^)
    elif model == "conductor" or model == "metal":
        var optical = False
        for name in [String("eta"), "k"]:
            for declaration in _radiometric_declarations(name):
                optical |= params.has(declaration)
        if optical:
            for name in [String("eta"), "k"]:
                var declarations = _radiometric_declarations(name)
                _ = declarations.pop()
                allowed.extend(declarations^)
            allowed.extend(
                [
                    String("float roughness"),
                    "float uroughness",
                    "float vroughness",
                    "texture roughness",
                    "bool remaproughness",
                    "float displacement",
                    "texture displacement",
                ]
            )
        else:
            allowed.extend(_radiometric_declarations("reflectance"))
            allowed.extend([String("texture reflectance"), "float roughness"])
    else:
        raise PbrtError.unsupported(
            t"unsupported PBRT material: {model}", source=params.source
        )
    if model != "mix":
        allowed.append("string normalmap")
    params.require_supported(t"material '{model}'", allowed)


def _surface(
    mut builder: _Builder,
    model: StringSpan,
    params: _Parameters,
    source_path: String = "",
    named: Bool = False,
) raises PbrtError -> SurfaceId[1]:
    # These coating interfaces currently have a constant IOR. Reject an
    # authored wavelength-dependent declaration rather than dropping it.
    var interface_name = String("interface.eta") if model == StringSpan(
        "coatedconductor"
    ) else String("eta")
    if model == StringSpan("coateddiffuse") or model == StringSpan(
        "coatedconductor"
    ):
        if (
            params.has("spectrum " + interface_name)
            or params.has("rgb " + interface_name)
            or params.has("color " + interface_name)
            or params.has("texture " + interface_name)
            or params.has("blackbody " + interface_name)
        ):
            raise PbrtError.unsupported(
                "coating interface IOR currently requires a float constant",
                source=params.source,
            )
    _validate_material(model, params, named)
    var surface = _surface_parameters(builder, model, params)
    if (
        model == "diffuse"
        or model == "matte"
        or model == "coateddiffuse"
        or model == "coatedconductor"
        or surface.kind() == .METAL
    ):
        var fallback = Color(0.5)
        if surface.kind() == .METAL:
            fallback = builder.scene.surfaces.metals[
                Int(surface.index())
            ].albedo
        elif surface.kind() == .COATED_DIFFUSE:
            fallback = builder.scene.surfaces.coated_diffuses[
                Int(surface.index())
            ].albedo
        var reflectance = _color_texture_parameter(
            builder, params, "reflectance", fallback
        )
        builder.scene.surfaces.albedo_spectra[
            surface.value[0]
        ] = reflectance.spectrum
    if surface.kind() == .DIELECTRIC:
        ref material = builder.scene.surfaces.dielectrics[Int(surface.index())]
        var source: SpectrumSource
        if material.eta_spectrum != NO_TEXTURE:
            ref curve = builder.scene.surfaces.optical_spectra[
                Int(material.eta_spectrum)
            ]
            if curve.evaluate(360) <= 0 or curve.evaluate(830) <= 0:
                raise PbrtError.invalid_input(
                    "dielectric IOR must be positive across the visible domain",
                    source=params.source,
                )
            for index in range(0, len(curve.samples), 2):
                if (
                    curve.samples[index] >= 360
                    and curve.samples[index] <= 830
                    and curve.samples[index + 1] <= 0
                ):
                    raise PbrtError.invalid_input(
                        (
                            "dielectric IOR must be positive across the visible"
                            " domain"
                        ),
                        source=params.source,
                    )
            source = SpectrumSource.curve(material.eta_spectrum)
        elif (
            params.has("rgb eta")
            or params.has("color eta")
            or len(params.values("spectrum eta")) == 3
        ):
            source = SpectrumSource.rgb(
                _optical_constant(
                    params, "eta", Color(material.refraction_index)
                )
            )
        else:
            source = SpectrumSource.constant(material.refraction_index)
        builder.scene.surfaces.dielectric_eta_sources[
            surface.value[0]
        ] = _append_spectrum(builder, source)
    if surface.kind() == .COATED_DIFFUSE:
        var layer = _radiometric_parameter(builder, params, "albedo", Color(0))
        builder.scene.surfaces.layer_albedo_spectra[
            surface.value[0]
        ] = layer.spectrum
    var normal_map = params.string_or_empty("string normalmap")
    if normal_map.byte_length():
        var filename = std.os.path.join(
            std.os.path.dirname(source_path), String(normal_map)
        )
        var image = builder.image_index(filename, data_encoding=True)
        builder.scene.surfaces.normal_maps[surface.value[0]] = image
    return surface^


def _surface_parameters(
    mut builder: _Builder, model: StringSpan, params: _Parameters
) raises PbrtError -> SurfaceId[1]:
    match model:
        case "mix":
            var names = params.values("string materials")
            if len(names) != 2:
                raise PbrtError.invalid_input(
                    "PBRT mix requires two named materials",
                    source=params.source,
                )
            var first = String(names[0])
            var second = String(names[1])
            if (
                first not in builder.named_materials
                or second not in builder.named_materials
            ):
                raise PbrtError.invalid_input(
                    "unknown PBRT mix material reference", source=params.source
                )
            var amount = _scalar_parameter(builder, params, "amount", 0.5)
            var first_surface = _lookup(
                builder.named_materials, first, source=params.source
            )
            var second_surface = _lookup(
                builder.named_materials, second, source=params.source
            )
            try:
                return builder.scene.surfaces.add_mix(
                    first_surface,
                    second_surface,
                    amount.scale,
                    amount.image_index,
                    amount.u_scale,
                    amount.v_scale,
                )
            except error:
                raise PbrtError.invalid_input(error, source=params.source)
        case "coatedconductor":
            var interface_eta = params.f32("float interface.eta", 1.5)
            var has_reflectance = (
                params.has("texture reflectance")
                or params.has("rgb reflectance")
                or params.has("color reflectance")
                or params.has("float reflectance")
                or params.has("spectrum reflectance")
                or params.has("blackbody reflectance")
            )
            var has_eta = (
                params.has("spectrum conductor.eta")
                or params.has("rgb conductor.eta")
                or params.has("color conductor.eta")
                or params.has("float conductor.eta")
            )
            var has_k = (
                params.has("spectrum conductor.k")
                or params.has("rgb conductor.k")
                or params.has("color conductor.k")
                or params.has("float conductor.k")
            )
            if has_reflectance and (has_eta or has_k):
                raise PbrtError.invalid_input(
                    (
                        "coatedconductor reflectance cannot be combined with"
                        " conductor eta/k"
                    ),
                    source=params.source,
                )
            if has_reflectance:
                var r = _color_texture_parameter(
                    builder, params, "reflectance", Color(1.0)
                )
                return builder.scene.surfaces.add_coated_conductor_reflectance(
                    r.scale,
                    _material_roughness(params, "conductor.", 0.0),
                    _material_roughness(params, "interface.", 0.0),
                    interface_eta,
                    params.f32("float thickness", 0.01),
                    params.color("albedo", Color(0.0)),
                    params.f32("float g", 0.0),
                    params.integer("integer maxdepth", 10),
                    params.integer("integer nsamples", 1),
                    r.image_index,
                )
            var surface = builder.scene.surfaces.add_coated_conductor(
                _optical_constant(
                    params,
                    "conductor.eta",
                    _named_optical_constant(
                        "metal-Cu-eta", source=params.source
                    ),
                ),
                _optical_constant(
                    params,
                    "conductor.k",
                    _named_optical_constant("metal-Cu-k", source=params.source),
                ),
                _material_roughness(params, "conductor.", 0.0),
                _material_roughness(params, "interface.", 0.0),
                interface_eta,
                params.f32("float thickness", 0.01),
                params.color("albedo", Color(0.0)),
                params.f32("float g", 0.0),
                params.integer("integer maxdepth", 10),
                params.integer("integer nsamples", 1),
            )
            var eta_spectrum = _retain_optical_spectrum(
                builder, params, "conductor.eta"
            )
            var k_spectrum = _retain_optical_spectrum(
                builder, params, "conductor.k"
            )
            if not has_eta:
                eta_spectrum = _retain_named_optical_spectrum(
                    builder, "metal-Cu-eta"
                )
            if not has_k:
                k_spectrum = _retain_named_optical_spectrum(
                    builder, "metal-Cu-k"
                )
            ref material = builder.scene.surfaces.coated_diffuses[
                Int(surface.index())
            ]
            material.conductor_eta_spectrum = eta_spectrum
            material.conductor_k_spectrum = k_spectrum
            return surface^
        case "coateddiffuse":
            var reflectance = _color_texture_parameter(
                builder, params, "reflectance", Color(0.5)
            )
            var displacement = _scalar_parameter(
                builder, params, "displacement", 0.0
            )
            var roughness = _material_roughness(params, "", 0.0)
            return builder.scene.surfaces.add_coated_diffuse(
                reflectance.scale,
                roughness,
                params.f32("float eta", 1.5),
                reflectance.image_index,
                displacement.image_index,
                displacement.scale,
                displacement.u_scale,
                displacement.v_scale,
                params.f32("float thickness", 0.01),
                params.color("albedo", Color(0.0)),
                params.f32("float g", 0.0),
                params.integer("integer maxdepth", 10),
                params.integer("integer nsamples", 1),
            )
        case "diffuse" | "matte":
            var reflectance = _color_texture_parameter(
                builder, params, "reflectance", Color(0.5)
            )
            return builder.scene.surfaces.add_lambertian(
                reflectance.scale, reflectance.image_index
            )
        case "conductor" | "metal":
            if (
                params.has("spectrum eta")
                or params.has("spectrum k")
                or params.has("rgb eta")
                or params.has("rgb k")
                or params.has("color eta")
                or params.has("color k")
                or params.has("float eta")
                or params.has("float k")
            ):
                var surface = builder.scene.surfaces.add_conductor(
                    _optical_constant(params, "eta", Color(1.0)),
                    _optical_constant(params, "k", Color(1.0)),
                    _material_roughness(params, "", 0.0),
                )
                var roughness = _scalar_parameter(
                    builder, params, "roughness", 0.0
                )
                var bump = _scalar_parameter(
                    builder, params, "displacement", 0.0
                )
                var eta_spectrum = _retain_optical_spectrum(
                    builder, params, "eta"
                )
                var k_spectrum = _retain_optical_spectrum(builder, params, "k")
                ref material = builder.scene.surfaces.coated_diffuses[
                    Int(surface.index())
                ]
                material.conductor_eta_spectrum = eta_spectrum
                material.conductor_k_spectrum = k_spectrum
                material.roughness_texture_index = roughness.image_index
                material.roughness_scale = roughness.scale
                material.roughness_u_scale = roughness.u_scale
                material.roughness_v_scale = roughness.v_scale
                material.remap_roughness = params.string_or_empty(
                    "bool remaproughness"
                ) != StringSpan("false")
                material.displacement_texture_index = bump.image_index
                material.displacement_scale = bump.scale
                material.displacement_u_scale = bump.u_scale
                material.displacement_v_scale = bump.v_scale
                return surface^
            var roughness = params.f32("float roughness", 0.05).clamp(0.0, 1.0)
            var reflectance = _color_texture_parameter(
                builder, params, "reflectance", Color(0.9)
            )
            return builder.scene.surfaces.add_metal(
                reflectance.scale, roughness, reflectance.image_index
            )
        case "dielectric" | "glass":
            # One representative wavelength for the existing scalar-IOR BSDF.
            var eta = _optical_constant(
                params, "eta", Color(params.f32("float eta", 1.5))
            )
            var surface = builder.scene.surfaces.add_dielectric(eta.y)
            var bump = _scalar_parameter(builder, params, "displacement", 0.0)
            var eta_spectrum = _retain_optical_spectrum(builder, params, "eta")
            ref material = builder.scene.surfaces.dielectrics[
                Int(surface.index())
            ]
            material.eta_spectrum = eta_spectrum
            material.roughness = _material_roughness(params, "", 0.0)
            material.displacement_texture_index = bump.image_index
            material.displacement_scale = bump.scale
            material.displacement_u_scale = bump.u_scale
            material.displacement_v_scale = bump.v_scale
            return surface^
        case _:
            raise PbrtError.unsupported(
                t"unsupported PBRT material: {model}", source=params.source
            )


def _shape[
    Loader: AssetLoader
](
    mut builder: _Builder,
    kind: StringSpan,
    params: _Parameters,
    source_path: String,
    loader: Loader,
) raises PbrtError:
    var allowed = List[String](["float alpha", "texture alpha"])
    if kind == "sphere":
        allowed.append("float radius")
    elif kind == "plymesh":
        allowed.append("string filename")
    elif kind == "trianglemesh":
        allowed.extend(
            [
                String("point3 P"),
                "point P",
                "integer indices",
                "normal N",
                "normal3 N",
                "point2 uv",
                "float uv",
                "float st",
            ]
        )
    else:
        raise PbrtError.unsupported(
            t"unsupported PBRT shape: {kind}", source=params.source
        )
    params.require_supported(t"shape '{kind}'", allowed)
    var surface = builder.state.surface.copy()

    match kind:
        case "sphere":
            var center = builder.state.transform.point(_PointL(0.0))
            var scale = _sphere_scale(
                builder.state.transform, source=params.source
            )
            var radius = params.f32("float radius", 1.0) * scale
            if not isfinite(radius) or radius == 0:
                raise PbrtError.invalid_input(
                    "PBRT sphere radius must be finite and non-zero",
                    source=params.source,
                )
            builder.scene.add_sphere(
                center,
                -radius if builder.state.reverse_orientation else radius,
                surface,
            )
            return

        case "plymesh":
            var filename = params.string_or_empty("string filename")
            if filename.byte_length() == 0:
                raise PbrtError.invalid_input(
                    "PBRT plymesh requires a string filename",
                    source=params.source,
                )
            var mesh_path = std.os.path.join(
                std.os.path.dirname(source_path), String(filename)
            )
            builder.add_ply_mesh(mesh_path, loader, surface)
            return

        case "trianglemesh":
            var points = params.values("point3 P")
            if len(points) == 0:
                points = params.values("point P")
            if len(points) % 3 != 0:
                raise PbrtError.invalid_input(
                    "PBRT trianglemesh P must contain xyz triples",
                    source=params.source,
                )
            var indices = params.values("integer indices")
            var indexed = len(indices) != 0
            if indexed and len(indices) % 3 != 0:
                raise PbrtError.invalid_input(
                    "PBRT trianglemesh indices must contain triples",
                    source=params.source,
                )
            if not indexed and len(points) % 9 != 0:
                raise PbrtError.invalid_input(
                    "unindexed PBRT trianglemesh must contain triangles",
                    source=params.source,
                )
            var point_count = len(points) / 3
            var normals = params.values("normal N")
            if len(normals) == 0:
                normals = params.values("normal3 N")
            var texcoords = params.values("point2 uv")
            if len(texcoords) == 0:
                texcoords = params.values("float uv")
            if len(texcoords) == 0:
                texcoords = params.values("float st")
            if len(normals) != 0 and len(normals) != 3 * point_count:
                raise PbrtError.invalid_input(
                    "PBRT trianglemesh N must match the vertex count",
                    source=params.source,
                )
            if len(texcoords) != 0 and len(texcoords) != 2 * point_count:
                raise PbrtError.invalid_input(
                    "PBRT trianglemesh uv must match the vertex count",
                    source=params.source,
                )
            var attributed = (
                len(normals) != 0
                or len(texcoords) != 0
                or builder.object_name.byte_length() != 0
            )
            var local_vertices = List[_PointL]()
            var packed_normals = List[Float32]()
            var packed_texcoords = List[Float32]()
            var local_bounds = AABB[.LOCAL].invalid()
            # Leave unused point strings unevaluated and retain the original
            # index-before-coordinate validation order.
            var vertices = List[Optional[_PointW]](
                length=point_count if indexed else 0,
                fill=Optional[_PointW](),
            )
            var transform = builder.state.transform.copy()

            @inline(.always)
            def decode_vertex(index: Int) raises PbrtError {imm} -> _PointW:
                var base = 3 * index
                return transform.point(
                    _PointL(
                        _parse_f32(points[base], source=params.source),
                        _parse_f32(points[base + 1], source=params.source),
                        _parse_f32(points[base + 2], source=params.source),
                    )
                )

            @inline(.always)
            def vertex(
                index: Int,
            ) raises PbrtError {imm, mut vertices} -> _PointW:
                if not indexed:
                    return decode_vertex(index)
                if not vertices[index]:
                    vertices[index] = decode_vertex(index)
                return vertices[index].value()

            var element_count = len(indices) if indexed else point_count
            for base in range(0, element_count, 3):
                var i0 = _parse_integer(
                    indices[base], "PBRT", source=params.source
                ) if indexed else base
                var i1 = (
                    _parse_integer(
                        indices[base + 1], "PBRT", source=params.source
                    ) if indexed else base
                    + 1
                )
                var i2 = (
                    _parse_integer(
                        indices[base + 2], "PBRT", source=params.source
                    ) if indexed else base
                    + 2
                )
                if (
                    i0 < 0
                    or i0 >= point_count
                    or i1 < 0
                    or i1 >= point_count
                    or i2 < 0
                    or i2 >= point_count
                ):
                    raise PbrtError.invalid_input(
                        "PBRT trianglemesh index is out of range",
                        source=params.source,
                    )
                if attributed:
                    # Store source-space attributes with the source-space mesh.
                    # Existing instance shading applies the inverse transpose to
                    # interpolated normals and keeps UVs attached to each corner.
                    # Swapping indices also swaps every vertex attribute.
                    if builder.state.reverse_orientation:
                        var swap = i1
                        i1 = i2
                        i2 = swap
                    for index in [i0, i1, i2]:
                        var source = 3 * index
                        var point = _PointL(
                            _parse_f32(points[source], source=params.source),
                            _parse_f32(
                                points[source + 1], source=params.source
                            ),
                            _parse_f32(
                                points[source + 2], source=params.source
                            ),
                        )
                        local_vertices.append(point)
                        local_bounds.grow(point)
                        if len(normals):
                            for axis in range(3):
                                packed_normals.append(
                                    _parse_f32(
                                        normals[source + axis],
                                        source=params.source,
                                    )
                                )
                        if len(texcoords):
                            for axis in range(2):
                                packed_texcoords.append(
                                    _parse_f32(
                                        texcoords[2 * index + axis],
                                        source=params.source,
                                    )
                                )
                    continue
                var p0 = vertex(i0)
                var p1 = vertex(i1)
                var p2 = vertex(i2)
                if builder.state.reverse_orientation:
                    builder.scene.add_triangle(p0, p2, p1, surface)
                else:
                    builder.scene.add_triangle(p0, p1, p2, surface)
            if attributed and len(local_vertices):
                _ = builder.scene.add_owned_triangle_mesh_instance(
                    local_vertices^,
                    packed_normals^,
                    packed_texcoords^,
                    transform,
                    local_bounds,
                    surface,
                )
            return

        case _:
            raise PbrtError.unsupported(
                t"unsupported PBRT shape: {kind}", source=params.source
            )


def _fixed_f32(mut lexer: _Lexer, count: Int) raises PbrtError -> List[Float32]:
    var values = List[Float32](capacity=count)
    for _ in range(count):
        values.append(_parse_f32(lexer.next().value, source=lexer.source))
    return values^


def _quoted_name(mut lexer: _Lexer) raises PbrtError -> String:
    var token = lexer.next()
    if not token.quoted:
        raise PbrtError.invalid_input(
            t"PBRT {lexer.source.directive} requires a quoted name",
            source=lexer.source,
        )
    return String(token.value)


def _bracket_values(
    mut lexer: _Lexer,
) raises PbrtError -> List[StringSpan[lexer.origin]]:
    if not lexer.next().value == "[":
        raise PbrtError.invalid_input(
            "expected '[' in PBRT transform", source=lexer.source
        )
    var values = List[StringSpan[lexer.origin]]()
    while True:
        var token = lexer.next()
        if token.value == "]":
            return values^
        values.append(token.value)


def _named_params(
    mut lexer: _Lexer,
) raises PbrtError -> _Parameters[lexer.origin]:
    _ = lexer.next()  # Implementation name precedes its parameter declarations.
    return _parse_params(lexer)


def _include_path(mut lexer: _Lexer, path: String) raises PbrtError -> String:
    return std.os.path.join(
        std.os.path.dirname(path), String(lexer.next().value)
    )


def _parse_text[
    Loader: AssetLoader
](
    mut builder: _Builder,
    text: String,
    path: String,
    loader: Loader,
    depth: Int,
) raises PbrtError:
    var source = PbrtSource(path, 1, "scene")
    if depth > 32:
        raise PbrtError.invalid_input(
            "PBRT Include nesting exceeds 32 files", source=source
        )
    var span = StringSpan(text)
    var lexer = _Lexer(span.as_bytes(), source)
    var command_token = _Token(span[byte=0:0], False, 1)
    _parse_scene_directives(builder, lexer, command_token, path, loader, depth)


def _parse_scene_directives[
    Loader: AssetLoader
](
    mut builder: _Builder,
    mut lexer: _Lexer,
    mut command_token: _Token[lexer.origin],
    path: String,
    loader: Loader,
    depth: Int,
) raises PbrtError:
    while lexer.has_next():
        lexer.source = PbrtSource(path, lexer.line, "input")
        command_token = lexer.next()
        lexer.source = PbrtSource(
            path, command_token.line, String(command_token.value)
        )
        builder.source = lexer.source.copy()
        if command_token.quoted:
            raise PbrtError.invalid_input(
                t"expected PBRT directive at line {command_token.line}",
                source=lexer.source,
            )

        match command_token.value:
            case "LookAt":
                builder.camera_options.transform = (
                    builder.state.transform.copy()
                )
                builder.camera_options.parse_look_at(lexer)
                builder.state.transform = (
                    builder.camera_options.transform.copy()
                )

            case "Camera":
                builder.camera_options.transform = (
                    builder.state.transform.copy()
                )
                builder.camera_options.parse_camera(lexer)

            case "Film":
                var film_name = lexer.next().value
                if film_name != "rgb":
                    raise PbrtError.unsupported(
                        t"unsupported PBRT film: {film_name}",
                        source=lexer.source,
                    )
                var params = _parse_params(lexer)
                params.require_supported(
                    "rgb film",
                    [
                        "string filename",
                        "integer xresolution",
                        "integer yresolution",
                        "float iso",
                        "float whitebalance",
                        "string sensor",
                        "float maxcomponentvalue",
                    ],
                )
                builder.output_filename = String(
                    params.string_or_empty("string filename")
                )
                var iso = params.f32("float iso", 100.0)
                if not isfinite(iso) or iso <= 0.0:
                    raise PbrtError.invalid_input(
                        "film ISO must be finite and positive",
                        source=lexer.source,
                    )
                var sensor = params.string_or_empty("string sensor")
                builder.film = FilmResponse(iso / 100.0)
                builder.film.white_balance_temperature = params.f32(
                    "float whitebalance", 0
                )
                if sensor == StringSpan("canon_eos_5d_mkiv"):
                    builder.film.sensor_kind = .canon_eos_5d_mkiv
                elif sensor == StringSpan("canon_eos_100d"):
                    builder.film.sensor_kind = .canon_eos_100d
                builder.film_uses_cie1931 = builder.film.sensor_kind == .cie1931
                builder.film.max_component_value = params.f32(
                    "float maxcomponentvalue",
                    builder.film.max_component_value,
                )
                if sensor == StringSpan("canon_eos_5d_mkiv"):
                    # RGB least-squares approximation of PBRT's Canon response,
                    # calibrated with its 24 color swatches under 6500 K daylight.
                    # Exact spectral sensor rendering is outside the RGB model.
                    builder.film.red = Color(
                        0.999688732, 0.000169681, -0.000045901
                    )
                    builder.film.green = Color(
                        0.000976912, 0.998400745, -0.000137268
                    )
                    builder.film.blue = Color(
                        0.000892690, -0.001314436, 0.999711980
                    )
                elif (
                    sensor.byte_length() != 0
                    and sensor != StringSpan("cie1931")
                    and sensor != StringSpan("canon_eos_100d")
                ):
                    raise PbrtError.unsupported(
                        t"unsupported PBRT sensor: {sensor}",
                        source=lexer.source,
                    )
                try:
                    if builder.film.sensor_kind == .canon_eos_100d:
                        builder.film = builder.film.prepared_rgb_sensor()
                    builder.film.validate()
                except error:
                    raise PbrtError.invalid_input(error, source=lexer.source)
                builder.image_width = params.integer("integer xresolution", 640)
                builder.image_height = params.integer(
                    "integer yresolution", 480
                )

            case "Sampler":
                var sampler_name = lexer.next().value
                builder.rng_seed = 2026
                match sampler_name:
                    case "halton":
                        builder.sampler = .HALTON
                    case "sobol":
                        builder.sampler = .OWEN_SOBOL
                    case "zsobol":
                        builder.sampler = .Z_SOBOL
                    case "independent":
                        builder.sampler = .INDEPENDENT
                    case _:
                        raise PbrtError.unsupported(
                            t"unsupported PBRT sampler: {sampler_name}",
                            source=lexer.source,
                        )
                var params = _parse_params(lexer)
                var allowed = List[String](["integer pixelsamples"])
                if builder.sampler == .Z_SOBOL:
                    allowed.extend(
                        [String("integer seed"), "string randomization"]
                    )
                params.require_supported(t"sampler '{sampler_name}'", allowed)
                builder.samples_per_pixel = params.integer(
                    "integer pixelsamples", 16
                )
                if builder.sampler == .Z_SOBOL:
                    var randomization = params.string_or_empty(
                        "string randomization"
                    )
                    if (
                        randomization.byte_length()
                        and randomization != "fastowen"
                    ):
                        raise PbrtError.unsupported(
                            "Z-Sobol supports fastowen randomization",
                            source=lexer.source,
                        )
                    var seed = params.integer("integer seed", 0)
                    if seed < Int(Int32.min) or seed > Int(Int32.max):
                        raise PbrtError.invalid_input(
                            "Z-Sobol seed must fit a signed 32-bit integer",
                            source=lexer.source,
                        )
                    builder.rng_seed = UInt64(UInt32(seed))

            case "Integrator":
                var integrator_name = lexer.next().value
                if not (
                    integrator_name == "path" or integrator_name == "volpath"
                ):
                    raise PbrtError.unsupported(
                        "only the PBRT path/volpath integrators are supported",
                        source=lexer.source,
                    )
                builder.integrator = .MIS
                var params = _parse_params(lexer)
                params.require_supported(
                    t"integrator '{integrator_name}'",
                    ["integer maxdepth"],
                )
                builder.max_depth = params.integer("integer maxdepth", 5)

            case "PixelFilter":
                var filter_name = lexer.next().value
                var params = _parse_params(lexer)
                var allowed = List[String](["float xradius", "float yradius"])
                if filter_name == "gaussian":
                    allowed.append("float sigma")
                params.require_supported(t"filter '{filter_name}'", allowed)
                if filter_name == "gaussian":
                    builder.filter = ReconstructionFilter.gaussian(
                        params.f32("float xradius", 1.5),
                        params.f32("float yradius", 1.5),
                        params.f32("float sigma", 0.5),
                    )
                elif filter_name == "box":
                    builder.filter = ReconstructionFilter(
                        x_radius=params.f32("float xradius", 0.5),
                        y_radius=params.f32("float yradius", 0.5),
                    )
                elif filter_name == "triangle":
                    builder.filter = ReconstructionFilter.triangle(
                        params.f32("float xradius", 2),
                        params.f32("float yradius", 2),
                    )
                else:
                    raise PbrtError.unsupported(
                        (
                            t"unsupported PBRT reconstruction filter:"
                            t" {filter_name}"
                        ),
                        source=lexer.source,
                    )
                try:
                    builder.filter.validate()
                except error:
                    raise PbrtError.invalid_input(error, source=lexer.source)

            case "Accelerator":
                raise PbrtError.unsupported(
                    (
                        "PBRT Accelerator declarations are not supported; Bajo"
                        " selects its acceleration structure"
                    ),
                    source=lexer.source,
                )

            case "ColorSpace":
                var color_space = lexer.next().value
                if not color_space == "srgb":
                    raise PbrtError.unsupported(
                        "only the PBRT sRGB color space is supported",
                        source=lexer.source,
                    )

            case "Option":
                var params = _parse_params(lexer)
                params.require_supported("Option", List[String]())

            case "WorldBegin":
                builder.state.transform = _Transform.identity()
                builder.camera_options.coordinate_systems[
                    "world"
                ] = _Transform.identity()
                builder.in_world = True

            case "CoordinateSystem":
                var name = _quoted_name(lexer)
                builder.camera_options.coordinate_systems[
                    name
                ] = builder.state.transform.copy()

            case "CoordSysTransform":
                builder.state.transform = (
                    builder.camera_options.coordinate_transform(
                        _quoted_name(lexer), source=lexer.source
                    )
                )

            case "ObjectBegin":
                builder.begin_object(_quoted_name(lexer))

            case "ObjectEnd":
                builder.end_object()

            case "ObjectInstance":
                var name = _quoted_name(lexer)
                if not builder.in_world or builder.object_name:
                    raise PbrtError.invalid_input(
                        (
                            "PBRT ObjectInstance requires the world outside an"
                            " object definition"
                        ),
                        source=lexer.source,
                    )
                builder.object_uses.append(
                    _ObjectUse(
                        name,
                        builder.state.transform.copy(),
                        lexer.source.copy(),
                    )
                )

            case "AttributeBegin":
                builder.push_scope(.attribute)

            case "AttributeEnd":
                builder.pop_scope(.attribute)

            case "TransformBegin":
                builder.push_scope(.transform)

            case "TransformEnd":
                builder.pop_scope(.transform)

            case "Identity":
                builder.state.transform = _Transform.identity()

            case "Translate":
                var v = _fixed_f32(lexer, 3)
                builder.state.transform = builder.state.transform.compose(
                    _LocalTransform.from_translation(_VecL(v[0], v[1], v[2]))
                )

            case "Scale":
                var v = _fixed_f32(lexer, 3)
                builder.state.transform = builder.state.transform.compose(
                    _LocalTransform.from_scale(_VecL(v[0], v[1], v[2]))
                )

            case "Rotate":
                var v = _fixed_f32(lexer, 4)
                builder.state.transform = builder.state.transform.compose(
                    _rotation_transform(
                        v[0], v[1], v[2], v[3], source=lexer.source
                    )
                )

            case "Transform":
                builder.state.transform = _parse_transform_matrix[.WORLD](
                    _bracket_values(lexer), source=lexer.source
                )

            case "ConcatTransform":
                builder.state.transform = builder.state.transform.compose(
                    _parse_transform_matrix[.LOCAL](
                        _bracket_values(lexer), source=lexer.source
                    )
                )

            case "ReverseOrientation":
                builder.state.reverse_orientation = (
                    not builder.state.reverse_orientation
                )

            case "Texture":
                _texture(
                    builder,
                    String(lexer.next().value),
                    lexer.next().value,
                    lexer.next().value,
                    _parse_params(lexer),
                    path,
                )

            case "Material":
                var model = lexer.next().value
                builder.state.surface = _surface(
                    builder, model, _parse_params(lexer), path
                )

            case "MakeNamedMaterial":
                var name = String(lexer.next().value)
                var params = _parse_params(lexer)
                if case .some(model) = params.string("string type"):
                    builder.named_materials[name] = _surface(
                        builder, model, params, path, named=True
                    )
                else:
                    builder.named_materials[name] = _surface(
                        builder,
                        StringSpan("diffuse"),
                        params,
                        path,
                        named=True,
                    )

            case "NamedMaterial":
                var name = String(lexer.next().value)
                if name not in builder.named_materials:
                    raise PbrtError.invalid_input(
                        t"unknown PBRT named material: {name}",
                        source=lexer.source,
                    )
                builder.state.surface = _lookup(
                    builder.named_materials, name, source=lexer.source
                )

            case "LightSource":
                var model = lexer.next().value
                var params = _parse_params(lexer)
                if model == "point" or model == "spot" or model == "distant":
                    _delta_light(builder, model, params)
                    continue
                if not model == "infinite":
                    raise PbrtError.unsupported(
                        t"unsupported PBRT light: {model}",
                        source=lexer.source,
                    )
                var allowed = _radiometric_declarations("L")
                allowed.extend([String("string filename"), "float scale"])
                params.require_supported("infinite light", allowed)
                var environment: Environment
                var multiplier = params.color("L", Color(1.0)) * params.f32(
                    "float scale", 1.0
                )
                var filename = params.string_or_empty("string filename")
                if filename.byte_length() == 0:
                    environment = Environment.uniform(multiplier)
                else:
                    var image_path = std.os.path.join(
                        std.os.path.dirname(path), String(filename)
                    )
                    var image_index = builder.image_index(image_path)
                    var inverse = builder.state.transform.inverse()
                    if not inverse.mask[0]:
                        raise PbrtError.invalid_input(
                            "PBRT infinite light transform is singular",
                            source=lexer.source,
                        )
                    environment = Environment.image(
                        image_index,
                        multiplier,
                        inverse.inv,
                        builder.state.transform,
                    )
                var source = _radiometric_parameter(
                    builder, params, "L", Color(1)
                )
                var scale = _append_spectrum(
                    builder,
                    SpectrumSource.constant(params.f32("float scale", 1)),
                )
                if params.has("spectrum L"):
                    environment.scale = source.scale * params.f32(
                        "float scale", 1
                    )
                environment.spectrum = _append_spectrum(
                    builder, SpectrumSource.product(source.spectrum, scale)
                )
                if builder.has_environment:
                    builder.scene.add_environment(environment)
                else:
                    builder.scene.set_environment(environment)
                builder.has_environment = True

            case "AreaLightSource":
                var model = lexer.next().value
                if not model == "diffuse":
                    raise PbrtError.unsupported(
                        "only diffuse PBRT area lights are supported",
                        source=lexer.source,
                    )
                var params = _parse_params(lexer)
                var allowed = _radiometric_declarations("L")
                allowed.extend([String("float scale"), "bool twosided"])
                params.require_supported("diffuse area light", allowed)
                builder.state.area_light = True
                var emission = params.color("L", Color(1.0))
                if params.has("blackbody L"):
                    emission = _pbrt_blackbody(
                        params.f32("blackbody L", 6500.0), source=lexer.source
                    )
                builder.state.emission = emission * params.f32(
                    "float scale", 1.0
                )
                var source = _radiometric_parameter(
                    builder, params, "L", Color(1)
                )
                var scale = _append_spectrum(
                    builder,
                    SpectrumSource.constant(params.f32("float scale", 1)),
                )
                if params.has("spectrum L"):
                    builder.state.emission = source.scale * params.f32(
                        "float scale", 1
                    )
                builder.state.emission_spectrum = _append_spectrum(
                    builder, SpectrumSource.product(source.spectrum, scale)
                )
                builder.state.emission_two_sided = params.string_or_empty(
                    "bool twosided"
                ) == StringSpan("true")

            case "MakeNamedMedium":
                var name = String(lexer.next().value)
                var params = _parse_params(lexer)
                if params.string_or_empty("string type") != StringSpan(
                    "homogeneous"
                ):
                    raise PbrtError.unsupported(
                        "only homogeneous absorption media are supported",
                        source=lexer.source,
                    )
                var allowed = List[String](["string type", "float scale"])
                allowed.extend(_radiometric_declarations("sigma_a"))
                allowed.extend(_radiometric_declarations("sigma_s"))
                params.require_supported(
                    "homogeneous absorption medium", allowed
                )
                var scattering = _radiometric_parameter(
                    builder, params, "sigma_s", Color(0)
                )
                var sigma_s = scattering.scale
                # A curve may be zero at the three legacy RGB wavelengths.
                var pending = List[UInt32]([scattering.spectrum])
                while pending:
                    var node = builder.scene.surfaces.spectrum_sources[
                        Int(pending.pop())
                    ].copy()
                    if node.kind == SpectrumSource.CURVE:
                        for i in range(
                            1,
                            len(
                                builder.scene.surfaces.optical_spectra[
                                    Int(node.first)
                                ].samples
                            ),
                            2,
                        ):
                            if (
                                builder.scene.surfaces.optical_spectra[
                                    Int(node.first)
                                ].samples[i]
                                != 0
                            ):
                                raise PbrtError.unsupported(
                                    "medium scattering is not supported",
                                    source=lexer.source,
                                )
                    elif node.kind == SpectrumSource.BLACKBODY:
                        raise PbrtError.unsupported(
                            "medium scattering is not supported",
                            source=lexer.source,
                        )
                if sigma_s.x != 0.0 or sigma_s.y != 0.0 or sigma_s.z != 0.0:
                    raise PbrtError.unsupported(
                        "medium scattering is not supported",
                        source=lexer.source,
                    )
                var absorption = _radiometric_parameter(
                    builder, params, "sigma_a", Color(0)
                )
                var scale = _append_spectrum(
                    builder,
                    SpectrumSource.constant(params.f32("float scale", 1)),
                )
                var spectrum = _append_spectrum(
                    builder,
                    SpectrumSource.product(absorption.spectrum, scale),
                )
                var medium_scale = params.f32("float scale", 1)
                try:
                    builder.named_media[name] = builder.scene.media.add(
                        absorption.scale * medium_scale, spectrum
                    )
                except error:
                    raise PbrtError.invalid_input(error, source=lexer.source)

            case "MediumInterface":
                var inside_name = String(lexer.next().value)
                var outside_name = String(lexer.next().value)
                var inside = UInt32(0)
                var outside = UInt32(0)
                if inside_name:
                    if inside_name not in builder.named_media:
                        raise PbrtError.invalid_input(
                            t"unknown inside medium: {inside_name}",
                            source=lexer.source,
                        )
                    inside = _lookup(
                        builder.named_media, inside_name, source=lexer.source
                    )
                if outside_name:
                    if outside_name not in builder.named_media:
                        raise PbrtError.invalid_input(
                            t"unknown outside medium: {outside_name}",
                            source=lexer.source,
                        )
                    outside = _lookup(
                        builder.named_media, outside_name, source=lexer.source
                    )
                builder.state.medium_boundary = inside | (outside << 16)

            case "Shape":
                var sphere_begin = len(builder.scene.spheres)
                var triangle_begin = len(builder.scene.triangle_surfaces)
                var instance_begin = len(builder.scene.triangle_instances)
                var shape_kind = lexer.next().value
                var shape_params = _parse_params(lexer)
                var alpha = _scalar_parameter(
                    builder, shape_params, "alpha", 1.0
                )
                _shape(
                    builder,
                    shape_kind,
                    shape_params,
                    path,
                    loader,
                )
                if builder.object_name:
                    builder.capture_object_shape(
                        sphere_begin,
                        instance_begin,
                        _ObjectBindings(
                            builder.state.surface.copy(),
                            Opacity(
                                alpha.scale,
                                alpha.image_index,
                                alpha.u_scale,
                                alpha.v_scale,
                            ),
                            AreaEmitter(
                                builder.state.emission,
                                builder.state.emission_two_sided,
                                builder.state.emission_spectrum,
                            ),
                            builder.state.area_light,
                            builder.state.medium_boundary,
                        ),
                    )
                    continue
                if builder.state.area_light:
                    var emitter = AreaEmitter(
                        builder.state.emission,
                        builder.state.emission_two_sided,
                        builder.state.emission_spectrum,
                    )
                    for index in range(
                        sphere_begin, len(builder.scene.spheres)
                    ):
                        builder.scene.emission.records[
                            PrimitiveId(.SPHERE, UInt32(index)).value
                        ] = emitter.copy()
                    for index in range(
                        triangle_begin, len(builder.scene.triangle_surfaces)
                    ):
                        builder.scene.emission.records[
                            PrimitiveId(.TRIANGLE, UInt32(index)).value
                        ] = emitter.copy()
                    for index in range(
                        instance_begin,
                        len(builder.scene.triangle_instances),
                    ):
                        builder.scene.emission.records[
                            PrimitiveId(.TRIANGLE_INSTANCE, UInt32(index)).value
                        ] = emitter.copy()
                if alpha.scale != 1.0 or alpha.image_index != NO_TEXTURE:
                    var opacity = Opacity(
                        alpha.scale,
                        alpha.image_index,
                        alpha.u_scale,
                        alpha.v_scale,
                    )
                    for index in range(
                        sphere_begin, len(builder.scene.spheres)
                    ):
                        builder.scene.opacity.records[
                            PrimitiveId(.SPHERE, UInt32(index)).value
                        ] = opacity.copy()
                    for index in range(
                        triangle_begin, len(builder.scene.triangle_surfaces)
                    ):
                        builder.scene.opacity.records[
                            PrimitiveId(.TRIANGLE, UInt32(index)).value
                        ] = opacity.copy()
                    for index in range(
                        instance_begin,
                        len(builder.scene.triangle_instances),
                    ):
                        builder.scene.opacity.records[
                            PrimitiveId(.TRIANGLE_INSTANCE, UInt32(index)).value
                        ] = opacity.copy()
                var boundary = builder.state.medium_boundary
                if boundary != 0:
                    for index in range(
                        sphere_begin, len(builder.scene.spheres)
                    ):
                        SceneMedia.set_boundary(
                            builder.scene.media.spheres, index, boundary
                        )
                    for index in range(
                        triangle_begin, len(builder.scene.triangle_surfaces)
                    ):
                        SceneMedia.set_boundary(
                            builder.scene.media.triangles, index, boundary
                        )
                    for index in range(
                        instance_begin,
                        len(builder.scene.triangle_instances),
                    ):
                        SceneMedia.set_boundary(
                            builder.scene.media.instances, index, boundary
                        )

            case "Include":
                var include_path = _include_path(lexer, path)
                _parse_text(
                    builder,
                    _read_pbrt_text(include_path, loader),
                    include_path,
                    loader,
                    depth + 1,
                )

            case "WorldEnd":
                pass

            case _:
                raise PbrtError.unsupported(
                    (
                        t"unsupported PBRT directive '{command_token.value}' at"
                        t" line {command_token.line}"
                    ),
                    source=lexer.source,
                )


def _parse_pbrt[
    Loader: AssetLoader
](
    text: String, path: String, loader: Loader
) raises PbrtError -> SceneDescription:
    var builder = _Builder(PbrtSource(path, 1, "scene"))
    try:
        _parse_text(builder, text, path, loader, 0)
    except error:
        builder^.abort()
        raise error^
    builder.source = PbrtSource(path, 0, "scene")
    return builder^.finish(loader)


def _parse_camera_text[
    Loader: AssetLoader
](
    mut options: _CameraOptions,
    text: String,
    path: String,
    loader: Loader,
    depth: Int,
) raises PbrtError -> Bool:
    """Parse only the PBRT options block, stopping before scene assets."""
    var source = PbrtSource(path, 1, "scene")
    if depth > 32:
        raise PbrtError.invalid_input(
            "PBRT Include nesting exceeds 32 files", source=source
        )
    var span = StringSpan(text)
    var lexer = _Lexer(span.as_bytes(), source)
    var command_token = _Token(span[byte=0:0], False, 1)
    return _parse_camera_directives(
        options, lexer, command_token, path, loader, depth
    )


def _parse_camera_directives[
    Loader: AssetLoader
](
    mut options: _CameraOptions,
    mut lexer: _Lexer,
    mut command_token: _Token[lexer.origin],
    path: String,
    loader: Loader,
    depth: Int,
) raises PbrtError -> Bool:
    while lexer.has_next():
        lexer.source = PbrtSource(path, lexer.line, "input")
        command_token = lexer.next()
        lexer.source = PbrtSource(
            path, command_token.line, String(command_token.value)
        )
        options.source = lexer.source.copy()
        if command_token.quoted:
            raise PbrtError.invalid_input(
                t"expected PBRT directive at line {command_token.line}",
                source=lexer.source,
            )

        match command_token.value:
            case "WorldBegin":
                return True

            case "LookAt":
                options.parse_look_at(lexer)

            case "Camera":
                options.parse_camera(lexer)

            case "CoordinateSystem":
                var name = _quoted_name(lexer)
                options.coordinate_systems[name] = options.transform.copy()

            case "CoordSysTransform":
                options.transform = options.coordinate_transform(
                    _quoted_name(lexer), source=lexer.source
                )

            case "Film":
                var params = _named_params(lexer)
                try:
                    options.image_width = params.integer(
                        "integer xresolution", 640
                    )
                    options.image_height = params.integer(
                        "integer yresolution", 480
                    )
                except:
                    pass

            case "Sampler" | "Integrator" | "PixelFilter" | "Accelerator":
                _ = _named_params(lexer)

            case "ColorSpace":
                _ = lexer.next()

            case "Option":
                _ = _parse_params(lexer)

            case "Identity":
                options.transform = _Transform.identity()

            case "Translate":
                var v = _fixed_f32(lexer, 3)
                options.transform = options.transform.compose(
                    _LocalTransform.from_translation(_VecL(v[0], v[1], v[2]))
                )

            case "Scale":
                var v = _fixed_f32(lexer, 3)
                options.transform = options.transform.compose(
                    _LocalTransform.from_scale(_VecL(v[0], v[1], v[2]))
                )

            case "Rotate":
                var v = _fixed_f32(lexer, 4)
                options.transform = options.transform.compose(
                    _rotation_transform(
                        v[0], v[1], v[2], v[3], source=lexer.source
                    )
                )

            case "Transform":
                options.transform = _parse_transform_matrix[.WORLD](
                    _bracket_values(lexer), source=lexer.source
                )

            case "ConcatTransform":
                options.transform = options.transform.compose(
                    _parse_transform_matrix[.LOCAL](
                        _bracket_values(lexer), source=lexer.source
                    )
                )

            case "Include":
                var include_path = _include_path(lexer, path)
                if _parse_camera_text(
                    options,
                    _read_pbrt_text(include_path, loader),
                    include_path,
                    loader,
                    depth + 1,
                ):
                    return True
            case _:
                raise PbrtError.unsupported(
                    (
                        t"unsupported PBRT options directive"
                        t" '{command_token.value}' at line {command_token.line}"
                    ),
                    source=lexer.source,
                )
    return False


def _parse_pbrt_camera[
    Loader: AssetLoader
](text: String, path: String, loader: Loader) raises PbrtError -> Camera:
    var options = _CameraOptions(PbrtSource(path, 1, "Camera"))
    _ = _parse_camera_text(options, text, path, loader, 0)
    return options.to_camera()


def _parse_integer(
    text: StringSpan, context: String, *, source: PbrtSource
) raises PbrtError -> Int:
    try:
        return _parse_int_f32(text, context)
    except error:
        raise PbrtError.invalid_input(error, source=source)


def _lookup[
    value_type: Copyable
](
    values: Dict[String, value_type], key: String, *, source: PbrtSource
) raises PbrtError -> value_type:
    try:
        return values[key].copy()
    except error:
        raise PbrtError.invalid_input(error, source=source)


def _read_pbrt_text[
    Loader: AssetLoader
](path: String, loader: Loader) raises PbrtError -> String:
    try:
        return loader.read_text(path)
    except error:
        raise PbrtError.invalid_input(error, source=PbrtSource(path, 0, "read"))


def _pbrt_blackbody(
    temperature: Float32, *, source: PbrtSource
) raises PbrtError -> Color:
    try:
        return _blackbody_rgb(temperature)
    except error:
        raise PbrtError.invalid_input(error, source=source)


def _rotation_transform(
    angle: Float32, x: Float32, y: Float32, z: Float32, *, source: PbrtSource
) raises PbrtError -> _LocalTransform:
    try:
        return _LocalTransform.from_axis_angle(
            _VecL(x, y, z), degrees_to_radians(angle)
        )
    except error:
        raise PbrtError.invalid_input(error, source=source)


def _spectrum_scalar(
    text: StringSpan, name: String, *, source: PbrtSource
) raises PbrtError -> Float32:
    try:
        return _parse_f32(text, source=source)
    except PbrtError:
        raise PbrtError.unsupported(
            t"unsupported named spectrum or spectrum file: {text}",
            "spectrum " + name,
            source=source,
        )
