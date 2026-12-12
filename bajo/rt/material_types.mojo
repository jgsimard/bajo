"""Material, texture, environment, and surface storage types."""
from std.memory import MutOpaquePointer
from layout import TileTensor, Coord, Idx, row_major
from bajo.core.image import ImageTexture
from bajo.core.texture_filter import TextureFootprint
from bajo.rt.texture_footprint import (
    ShadingDifferentials,
    normalized_derivative,
)
from bajo.core.geometry import normal_from_slopes as bump_normal

from std.sys.info import size_of
from std.memory import bitcast
from std.builtin.device_passable import DevicePassable, DeviceTypeEncoder
from bajo.rt.texture_math import (
    mapped_normal,
    albedo_from_texture,
    roughness_from_scalar,
    bump_slope_scalar,
)
from bajo.core.color import Color
from bajo.core.spectrum import PiecewiseLinearSpectrum
from bajo.rt.spectrum_sources import SpectrumSource, NO_SPECTRUM
from std.utils.numerics import isfinite

from bajo.core import Affine3f32, Vec3, normalize
from bajo.core.tensor_gather import gather_record_vec3, gather_record_field
from bajo.bvh.constants import PrimitiveKind


comptime NO_TEXTURE = UInt32.max


enum EnvironmentKind(DevicePassable, Writable):
    """Environment model."""

    case black
    case procedural
    case uniform
    case image

    def value(self) -> UInt32:
        return UInt32(self._get_enum_discriminant())

    def __init__(out self, value: UInt32):
        debug_assert(value <= 3)
        match Int(value):
            case 0:
                self = Self.black
            case 1:
                self = Self.procedural
            case 2:
                self = Self.uniform
            case _:
                self = Self.image

    comptime device_type: AnyType = Self

    def _to_device_type(
        self, mut encoder: Some[DeviceTypeEncoder], target: MutOpaquePointer[_]
    ):
        encoder.encode(self, target)

    @staticmethod
    def get_type_name() -> String:
        return "EnvironmentKind"


struct Environment(Copyable, Writable):
    """Scene-owned radiance for rays that leave the world."""

    var kind: EnvironmentKind
    var texture_index: UInt32
    var scale: Color
    var spectrum: UInt32
    var world_to_light: Affine3f32[.world, .local]
    var light_to_world: Affine3f32[.local, .world]

    def __init__(out self):
        self.kind = .procedural
        self.texture_index = NO_TEXTURE
        self.scale = Color(1.0)
        self.spectrum = NO_SPECTRUM
        self.world_to_light = Affine3f32[.world, .local].identity()
        self.light_to_world = Affine3f32[.local, .world].identity()

    @staticmethod
    def black() -> Self:
        var result = Self()
        result.kind = .black
        result.scale = Color(0.0)
        return result^

    @staticmethod
    def uniform(radiance: Color) -> Self:
        var result = Self()
        result.kind = .uniform
        result.scale = radiance
        return result^

    @staticmethod
    def image(
        texture_index: UInt32,
        scale: Color,
        world_to_light: Affine3f32[.world, .local],
        light_to_world: Affine3f32[.local, .world],
    ) -> Self:
        var result = Self()
        result.kind = .image
        result.texture_index = texture_index
        result.scale = scale
        result.world_to_light = world_to_light.copy()
        result.light_to_world = light_to_world.copy()
        return result^


enum MaterialKind(Equatable, ImplicitlyCopyable, Writable):
    case lambertian
    case metal
    case dielectric
    case emissive
    case coated_diffuse
    case mix

    comptime has_bsdf[kind: Self] = kind != Self.emissive

    def __init__(out self, value: UInt32):
        debug_assert(value <= 5)
        match Int(value):
            case 0:
                self = Self.lambertian
            case 1:
                self = Self.metal
            case 2:
                self = Self.dielectric
            case 3:
                self = Self.emissive
            case 4:
                self = Self.coated_diffuse
            case _:
                self = Self.mix

    def value(self) -> UInt32:
        return UInt32(self._get_enum_discriminant())


comptime SURFACE_KIND_BITS = UInt32(4)
comptime SURFACE_INDEX_BITS = 32 - SURFACE_KIND_BITS
comptime SURFACE_INDEX_MASK = UInt32((1 << SURFACE_INDEX_BITS) - 1)


comptime PRIMITIVE_KIND_BITS = UInt32(4)
comptime PRIMITIVE_INDEX_BITS = 32 - PRIMITIVE_KIND_BITS
comptime PRIMITIVE_INDEX_MASK = UInt32((1 << PRIMITIVE_INDEX_BITS) - 1)


def sample_mix_branch(amount: Float32, mut random: Float32) -> Int:
    """Choose a child and remap its uniform variate for nested mixes."""
    if random < amount:
        random /= amount
        return 1
    random = (random - amount) / (1.0 - amount)
    return 0


enum Integrator(Equatable, ImplicitlyCopyable, Writable):
    """Render algorithm."""

    case path
    case normals
    case ao
    case nee
    case mis

    comptime is_path_tracing[integrator: Self] = (
        integrator == Self.path
        or integrator == Self.nee
        or integrator == Self.mis
    )
    comptime uses_direct_lighting[integrator: Self] = (
        integrator == Self.nee or integrator == Self.mis
    )
    comptime uses_visibility[integrator: Self] = (
        integrator == Self.ao or Self.uses_direct_lighting[integrator]
    )


@fieldwise_init
struct PrimitiveId(Copyable, Writable):
    var value: UInt32

    def __init__(out self, kind: PrimitiveKind, index: UInt32):
        debug_assert["safe", _use_compiler_assume=True](kind != .unknown)
        debug_assert["safe", _use_compiler_assume=True](
            index < (UInt32(1) << PRIMITIVE_INDEX_BITS)
        )
        self.value = (kind.value() << PRIMITIVE_INDEX_BITS) | index

    def kind(self) -> PrimitiveKind:
        return PrimitiveKind(self.value >> PRIMITIVE_INDEX_BITS)

    def index(self) -> UInt32:
        return self.value & PRIMITIVE_INDEX_MASK


@fieldwise_init
struct SurfaceId[length: SIMDLength = 1](Copyable, Writable):
    var value: SIMD[.uint32, Self.length]

    def __init__(out self, kind: MaterialKind, index: UInt32):
        debug_assert["safe", _use_compiler_assume=True](
            index < (UInt32(1) << SURFACE_INDEX_BITS)
        )
        self.value = Self.pack_raw(kind, index)

    @staticmethod
    def pack_raw(kind: MaterialKind, index: UInt32) -> UInt32:
        return (kind.value() << SURFACE_INDEX_BITS) | index

    def kind(self) -> MaterialKind:
        comptime assert Self.length == 1
        return Self.kind_from_raw(self.value[0])

    def index(self) -> UInt32:
        comptime assert Self.length == 1
        return Self.index_from_raw(self.value[0])

    @staticmethod
    def from_raw(value: UInt32) -> SurfaceId[1]:
        return SurfaceId[1](SIMD[.uint32, 1](value))

    @staticmethod
    def kind_from_raw(value: UInt32) -> MaterialKind:
        return MaterialKind(value >> SURFACE_INDEX_BITS)

    @staticmethod
    def index_from_raw(value: UInt32) -> UInt32:
        return value & SURFACE_INDEX_MASK

    def get(self, lane: Int) -> SurfaceId[1]:
        return SurfaceId[1](self.value[lane])


@inline(.always)
def _color_in_range(value: Color, bounded: Bool = True) -> Bool:
    return not (
        value.x < 0
        or (bounded and value.x > 1)
        or value.y < 0
        or (bounded and value.y > 1)
        or value.z < 0
        or (bounded and value.z > 1)
    )


@inline(.always)
def _unit_interval(value: Float32) -> Bool:
    return isfinite(value) and value >= 0 and value <= 1


@inline(.always)
def _validate_albedo[
    label: StaticString
](albedo: Color, texture: UInt32) raises:
    if not albedo.is_finite()[0]:
        comptime message = label + " albedo must be finite"
        raise Error(message)
    if not _color_in_range(albedo, texture == NO_TEXTURE):
        comptime message = label + " albedo must be within [0, 1]"
        raise Error(message)


@inline(.always)
def _validate_displacement[
    label: StaticString
](scale: Float32, u: Float32, v: Float32) raises:
    if not isfinite(scale) or not isfinite(u) or not isfinite(v):
        comptime message = label + " displacement parameters must be finite"
        raise Error(message)


@inline(.always)
def _validate_material_index[
    label: StaticString
](index: UInt32, count: Int) raises:
    if index != NO_TEXTURE and index >= UInt32(count):
        comptime message = label + " index is out of range"
        raise Error(message)


struct Lambertian(Copyable, Writable):
    var albedo: Color
    var texture_index: UInt32

    def __init__(out self, albedo: Color, texture_index: UInt32 = NO_TEXTURE):
        self.albedo = albedo
        self.texture_index = texture_index

    def validate(self) raises:
        _validate_albedo["lambertian"](self.albedo, self.texture_index)


struct Metal(Copyable, Writable):
    var albedo: Color
    var fuzz: Float32
    var texture_index: UInt32

    def __init__(
        out self,
        albedo: Color,
        fuzz: Float32,
        texture_index: UInt32 = NO_TEXTURE,
    ):
        self.albedo = albedo
        self.fuzz = fuzz
        self.texture_index = texture_index

    def validate(self) raises:
        _validate_albedo["metal"](self.albedo, self.texture_index)
        if not isfinite(self.fuzz):
            raise Error("metal fuzz must be finite")
        if self.fuzz < 0.0 or self.fuzz > 1.0:
            raise Error("metal fuzz must be within [0, 1]")


struct CoatedDiffuse(Copyable, Writable):
    """Shared layered material: dielectric coat over diffuse or conductor.

    Zero conductor eta and k select the diffuse substrate. The historical type and
    surface kind retain one CPU/GPU shading pipeline for both substrates.
    """

    var albedo: Color
    var roughness: Float32
    var eta: Float32
    var texture_index: UInt32
    var displacement_texture_index: UInt32
    var displacement_scale: Float32
    var displacement_u_scale: Float32
    var displacement_v_scale: Float32
    var thickness: Float32
    var layer_albedo: Color
    var g: Float32
    var max_depth: Int
    var n_samples: Int
    var conductor_eta: Color
    var conductor_k: Color
    var conductor_roughness: Float32
    var roughness_texture_index: UInt32
    var roughness_scale: Float32
    var roughness_u_scale: Float32
    var roughness_v_scale: Float32
    var remap_roughness: Bool
    var conductor_eta_spectrum: UInt32
    var conductor_k_spectrum: UInt32
    var conductor_reflectance: Bool

    def __init__(
        out self,
        albedo: Color,
        roughness: Float32,
        eta: Float32,
        texture_index: UInt32,
        displacement_texture_index: UInt32,
        displacement_scale: Float32,
        displacement_u_scale: Float32,
        displacement_v_scale: Float32,
        thickness: Float32,
        layer_albedo: Color,
        g: Float32,
        max_depth: Int,
        n_samples: Int,
        conductor_eta: Color = Color(0.0),
        conductor_k: Color = Color(0.0),
        conductor_roughness: Float32 = 0.0,
    ):
        self.albedo = albedo
        self.roughness = roughness
        self.eta = eta
        self.texture_index = texture_index
        self.displacement_texture_index = displacement_texture_index
        self.displacement_scale = displacement_scale
        self.displacement_u_scale = displacement_u_scale
        self.displacement_v_scale = displacement_v_scale
        self.thickness = thickness
        self.layer_albedo = layer_albedo
        self.g = g
        self.max_depth = max_depth
        self.n_samples = n_samples
        self.conductor_eta = conductor_eta
        self.conductor_k = conductor_k
        self.conductor_roughness = conductor_roughness
        self.roughness_texture_index = NO_TEXTURE
        self.roughness_scale = 1.0
        self.roughness_u_scale = 1.0
        self.roughness_v_scale = 1.0
        self.remap_roughness = True
        self.conductor_eta_spectrum = NO_TEXTURE
        self.conductor_k_spectrum = NO_TEXTURE
        self.conductor_reflectance = False

    def validate(self) raises:
        if (
            not self.conductor_eta.is_finite()[0]
            or not self.conductor_k.is_finite()[0]
        ):
            raise Error("conductor optical constants must be finite")
        if not _color_in_range(
            self.conductor_eta, False
        ) or not _color_in_range(self.conductor_k, False):
            raise Error("conductor optical constants must be non-negative")
        if (
            not isfinite(self.roughness_scale)
            or not isfinite(self.roughness_u_scale)
            or not isfinite(self.roughness_v_scale)
            or self.roughness_scale < 0.0
        ):
            raise Error("conductor roughness texture parameters are invalid")
        if not _unit_interval(self.conductor_roughness):
            raise Error("conductor roughness must be within [0, 1]")
        _validate_albedo["coated diffuse"](self.albedo, self.texture_index)
        if not _unit_interval(self.roughness):
            raise Error("coated diffuse roughness must be within [0, 1]")
        if not isfinite(self.eta) or self.eta <= 0.0:
            raise Error("coated diffuse eta must be positive")
        if not isfinite(self.thickness) or self.thickness < 0.0:
            raise Error("coated diffuse thickness must be non-negative")
        if not self.layer_albedo.is_finite()[0] or not _color_in_range(
            self.layer_albedo
        ):
            raise Error("coated diffuse layer albedo must be within [0, 1]")
        if not isfinite(self.g) or self.g < -1.0 or self.g > 1.0:
            raise Error("coated diffuse g must be within [-1, 1]")
        if self.max_depth <= 0:
            raise Error("coated diffuse max depth must be positive")
        if self.n_samples <= 0:
            raise Error("coated diffuse sample count must be positive")
        _validate_displacement["coated diffuse"](
            self.displacement_scale,
            self.displacement_u_scale,
            self.displacement_v_scale,
        )


struct Dielectric(Copyable, Writable):
    var refraction_index: Float32
    var roughness: Float32
    var eta_spectrum: UInt32
    var displacement_texture_index: UInt32
    var displacement_scale: Float32
    var displacement_u_scale: Float32
    var displacement_v_scale: Float32

    def __init__(
        out self,
        refraction_index: Float32,
        displacement_texture_index: UInt32 = NO_TEXTURE,
        displacement_scale: Float32 = 0.0,
        displacement_u_scale: Float32 = 1.0,
        displacement_v_scale: Float32 = 1.0,
        roughness: Float32 = 0.0,
    ):
        self.refraction_index = refraction_index
        self.roughness = roughness
        self.eta_spectrum = NO_TEXTURE
        self.displacement_texture_index = displacement_texture_index
        self.displacement_scale = displacement_scale
        self.displacement_u_scale = displacement_u_scale
        self.displacement_v_scale = displacement_v_scale

    def validate(self) raises:
        if not _unit_interval(self.roughness):
            raise Error("dielectric roughness must be finite and within [0, 1]")
        _validate_displacement["dielectric"](
            self.displacement_scale,
            self.displacement_u_scale,
            self.displacement_v_scale,
        )
        if not isfinite(self.refraction_index):
            raise Error("dielectric refraction index must be finite")
        if self.refraction_index <= 0.0:
            raise Error("dielectric refraction index must be positive")


@fieldwise_init
struct Emissive(Copyable, Writable):
    var radiance: Color

    def validate(self) raises:
        if not self.radiance.is_finite()[0]:
            raise Error("emissive radiance must be finite")
        if (
            self.radiance.x[0] < 0.0
            or self.radiance.y[0] < 0.0
            or self.radiance.z[0] < 0.0
        ):
            raise Error("emissive radiance must be non-negative")


def _material_field_index[Material: Copyable, name: StaticString]() -> Int:
    comptime fields = reflect[Material].field_names()
    comptime for field in range(len(fields)):
        comptime if StaticString(fields[field]) == name:
            return field
    return -1


@inline(.always)
def gather_material_field[
    Material: Copyable, length: SIMDLength, //, dtype: DType, name: StaticString
](
    materials: ImmSpan[Material, _],
    ids: SIMD[.uint32, length],
    component: Int = 0,
) -> SIMD[dtype, length]:
    """Gather a typed authoring field using its actual address and record stride.
    """
    comptime field = _material_field_index[Material, name]()
    comptime assert field >= 0, "unknown material field"
    comptime assert size_of[Material]() % size_of[Scalar[dtype]]() == 0
    comptime Field = reflect[Material].field_types()[field]
    comptime assert (
        Field == Scalar[dtype]
        or (Field == Color and dtype == .float32)
        or (Field == Bool and dtype == .uint8)
    )
    comptime assert size_of[Color]() == 3 * size_of[Float32]()
    ref value = reflect[Material].field_ref[field](materials[0])
    var pointer = Pointer(to=value).unsafe_bitcast[Scalar[dtype]]()
    var offsets = ids.cast[.int64]() * Int64(
        size_of[Material]() // size_of[Scalar[dtype]]()
    ) + Int64(component)
    return pointer.unsafe_gather(offsets)


@inline(.always)
def _gather_albedo_fields[
    Material: Copyable, length: SIMDLength
](materials: ImmSpan[Material, _], ids: SIMD[.uint32, length]) -> Tuple[
    Vec3[.float32, .world, length], SIMD[.uint32, length]
]:
    return (
        Vec3[.float32, .world, length](
            gather_material_field[.float32, "albedo"](materials, ids, 0),
            gather_material_field[.float32, "albedo"](materials, ids, 1),
            gather_material_field[.float32, "albedo"](materials, ids, 2),
        ),
        gather_material_field[.uint32, "texture_index"](materials, ids),
    )


@inline(.always)
def _sample_material_texture[
    length: SIMDLength, filtered: Bool, scalar: Bool, bilinear: Bool
](
    image: ImageTexture,
    u: SIMD[.float32, length],
    v: SIMD[.float32, length],
    footprint: TextureFootprint[length],
) -> Vec3[.float32, .world, length]:
    comptime if filtered:
        comptime if scalar:
            var value = image.sample_scalar_filtered(u, v, footprint)
            return Vec3[.float32, .world, length](value, value, value)
        else:
            return image.sample_filtered(u, v, footprint)
    else:
        return image.sample_bilinear(u, v) if bilinear else image.sample(u, v)


struct SurfaceStore(Defaultable):
    var lambertians: List[Lambertian]
    var metals: List[Metal]
    var dielectrics: List[Dielectric]
    var emissives: List[Emissive]
    var coated_diffuses: List[CoatedDiffuse]
    var image_textures: List[ImageTexture]
    var optical_spectra: List[PiecewiseLinearSpectrum]
    var spectrum_sources: List[SpectrumSource]
    var albedo_spectra: Dict[UInt32, UInt32]
    var dielectric_eta_sources: Dict[UInt32, UInt32]
    var layer_albedo_spectra: Dict[UInt32, UInt32]
    var normal_maps: Dict[UInt32, UInt32]
    # Mix nodes refer only to existing surfaces, forming an acyclic graph.
    var mix_surfaces: List[UInt32]
    var mix_amounts: List[Float32]
    var mix_texture_indices: List[UInt32]
    var mix_uv_scales: List[Float32]

    def contains(self, surface: SurfaceId[1]) -> Bool:
        match surface.kind():
            case .lambertian:
                return surface.index() < UInt32(len(self.lambertians))
            case .metal:
                return surface.index() < UInt32(len(self.metals))
            case .dielectric:
                return surface.index() < UInt32(len(self.dielectrics))
            case .emissive:
                return surface.index() < UInt32(len(self.emissives))
            case .coated_diffuse:
                return surface.index() < UInt32(len(self.coated_diffuses))
            case .mix:
                return surface.index() < UInt32(len(self.mix_amounts))

    def add_mix(
        mut self,
        first: SurfaceId[1],
        second: SurfaceId[1],
        amount: Float32,
        texture_index: UInt32 = NO_TEXTURE,
        u_scale: Float32 = 1.0,
        v_scale: Float32 = 1.0,
    ) raises -> SurfaceId[1]:
        if not isfinite(amount) or amount < 0.0 or amount > 1.0:
            raise Error("mix amount must be within [0, 1]")
        if not self.contains(first) or not self.contains(second):
            raise Error("mix material reference is out of range")
        if first.kind() == .emissive or second.kind() == .emissive:
            raise Error("mix materials must reference BSDFs")
        var index = UInt32(len(self.mix_amounts))
        self.mix_surfaces.append(first.value[0])
        self.mix_surfaces.append(second.value[0])
        self.mix_amounts.append(amount)
        self.mix_texture_indices.append(texture_index)
        self.mix_uv_scales.append(u_scale)
        self.mix_uv_scales.append(v_scale)
        return SurfaceId(.mix, index)

    def _albedo_metadata[
        length: SIMDLength = 1
    ](
        self,
        surface: SurfaceId[length],
        active: SIMD[.bool, length] = SIMD[.bool, length](fill=True),
    ) -> Tuple[Vec3[.float32, .world, length], SIMD[.uint32, length]]:
        var color = Vec3[.float32, .world, length](0)
        var textures = SIMD[.uint32, length](NO_TEXTURE)
        comptime for kind in ParameterList.Of[
            MaterialKind.lambertian,
            MaterialKind.metal,
            MaterialKind.coated_diffuse,
        ]():
            var selected = active & (surface.value >> SURFACE_INDEX_BITS).eq(
                kind.value()
            )
            if not selected.reduce_or():
                continue
            var ids = selected.select(surface.value & SURFACE_INDEX_MASK, 0)
            var fields: Tuple[
                Vec3[.float32, .world, length], SIMD[.uint32, length]
            ]
            comptime if kind == .lambertian:
                fields = _gather_albedo_fields(self.lambertians, ids)
            elif kind == .metal:
                fields = _gather_albedo_fields(self.metals, ids)
            else:
                fields = _gather_albedo_fields(self.coated_diffuses, ids)
            color = Vec3.select(selected, fields[0], color)
            textures = selected.select(fields[1], textures)
        return color, textures

    def _displacement_metadata(
        self, surface: SurfaceId[1]
    ) -> Tuple[UInt32, Float32, Float32, Float32]:
        match surface.kind():
            case .coated_diffuse:
                ref material = self.coated_diffuses[Int(surface.index())]
                return (
                    material.displacement_texture_index,
                    material.displacement_scale,
                    material.displacement_u_scale,
                    material.displacement_v_scale,
                )
            case .dielectric:
                ref material = self.dielectrics[Int(surface.index())]
                return (
                    material.displacement_texture_index,
                    material.displacement_scale,
                    material.displacement_u_scale,
                    material.displacement_v_scale,
                )
            case _:
                return NO_TEXTURE, 0.0, 1.0, 1.0

    def sample_mix_amount(
        self,
        index: Int,
        u: Float32,
        v: Float32,
        footprint: TextureFootprint[1] = TextureFootprint[1].point(),
    ) -> Float32:
        var amount = self.mix_amounts[index]
        var texture_index = self.mix_texture_indices[index]
        if texture_index != NO_TEXTURE:
            var scales = TileTensor(
                self.mix_uv_scales,
                row_major(Coord(len(self.mix_uv_scales) // 2, Idx[2])),
            )
            amount *= self.image_textures[
                Int(texture_index)
            ].sample_scalar_filtered(
                u * scales[index, 0],
                v * scales[index, 1],
                footprint.scale(scales[index, 0], scales[index, 1]),
            )
        return amount.clamp(0.0, 1.0)

    def resolve_mix(
        self,
        surface: SurfaceId[1],
        var random: Float32,
        u: Float32 = 0.0,
        v: Float32 = 0.0,
        footprint: TextureFootprint[1] = TextureFootprint[1].point(),
    ) -> SurfaceId[1]:
        var selected = surface.copy()
        random = random.clamp(0.0, 0.99999994)
        var children = TileTensor(
            self.mix_surfaces,
            row_major(Coord(len(self.mix_surfaces) // 2, Idx[2])),
        )
        while selected.kind() == .mix:
            var index = Int(selected.index())
            var amount = self.sample_mix_amount(index, u, v, footprint)
            var branch = sample_mix_branch(amount, random)
            selected = SurfaceId.from_raw(children[index, branch])
        return selected^

    def resolve_mix_packet[
        length: SIMDLength
    ](
        self,
        surface: SurfaceId[length],
        var random: SIMD[.float32, length],
        u: SIMD[.float32, length],
        v: SIMD[.float32, length],
        active: SIMD[.bool, length] = SIMD[.bool, length](fill=True),
        footprint: TextureFootprint[length] = TextureFootprint[length].point(),
    ) -> SurfaceId[length]:
        comptime if length == 1:
            if active[0]:
                var resolved = self.resolve_mix(
                    surface.get(0), random[0], u[0], v[0], footprint.get(0)
                )
                return SurfaceId[length](
                    SIMD[.uint32, length](resolved.value[0])
                )
            return surface.copy()
        var selected = surface.copy()
        random = random.clamp(0, 0.99999994)
        var pending = active & (selected.value >> SURFACE_INDEX_BITS).eq(
            MaterialKind.mix.value()
        )
        var scales = TileTensor(
            self.mix_uv_scales,
            row_major(Coord(len(self.mix_uv_scales) // 2, Idx[2])),
        )
        var children = TileTensor(
            self.mix_surfaces,
            row_major(Coord(len(self.mix_surfaces) // 2, Idx[2])),
        )
        while pending.reduce_or():
            var ids = pending.select(
                selected.value & SURFACE_INDEX_MASK, 0
            ).cast[.int64]()
            var amount = self.mix_amounts.unsafe_ptr().unsafe_gather(ids)
            var textures = pending.select(
                self.mix_texture_indices.unsafe_ptr().unsafe_gather(ids),
                NO_TEXTURE,
            )
            var us = gather_record_field[0](scales, ids)
            var vs = gather_record_field[1](scales, ids)
            var texel = self.sample_filtered_textures[length, True](
                textures, u * us, v * vs, footprint.scale_lanes(us, vs)
            )
            amount = (
                textures.ne(NO_TEXTURE)
                .select(amount * texel.x, amount)
                .clamp(0, 1)
            )
            var second = random.lt(amount)
            var remapped = second.select(
                random / second.select(amount, 1),
                (random - amount) / second.select(Float32(1), 1 - amount),
            )
            random = pending.select(remapped, random)
            var child = gather_record_field(
                children, ids, second.cast[.int64]()
            )
            selected.value = pending.select(child, selected.value)
            pending = active & (selected.value >> SURFACE_INDEX_BITS).eq(
                MaterialKind.mix.value()
            )
        return selected^

    def sample_conductor_roughness[
        length: SIMDLength = 1
    ](
        self,
        surface: SurfaceId[length],
        u: SIMD[.float32, length],
        v: SIMD[.float32, length],
        active: SIMD[.bool, length] = SIMD[.bool, length](fill=True),
        footprint: TextureFootprint[length] = TextureFootprint[length].point(),
    ) -> SIMD[.float32, length]:
        # An empty packet must not form pointers into an empty material list.
        if not active.reduce_or():
            return SIMD[.float32, length](0)
        var ids = active.select(surface.value & SURFACE_INDEX_MASK, 0)
        var roughness = active.select(
            gather_material_field[.float32, "conductor_roughness"](
                self.coated_diffuses, ids
            ),
            0,
        )
        var textures = active.select(
            gather_material_field[.uint32, "roughness_texture_index"](
                self.coated_diffuses, ids
            ),
            NO_TEXTURE,
        )
        if not textures.ne(NO_TEXTURE).reduce_or():
            return roughness
        var scale = active.select(
            gather_material_field[.float32, "roughness_scale"](
                self.coated_diffuses, ids
            ),
            1,
        )
        var us = active.select(
            gather_material_field[.float32, "roughness_u_scale"](
                self.coated_diffuses, ids
            ),
            1,
        )
        var vs = active.select(
            gather_material_field[.float32, "roughness_v_scale"](
                self.coated_diffuses, ids
            ),
            1,
        )
        comptime assert size_of[Bool]() == size_of[UInt8]()
        var remap = active & gather_material_field[.uint8, "remap_roughness"](
            self.coated_diffuses, ids
        ).ne(0)
        var mapped = roughness_from_scalar(
            self.sample_filtered_textures[length, True](
                textures, u * us, v * vs, footprint.scale_lanes(us, vs)
            ).x,
            scale,
            remap,
        )
        return textures.ne(NO_TEXTURE).select(mapped, roughness)

    def emitted_radiance[
        length: SIMDLength = 1
    ](
        self,
        surface: SurfaceId[length],
        front_face: SIMD[.bool, length],
        active: SIMD[.bool, length] = SIMD[.bool, length](fill=True),
    ) -> Vec3[.float32, .world, length]:
        var emitting = (
            active
            & front_face
            & (surface.value >> SURFACE_INDEX_BITS).eq(
                MaterialKind.emissive.value()
            )
        )
        var zero = Vec3[.float32, .world, length](0.0)
        if not emitting.reduce_or():
            return zero
        var ids = emitting.select(surface.value & SURFACE_INDEX_MASK, 0)
        debug_assert["safe", _use_compiler_assume=True](
            (~emitting | ids.lt(UInt32(len(self.emissives)))).reduce_and(),
            "emissive surface index is out of range",
        )
        comptime assert size_of[Emissive]() == 3 * size_of[Float32]()
        var records = TileTensor(
            ptr=self.emissives.unsafe_ptr().unsafe_bitcast[Float32](),
            layout=row_major(Coord(len(self.emissives), Idx[3])),
        )
        return Vec3.select(emitting, gather_record_vec3(records, ids), zero)

    def add_image_texture(mut self, var texture: ImageTexture) -> UInt32:
        var index = UInt32(len(self.image_textures))
        self.image_textures.append(texture^)
        return index

    def sample_filtered_textures[
        length: SIMDLength, scalar: Bool = False
    ](
        self,
        indices: SIMD[.uint32, length],
        u: SIMD[.float32, length],
        v: SIMD[.float32, length],
        footprint: TextureFootprint[length],
    ) -> Vec3[.float32, .world, length]:
        """Share filtered work within each image group; missing maps are identity.
        """
        return self._sample_texture_groups[length, True, scalar](
            indices, u, v, footprint
        )

    def _sample_texture_groups[
        length: SIMDLength,
        filtered: Bool,
        scalar: Bool = False,
        bilinear: Bool = False,
    ](
        self,
        indices: SIMD[.uint32, length],
        u: SIMD[.float32, length],
        v: SIMD[.float32, length],
        footprint: TextureFootprint[length],
    ) -> Vec3[.float32, .world, length]:
        var result = Vec3[.float32, .world, length](1)
        var pending = indices.ne(NO_TEXTURE)
        var first = 0
        while pending.reduce_or():
            while not pending[first]:
                first += 1
            var group = pending & indices.eq(indices[first])
            ref image = self.image_textures[Int(indices[first])]
            var peers = group
            peers[first] = False
            if peers.reduce_or():
                var sampled = _sample_material_texture[
                    length, filtered, scalar, bilinear
                ](
                    image,
                    group.select(u, 0),
                    group.select(v, 0),
                    footprint.masked(group),
                )
                result = Vec3.select(group, sampled, result)
            else:
                var sampled = _sample_material_texture[
                    1, filtered, scalar, bilinear
                ](image, u[first], v[first], footprint.get(first))
                result.x[first] = sampled.x
                result.y[first] = sampled.y
                result.z[first] = sampled.z
            pending &= ~group
        return result

    def sample_image_textures[
        length: SIMDLength, bilinear: Bool = False
    ](
        self,
        indices: SIMD[.uint32, length],
        u: SIMD[.float32, length],
        v: SIMD[.float32, length],
    ) -> Vec3[.float32, .world, length]:
        """Share SIMD work within bilinear groups and gather shared maps.

        Bilinear samples share work within image groups. Missing maps
        contribute identity without reading their coordinates or storage.
        """
        var result = Vec3[.float32, .world, length](1.0)
        var mapped = indices.ne(NO_TEXTURE)
        if not mapped.reduce_or():
            return result
        var first = 0
        while not mapped[first]:
            first += 1
        var safe_u = mapped.select(u, 0.0)
        var safe_v = mapped.select(v, 0.0)
        if (~mapped | indices.eq(indices[first])).reduce_and():
            ref texture = self.image_textures[Int(indices[first])]
            var sampled = texture.sample_bilinear(
                safe_u, safe_v
            ) if bilinear else texture.sample(safe_u, safe_v)
            return Vec3.select(mapped, sampled, result)
        comptime if not bilinear:
            # Nearest sampling has too little arithmetic to amortize gathering
            # different image descriptors. Measurements favor direct reads.
            comptime for lane in range(Int(length)):
                if mapped[lane]:
                    var sampled = self.image_textures[
                        Int(indices[lane])
                    ].sample(safe_u[lane], safe_v[lane])
                    result.x[lane] = sampled.x
                    result.y[lane] = sampled.y
                    result.z[lane] = sampled.z
            return result
        return self._sample_mixed_image_textures[length, bilinear](
            indices, safe_u, safe_v
        )

    def _sample_mixed_image_textures[
        length: SIMDLength, bilinear: Bool
    ](
        self,
        indices: SIMD[.uint32, length],
        safe_u: SIMD[.float32, length],
        safe_v: SIMD[.float32, length],
    ) -> Vec3[.float32, .world, length]:
        return self._sample_texture_groups[length, False, False, bilinear](
            indices, safe_u, safe_v, TextureFootprint[length].point()
        )

    def sample_albedo[
        length: SIMDLength = 1
    ](
        self,
        surface: SurfaceId[length],
        u: SIMD[.float32, length],
        v: SIMD[.float32, length],
        active: SIMD[.bool, length] = SIMD[.bool, length](fill=True),
        footprint: TextureFootprint[length] = TextureFootprint[length].point(),
    ) -> Vec3[.float32, .world, length]:
        var albedo, textures = self._albedo_metadata(surface, active)
        if not textures.ne(NO_TEXTURE).reduce_or():
            return albedo
        return albedo_from_texture(
            albedo,
            self.sample_filtered_textures(textures, u, v, footprint),
            textures.ne(NO_TEXTURE),
        )

    def shading_normal[
        length: SIMDLength = 1
    ](
        self,
        surface: SurfaceId[length],
        normal: Vec3[.float32, .world, length],
        u: SIMD[.float32, length],
        v: SIMD[.float32, length],
        active: SIMD[.bool, length] = SIMD[.bool, length](fill=True),
        dpdu: Vec3[.float32, .world, length] = Vec3[.float32, .world, length](
            0.0
        ),
        front_face: SIMD[.bool, length] = SIMD[.bool, length](fill=True),
        footprint: TextureFootprint[length] = TextureFootprint[length].point(),
    ) -> Vec3[.float32, .world, length]:
        var base_normal = normal
        var normal_maps = SIMD[.uint32, length](NO_TEXTURE)
        for lane in range(Int(length)):
            if active[lane]:
                if case .some(index) = self.normal_maps.get(
                    surface.value[lane]
                ):
                    normal_maps[lane] = index
        var normal_mapped = normal_maps.ne(NO_TEXTURE)
        if normal_mapped.reduce_or():
            var outward = Vec3.select(front_face, normal, -normal)
            var color = self.sample_filtered_textures(
                normal_maps, u, v, footprint
            )
            var mapped = mapped_normal(outward, dpdu, color)
            mapped = Vec3.select(front_face, mapped, -mapped)
            base_normal = Vec3.select(normal_mapped, mapped, base_normal)
        var textures = SIMD[.uint32, length](NO_TEXTURE)
        var scale = SIMD[.float32, length](0.0)
        var u_scale = SIMD[.float32, length](1.0)
        var v_scale = SIMD[.float32, length](1.0)
        var widths = SIMD[.float32, length](1.0)
        var heights = SIMD[.float32, length](1.0)
        comptime for lane in range(Int(length)):
            if active[lane]:
                var value = SurfaceId.from_raw(surface.value[lane])
                var metadata = self._displacement_metadata(value)
                if metadata[0] != NO_TEXTURE and metadata[1] != 0.0:
                    textures[lane] = metadata[0]
                    scale[lane] = metadata[1]
                    u_scale[lane] = metadata[2]
                    v_scale[lane] = metadata[3]
                    ref texture = self.image_textures[Int(textures[lane])]
                    widths[lane] = Float32(texture.width)
                    heights[lane] = Float32(texture.height)
        var mapped = textures.ne(NO_TEXTURE)
        if not mapped.reduce_or():
            return base_normal
        var tu = u * u_scale
        var tv = v * v_scale
        var fp = footprint.scale_lanes(u_scale, v_scale)
        var du = 0.5 / widths
        var dv = 0.5 / heights
        var slope_u = bump_slope_scalar(
            self.sample_filtered_textures[length, True](
                textures, tu - du, tv, fp
            ).x,
            self.sample_filtered_textures[length, True](
                textures, tu + du, tv, fp
            ).x,
            widths,
            u_scale,
            scale,
        )
        var slope_v = bump_slope_scalar(
            self.sample_filtered_textures[length, True](
                textures, tu, tv - dv, fp
            ).x,
            self.sample_filtered_textures[length, True](
                textures, tu, tv + dv, fp
            ).x,
            heights,
            v_scale,
            scale,
        )
        var bumped = bump_normal(base_normal, slope_u, slope_v)
        return Vec3.select(mapped, bumped, base_normal)

    def shading_normal_differentials[
        length: SIMDLength
    ](
        self,
        surface: SurfaceId[length],
        normal: Vec3[.float32, .world, length],
        mapped: Vec3[.float32, .world, length],
        u: SIMD[.float32, length],
        v: SIMD[.float32, length],
        tangent: Vec3[.float32, .world, length],
        front_face: SIMD[.bool, length],
        footprint: TextureFootprint[length],
        derivatives: ShadingDifferentials[length],
        active: SIMD[.bool, length],
    ) -> ShadingDifferentials[length]:
        var changed = SIMD[.bool, length](fill=False)
        for lane in range(Int(length)):
            if active[lane]:
                var value = SurfaceId.from_raw(surface.value[lane])
                if value.kind() == .lambertian or value.kind() == .emissive:
                    continue
                var bump = self._displacement_metadata(value)
                changed[lane] = value.value[0] in self.normal_maps or (
                    bump[0] != NO_TEXTURE and bump[1] != 0
                )
        if not changed.reduce_or():
            return derivatives
        var result = derivatives
        var finite_uv = (
            isfinite(footprint.dudx)
            & isfinite(footprint.dvdx)
            & isfinite(footprint.dudy)
            & isfinite(footprint.dvdy)
        )
        var sampled = changed & finite_uv
        # Differentiate the complete normal/bump evaluator with the filtering
        # footprint fixed. Central differences also include the changing frame.
        comptime step = Float32(0.01)
        comptime for axis in range(2):
            var dn = (
                derivatives.normal_dx if axis == 0 else derivatives.normal_dy
            )
            var dt = (
                derivatives.tangent_dx if axis == 0 else derivatives.tangent_dy
            )
            var du = footprint.dudx if axis == 0 else footprint.dudy
            var dv = footprint.dvdx if axis == 0 else footprint.dvdy
            var plus = self.shading_normal(
                surface,
                normalize(normal + dn * step),
                u + du * step,
                v + dv * step,
                sampled,
                tangent + dt * step,
                front_face,
                footprint,
            )
            var minus = self.shading_normal(
                surface,
                normalize(normal - dn * step),
                u - du * step,
                v - dv * step,
                sampled,
                tangent - dt * step,
                front_face,
                footprint,
            )
            var derivative = normalized_derivative(
                mapped, (plus - minus) / (2 * step)
            )
            comptime if axis == 0:
                result.normal_dx = Vec3.select(
                    changed, derivative, derivatives.normal_dx
                )
            else:
                result.normal_dy = Vec3.select(
                    changed, derivative, derivatives.normal_dy
                )
        var undefined = changed & ~finite_uv
        var infinity = Vec3[.float32, .world, length](
            bitcast[.float32](UInt32(0x7F800000))
        )
        result.normal_dx = Vec3.select(undefined, infinity, result.normal_dx)
        result.normal_dy = Vec3.select(undefined, infinity, result.normal_dy)
        return result

    def add_lambertian(
        mut self, albedo: Color, texture_index: UInt32 = NO_TEXTURE
    ) -> SurfaceId[1]:
        var index = UInt32(len(self.lambertians))
        self.lambertians.append(Lambertian(albedo, texture_index))
        return SurfaceId(.lambertian, index)

    def add_metal(
        mut self,
        albedo: Color,
        fuzz: Float32,
        texture_index: UInt32 = NO_TEXTURE,
    ) -> SurfaceId[1]:
        var index = UInt32(len(self.metals))
        self.metals.append(Metal(albedo, fuzz, texture_index))
        return SurfaceId(.metal, index)

    def add_dielectric(mut self, refraction_index: Float32) -> SurfaceId[1]:
        var index = UInt32(len(self.dielectrics))
        self.dielectrics.append(Dielectric(refraction_index))
        return SurfaceId(.dielectric, index)

    def add_coated_diffuse(
        mut self,
        albedo: Color,
        roughness: Float32,
        eta: Float32,
        texture_index: UInt32 = NO_TEXTURE,
        displacement_texture_index: UInt32 = NO_TEXTURE,
        displacement_scale: Float32 = 0.0,
        displacement_u_scale: Float32 = 1.0,
        displacement_v_scale: Float32 = 1.0,
        thickness: Float32 = 0.01,
        layer_albedo: Color = Color(0.0),
        g: Float32 = 0.0,
        max_depth: Int = 10,
        n_samples: Int = 1,
    ) -> SurfaceId[1]:
        var index = UInt32(len(self.coated_diffuses))
        self.coated_diffuses.append(
            CoatedDiffuse(
                albedo,
                roughness,
                eta,
                texture_index,
                displacement_texture_index,
                displacement_scale,
                displacement_u_scale,
                displacement_v_scale,
                thickness,
                layer_albedo,
                g,
                max_depth,
                n_samples,
            )
        )
        return SurfaceId(.coated_diffuse, index)

    def add_coated_conductor(
        mut self,
        conductor_eta: Color,
        conductor_k: Color,
        conductor_roughness: Float32,
        roughness: Float32 = 0.0,
        eta: Float32 = 1.5,
        thickness: Float32 = 0.01,
        layer_albedo: Color = Color(0.0),
        g: Float32 = 0.0,
        max_depth: Int = 10,
        n_samples: Int = 1,
    ) -> SurfaceId[1]:
        var index = UInt32(len(self.coated_diffuses))
        self.coated_diffuses.append(
            CoatedDiffuse(
                Color(1.0),
                roughness,
                eta,
                NO_TEXTURE,
                NO_TEXTURE,
                0.0,
                1.0,
                1.0,
                thickness,
                layer_albedo,
                g,
                max_depth,
                n_samples,
                conductor_eta / eta,
                conductor_k / eta,
                conductor_roughness,
            )
        )
        return SurfaceId(.coated_diffuse, index)

    def add_coated_conductor_reflectance(
        mut self,
        reflectance: Color,
        conductor_roughness: Float32,
        roughness: Float32 = 0.0,
        eta: Float32 = 1.5,
        thickness: Float32 = 0.01,
        layer_albedo: Color = Color(0.0),
        g: Float32 = 0.0,
        max_depth: Int = 10,
        n_samples: Int = 1,
        texture_index: UInt32 = NO_TEXTURE,
    ) -> SurfaceId[1]:
        var surface = self.add_coated_conductor(
            Color(1.0),
            Color(0.0),
            conductor_roughness,
            roughness,
            eta,
            thickness,
            layer_albedo,
            g,
            max_depth,
            n_samples,
        )
        ref material = self.coated_diffuses[Int(surface.index())]
        material.albedo = reflectance
        material.texture_index = texture_index
        material.conductor_reflectance = True
        return surface^

    def add_conductor(
        mut self,
        eta: Color,
        k: Color,
        roughness: Float32,
    ) -> SurfaceId[1]:
        # A unit-IOR, zero-thickness interface is evaluated directly as a GGX
        # conductor, sharing the layered table and queue.
        return self.add_coated_conductor(eta, k, roughness, 0.0, 1.0, 0.0)

    def add_emissive(mut self, radiance: Color) -> SurfaceId[1]:
        var index = UInt32(len(self.emissives))
        self.emissives.append(Emissive(radiance))
        return SurfaceId(.emissive, index)
