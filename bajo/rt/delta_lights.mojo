"""World-space delta-position and delta-direction light declarations."""

from std.math import cos, pi
from bajo.core import Point3f32, Vec3f32, Affine3f32, length2, normalize
from bajo.core.geometry import orthonormal_basis
from bajo.core.color import Color
from bajo.rt.spectrum_sources import NO_SPECTRUM


__enum LightKind(Equatable, ImplicitlyCopyable, Writable):
    case area
    case point
    case spot
    case distant

    def value(self) -> UInt32:
        return UInt32(self._get_enum_discriminant())

    def __init__(out self, value: UInt32):
        match value:
            case 1:
                self = Self.point
            case 2:
                self = Self.spot
            case 3:
                self = Self.distant
            case _:
                self = Self.area


@fieldwise_init
struct DeltaLight(Copyable, Writable):
    var kind: LightKind
    var position: Point3f32[.WORLD]
    # Spotlight emission axis, or incoming direction toward a distant light.
    var axis: Vec3f32[.WORLD]
    var value: Color
    var cos_outer: Float32
    var cos_inner: Float32
    var spectrum: UInt32
    var spot_inverse: Affine3f32[.WORLD, .LOCAL]

    @staticmethod
    def point(
        position: Point3f32[.WORLD],
        intensity: Color,
        spectrum: UInt32 = NO_SPECTRUM,
    ) -> Self:
        return Self(
            .point,
            position,
            Vec3f32[.WORLD](0, 0, 1),
            intensity,
            -1,
            -1,
            spectrum,
            Affine3f32[.WORLD, .LOCAL].identity(),
        )

    @staticmethod
    def spot(
        position: Point3f32[.WORLD],
        direction: Vec3f32[.WORLD],
        intensity: Color,
        cone_angle: Float32 = 30,
        cone_delta: Float32 = 5,
        spectrum: UInt32 = NO_SPECTRUM,
    ) raises -> Self:
        if not (
            cone_angle > 0
            and cone_angle <= 180
            and cone_delta >= 0
            and cone_delta <= cone_angle
        ):
            raise Error(
                "spot cone angle must be in (0, 180] and delta within the cone"
            )
        if not direction.is_finite()[0] or not length2(direction) > 0:
            raise Error("spot direction must be finite and nonzero")
        var axis = normalize(direction)
        var x, y = orthonormal_basis(axis)
        var inverse = Affine3f32[.WORLD, .LOCAL](
            x.x, x.y, x.z, 0, y.x, y.y, y.z, 0, axis.x, axis.y, axis.z, 0
        )
        return Self(
            .spot,
            position,
            axis,
            intensity,
            cos(cone_angle * (pi / 180)),
            cos((cone_angle - cone_delta) * (pi / 180)),
            spectrum,
            inverse^,
        )

    @staticmethod
    def distant(
        direction: Vec3f32[.WORLD],
        radiance: Color,
        spectrum: UInt32 = NO_SPECTRUM,
    ) raises -> Self:
        if not direction.is_finite()[0] or not length2(direction) > 0:
            raise Error("distant direction must be finite and nonzero")
        return Self(
            .distant,
            Point3f32[.WORLD](0),
            normalize(direction),
            radiance,
            -1,
            -1,
            spectrum,
            Affine3f32[.WORLD, .LOCAL].identity(),
        )

    def transformed(self, transform: Affine3f32[.WORLD, .WORLD]) raises -> Self:
        var inverse = transform.inverse()
        if not inverse.mask[0] or not inverse.inv.is_finite()[0]:
            raise Error("delta light transform must be finite and invertible")
        return Self(
            self.kind,
            transform.point(self.position),
            normalize(transform.vector(self.axis)),
            self.value,
            self.cos_outer,
            self.cos_inner,
            self.spectrum,
            self.spot_inverse.compose(inverse.inv),
        )

    def measure(self, scene_radius_squared: Float32) -> Float32:
        # Match the area emitters' power/pi convention for light selection.
        if self.kind == .point:
            return 4
        if self.kind == .spot:
            return 2 * (
                (1 - self.cos_inner) + (self.cos_inner - self.cos_outer) / 2
            )
        return scene_radius_squared

    def validate(self) raises:
        if self.kind == .area:
            raise Error("a delta light requires point, spot or distant kind")
        if (
            not self.position.is_finite()[0]
            or not self.axis.is_finite()[0]
            or not self.value.is_finite()[0]
        ):
            raise Error("delta light fields must be finite")
        if self.value.x < 0 or self.value.y < 0 or self.value.z < 0:
            raise Error("delta light intensity must be non-negative")
        if self.kind != .point and not length2(self.axis) > 0:
            raise Error("delta light direction must be nonzero")
        if not self.spot_inverse.is_finite()[0]:
            raise Error("spot transform must be finite")
        if self.kind == .spot and not (
            self.cos_outer >= -1
            and self.cos_inner <= 1
            and self.cos_outer <= self.cos_inner
        ):
            raise Error("spot cone cosines must be ordered within [-1, 1]")
