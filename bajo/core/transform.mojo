from layout import Coord, TileTensor, row_major
from std.builtin.device_passable import DevicePassable, DeviceTypeEncoder
from std.sys import align_of
from std.math import abs, fma, sqrt
from std.memory import MutOpaquePointer
from std.utils.numerics import max_finite

from bajo.core.vec import (
    Vec3,
    Normal3,
    Point3,
    Geo3,
    GeoKind,
    normalize,
    cross,
    dot,
)
from bajo.core.quat import Quaternion
from bajo.core.mat import Mat
from bajo.core.frame import Frame
from bajo.core.ray import Ray


comptime AFFINE_MATRIX_LAYOUT = row_major[3, 4]()


@fieldwise_init
struct Affine3InverseResult[
    dtype: DType,
    From: Frame,
    To: Frame,
    width: SIMDLength,
]:
    var mask: SIMD[.bool, Self.width]
    var inv: Affine3[Self.dtype, Self.From, Self.To, Self.width]


@fieldwise_init
struct Affine3[dtype: DType, From: Frame, To: Frame, width: SIMDLength = 1](
    Copyable, DevicePassable, Writable
):
    """3D affine transform.

    Points  : p_out = M * p_in + t

    Vectors : v_out = M * v_in
    """

    comptime STRIDE = 12

    var m00: SIMD[Self.dtype, Self.width]
    var m01: SIMD[Self.dtype, Self.width]
    var m02: SIMD[Self.dtype, Self.width]
    var tx: SIMD[Self.dtype, Self.width]

    var m10: SIMD[Self.dtype, Self.width]
    var m11: SIMD[Self.dtype, Self.width]
    var m12: SIMD[Self.dtype, Self.width]
    var ty: SIMD[Self.dtype, Self.width]

    var m20: SIMD[Self.dtype, Self.width]
    var m21: SIMD[Self.dtype, Self.width]
    var m22: SIMD[Self.dtype, Self.width]
    var tz: SIMD[Self.dtype, Self.width]

    # DevicePassable stuff
    comptime device_type: AnyType = Self

    def _to_device_type(
        self, mut encoder: Some[DeviceTypeEncoder], target: MutOpaquePointer[_]
    ):
        encoder.encode(self, target)

    @staticmethod
    def get_type_name() -> String:
        return String(
            t"Affine3[{reflect[Scalar[Self.dtype]].name()},{Int(Self.width)}]"
        )

    def __init__(out self, v: Scalar[Self.dtype]):
        self.m00 = v
        self.m01 = v
        self.m02 = v
        self.tx = v

        self.m10 = v
        self.m11 = v
        self.m12 = v
        self.ty = v

        self.m20 = v
        self.m21 = v
        self.m22 = v
        self.tz = v

    @staticmethod
    def identity() -> Self:
        var m = Self(Scalar[Self.dtype](0))

        m.m00 = 1.0
        m.m11 = 1.0
        m.m22 = 1.0

        return m^

    @inline(.always)
    def is_finite(
        self,
    ) -> SIMD[.bool, Self.width] where Self.dtype.is_floating_point():
        comptime limit = max_finite[Self.dtype]()
        return (
            abs(self.m00).le(limit)
            & abs(self.m01).le(limit)
            & abs(self.m02).le(limit)
            & abs(self.tx).le(limit)
            & abs(self.m10).le(limit)
            & abs(self.m11).le(limit)
            & abs(self.m12).le(limit)
            & abs(self.ty).le(limit)
            & abs(self.m20).le(limit)
            & abs(self.m21).le(limit)
            & abs(self.m22).le(limit)
            & abs(self.tz).le(limit)
        )

    @inline(.always)
    def reverses_orientation(self) -> SIMD[.bool, Self.width]:
        """Return whether the linear part has negative determinant."""
        var determinant = (
            self.m00 * (self.m11 * self.m22 - self.m12 * self.m21)
            - self.m01 * (self.m10 * self.m22 - self.m12 * self.m20)
            + self.m02 * (self.m10 * self.m21 - self.m11 * self.m20)
        )
        return determinant.lt(0.0)

    @inline(.always)
    def mixes_axes(self) -> SIMD[.bool, Self.width]:
        """Whether any output coordinate depends on more than one input axis."""
        return (
            (self.m00.ne(0) & self.m01.ne(0))
            | (self.m00.ne(0) & self.m02.ne(0))
            | (self.m01.ne(0) & self.m02.ne(0))
            | (self.m10.ne(0) & self.m11.ne(0))
            | (self.m10.ne(0) & self.m12.ne(0))
            | (self.m11.ne(0) & self.m12.ne(0))
            | (self.m20.ne(0) & self.m21.ne(0))
            | (self.m20.ne(0) & self.m22.ne(0))
            | (self.m21.ne(0) & self.m22.ne(0))
        )

    @staticmethod
    def from_translation(
        t: Geo3[Self.dtype, _, _, Self.width]
    ) -> Self:  # TODO: fix this ?
        var m = Self.identity()

        m.tx = t.x
        m.ty = t.y
        m.tz = t.z

        return m^

    @staticmethod
    def from_scale(s: Vec3[Self.dtype, _, Self.width]) -> Self:
        var m = Self(Scalar[Self.dtype](0))

        m.m00 = s.x
        m.m11 = s.y
        m.m22 = s.z

        return m^

    @staticmethod
    def from_rotation(
        rotation: Quaternion[Self.dtype, _, Self.width],
    ) -> Self where Self.dtype.is_floating_point():
        return Self.from_rotation_scale(
            rotation, Vec3[Self.dtype, Self.From, Self.width](1)
        )

    @staticmethod
    def from_axis_angle(
        axis: Vec3[Self.dtype, Self.From, Self.width],
        angle: SIMD[Self.dtype, Self.width],
    ) raises -> Self where Self.dtype.is_floating_point():
        """Construct a rotation in radians, normalizing a finite non-zero axis.
        """
        var axis_length = sqrt(dot(axis, axis))
        comptime limit = max_finite[Self.dtype]()
        if not (axis_length.gt(0) & axis_length.le(limit)).reduce_and():
            raise Error("rotation axis must be finite and non-zero")
        if not abs(angle).le(limit).reduce_and():
            raise Error("rotation angle must be finite")
        return Self.from_rotation(
            Quaternion[Self.dtype, Self.From, Self.width].from_axis_angle(
                axis / axis_length, angle
            )
        )

    @staticmethod
    def from_matrix(
        matrix: Mat[Self.dtype, 4, 4, Self.From, Self.width],
    ) raises -> Self:
        """Convert a homogeneous matrix, rejecting a projective bottom row."""
        if not (
            matrix[3][0].eq(0)
            & matrix[3][1].eq(0)
            & matrix[3][2].eq(0)
            & matrix[3][3].eq(1)
        ).reduce_and():
            raise Error("projective matrices cannot be represented by Affine3")
        return Self(
            matrix[0][0],
            matrix[0][1],
            matrix[0][2],
            matrix[0][3],
            matrix[1][0],
            matrix[1][1],
            matrix[1][2],
            matrix[1][3],
            matrix[2][0],
            matrix[2][1],
            matrix[2][2],
            matrix[2][3],
        )

    @staticmethod
    def from_look_at(
        origin: Point3[Self.dtype, Self.From, Self.width],
        target: Point3[Self.dtype, Self.From, Self.width],
        up: Vec3[Self.dtype, Self.From, Self.width],
    ) -> Self where Self.dtype.is_floating_point():
        """Construct a view matrix with +Z forward and Cross(up, forward) right.
        """
        var forward = normalize(target - origin)
        var right = -normalize(cross(forward, up))
        var camera_up = normalize(cross(-right, forward))
        var position = Vec3[Self.dtype, Self.From, Self.width](
            origin.x, origin.y, origin.z
        )
        return Self(
            right.x,
            right.y,
            right.z,
            -dot(right, position),
            camera_up.x,
            camera_up.y,
            camera_up.z,
            -dot(camera_up, position),
            forward.x,
            forward.y,
            forward.z,
            -dot(forward, position),
        )

    def compose[
        Before: Frame
    ](
        self, before: Affine3[Self.dtype, Before, Self.From, Self.width]
    ) -> Affine3[Self.dtype, Before, Self.To, Self.width]:
        # fmt: off
        return Affine3[Self.dtype, Before, Self.To, Self.width](
            self.m00 * before.m00 + self.m01 * before.m10 + self.m02 * before.m20,
            self.m00 * before.m01 + self.m01 * before.m11 + self.m02 * before.m21,
            self.m00 * before.m02 + self.m01 * before.m12 + self.m02 * before.m22,
            self.m00 * before.tx + self.m01 * before.ty + self.m02 * before.tz + self.tx,
            self.m10 * before.m00 + self.m11 * before.m10 + self.m12 * before.m20,
            self.m10 * before.m01 + self.m11 * before.m11 + self.m12 * before.m21,
            self.m10 * before.m02 + self.m11 * before.m12 + self.m12 * before.m22,
            self.m10 * before.tx + self.m11 * before.ty + self.m12 * before.tz + self.ty,
            self.m20 * before.m00 + self.m21 * before.m10 + self.m22 * before.m20,
            self.m20 * before.m01 + self.m21 * before.m11 + self.m22 * before.m21,
            self.m20 * before.m02 + self.m21 * before.m12 + self.m22 * before.m22,
            self.m20 * before.tx + self.m21 * before.ty + self.m22 * before.tz + self.tz,
        )
        # fmt: on

    @staticmethod
    def from_rotation_scale(
        r: Quaternion[Self.dtype, _, Self.width],
        s: Vec3[Self.dtype, _, Self.width],
    ) -> Self where Self.dtype.is_floating_point():
        return Self.from_rotation_scale_translation(
            r,
            s,
            Vec3[Self.dtype, Self.To, Self.width](0),
        )

    @staticmethod
    def from_rotation_scale_translation(
        r: Quaternion[Self.dtype, _, Self.width],
        s: Vec3[Self.dtype, _, Self.width],
        t: Vec3[Self.dtype, _, Self.width],
    ) -> Self where Self.dtype.is_floating_point():
        var x2 = r.x * r.x
        var y2 = r.y * r.y
        var z2 = r.z * r.z

        var xy = r.x * r.y
        var xz = r.x * r.z
        var yz = r.y * r.z

        var wx = r.w * r.x
        var wy = r.w * r.y
        var wz = r.w * r.z

        var sx = s.x
        var sy = s.y
        var sz = s.z

        var dsx = sx * 2.0
        var dsy = sy * 2.0
        var dsz = sz * 2.0
        # fmt: off
        return Self(
            sx - dsx * (y2 + z2), dsy * (xy - wz),      dsz * (xz + wy),      t.x,
            dsx * (xy + wz),      sy - dsy * (x2 + z2), dsz * (yz - wx),      t.y,
            dsx * (xz - wy),      dsy * (yz + wx),      sz - dsz * (x2 + y2), t.z,
        )
        # fmt: on

    def point(
        self, p: Point3[Self.dtype, Self.From, Self.width]
    ) -> Point3[Self.dtype, Self.To, Self.width]:
        """Formula : p_out = M * p_in + t."""
        return Point3[Self.dtype, Self.To, Self.width](
            fma(self.m00, p.x, fma(self.m01, p.y, fma(self.m02, p.z, self.tx))),
            fma(self.m10, p.x, fma(self.m11, p.y, fma(self.m12, p.z, self.ty))),
            fma(self.m20, p.x, fma(self.m21, p.y, fma(self.m22, p.z, self.tz))),
        )

    def vector(
        self, v: Vec3[Self.dtype, Self.From, Self.width]
    ) -> Vec3[Self.dtype, Self.To, Self.width]:
        """Formula : v_out = M * v_in."""
        return Vec3[Self.dtype, Self.To, Self.width](
            fma(self.m00, v.x, fma(self.m01, v.y, self.m02 * v.z)),
            fma(self.m10, v.x, fma(self.m11, v.y, self.m12 * v.z)),
            fma(self.m20, v.x, fma(self.m21, v.y, self.m22 * v.z)),
        )

    def ray(
        self,
        ray: Ray[Self.dtype, Self.From],
        t_max: Scalar[Self.dtype],
    ) -> Ray[Self.dtype, Self.To]:
        comptime assert Self.width == 1
        var origin = self.point(
            Point3[Self.dtype, Self.From, Self.width](
                ray.o.x,
                ray.o.y,
                ray.o.z,
            )
        )
        var direction = self.vector(
            Vec3[Self.dtype, Self.From, Self.width](
                ray.d.x,
                ray.d.y,
                ray.d.z,
            )
        )
        return Ray[Self.dtype, Self.To](
            Point3[Self.dtype, Self.To](
                origin.x[0],
                origin.y[0],
                origin.z[0],
            ),
            Vec3[Self.dtype, Self.To](
                direction.x[0],
                direction.y[0],
                direction.z[0],
            ),
            ray.t_min,
            t_max,
        )

    @staticmethod
    def normal_from_inverse(
        n: Normal3[Self.dtype, Self.From, Self.width],
        inverse: Affine3[Self.dtype, Self.To, Self.From, Self.width],
    ) -> Normal3[
        Self.dtype, Self.To, Self.width
    ] where Self.dtype.is_floating_point():
        """Transform and normalize a normal using an inverse affine matrix."""
        return normalize(
            Vec3[Self.dtype, Self.To, Self.width](
                fma(
                    inverse.m00,
                    n.x,
                    fma(inverse.m10, n.y, inverse.m20 * n.z),
                ),
                fma(
                    inverse.m01,
                    n.x,
                    fma(inverse.m11, n.y, inverse.m21 * n.z),
                ),
                fma(
                    inverse.m02,
                    n.x,
                    fma(inverse.m12, n.y, inverse.m22 * n.z),
                ),
            )
        ).unsafe_convert[new_kind=GeoKind.normal]()

    def translation[
        kind: GeoKind = GeoKind.vector
    ](self) -> Geo3[Self.dtype, kind, Self.To, Self.width]:
        return Geo3[Self.dtype, kind, Self.To, Self.width](
            self.tx, self.ty, self.tz
        )

    @staticmethod
    def load(data: ImmSpan[Scalar[Self.dtype], _], base: Int) -> Self:
        comptime assert Self.width == 1
        debug_assert["safe", _use_compiler_assume=True](
            base >= 0 and base <= len(data) - Self.STRIDE,
            "Affine3 load is outside the input span",
        )
        var matrix = TileTensor(
            ptr=data.unsafe_ptr().unsafe_offset(base),
            layout=AFFINE_MATRIX_LAYOUT,
        )
        # fmt: off
        var r0 = matrix.load[width=4, alignment=align_of[Scalar[Self.dtype]]()](Coord(0, 0))
        var r1 = matrix.load[width=4, alignment=align_of[Scalar[Self.dtype]]()](Coord(1, 0))
        var r2 = matrix.load[width=4, alignment=align_of[Scalar[Self.dtype]]()](Coord(2, 0))
        return Self(
            r0[0], r0[1], r0[2], r0[3],
            r1[0], r1[1], r1[2], r1[3],
            r2[0], r2[1], r2[2], r2[3],
        )
        # fmt: on

    def store(self, data: MutSpan[Scalar[Self.dtype], _], base: Int):
        comptime assert Self.width == 1
        debug_assert["safe", _use_compiler_assume=True](
            base >= 0 and base <= len(data) - Self.STRIDE,
            "Affine3 store is outside the output span",
        )
        var matrix = TileTensor(
            ptr=data.unsafe_ptr().unsafe_offset(base),
            layout=AFFINE_MATRIX_LAYOUT,
        )
        # fmt: off
        matrix.store[width=4, alignment=align_of[Scalar[Self.dtype]]()](Coord(0, 0), [self.m00[0], self.m01[0], self.m02[0], self.tx[0]])
        matrix.store[width=4, alignment=align_of[Scalar[Self.dtype]]()](Coord(1, 0), [self.m10[0], self.m11[0], self.m12[0], self.ty[0]])
        matrix.store[width=4, alignment=align_of[Scalar[Self.dtype]]()](Coord(2, 0), [self.m20[0], self.m21[0], self.m22[0], self.tz[0]])
        # fmt: on

    def inverse(
        self,
        eps: Scalar[Self.dtype] = 1.0e-8,
    ) -> Affine3InverseResult[
        Self.dtype, Self.To, Self.From, Self.width
    ] where Self.dtype.is_floating_point():
        # full fma version = harder to read, but asm is the same length
        # inverse of the 3x3 linear part : inv(Mat33)
        var inv00 = self.m11 * self.m22 - self.m12 * self.m21
        var inv01 = self.m02 * self.m21 - self.m01 * self.m22
        var inv02 = self.m01 * self.m12 - self.m02 * self.m11

        var inv10 = self.m12 * self.m20 - self.m10 * self.m22
        var inv11 = self.m00 * self.m22 - self.m02 * self.m20
        var inv12 = self.m02 * self.m10 - self.m00 * self.m12

        var inv20 = self.m10 * self.m21 - self.m11 * self.m20
        var inv21 = self.m01 * self.m20 - self.m00 * self.m21
        var inv22 = self.m00 * self.m11 - self.m01 * self.m10

        var det = self.m00 * inv00 + self.m01 * inv10 + self.m02 * inv20

        var mask = abs(det).gt(eps)

        var safe_det = mask.select(det, 1.0)
        var rcp_det = 1.0 / safe_det

        inv00 *= rcp_det
        inv01 *= rcp_det
        inv02 *= rcp_det

        inv10 *= rcp_det
        inv11 *= rcp_det
        inv12 *= rcp_det

        inv20 *= rcp_det
        inv21 *= rcp_det
        inv22 *= rcp_det

        # inverse of the translation: -inv_M * t
        var inv_tx = -(inv00 * self.tx + inv01 * self.ty + inv02 * self.tz)
        var inv_ty = -(inv10 * self.tx + inv11 * self.ty + inv12 * self.tz)
        var inv_tz = -(inv20 * self.tx + inv21 * self.ty + inv22 * self.tz)

        return Affine3InverseResult(
            mask,
            # fmt: off
            Affine3[Self.dtype, Self.To, Self.From, Self.width](
                inv00, inv01, inv02, inv_tx,
                inv10, inv11, inv12, inv_ty,
                inv20, inv21, inv22, inv_tz,
            ),
            # fmt: on
        )

    def flatten(self) -> List[SIMD[Self.dtype, Self.width]]:
        return [
            self.m00,
            self.m01,
            self.m02,
            self.tx,
            self.m10,
            self.m11,
            self.m12,
            self.ty,
            self.m20,
            self.m21,
            self.m22,
            self.tz,
        ]

    def unsafe_convert_frames[
        new_from: Frame, new_to: Frame
    ](self) -> Affine3[Self.dtype, new_from, new_to, Self.width]:
        """Relabel source/destination frames without changing matrix values."""
        return Affine3[Self.dtype, new_from, new_to, Self.width](
            self.m00,
            self.m01,
            self.m02,
            self.tx,
            self.m10,
            self.m11,
            self.m12,
            self.ty,
            self.m20,
            self.m21,
            self.m22,
            self.tz,
        )
