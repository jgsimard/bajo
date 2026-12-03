"""Triangle texture charts shared by GPU hit reconstruction and opacity tests."""

from layout import TileTensor
from bajo.core import Frame, Point3, Vec3, Affine3f32, cross
from bajo.core.geometry import (
    triangle_barycentric_gradients,
    triangle_uv_derivatives,
    triangle_uv_gradients,
)


@fieldwise_init
struct TriangleTextureChart[frame: Frame](TrivialRegisterPassable):
    comptime stride = 24
    var anchor: Point3[.float32, Self.frame]
    var normal: Vec3[.float32, Self.frame]
    var dpdu: Vec3[.float32, Self.frame]
    var dpdv: Vec3[.float32, Self.frame]
    var u_gradient: Vec3[.float32, Self.frame]
    var v_gradient: Vec3[.float32, Self.frame]
    var b1_gradient: Vec3[.float32, Self.frame]
    var b2_gradient: Vec3[.float32, Self.frame]

    @staticmethod
    def triangle(
        p0: Point3[.float32, Self.frame],
        p1: Point3[.float32, Self.frame],
        p2: Point3[.float32, Self.frame],
    ) -> Self:
        var b1, b2 = triangle_barycentric_gradients(p0, p1, p2)
        return Self(
            p0, cross(p1 - p0, p2 - p0), p1 - p0, p2 - p1, b1 + b2, b2, b1, b2
        )

    @staticmethod
    def with_uv(
        p0: Point3[.float32, Self.frame],
        p1: Point3[.float32, Self.frame],
        p2: Point3[.float32, Self.frame],
        uv: TileTensor[.float32, _, _],
    ) -> Self:
        var du, dv = triangle_uv_derivatives(p0, p1, p2, uv)
        var gu, gv = triangle_uv_gradients(p0, p1, p2, uv)
        var b1, b2 = triangle_barycentric_gradients(p0, p1, p2)
        return Self(p0, cross(p1 - p0, p2 - p0), du, dv, gu, gv, b1, b2)

    def append(self, mut words: List[Float32]):
        words.extend([self.anchor.x, self.anchor.y, self.anchor.z])
        words.extend([self.normal.x, self.normal.y, self.normal.z])
        words.extend([self.dpdu.x, self.dpdu.y, self.dpdu.z])
        words.extend([self.dpdv.x, self.dpdv.y, self.dpdv.z])
        words.extend([self.u_gradient.x, self.u_gradient.y, self.u_gradient.z])
        words.extend([self.v_gradient.x, self.v_gradient.y, self.v_gradient.z])
        words.extend(
            [self.b1_gradient.x, self.b1_gradient.y, self.b1_gradient.z]
        )
        words.extend(
            [self.b2_gradient.x, self.b2_gradient.y, self.b2_gradient.z]
        )

    @staticmethod
    def load(words: ImmPointer[Float32, _], index: UInt32) -> Self:
        var p = words.unsafe_offset(Int(index) * Self.stride)
        return Self(
            Point3[.float32, Self.frame](p),
            Vec3[.float32, Self.frame](p.unsafe_offset(3)),
            Vec3[.float32, Self.frame](p.unsafe_offset(6)),
            Vec3[.float32, Self.frame](p.unsafe_offset(9)),
            Vec3[.float32, Self.frame](p.unsafe_offset(12)),
            Vec3[.float32, Self.frame](p.unsafe_offset(15)),
            Vec3[.float32, Self.frame](p.unsafe_offset(18)),
            Vec3[.float32, Self.frame](p.unsafe_offset(21)),
        )

    def world(
        self, inverse: Affine3f32[.WORLD, .LOCAL]
    ) -> TriangleTextureChart[.WORLD]:
        comptime assert Self.frame == .LOCAL
        var forward_result = inverse.inverse()
        ref forward = forward_result.inv
        return TriangleTextureChart[.WORLD](
            forward.point(rebind[Point3[.float32, .LOCAL]](self.anchor)),
            _world_gradient(
                rebind[Vec3[.float32, .LOCAL]](self.normal), inverse
            ),
            forward.vector(rebind[Vec3[.float32, .LOCAL]](self.dpdu)),
            forward.vector(rebind[Vec3[.float32, .LOCAL]](self.dpdv)),
            _world_gradient(
                rebind[Vec3[.float32, .LOCAL]](self.u_gradient), inverse
            ),
            _world_gradient(
                rebind[Vec3[.float32, .LOCAL]](self.v_gradient), inverse
            ),
            _world_gradient(
                rebind[Vec3[.float32, .LOCAL]](self.b1_gradient), inverse
            ),
            _world_gradient(
                rebind[Vec3[.float32, .LOCAL]](self.b2_gradient), inverse
            ),
        )


def _world_gradient(
    value: Vec3[.float32, .LOCAL], inverse: Affine3f32[.WORLD, .LOCAL]
) -> Vec3[.float32, .WORLD]:
    # Gradients use the inverse transpose without normalization.
    return Vec3[.float32, .WORLD](
        inverse.m00 * value.x + inverse.m10 * value.y + inverse.m20 * value.z,
        inverse.m01 * value.x + inverse.m11 * value.y + inverse.m21 * value.z,
        inverse.m02 * value.x + inverse.m12 * value.y + inverse.m22 * value.z,
    )
