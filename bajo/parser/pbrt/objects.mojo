"""Reusable PBRT object geometry and definition-time surface bindings."""

from std.math import abs
from std.utils.numerics import isfinite
from bajo.core import AABB, Affine3f32, Point3f32, Vec3f32, dot, length
from bajo.core.geometry import Sphere
from bajo.rt.scene_data import SceneBuilder
from bajo.rt.material_types import PrimitiveId, SurfaceId, NO_TEXTURE
from bajo.rt.opacity import Opacity
from bajo.rt.emission import AreaEmitter
from bajo.rt.media import SceneMedia
from .errors import PbrtError, PbrtSource


def _sphere_scale(
    transform: Affine3f32[.LOCAL, .WORLD], *, source: PbrtSource
) raises PbrtError -> Float32:
    var x = transform.vector(Vec3f32[.LOCAL](1, 0, 0))
    var y = transform.vector(Vec3f32[.LOCAL](0, 1, 0))
    var z = transform.vector(Vec3f32[.LOCAL](0, 0, 1))
    var sx = length(x)
    var sy = length(y)
    var sz = length(z)
    if (
        not transform.is_finite()[0]
        or not isfinite(sx)
        or not isfinite(sy)
        or not isfinite(sz)
        or sx == 0
        or sy == 0
        or sz == 0
    ):
        raise source.invalid_input(
            "PBRT sphere transform must be finite and invertible"
        )
    var tolerance = 1e-5 * max(sx, max(sy, sz))
    if (
        abs(sx - sy) > tolerance
        or abs(sx - sz) > tolerance
        or abs(dot(x / sx, y / sy)) > 1e-5
        or abs(dot(x / sx, z / sz)) > 1e-5
        or abs(dot(y / sy, z / sz)) > 1e-5
    ):
        raise source.unsupported(
            "non-uniformly transformed PBRT spheres are not supported"
        )
    return sx


@fieldwise_init
struct _ObjectBindings(Copyable):
    var surface: SurfaceId[1]
    var opacity: Opacity
    var emitter: AreaEmitter
    var has_emission: Bool
    var medium_boundary: UInt32

    def has_overrides(self) -> Bool:
        return (
            self.opacity.scale != 1
            or self.opacity.texture_index != NO_TEXTURE
            or self.has_emission
            or self.medium_boundary != 0
        )

    def apply(self, mut scene: SceneBuilder, primitive: PrimitiveId):
        if self.opacity.scale != 1 or self.opacity.texture_index != NO_TEXTURE:
            scene.opacity.records[primitive.value] = self.opacity.copy()
        if self.has_emission:
            scene.emission.records[primitive.value] = self.emitter.copy()
        if primitive.kind() == .SPHERE:
            SceneMedia.set_boundary(
                scene.media.spheres,
                Int(primitive.index()),
                self.medium_boundary,
            )
        elif primitive.kind() == .TRIANGLE:
            SceneMedia.set_boundary(
                scene.media.triangles,
                Int(primitive.index()),
                self.medium_boundary,
            )
        else:
            SceneMedia.set_boundary(
                scene.media.instances,
                Int(primitive.index()),
                self.medium_boundary,
            )


@fieldwise_init
struct _ObjectSphere(Copyable):
    var sphere: Sphere[.WORLD]
    var bindings: _ObjectBindings


@fieldwise_init
struct _ObjectMesh(Copyable):
    var mesh_index: UInt32
    var transform: Affine3f32[.LOCAL, .WORLD]
    var bindings: _ObjectBindings


struct _ObjectDefinition(Copyable, Defaultable):
    var spheres: List[_ObjectSphere]
    var meshes: List[_ObjectMesh]

    def append_to(
        self,
        mut scene: SceneBuilder,
        transform: Affine3f32[.LOCAL, .WORLD],
        *,
        source: PbrtSource,
    ) raises PbrtError:
        var inverse = transform.inverse()
        if (
            not transform.is_finite()[0]
            or not inverse.mask[0]
            or not inverse.inv.is_finite()[0]
        ):
            raise source.invalid_input(
                "PBRT object instance transform must be finite and invertible"
            )
        if len(self.spheres):
            var scale = _sphere_scale(transform, source=source)
            for prototype in self.spheres:
                var primitive = PrimitiveId(.SPHERE, UInt32(len(scene.spheres)))
                var center = prototype.sphere.center
                scene.add_sphere(
                    transform.point(
                        Point3f32[.LOCAL](center.x, center.y, center.z)
                    ),
                    prototype.sphere.radius * scale,
                    prototype.bindings.surface,
                )
                prototype.bindings.apply(scene, primitive)
        for prototype in self.meshes:
            var primitive = PrimitiveId(
                .TRIANGLE_INSTANCE, UInt32(len(scene.triangle_instances))
            )
            scene.add_triangle_instance(
                prototype.mesh_index,
                transform.compose(
                    prototype.transform.unsafe_convert_frames[.LOCAL, .LOCAL]()
                ),
                # SceneData finalization recomputes bounds from the shared mesh,
                # including PLY geometry loaded after its object definition.
                AABB[.LOCAL].point(Point3f32[.LOCAL](0)),
                prototype.bindings.surface,
            )
            prototype.bindings.apply(scene, primitive)


@fieldwise_init
struct _ObjectUse(Copyable):
    var name: String
    var transform: Affine3f32[.LOCAL, .WORLD]
    var source: PbrtSource
