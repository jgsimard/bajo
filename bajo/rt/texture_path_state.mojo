"""Texture footprints owned by stable path IDs, independent of queue order."""

from std.builtin.device_passable import DevicePassable, DeviceTypeEncoder
from std.sys.intrinsics import scatter
from std.memory import MutOpaquePointer
from bajo.core import Vec3, normalize
from std.utils.numerics import max_finite
from bajo.core.camera import Camera
from bajo.core.texture_filter import TextureFootprint
from bajo.rt.texture_footprint import (
    RayDifferentials,
    SurfaceDifferentials,
    ShadingDifferentials,
    TextureRayContext,
)


struct TexturePathLayout:
    comptime origin_dx = 0
    comptime origin_dy = 3
    comptime direction_dx = 6
    comptime direction_dy = 9
    comptime valid = 12
    comptime uv = 13
    comptime position_dx = 17
    comptime position_dy = 20
    comptime normal = 23
    comptime normal_dx = 26
    comptime normal_dy = 29
    comptime surface_valid = 32
    comptime planes = 33


struct TexturePathView[
    data_origin: MutOrigin,
    camera_origin: ImmOrigin,
](Copyable, DevicePassable, ImplicitlyCopyable, Writable):
    var data: Optional[MutPointer[Float32, Self.data_origin]]
    var capacity: Int
    var base: UInt32
    var camera: Optional[ImmPointer[Camera, Self.camera_origin]]
    var angular_step: Float32
    var scale_camera_fov: Bool

    def __init__(
        out self: TexturePathView[
            type_of(data.value()).origin, type_of(camera.value()).origin
        ],
        data: Optional[MutPointer[Float32, _]],
        capacity: Int,
        base: UInt32 = 0,
        *,
        camera: Optional[ImmPointer[Camera, _]],
        angular_step: Float32 = 0,
        scale_camera_fov: Bool = False,
    ):
        self.data = data
        self.capacity = capacity
        self.base = base
        self.camera = camera
        self.angular_step = angular_step
        self.scale_camera_fov = scale_camera_fov

    def __init__(out self: EmptyTexturePathView):
        self = TexturePathView(
            Optional[MutPointer[Float32, MutUnsafeUntrackedOrigin]](),
            0,
            camera=Optional[ImmPointer[Camera, ImmStaticOrigin]](),
        )

    def __init__(
        out self: TexturePathView[data.origin, ImmStaticOrigin],
        data: MutPointer[Float32, _],
        capacity: Int,
        base: UInt32 = 0,
    ):
        self = TexturePathView(
            data,
            capacity,
            base,
            camera=Optional[ImmPointer[Camera, ImmStaticOrigin]](),
        )

    comptime device_type: AnyType = DeviceTexturePathView

    def _to_device_type(
        self, mut encoder: Some[DeviceTypeEncoder], target: MutOpaquePointer[_]
    ):
        encoder.encode(self, target)

    @staticmethod
    def get_type_name() -> String:
        return "TexturePathView"

    def unsafe_device_view(self) -> DeviceTexturePathView:
        """Build a GPU ABI value; retain both owners until GPU work completes.
        """
        var data = Optional[
            MutPointer[Float32, DeviceTexturePathView.data_origin]
        ]()
        if self.data:
            data = self.data.value().unsafe_origin_cast[
                DeviceTexturePathView.data_origin
            ]()
        var camera = Optional[
            ImmPointer[Camera, DeviceTexturePathView.camera_origin]
        ]()
        if self.camera:
            camera = self.camera.value().unsafe_origin_cast[
                DeviceTexturePathView.camera_origin
            ]()
        return DeviceTexturePathView(
            data,
            self.capacity,
            self.base,
            camera=camera,
            angular_step=self.angular_step,
            scale_camera_fov=self.scale_camera_fov,
        )

    def camera_step(self) -> Float32:
        if self.scale_camera_fov and self.camera:
            return self.angular_step * self.camera.value()[].fov_scale
        return self.angular_step

    def environment_context[
        width: SIMDLength = 1
    ](self) -> TextureRayContext[width, Self.camera_origin]:
        """Use the same camera approximation for NEE and scattered misses."""
        return TextureRayContext[width, Self.camera_origin](
            camera=self.camera, angular_step=self.camera_step()
        )

    def _indices[
        width: SIMDLength
    ](self, ids: SIMD[.uint32, width], active: SIMD[.bool, width]) -> SIMD[
        .int64, width
    ]:
        debug_assert["safe", _use_compiler_assume=True](
            (
                ~active
                | (
                    ids.ge(self.base)
                    & (ids - self.base).lt(UInt32(self.capacity))
                )
            ).reduce_and(),
            "texture path ID is outside its chunk",
        )
        return active.select(ids - self.base, 0).cast[.int64]()

    def _load[
        width: SIMDLength
    ](
        self, field: Int, ids: SIMD[.uint32, width], active: SIMD[.bool, width]
    ) -> SIMD[.float32, width]:
        var offsets = self._indices(ids, active) + Int64(field * self.capacity)
        return self.data.value().unsafe_gather(
            offsets, active, SIMD[.float32, width](0)
        )

    def _store[
        width: SIMDLength
    ](
        self,
        field: Int,
        ids: SIMD[.uint32, width],
        value: SIMD[.float32, width],
        active: SIMD[.bool, width],
    ):
        var offsets = self._indices(ids, active) + Int64(field * self.capacity)
        var addresses = (
            SIMD[.int64, width](Int64(Int(self.data.value()))) + offsets * 4
        )
        scatter(value, addresses.cast[.int](), active)

    def load_vector[
        width: SIMDLength
    ](
        self, field: Int, ids: SIMD[.uint32, width], active: SIMD[.bool, width]
    ) -> Vec3[.float32, .world, width]:
        return Vec3[.float32, .world, width](
            self._load(field, ids, active),
            self._load(field + 1, ids, active),
            self._load(field + 2, ids, active),
        )

    def store_vector[
        width: SIMDLength
    ](
        self,
        field: Int,
        ids: SIMD[.uint32, width],
        value: Vec3[.float32, .world, width],
        active: SIMD[.bool, width],
    ):
        self._store(field, ids, value.x, active)
        self._store(field + 1, ids, value.y, active)
        self._store(field + 2, ids, value.z, active)

    def store_ray[
        width: SIMDLength
    ](
        self,
        ids: SIMD[.uint32, width],
        value: RayDifferentials[width],
        active: SIMD[.bool, width],
    ):
        if not self.data:
            return
        self.store_vector(
            TexturePathLayout.origin_dx, ids, value.origin_dx, active
        )
        self.store_vector(
            TexturePathLayout.origin_dy, ids, value.origin_dy, active
        )
        self.store_vector(
            TexturePathLayout.direction_dx, ids, value.direction_dx, active
        )
        self.store_vector(
            TexturePathLayout.direction_dy, ids, value.direction_dy, active
        )
        self._store(
            TexturePathLayout.valid,
            ids,
            value.valid.select(SIMD[.float32, width](1), 0),
            active,
        )

    def context[
        width: SIMDLength
    ](
        self, ids: SIMD[.uint32, width], active: SIMD[.bool, width]
    ) -> TextureRayContext[width, Self.camera_origin]:
        if not self.data:
            return TextureRayContext[width, Self.camera_origin](
                camera=Optional[ImmPointer[Camera, Self.camera_origin]]()
            )
        var ray = RayDifferentials[width](
            self.load_vector(TexturePathLayout.origin_dx, ids, active),
            self.load_vector(TexturePathLayout.origin_dy, ids, active),
            self.load_vector(TexturePathLayout.direction_dx, ids, active),
            self.load_vector(TexturePathLayout.direction_dy, ids, active),
            self._load(TexturePathLayout.valid, ids, active).ne(0) & active,
        )
        return TextureRayContext[width, Self.camera_origin](
            ray, self.camera, self.camera_step()
        )

    def store_surface[
        width: SIMDLength
    ](
        self,
        ids: SIMD[.uint32, width],
        value: SurfaceDifferentials[width],
        normal: Vec3[.float32, .world, width],
        active: SIMD[.bool, width],
    ):
        if not self.data:
            return
        self._store(TexturePathLayout.uv, ids, value.footprint.dudx, active)
        self._store(TexturePathLayout.uv + 1, ids, value.footprint.dvdx, active)
        self._store(TexturePathLayout.uv + 2, ids, value.footprint.dudy, active)
        self._store(TexturePathLayout.uv + 3, ids, value.footprint.dvdy, active)
        self.store_vector(
            TexturePathLayout.position_dx, ids, value.position_dx, active
        )
        self.store_vector(
            TexturePathLayout.position_dy, ids, value.position_dy, active
        )
        self.store_vector(TexturePathLayout.normal, ids, normal, active)

        self._store(
            TexturePathLayout.surface_valid,
            ids,
            value.valid.select(SIMD[.float32, width](1), 0),
            active,
        )
        var zero = Vec3[.float32, .world, width](0)
        self.store_vector(TexturePathLayout.normal_dx, ids, zero, active)
        self.store_vector(TexturePathLayout.normal_dy, ids, zero, active)

    def store_shading[
        width: SIMDLength
    ](
        self,
        ids: SIMD[.uint32, width],
        normal: Vec3[.float32, .world, width],
        derivatives: ShadingDifferentials[width],
        active: SIMD[.bool, width],
    ):
        if not self.data:
            return
        self.store_vector(TexturePathLayout.normal, ids, normal, active)
        self.store_vector(
            TexturePathLayout.normal_dx, ids, derivatives.normal_dx, active
        )
        self.store_vector(
            TexturePathLayout.normal_dy, ids, derivatives.normal_dy, active
        )

    def continue_specular[
        width: SIMDLength
    ](
        self,
        ids: SIMD[.uint32, width],
        incident: Vec3[.float32, .world, width],
        outgoing: Vec3[.float32, .world, width],
        relative_eta: SIMD[.float32, width],
        delta: SIMD[.bool, width],
        active: SIMD[.bool, width],
    ):
        if not self.data:
            return
        var differential = self.context(ids, active).rays.specular(
            incident,
            outgoing,
            self.load_vector(TexturePathLayout.normal, ids, active),
            self.load_vector(TexturePathLayout.normal_dx, ids, active),
            self.load_vector(TexturePathLayout.normal_dy, ids, active),
            self.load_vector(TexturePathLayout.position_dx, ids, active),
            self.load_vector(TexturePathLayout.position_dy, ids, active),
            relative_eta,
            delta,
        )
        differential.valid &= self._load(
            TexturePathLayout.surface_valid, ids, active
        ).ne(0)
        self.store_ray(ids, differential, active)

    def footprint[
        width: SIMDLength
    ](
        self, ids: SIMD[.uint32, width], active: SIMD[.bool, width]
    ) -> TextureFootprint[width]:
        if not self.data:
            return TextureFootprint[width].point()
        return TextureFootprint[width](
            self._load(TexturePathLayout.uv, ids, active),
            self._load(TexturePathLayout.uv + 1, ids, active),
            self._load(TexturePathLayout.uv + 2, ids, active),
            self._load(TexturePathLayout.uv + 3, ids, active),
        )

    def shadow_context[
        width: SIMDLength
    ](
        self,
        ids: SIMD[.uint32, width],
        direction: Vec3[.float32, .world, width],
        distance: SIMD[.float32, width],
        active: SIMD[.bool, width],
    ) -> TextureRayContext[width, Self.camera_origin]:
        if not self.data:
            return TextureRayContext[width, Self.camera_origin](
                camera=Optional[ImmPointer[Camera, Self.camera_origin]]()
            )
        var dx = self.load_vector(TexturePathLayout.position_dx, ids, active)
        var dy = self.load_vector(TexturePathLayout.position_dy, ids, active)
        var finite_light = distance.gt(0) & distance.lt(max_finite[.float32]())
        var inverse = 1 / finite_light.select(distance, 1)
        var ddx = normalize(direction - dx * inverse) - direction
        var ddy = normalize(direction - dy * inverse) - direction
        var zero = Vec3[.float32, .world, width](0)
        ddx = Vec3.select(finite_light, ddx, zero)
        ddy = Vec3.select(finite_light, ddy, zero)
        var valid = (
            active
            & self._load(TexturePathLayout.surface_valid, ids, active).ne(0)
            & dx.is_finite()
            & dy.is_finite()
            & ddx.is_finite()
            & ddy.is_finite()
        )
        return TextureRayContext[width, Self.camera_origin](
            RayDifferentials[width](dx, dy, ddx, ddy, valid),
            self.camera,
            self.camera_step(),
        )

    def invalidate[
        width: SIMDLength
    ](self, ids: SIMD[.uint32, width], active: SIMD[.bool, width]):
        if self.data:
            self._store(
                TexturePathLayout.valid, ids, SIMD[.float32, width](0), active
            )


comptime EmptyTexturePathView = TexturePathView[
    MutUnsafeUntrackedOrigin, ImmStaticOrigin
]


comptime DeviceTexturePathView = TexturePathView[
    MutUnsafeUntrackedOrigin, ImmUnsafeUntrackedOrigin
]
