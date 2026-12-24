"""GPU launch sampling values, with optional stream-ordered graph offset."""
from std.builtin.device_passable import DevicePassable, DeviceTypeEncoder
from bajo.rt.render_types import SamplingConfig, DeviceSamplingConfig
from std.memory import MutOpaquePointer


@fieldwise_init
struct GpuRtSamplingConfig(Copyable, DevicePassable):
    var fixed: DeviceSamplingConfig
    var offset: Optional[Pointer[UInt32, ImmUnsafeUntrackedOrigin]]

    def __init__(
        out self,
        fixed: SamplingConfig[_, _, _],
        offset: Optional[Pointer[UInt32, ImmUnsafeUntrackedOrigin]],
    ):
        self.fixed = fixed.unsafe_device_view()
        self.offset = offset

    comptime device_type: AnyType = Self

    def _to_device_type(
        self, mut encoder: Some[DeviceTypeEncoder], target: MutOpaquePointer[_]
    ):
        encoder.encode(self, target)

    @staticmethod
    def get_type_name() -> String:
        return "GpuRtSamplingConfig"

    def load(self) -> DeviceSamplingConfig:
        var value = self.fixed.copy()
        if self.offset:
            value.sample_offset = self.offset.value().unsafe_offset(0)[]
        return value
