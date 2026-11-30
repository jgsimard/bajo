"""Shared launches preserve encoded device layouts and zero-sized slots."""

from max.gpu import global_idx
from max.gpu.host import DeviceContext
from std.builtin.device_passable import DevicePassable, DeviceTypeEncoder
from std.testing import TestSuite, assert_equal
from bajo.rt.gpu.launch import enqueue_rt_function


struct _EmptyLaunchArg(Copyable, DevicePassable, TrivialRegisterPassable):
    comptime device_type: AnyType = Self

    def __init__(out self):
        pass

    def _to_device_type(
        self, mut encoder: Some[DeviceTypeEncoder], target: MutOpaquePointer[_]
    ):
        encoder.encode(self, target)


@fieldwise_init
struct _EncodedLaunchWord(Copyable, DevicePassable, TrivialRegisterPassable):
    # A host-only prefix makes raw host storage differ from the encoded word.
    var host_only: UInt64
    var low: UInt32
    var high: UInt32

    comptime device_type: AnyType = UInt64

    def _to_device_type(
        self, mut encoder: Some[DeviceTypeEncoder], target: MutOpaquePointer[_]
    ):
        encoder.encode(UInt64(self.low) | (UInt64(self.high) << 32), target)


def _encoded_launch_kernel[
    add: Bool
](
    output: Pointer[UInt32, MutUntrackedOrigin],
    unused: _EmptyLaunchArg,
    packed: UInt64,
    seed: UInt32,
):
    var index = Int(global_idx.x)
    if index >= 17:
        return
    var value = UInt32(packed) ^ UInt32(packed >> 32) ^ seed ^ UInt32(index)
    comptime if add:
        output[unsafe_offset=index] += value
    else:
        output[unsafe_offset=index] = value


def test_shared_gpu_launch_preserves_encoded_layout_and_zero_size_slots() raises:
    var first = _EncodedLaunchWord(0xDEADBEEFCAFEBABE, 0x80000001, 0x12345678)
    var second = _EncodedLaunchWord(0, 0x7FC00000, 0xFFFFFFFF)
    with DeviceContext() as ctx:
        var output = ctx.enqueue_create_buffer[.uint32](17)
        enqueue_rt_function[_encoded_launch_kernel[False]](
            ctx,
            output,
            _EmptyLaunchArg(),
            first,
            UInt32(37),
            grid_dim=1,
            block_dim=32,
            shared_mem_bytes=256,
        )
        enqueue_rt_function[_encoded_launch_kernel[True]](
            ctx,
            output,
            _EmptyLaunchArg(),
            second,
            UInt32(53),
            grid_dim=1,
            block_dim=32,
        )
        with output.map_to_host() as values:
            for index in range(17):
                var a = first.low ^ first.high ^ UInt32(37) ^ UInt32(index)
                var b = second.low ^ second.high ^ UInt32(53) ^ UInt32(index)
                assert_equal(values[index], a + b)


def run_tests[_discovery: Bool = True]() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
