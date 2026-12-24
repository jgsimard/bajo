# ===----------------------------------------------------------------------=== #
# Copyright (c) 2026, Modular Inc. All rights reserved.
#
# Licensed under the Apache License v2.0 with LLVM Exceptions:
# https://llvm.org/LICENSE.txt
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ===----------------------------------------------------------------------=== #

"""Share host launch encoding by argument signature instead of kernel identity.

Kernel compilation retains the SDK's wrappers and cache. The NVIDIA legacy
path uses the SDK's checked layout, encoder and enqueue helper, with the owning
compiled function retained through submission. Other backends keep SDK launch.
Only the grid/block launches used by renderer orchestration belong here.
"""

from std.builtin.device_passable import DevicePassable
from std.collections.optional import OptionalReg
from std.math import align_up
from std.memory import (
    unsafe_stack_allocation,
    MutOpaquePointer,
    ImmOpaquePointer,
)
from std.reflection import call_location, reflect_fn, SourceLocation
from std.sys.info import CompilationTarget, size_of
from max.gpu.host import DeviceContext, Dim, LaunchAttribute, FuncAttribute
from max.gpu.host.info import default_accelerator
from max.gpu.host import _launch_args
from max.gpu.host._driver_common import _check_dim_in_range
from max.gpu.host._driver_handles import _DeviceFunctionPtr
from max.gpu.host._legacy.device_context import (
    LegacyDeviceContext,
    DefaultDeviceTypeEncoder,
    _enqueue_packed_checked,
)
from max._driver.max_license.device_context_dispatch.device_context import (
    use_legacy_backend,
)
from max._driver.max_license.hal.plugins import (
    M_driver_dim,
    M_driver_queue_execute_config_gpu,
)
from max._plugin import MaxPluginForTarget


@inline(.never)
def _enqueue_arguments[
    Declared: TypeList[Trait=AnyType, ...],
    accelerator: CompilationTarget,
    *Ts: DevicePassable,
](
    ctx: LegacyDeviceContext[accelerator],
    handle: _DeviceFunctionPtr[mut=True],
    name: StaticString,
    *args: *Ts,
    grid_dim: Dim,
    block_dim: Dim,
    shared_mem_bytes: Int,
    location: SourceLocation,
) raises:
    var validated = _launch_args._validate_encodable_arguments[
        accelerator, DeclaredArgTypes=Declared, ActualArgTypes=Ts
    ]()

    def storage_size() -> Int:
        var total = 8
        comptime for i in range(Ts.length):
            total += align_up(
                size_of[Ts[i].device_type, target=accelerator](), 8
            )
        return total

    comptime bytes = storage_size()
    # Enqueue copies these argument bytes synchronously, as it does for the
    # SDK's temporary arrays. No pointer to this scratch storage escapes.
    var storage = unsafe_stack_allocation[bytes, Byte, alignment=8]()
    var pointers = unsafe_stack_allocation[
        max(Ts.length, 1), ImmOpaquePointer[ImmAnyOrigin]
    ]()
    var encoder = DefaultDeviceTypeEncoder[accelerator]()
    var slot = 0
    comptime for i in range(Ts.length):
        var offset = validated[1][i]
        if offset >= 0:
            var pointer = storage.unsafe_offset(offset).unsafe_bitcast[
                NoneType
            ]()
            args[i]._to_device_type(encoder, pointer)
            pointers.unsafe_offset(
                slot
            )[] = pointer.as_imm().as_unsafe_any_origin()
            slot += 1

    var attributes = List[LaunchAttribute]()
    _enqueue_packed_checked(
        ctx,
        func_handle=handle,
        device_context=ctx.assert_default_target(),
        func_name=name,
        dense_args_addrs=pointers,
        dense_args_sizes=Optional[Pointer[UInt64, MutUnsafeUntrackedOrigin]](),
        num_args=validated[0],
        config=M_driver_queue_execute_config_gpu(
            grid=M_driver_dim(
                x=UInt32(grid_dim.x()),
                y=UInt32(grid_dim.y()),
                z=UInt32(grid_dim.z()),
            ),
            block=M_driver_dim(
                x=UInt32(block_dim.x()),
                y=UInt32(block_dim.y()),
                z=UInt32(block_dim.z()),
            ),
            shared_mem_bytes=UInt32(shared_mem_bytes),
            attributes_list=attributes,
        ),
        location=location,
    )


@inline(.always)
def enqueue_rt_function[
    Declared: TypeList[Trait=AnyType, ...],
    accelerator: CompilationTarget,
    //,
    func: def(*args: *Declared) thin -> None,
    *Ts: DevicePassable,
](
    ctx: DeviceContext[accelerator],
    *args: *Ts,
    grid_dim: Dim,
    block_dim: Dim,
    shared_mem_bytes: OptionalReg[Int] = None,
    location: Optional[SourceLocation] = None,
) raises:
    comptime if use_legacy_backend() and accelerator.is_nvidia_gpu() and not MaxPluginForTarget[
        accelerator
    ]._handles_enqueue_function and accelerator._eq_triple_and_arch[
        default_accelerator()
    ]():
        _check_dim_in_range["DeviceContext.enqueue_function", "grid_dim"](
            grid_dim, location=call_location()
        )
        _check_dim_in_range["DeviceContext.enqueue_function", "block_dim"](
            block_dim, location=call_location()
        )
        var legacy_ctx = ctx.unwrap_legacy()
        var attribute = OptionalReg[FuncAttribute](None)
        if shared_mem_bytes.or_else(0) > 0:
            attribute = FuncAttribute.MAX_DYNAMIC_SHARED_SIZE_BYTES(
                UInt32(shared_mem_bytes.or_else(0))
            )
        var compiled = ctx.compile_function[func](func_attribute=attribute)
        var kernel = compiled.unwrap_legacy()
        _enqueue_arguments[Declared, accelerator](
            legacy_ctx,
            kernel._handle,
            reflect_fn[func].display_name(),
            *args,
            grid_dim=grid_dim,
            block_dim=block_dim,
            shared_mem_bytes=shared_mem_bytes.or_else(0),
            location=location.or_else(call_location()),
        )
    else:
        ctx.enqueue_function[func](
            *args,
            grid_dim=grid_dim,
            block_dim=block_dim,
            shared_mem_bytes=shared_mem_bytes,
            location=location,
        )
