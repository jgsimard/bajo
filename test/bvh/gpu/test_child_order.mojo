"""Wide traversal preserves scalar nearest-child ties and sibling stack order."""

from max.gpu import global_idx
from max.gpu.host import DeviceContext
from std.memory import bitcast
from std.testing import TestSuite, assert_equal
from bajo.bvh.constants import WideNode, EMPTY_LANE, GPU_STACK_SIZE
from bajo.bvh.wide_meta import _pack_wide_meta
from bajo.bvh.gpu.trace import trace_bounds_bvh_state
from bajo.bvh.gpu.utils import upload_list
from bajo.bvh.types import Hit
from bajo.core import Point3f32, Vec3f32, Rayf32


@fieldwise_init
struct _Visits(TrivialRegisterPassable):
    var output: MutPointer[UInt32, MutUntrackedOrigin]


def _record_leaf(
    state: _Visits,
    data: UInt32,
    count: UInt32,
    ray: Rayf32[.WORLD],
    mut hit: Hit[.WORLD],
) -> Bool:
    var slot = Int(state.output[unsafe_offset=0]) + 1
    state.output[unsafe_offset=slot] = data
    state.output[unsafe_offset=0] += 1
    return False


def _walk[
    width: SIMDLength
](
    nodes: ImmPointer[Float32, ImmUntrackedOrigin],
    output: MutPointer[UInt32, MutUntrackedOrigin],
    cases: Int32,
):
    var index = Int(global_idx.x)
    if index >= Int(cases):
        return
    var result = output.unsafe_offset(index * (Int(width) + 1))
    result[unsafe_offset=0] = 0
    var ray = Rayf32[.WORLD](
        Point3f32[.WORLD](0), Vec3f32[.WORLD](0, 0, 1), 0, 32
    )
    _ = trace_bounds_bvh_state[
        .WORLD, width, .CLOSEST_HIT, _Visits, _record_leaf
    ](nodes, _Visits(result), UInt32(index * (Int(width) + 1)), ray)


def _mask[width: SIMDLength](selector: Int) -> UInt32:
    comptime if width <= 8:
        return UInt32(selector)
    else:
        var full = UInt32.max >> UInt32(32 - Int(width))
        # Dense roots must fit within the traversal's bounded sibling stack.
        comptime if width > GPU_STACK_SIZE:
            full = UInt32.max >> UInt32(32 - GPU_STACK_SIZE)
        if selector == 0:
            return 0
        if selector == 1:
            return full
        if selector < 2 + Int(width):
            return UInt32(1) << UInt32(selector - 2)
        if selector < 2 + 2 * Int(width):
            return full ^ (UInt32(1) << UInt32(selector - 2 - Int(width)))
        return (UInt32(selector) * UInt32(0x9E3779B9)) & full


def _distance[width: SIMDLength](pattern: Int, lane: Int) -> Float32:
    var code = UInt32(pattern)
    comptime if width != 4:
        code *= UInt32(0x9E3779B9)
    return Float32((code >> UInt32(2 * (lane % 16))) & UInt32(3)) + 1


def _set_lane[
    width: SIMDLength
](
    mut nodes: List[Float32],
    node: Int,
    lane: Int,
    distance: Float32,
    data: UInt32,
    count: UInt32,
):
    var base = node * Int(width) * WideNode.CHILD_STRIDE + lane
    nodes[base + WideNode.MIN_X * Int(width)] = -1
    nodes[base + WideNode.MIN_Y * Int(width)] = -1
    nodes[base + WideNode.MIN_Z * Int(width)] = distance
    nodes[base + WideNode.MAX_X * Int(width)] = 1
    nodes[base + WideNode.MAX_Y * Int(width)] = 1
    nodes[base + WideNode.MAX_Z * Int(width)] = distance + 0.25
    nodes[base + WideNode.META * Int(width)] = bitcast[.float32](
        _pack_wide_meta(data, count)
    )


def _check[width: SIMDLength](mut ctx: DeviceContext) raises:
    comptime masks = (1 << Int(width)) if width <= 8 else 64
    comptime patterns = 256 if width == 4 else 16
    comptime cases = masks * patterns
    var node_count = cases * (Int(width) + 1)
    var nodes = List[Float32](
        length=node_count * Int(width) * WideNode.CHILD_STRIDE, fill=0
    )
    for node in range(node_count):
        for lane in range(Int(width)):
            nodes[
                node * Int(width) * WideNode.CHILD_STRIDE
                + WideNode.META * Int(width)
                + lane
            ] = bitcast[.float32](UInt32(EMPTY_LANE))
    for case_index in range(cases):
        var root = case_index * (Int(width) + 1)
        var mask = _mask[width](case_index % masks)
        var pattern = case_index // masks
        for lane in range(Int(width)):
            if (mask & (UInt32(1) << UInt32(lane))) != 0:
                var distance = _distance[width](pattern, lane)
                _set_lane[width](
                    nodes, root, lane, distance, UInt32(root + lane + 1), 0
                )
                _set_lane[width](
                    nodes, root + lane + 1, 0, distance, UInt32(lane + 1), 1
                )
    var device_nodes = upload_list(ctx, nodes)
    var output = ctx.enqueue_create_buffer[.uint32](cases * (Int(width) + 1))
    ctx.enqueue_function[_walk[width]](
        device_nodes,
        output,
        Int32(cases),
        grid_dim=(cases + 127) // 128,
        block_dim=128,
    )
    with output.map_to_host() as actual:
        for case_index in range(cases):
            var mask = _mask[width](case_index % masks)
            var pattern = case_index // masks
            var nearest = -1
            var nearest_distance = Float32.max
            var expected = List[UInt32]()
            for lane in range(Int(width)):
                if (mask & (UInt32(1) << UInt32(lane))) != 0:
                    var distance = _distance[width](pattern, lane)
                    if distance < nearest_distance:
                        nearest = lane
                        nearest_distance = distance
            if nearest != -1:
                expected.append(UInt32(nearest + 1))
            for lane in range(Int(width) - 1, -1, -1):
                if (
                    lane != nearest
                    and (mask & (UInt32(1) << UInt32(lane))) != 0
                ):
                    expected.append(UInt32(lane + 1))
            var base = case_index * (Int(width) + 1)
            assert_equal(actual[base], UInt32(len(expected)))
            for index in range(len(expected)):
                assert_equal(actual[base + index + 1], expected[index])
    print(
        "Child visitation order matches scalar reference; width",
        Int(width),
        "cases",
        cases,
    )


def test_gpu_wide_child_masks_and_ties_preserve_scalar_visitation_order() raises:
    with DeviceContext() as ctx:
        _check[2](ctx)
        _check[4](ctx)
        _check[8](ctx)
        _check[16](ctx)
        _check[32](ctx)


def run_tests[_discovery: Bool = True]() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
