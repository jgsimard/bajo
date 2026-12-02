"""Independent bounds-forest invariants for host and device builds."""

from std.testing import assert_equal, assert_true
from std.math import min, max
from bajo.core import AABB
from bajo.bvh.spatial import SpatialBoundsBvh
from bajo.bvh.constants import EMPTY_LANE, f32_max


def check_forest(
    tree: SpatialBoundsBvh[.WORLD], boxes: ImmSpan[AABB[.WORLD], _]
) raises:
    var total_nodes = len(tree.nodes) // 2
    assert_equal(len(tree.bounds), total_nodes * 6)
    if len(boxes) == 0:
        assert_equal(total_nodes, 0)
        return
    var roots = List[UInt32]()
    roots.append(0)
    for root in tree.group_roots:
        roots.append(root)
    var previous_end = 0
    for scope in range(len(roots)):
        var root = Int(roots[scope])
        assert_equal(root, previous_end)
        var end = Int(tree.nodes[root * 2])
        assert_true(root < end and end <= total_nodes)
        var seen = List[Bool](length=len(boxes), fill=False)
        var leaves = 0
        for node in range(root, end):
            var escape = Int(tree.nodes[node * 2])
            assert_true(node < escape and escape <= end)
            var payload = tree.nodes[node * 2 + 1]
            if payload != EMPTY_LANE:
                assert_equal(escape, node + 1)
                assert_true(Int(payload) < len(boxes))
                assert_true(not seen[Int(payload)])
                seen[Int(payload)] = True
                leaves += 1
            else:
                var left = node + 1
                var right = Int(tree.nodes[left * 2])
                assert_true(left < right and right < escape)
                assert_equal(Int(tree.nodes[right * 2]), escape)
            # Independently scan every descendant primitive rather than
            # reproducing either builder's range scan or child-bound merge.
            for axis in range(3):
                var lo = Float32(f32_max)
                var hi = -lo
                var found = False
                for descendant in range(node, escape):
                    var face = tree.nodes[descendant * 2 + 1]
                    if face != EMPTY_LANE:
                        found = True
                        lo = min(lo, boxes[Int(face)]._min[axis])
                        hi = max(hi, boxes[Int(face)]._max[axis])
                assert_true(found)
                assert_equal(tree.bounds[node * 6 + axis], lo)
                assert_equal(tree.bounds[node * 6 + axis + 3], hi)
        for face in range(len(boxes)):
            var wanted = scope == 0
            if scope > 0:
                wanted = tree.groups[face] == tree.group_ids[scope - 1]
            assert_equal(seen[face], wanted)
        assert_equal(end - root, leaves * 2 - 1)
        previous_end = end
    assert_equal(previous_end, total_nodes)
