"""Bit-exact bounds checks and total-order keys."""

from std.testing import assert_equal, assert_true
from std.memory import bitcast
from bajo.core import AABB
from bajo.bvh.constants import EMPTY_LANE
from bajo.bvh.spatial import SpatialBoundsBvh


def key(bits: UInt32) -> UInt32:
    if (bits & UInt32(0x7FFFFFFF)) == 0:
        return UInt32(0x80000000)
    return bits ^ (
        UInt32(0xFFFFFFFF) if (bits >> 31) != 0 else UInt32(0x80000000)
    )


def check_bits(
    tree: SpatialBoundsBvh[.WORLD], boxes: ImmSpan[AABB[.WORLD], _]
) raises:
    var roots = List[UInt32]()
    if len(boxes) > 0:
        roots.append(0)
    for root in tree.group_roots:
        roots.append(root)
    var previous = 0
    for scope in range(len(roots)):
        var root = Int(roots[scope])
        assert_equal(root, previous)
        var end = Int(tree.nodes[root * 2])
        var seen = List[Bool](length=len(boxes), fill=False)
        for node in range(root, end):
            var escape = Int(tree.nodes[node * 2])
            assert_true(node < escape and escape <= end)
            var id = tree.nodes[node * 2 + 1]
            if id != EMPTY_LANE:
                assert_equal(escape, node + 1)
                assert_true(Int(id) < len(boxes) and not seen[Int(id)])
                seen[Int(id)] = True
            else:
                var right = Int(tree.nodes[(node + 1) * 2])
                assert_true(node + 1 < right and right < escape)
                assert_equal(Int(tree.nodes[right * 2]), escape)
            for axis in range(3):
                var lower = UInt32(0x7F7FFFFF)
                var upper = UInt32(0xFF7FFFFF)
                for descendant in range(node, escape):
                    var face = tree.nodes[descendant * 2 + 1]
                    if face != EMPTY_LANE:
                        var lo = bitcast[.uint32](boxes[Int(face)]._min[axis])
                        var hi = bitcast[.uint32](boxes[Int(face)]._max[axis])
                        if key(lo) < key(lower):
                            lower = lo
                        if key(hi) > key(upper):
                            upper = hi
                assert_equal(
                    key(bitcast[.uint32](tree.bounds[node * 6 + axis])),
                    key(lower),
                )
                assert_equal(
                    key(bitcast[.uint32](tree.bounds[node * 6 + axis + 3])),
                    key(upper),
                )
        for face in range(len(boxes)):
            var wanted = scope == 0
            if scope > 0:
                wanted = tree.groups[face] == tree.group_ids[scope - 1]
            assert_equal(seen[face], wanted)
        previous = end
    assert_equal(previous, len(tree.nodes) // 2)
