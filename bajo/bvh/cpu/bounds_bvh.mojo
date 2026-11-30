from std.math import iota
from std.sys.intrinsics import masked_load
from std.sys import size_of
from layout import Coord, Idx, TileTensor, row_major
from max.algorithm import parallelize
from std.atomic import Atomic, Ordering

from bajo.core import AABB, AxisAlignedBoundingBox, Point3f32, Frame
from bajo.bvh.constants import EMPTY_LANE, f32_max
from bajo.bvh.cpu.builder import BinaryBoundsBvh, BoundsItem
from bajo.bvh.tagged_ref import (
    encode_internal_ref,
    encode_leaf_ref,
)


comptime PARALLEL_COLLAPSE_DP_MIN_NODES = UInt32(16384)
comptime COLLAPSE_DP_FRONTIER_DEPTH = 4
comptime COLLAPSE_DP_FRONTIER_CAPACITY = 1 << COLLAPSE_DP_FRONTIER_DEPTH


@fieldwise_init
struct WideLeafRange(Copyable):
    """Construction-time item range referenced by a tagged leaf."""

    var first_item: UInt32
    var item_count: UInt32


@fieldwise_init
struct WideBvhNode[frame: Frame, width: SIMDLength](Copyable):
    """Compact lane node used by BoundsBvh traversal.

    Lane encoding in data:
        data[i] == EMPTY_LANE             -> unused lane
        is_leaf_ref(data[i]) == False  -> child node index
        is_leaf_ref(data[i]) == True   -> leaf payload index
    """

    var aabb: AxisAlignedBoundingBox[.float32, Self.frame, Self.width]
    var data: SIMD[.uint32, Self.width]

    def __init__(out self):
        self.aabb = AxisAlignedBoundingBox[
            .float32, Self.frame, Self.width
        ].invalid()
        self.data = SIMD[.uint32, Self.width](EMPTY_LANE)


def _checked_typed_leaf_range[
    leaf_width: SIMDLength
](first_item: UInt32, item_count: UInt32, item_index_count: Int) -> Tuple[
    Int, Int
]:
    """Validate and convert a builder leaf range for typed payload packing."""
    var first = Int(first_item)
    var count = Int(item_count)

    debug_assert["safe", _use_compiler_assume=True](
        count <= Int(leaf_width),
        "typed BVH leaf exceeds SIMD width",
    )
    debug_assert["safe", _use_compiler_assume=True](
        first <= item_index_count and count <= item_index_count - first,
        "typed BVH leaf range is outside item indices",
    )
    return (first, count)


struct _WideCollapseDp:
    """Temporary DP storage for binary -> wide BVH collapse.

    For binary node n and k in [1, width]:

        costs[n, k - 1]

    is the minimum downstream wide-node SAH numerator when subtree n
    occupies exactly k lanes in its parent's wide node.

    k == 1 means n remains as one lane and, if internal, becomes the root
    of another wide node.

    k > 1 means n is flattened into k lanes of the current wide node.

    Leaf primitive-intersection cost is omitted because the binary leaves
    are unchanged by collapse, so it is constant across all alternatives.
    """

    var costs: List[Float32]
    var splits: List[UInt8]
    var best_slots: List[UInt8]
    var max_slots: List[UInt8]

    def __init__(out self, node_count: Int, width: Int):
        # Every reachable DP state is assigned bottom-up before it is read.
        # Avoid clearing the much larger full state arrays on every build.
        var state_count = node_count * width
        self.costs = List[Float32](unsafe_uninit_length=state_count)
        self.splits = List[UInt8](unsafe_uninit_length=state_count)
        self.best_slots = List[UInt8](unsafe_uninit_length=node_count)
        self.max_slots = List[UInt8](unsafe_uninit_length=node_count)


struct BoundsBvh[frame: Frame, width: SIMDLength](Copyable):
    """Compact wide/lane BVH with caller-packed leaf payloads."""

    var nodes: List[WideBvhNode[Self.frame, Self.width]]

    def __init__[
        PackLeafFn: def(UInt32, UInt32) -> UInt32,
        parallel_emit: Bool = False,
        use_dp_collapse: Bool = True,
    ](out self, bvh: BinaryBoundsBvh, ref pack_leaf_fn: PackLeafFn):
        """Collapse a binary BVH while packing its final leaf payloads.

        The default dynamic-programming collapse minimizes the internal-node
        SAH cost. Disable it only for workloads that prioritize build latency;
        the greedy collapse is faster but can reduce traversal quality.
        """
        self.nodes = {}

        if bvh.nodes_used > 0:
            self._collapse_root[PackLeafFn, parallel_emit, use_dp_collapse](
                bvh, pack_leaf_fn
            )

    def _collapse_root[
        PackLeafFn: def(UInt32, UInt32) -> UInt32,
        parallel_emit: Bool,
        use_dp_collapse: Bool,
    ](mut self, bvh: BinaryBoundsBvh, ref pack_leaf_fn: PackLeafFn):
        comptime if Self.width > 2 and use_dp_collapse:
            var dp = _WideCollapseDp(Int(bvh.nodes_used), Int(Self.width))
            if bvh.nodes_used >= PARALLEL_COLLAPSE_DP_MIN_NODES:
                self._compute_collapse_dp_parallel(bvh, dp)
            else:
                self._compute_collapse_dp(bvh, 0, dp)

            def dp_frontier(
                bin_idx: UInt32,
            ) {imm} -> Tuple[Array[UInt32, Self.width], Int]:
                return Self._dp_frontier(bvh, bin_idx, dp)

            comptime if parallel_emit:
                self._collapse_parallel_root(bvh, dp_frontier, pack_leaf_fn)
            else:
                _ = self._collapse(bvh, 0, dp_frontier, pack_leaf_fn)
        else:

            def greedy_frontier(
                bin_idx: UInt32,
            ) {imm} -> Tuple[Array[UInt32, Self.width], Int]:
                return Self._greedy_frontier(bvh, bin_idx)

            comptime if parallel_emit:
                self._collapse_parallel_root(bvh, greedy_frontier, pack_leaf_fn)
            else:
                _ = self._collapse(bvh, 0, greedy_frontier, pack_leaf_fn)

    def _compute_collapse_dp(
        self,
        bvh: BinaryBoundsBvh,
        bin_idx: UInt32,
        mut dp: _WideCollapseDp,
    ):
        """Bottom-up SAH-optimal collapse constrained to the binary topology.

        The cost is proportional to the sum of surface areas of wide internal
        nodes. This is sufficient for comparing collapse alternatives because:

        * Self.width is fixed, so one wide-node traversal has fixed cost.
        * Binary leaves and primitive ranges are unchanged by collapse, so leaf
          intersection cost is constant across alternatives.
        """
        ref node = bvh.nodes[Int(bin_idx)]
        if not node.is_leaf():
            self._compute_collapse_dp(bvh, node.left_child(), dp)
            self._compute_collapse_dp(bvh, node.right_child(), dp)
        self._compute_collapse_dp_node(bvh, bin_idx, dp)

    def _compute_collapse_dp_parallel(
        self, bvh: BinaryBoundsBvh, mut dp: _WideCollapseDp
    ):
        var frontier = List[UInt32](capacity=COLLAPSE_DP_FRONTIER_CAPACITY)
        self._collect_collapse_dp_frontier(
            bvh, 0, COLLAPSE_DP_FRONTIER_DEPTH, frontier
        )

        def worker(task_idx: Int) {imm, mut dp}:
            self._compute_collapse_dp(bvh, frontier[task_idx], dp)

        var task_count = len(frontier)
        parallelize(worker, task_count)
        self._compute_collapse_dp_ancestors(
            bvh, 0, COLLAPSE_DP_FRONTIER_DEPTH, dp
        )

    def _collect_collapse_dp_frontier(
        self,
        bvh: BinaryBoundsBvh,
        bin_idx: UInt32,
        depth: Int,
        mut frontier: List[UInt32],
    ):
        ref node = bvh.nodes[Int(bin_idx)]
        if node.is_leaf() or depth == 0:
            frontier.append(bin_idx)
            return
        self._collect_collapse_dp_frontier(
            bvh, node.left_child(), depth - 1, frontier
        )
        self._collect_collapse_dp_frontier(
            bvh, node.right_child(), depth - 1, frontier
        )

    def _compute_collapse_dp_ancestors(
        self,
        bvh: BinaryBoundsBvh,
        bin_idx: UInt32,
        depth: Int,
        mut dp: _WideCollapseDp,
    ):
        ref node = bvh.nodes[Int(bin_idx)]
        if node.is_leaf() or depth == 0:
            return
        self._compute_collapse_dp_ancestors(
            bvh, node.left_child(), depth - 1, dp
        )
        self._compute_collapse_dp_ancestors(
            bvh, node.right_child(), depth - 1, dp
        )
        self._compute_collapse_dp_node(bvh, bin_idx, dp)

    def _compute_collapse_dp_node(
        self,
        bvh: BinaryBoundsBvh,
        bin_idx: UInt32,
        mut dp: _WideCollapseDp,
    ):
        var node_i = Int(bin_idx)
        var costs = TileTensor(
            dp.costs,
            row_major(Coord(len(dp.best_slots), Idx[Self.width])),
        )
        var splits = TileTensor(
            dp.splits,
            row_major(Coord(len(dp.best_slots), Idx[Self.width])),
        )
        ref node = bvh.nodes[node_i]

        if node.is_leaf():
            costs[node_i, 0] = 0.0
            dp.best_slots[node_i] = UInt8(1)
            dp.max_slots[node_i] = UInt8(1)
            return

        var left_idx = node.left_child()
        var right_idx = node.right_child()

        var left_i = Int(left_idx)
        var right_i = Int(right_idx)

        var left_max = Int(dp.max_slots[left_i])
        var right_max = Int(dp.max_slots[right_i])

        var subtree_max = left_max + right_max
        if subtree_max > Int(Self.width):
            subtree_max = Int(Self.width)
        dp.max_slots[node_i] = UInt8(subtree_max)

        # k > 1: flatten this binary node into exactly k lanes of the current
        # wide node. Split those k lanes optimally between left and right.
        for k in range(2, subtree_max + 1):
            var first_left_slots = 1
            var required_left_slots = k - right_max
            if required_left_slots > first_left_slots:
                first_left_slots = required_left_slots

            var last_left_slots = k - 1
            if last_left_slots > left_max:
                last_left_slots = left_max

            var best_cost = f32_max
            var best_left_slots = 0

            for left_slots in range(first_left_slots, last_left_slots + 1):
                var right_slots = k - left_slots
                var candidate_cost = (
                    costs[left_i, left_slots - 1]
                    + costs[right_i, right_slots - 1]
                )

                if candidate_cost < best_cost:
                    best_cost = candidate_cost
                    best_left_slots = left_slots

            debug_assert["safe", _use_compiler_assume=True](
                best_left_slots > 0,
                "wide-collapse DP could not find a valid slot split",
            )
            costs[node_i, k - 1] = best_cost
            splits[node_i, k - 1] = UInt8(best_left_slots)

        # k == 1: keep this binary node as one parent lane. It therefore
        # becomes a wide internal node itself. Choose the best arity for that
        # wide node, and add its traversal probability numerator: area(node).
        #
        # Start from the largest feasible arity so exact ties prefer fuller
        # nodes rather than introducing unnecessary under-filled nodes.
        var best_k = subtree_max
        var best_children_cost = costs[node_i, best_k - 1]

        for k in range(2, subtree_max):
            var candidate_cost = costs[node_i, k - 1]
            if candidate_cost < best_children_cost:
                best_children_cost = candidate_cost
                best_k = k

        dp.best_slots[node_i] = UInt8(best_k)
        costs[node_i, 0] = node.surface_area() + best_children_cost

    @staticmethod
    def _dp_frontier(
        bvh: BinaryBoundsBvh,
        bin_idx: UInt32,
        ref dp: _WideCollapseDp,
    ) -> Tuple[Array[UInt32, Self.width], Int]:
        """Reconstruct the DP-selected frontier for one wide node."""
        var pool = Array[UInt32, Self.width](fill=bin_idx)
        var slot_budget = Array[UInt8, Self.width](fill=UInt8(1))
        var p_size = 1
        var splits = TileTensor(
            dp.splits,
            row_major(Coord(len(dp.best_slots), Idx[Self.width])),
        )

        ref root = bvh.nodes[Int(bin_idx)]
        if not root.is_leaf():
            slot_budget[0] = dp.best_slots[Int(bin_idx)]

        while True:
            var expand_i = -1

            # Any lane with budget > 1 still needs to be flattened.
            for i in range(p_size):
                if slot_budget[i] > UInt8(1):
                    expand_i = i
                    break

            if expand_i == -1:
                break

            var candidate_idx = pool[expand_i]
            var candidate_i = Int(candidate_idx)
            var slots = Int(slot_budget[expand_i])
            ref candidate = bvh.nodes[candidate_i]

            debug_assert["safe", _use_compiler_assume=True](
                not candidate.is_leaf(),
                "wide-collapse DP assigned multiple slots to a leaf",
            )

            var left_slots = Int(splits[candidate_i, slots - 1])
            var right_slots = slots - left_slots

            debug_assert["safe", _use_compiler_assume=True](
                left_slots > 0 and right_slots > 0,
                "wide-collapse DP reconstructed an invalid slot split",
            )
            debug_assert["safe", _use_compiler_assume=True](
                p_size < Int(Self.width),
                "wide-collapse DP frontier exceeded BVH width",
            )

            pool[expand_i] = candidate.left_child()
            slot_budget[expand_i] = UInt8(left_slots)

            pool[p_size] = candidate.right_child()
            slot_budget[p_size] = UInt8(right_slots)
            p_size += 1

        return (pool^, p_size)

    @staticmethod
    def _frontier_bounds(
        bvh: BinaryBoundsBvh, pool: ImmPointer[UInt32, _], p_size: Int
    ) -> AxisAlignedBoundingBox[.float32, Self.frame, Self.width]:
        var bounds = AxisAlignedBoundingBox[
            .float32, Self.frame, Self.width
        ].invalid()
        # Mask frontier IDs before gathering: unused pool lanes are uninitialized.
        # Each field pointer advances by one binary-node stride per ID.
        var live = iota[.int64, Self.width]().lt(Int64(p_size))
        var ids = masked_load(pool, live, SIMD[.uint32, Self.width](0))
        comptime stride = size_of[type_of(bvh.nodes[0])]() // size_of[Float32]()
        var offsets = ids.cast[.int64]() * Int64(stride)
        bounds._min.x = Pointer(to=bvh.nodes[0].aabb._min.x).unsafe_gather(
            offsets, live, bounds._min.x
        )
        bounds._min.y = Pointer(to=bvh.nodes[0].aabb._min.y).unsafe_gather(
            offsets, live, bounds._min.y
        )
        bounds._min.z = Pointer(to=bvh.nodes[0].aabb._min.z).unsafe_gather(
            offsets, live, bounds._min.z
        )
        bounds._max.x = Pointer(to=bvh.nodes[0].aabb._max.x).unsafe_gather(
            offsets, live, bounds._max.x
        )
        bounds._max.y = Pointer(to=bvh.nodes[0].aabb._max.y).unsafe_gather(
            offsets, live, bounds._max.y
        )
        bounds._max.z = Pointer(to=bvh.nodes[0].aabb._max.z).unsafe_gather(
            offsets, live, bounds._max.z
        )

        return bounds

    def _collapse[
        FrontierFn: def(UInt32) -> Tuple[Array[UInt32, Self.width], Int],
        PackLeafFn: def(UInt32, UInt32) -> UInt32,
    ](
        mut self,
        bvh: BinaryBoundsBvh,
        bin_idx: UInt32,
        ref frontier_fn: FrontierFn,
        ref pack_leaf_fn: PackLeafFn,
    ) -> UInt32:
        var wide_idx = len(self.nodes)
        self.nodes.append(WideBvhNode[Self.frame, Self.width]())

        var frontier = frontier_fn(bin_idx)
        ref pool = frontier[0]
        var p_size = frontier[1]

        var node = WideBvhNode[Self.frame, Self.width]()

        node.aabb = Self._frontier_bounds(bvh, pool.unsafe_ptr(), p_size)

        # Leaf storage precedes recursive children, preserving packed offsets.
        var packed_data = Array[UInt32, Self.width](fill=EMPTY_LANE)
        for i in range(p_size):
            ref n = bvh.nodes[Int(pool[i])]
            if n.is_leaf():
                packed_data[i] = encode_leaf_ref(
                    pack_leaf_fn(n.first_item(), n.item_count)
                )

        for i in range(p_size):
            ref n = bvh.nodes[Int(pool[i])]
            if not n.is_leaf():
                packed_data[i] = encode_internal_ref(
                    self._collapse(bvh, pool[i], frontier_fn, pack_leaf_fn)
                )
        node.data = packed_data.unsafe_ptr().unsafe_load[Self.width]()

        self.nodes[wide_idx] = node^
        return UInt32(wide_idx)

    def _collapse_parallel_root[
        FrontierFn: def(UInt32) -> Tuple[Array[UInt32, Self.width], Int],
        PackLeafFn: def(UInt32, UInt32) -> UInt32,
    ](
        mut self,
        bvh: BinaryBoundsBvh,
        ref frontier_fn: FrontierFn,
        ref pack_leaf_fn: PackLeafFn,
    ):
        """Emit independent root subtrees concurrently into pre-sized nodes."""
        # A wide internal node always consumes at least one binary internal
        # node, so the binary internal count is a tight safe upper bound.
        var max_wide_nodes = max(1, (Int(bvh.nodes_used) - 1) // 2)
        self.nodes = List[WideBvhNode[Self.frame, Self.width]](
            unsafe_uninit_length=max_wide_nodes
        )
        var frontier = frontier_fn(0)
        ref pool = frontier[0]
        var p_size = frontier[1]
        var root = WideBvhNode[Self.frame, Self.width]()
        var task_bins = List[UInt32](capacity=Int(Self.width))

        root.aabb = Self._frontier_bounds(bvh, pool.unsafe_ptr(), p_size)
        var packed_data = Array[UInt32, Self.width](fill=EMPTY_LANE)
        for lane in range(p_size):
            ref node = bvh.nodes[Int(pool[lane])]
            if node.is_leaf():
                packed_data[lane] = encode_leaf_ref(
                    pack_leaf_fn(node.first_item(), node.item_count)
                )
            else:
                var child_wide_idx = UInt32(len(task_bins) + 1)
                packed_data[lane] = encode_internal_ref(child_wide_idx)
                task_bins.append(pool[lane])
        root.data = packed_data.unsafe_ptr().unsafe_load[Self.width]()

        self.nodes[0] = root^
        var next_node = [UInt32(len(task_bins) + 1)]

        def emit_worker(task_idx: Int) {imm, mut self, mut next_node}:
            self._collapse_parallel_subtree(
                bvh,
                task_bins[task_idx],
                UInt32(task_idx + 1),
                frontier_fn,
                next_node.unsafe_ptr(),
                pack_leaf_fn,
            )

        if len(task_bins) > 0:
            parallelize(emit_worker, len(task_bins))
        self.nodes.shrink(Int(next_node[0]))

    def _collapse_parallel_subtree[
        FrontierFn: def(UInt32) -> Tuple[Array[UInt32, Self.width], Int],
        PackLeafFn: def(UInt32, UInt32) -> UInt32,
    ](
        mut self,
        bvh: BinaryBoundsBvh,
        bin_idx: UInt32,
        wide_idx: UInt32,
        ref frontier_fn: FrontierFn,
        next_node: MutPointer[UInt32, _],
        ref pack_leaf_fn: PackLeafFn,
    ):
        var frontier = frontier_fn(bin_idx)
        ref pool = frontier[0]
        var p_size = frontier[1]
        var node = WideBvhNode[Self.frame, Self.width]()

        node.aabb = Self._frontier_bounds(bvh, pool.unsafe_ptr(), p_size)
        var packed_data = Array[UInt32, Self.width](fill=EMPTY_LANE)
        for lane in range(p_size):
            ref binary_node = bvh.nodes[Int(pool[lane])]
            if binary_node.is_leaf():
                packed_data[lane] = encode_leaf_ref(
                    pack_leaf_fn(
                        binary_node.first_item(), binary_node.item_count
                    )
                )

        for lane in range(p_size):
            ref binary_node = bvh.nodes[Int(pool[lane])]
            if not binary_node.is_leaf():
                var child_wide_idx = Atomic.fetch_add[
                    ordering=Ordering.relaxed
                ](next_node, UInt32(1))
                packed_data[lane] = encode_internal_ref(child_wide_idx)
                self._collapse_parallel_subtree(
                    bvh,
                    pool[lane],
                    child_wide_idx,
                    frontier_fn,
                    next_node,
                    pack_leaf_fn,
                )
        node.data = packed_data.unsafe_ptr().unsafe_load[Self.width]()

        self.nodes[Int(wide_idx)] = node^

    @staticmethod
    def _greedy_frontier(
        bvh: BinaryBoundsBvh, bin_idx: UInt32
    ) -> Tuple[Array[UInt32, Self.width], Int]:
        var pool = Array[UInt32, Self.width](fill=bin_idx)
        var p_size = 1

        # Pull up the largest internal nodes until the wide node is full or no
        # internal node remains.
        while p_size < Self.width:
            var best_a: Float32 = -1.0
            var best_i: Int = -1

            for i in range(p_size):
                ref candidate = bvh.nodes[Int(pool[i])]

                if not candidate.is_leaf():
                    var a = candidate.surface_area()

                    if a > best_a:
                        best_a = a
                        best_i = i

            if best_i == -1:
                break

            ref n = bvh.nodes[Int(pool[best_i])]
            pool[best_i] = n.left_child()
            pool[p_size] = n.right_child()
            p_size += 1

        return (pool^, p_size)

    def root_bounds(self) -> AABB[Self.frame]:
        var out = AABB[Self.frame].invalid()

        if len(self.nodes) > 0:
            ref root = self.nodes[0]

            comptime for lane in range(Self.width):
                if root.data[lane] != EMPTY_LANE:
                    out.grow(
                        Point3f32[Self.frame](
                            root.aabb._min.x[lane],
                            root.aabb._min.y[lane],
                            root.aabb._min.z[lane],
                        ),
                        Point3f32[Self.frame](
                            root.aabb._max.x[lane],
                            root.aabb._max.y[lane],
                            root.aabb._max.z[lane],
                        ),
                    )
        return out
