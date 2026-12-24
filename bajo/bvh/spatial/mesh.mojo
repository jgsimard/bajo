"""Context-selected CPU/GPU ownership for indexed spatial meshes."""

from max.gpu.host import (
    DeviceContext,
    DeviceBuffer,
    DeviceGraph,
    DeviceGraphBuilder,
)
from std.math import min, max, ceildiv, align_up
from std.sys.info import CompilationTarget, size_of
from .parallel_refit import (
    forest_parents,
    forest_parents_kernel,
    forest_chunks,
    clear_refit_kernel,
    validate_mesh_refit_kernel,
    refit_mesh_chunks_kernel,
    publish_mesh_chunk_parents_kernel,
)
from bajo.gpu.buffers import _download_u32
from bajo.gpu.buffers import (
    _copy_staging_slice,
    _packed_point3_span,
    _device_span,
    copy_to_device,
    upload_list,
)
from bajo.core import AABB, Frame, Point3f32, Vec3f32

from .device_update import (
    UPDATE_BLOCK_SIZE,
    mesh_update_kernel,
    velocity_update_kernel,
    validate_velocity_blocks,
    publish_velocity_blocks,
    clear_velocity_kernel,
    forest_rebuild_tiles,
    enqueue_forest_rebuild,
)
from .mesh_query import MeshQueryView
from .adjacency import refresh_adjacency_kernel
from .gpu_winding import GpuWindingCache
from .winding import DeviceWindingView
from .query import BoundsQueryView

from layout import Coord, Idx, TileTensor, row_major
from max.algorithm import parallelize
from bajo.bvh.cpu.parallel import _worker_count
from .policy import BUILD_WIDTH
from bajo.bvh.constants import EMPTY_LANE
from .bounds import SpatialBoundsBvh
from .winding import WindingLayout
from .adjacency import build_adjacency, refresh_adjacency


def _validate_mesh_vectors[
    T: TrivialRegisterPassable, message: StaticString
](values: ImmSpan[T, _],) raises:
    comptime assert size_of[T]() == 3 * size_of[Float32]()
    # Inspect exponent bits across contiguous coordinates. This treats all
    # finite values, including subnormals and signed zero, identically.
    var bits = values.unsafe_ptr().unsafe_bitcast[UInt32]()
    var count = len(values) * 3
    var end = count // BUILD_WIDTH * BUILD_WIDTH
    for first in range(0, end, BUILD_WIDTH):
        var packet = bits.unsafe_load[width=BUILD_WIDTH](first)
        if (packet & UInt32(0x7F800000)).eq(UInt32(0x7F800000)).reduce_or():
            raise Error(message)
    for first in range(end, count):
        if bits.unsafe_load(first) & UInt32(0x7F800000) == UInt32(0x7F800000):
            raise Error(message)


struct SpatialMesh[
    frame: Frame = .world,
    storage_width: SIMDLength = 8,
    target: CompilationTarget = CompilationTarget(),
]:
    """Move-only indexed mesh with context-selected CPU or GPU buffers.

    Host construction metadata and a CPU geometry arena retain the last host
    snapshot. Device updates preserve that snapshot and all published addresses.
    """

    var ctx: DeviceContext[Self.target]
    var bvh: SpatialBoundsBvh[Self.frame]
    var winding: WindingLayout[Self.frame, Self.storage_width]
    var _host_storage: DeviceBuffer[.uint32]
    var _host_lengths: Array[Int, 4]
    var _host_offsets: Array[Int, 5]
    var packed_triangles: DeviceBuffer[.float32]
    var adjacency: DeviceBuffer[.uint32]
    var points: DeviceBuffer[.float32]
    var indices: DeviceBuffer[.uint32]
    var velocities: DeviceBuffer[.float32]
    var bounds: DeviceBuffer[.float32]
    var nodes: DeviceBuffer[.uint32]
    var update_items: DeviceBuffer[.float32]
    var velocity_counters: DeviceBuffer[.uint32]
    var update_order: DeviceBuffer[.uint32]
    var update_chunks: DeviceBuffer[.uint32]
    var update_parents: DeviceBuffer[.uint32]
    var rebuild_scratch: DeviceBuffer[.uint32]
    var rebuild_tiles: DeviceBuffer[.uint32]
    var update_status: DeviceBuffer[.uint32]
    var device_winding: Optional[GpuWindingCache[Self.frame]]

    def __init__(
        out self,
        ctx: DeviceContext[Self.target],
        points: ImmSpan[Point3f32[Self.frame], _],
        indices: ImmSpan[UInt32, _],
        groups: Optional[ImmSpan[UInt32, _]] = Optional[
            ImmSpan[UInt32, ImmStaticOrigin]
        ](),
        velocities: Optional[ImmSpan[Vec3f32[Self.frame], _]] = Optional[
            ImmSpan[Vec3f32[Self.frame], ImmStaticOrigin]
        ](),
        cache_winding: Bool = True,
        cache_adjacency: Bool = True,
        enable_winding: Bool = False,
    ) raises:
        var cpu: DeviceContext.CPU
        comptime if Self.target.is_cpu():
            cpu = ctx.assert_cpu_target()
        else:
            cpu = DeviceContext.cpu()
        if len(points) > Int(UInt32.max) or len(indices) > Int(UInt32.max):
            raise Error("Mesh incidence storage exceeds UInt32 capacity")
        if len(indices) % 3 != 0:
            raise Error("Mesh indices must contain three vertex IDs per face")
        var velocity_count = len(velocities.value()) if velocities else 0
        if velocity_count != 0 and velocity_count != len(points):
            raise Error("Mesh velocity count must match vertex count")
        _validate_mesh_vectors[_, "Mesh vertices must be finite"](points)
        if velocities:
            _validate_mesh_vectors[_, "Mesh velocities must be finite"](
                velocities.value()
            )
        for index in indices:
            if Int(index) >= len(points):
                raise Error("Mesh vertex index is out of range")
        self.ctx = ctx.copy()
        self.bvh = SpatialBoundsBvh(Self._face_bounds(points, indices), groups)
        var adjacency = build_adjacency(
            indices, len(points), self.bvh.nodes
        ) if cache_adjacency else List[UInt32]()
        self._host_lengths = [
            len(points) * 3,
            len(indices),
            len(points) * 3,
            len(adjacency),
        ]
        self._host_offsets = Array[Int, 5](fill=0)
        for i in range(4):
            self._host_offsets[i + 1] = self._host_offsets[i] + Int(
                align_up(self._host_lengths[i], 16)
            )
        if cache_winding or enable_winding:
            self.winding = WindingLayout[Self.frame, Self.storage_width](
                indices, self.bvh.item_bounds
            )
        else:
            self.winding = WindingLayout[Self.frame, Self.storage_width](
                List[UInt32](), List[AABB[Self.frame]]()
            )
        self._host_storage = cpu.create_buffer_sync[.uint32](
            self._host_offsets[4]
            + Int(align_up(self.winding.packed_size(), 16))
        )
        self.packed_triangles = self._host_storage.create_sub_buffer[.float32](
            self._host_offsets[4], self.winding.packed_size()
        )
        var host_points = self._host_storage.create_sub_buffer[.float32](
            self._host_offsets[0], self._host_lengths[0]
        )
        var host_indices = self._host_storage.create_sub_buffer[.uint32](
            self._host_offsets[1], self._host_lengths[1]
        )
        var host_velocities = self._host_storage.create_sub_buffer[.float32](
            self._host_offsets[2], self._host_lengths[2]
        )
        var host_adjacency = self._host_storage.create_sub_buffer[.uint32](
            self._host_offsets[3], self._host_lengths[3]
        )
        _device_span[mut=True](host_points).copy_from(
            _packed_point3_span(points)
        )
        _device_span[mut=True](host_indices).copy_from(indices)
        _device_span[mut=True](host_adjacency).copy_from(adjacency)
        _device_span[mut=True](host_velocities).fill(0)
        if velocity_count:
            _device_span[mut=True](host_velocities).copy_from(
                _packed_point3_span(velocities.value())
            )
        comptime if Self.target.is_cpu():
            self.points = host_points^
            self.indices = host_indices^
            self.velocities = host_velocities^
            self.adjacency = host_adjacency^
            self.bounds = self._host_storage.create_sub_buffer[.float32](0, 0)
            self.nodes = self._host_storage.create_sub_buffer[.uint32](0, 0)
            self.update_items = self.bounds.copy()
            self.velocity_counters = self.nodes.copy()
            self.update_order = self.nodes.copy()
            self.update_chunks = self.nodes.copy()
            self.update_parents = self.nodes.copy()
            self.rebuild_scratch = self.nodes.copy()
            self.rebuild_tiles = self.nodes.copy()
            self.update_status = self.nodes.copy()
        else:
            var gpu = ctx.assert_default_target()
            self.adjacency = upload_list(
                gpu, _device_span[mut=False](host_adjacency)
            )
            var node_count = len(self.bvh.nodes) // 2
            var face_count = len(host_indices) // 3
            var tiles = (
                forest_rebuild_tiles(self.bvh.nodes) if face_count
                >= 256 else List[UInt32]()
            )
            var chunks = forest_chunks(self.bvh.nodes)
            var parents = List[UInt32]()
            if node_count < 4096:
                parents = forest_parents(self.bvh.nodes)
            # One allocation retains disjoint, 64-byte-aligned views. The uploaded
            # prefix contains geometry and initialized metadata; scratch follows it.
            var sizes = Array[Int, 14](fill=0)
            sizes[0] = len(host_points)
            sizes[1] = len(host_indices)
            sizes[2] = len(host_velocities)
            sizes[3] = len(self.bvh.bounds)
            sizes[4] = len(self.bvh.nodes)
            sizes[5] = len(tiles)
            sizes[6] = len(chunks)
            sizes[7] = len(parents)
            sizes[8] = 2
            sizes[9] = 1
            sizes[10] = face_count * (8 if face_count >= 256 else 6)
            sizes[11] = node_count
            sizes[12] = node_count if len(tiles) else 0
            sizes[13] = node_count if node_count >= 4096 else 0
            var starts = Array[Int, 15](fill=0)
            comptime for i in range(14):
                starts[i + 1] = starts[i] + Int(align_up(sizes[i], 16))
            var staging = gpu.enqueue_create_host_buffer[.uint32](starts[10])
            var storage = gpu.enqueue_create_buffer[.uint32](starts[14])
            var staging_span = staging.as_span()

            def part[
                dtype: DType
            ](
                slot: Int,
                values: Optional[ImmSpan[Scalar[dtype], _]] = Optional[
                    ImmSpan[Scalar[dtype], ImmStaticOrigin]
                ](),
            ) raises {imm} -> DeviceBuffer[dtype]:
                if slot < 10:
                    var count = len(values.value()) if values else 0
                    if values:
                        _copy_staging_slice(
                            staging_span, starts[slot], values.value()
                        )
                    staging_span[starts[slot] + count : starts[slot + 1]].fill(
                        0
                    )
                return storage.create_sub_buffer[dtype](
                    starts[slot], sizes[slot]
                )

            self.points = part(0, _device_span[mut=False](host_points))
            self.indices = part(1, _device_span[mut=False](host_indices))
            self.velocities = part(2, _device_span[mut=False](host_velocities))
            self.bounds = part(3, ImmSpan(self.bvh.bounds))
            self.nodes = part(4, ImmSpan(self.bvh.nodes))
            self.rebuild_tiles = part(5, ImmSpan(tiles))
            self.update_chunks = part(6, ImmSpan(chunks))
            self.velocity_counters = part[.uint32](8)
            self.update_status = part[.uint32](9)
            self.update_items = part[.float32](10)
            self.update_order = part[.uint32](11)
            self.rebuild_scratch = part[.uint32](12)
            self.update_parents = part(
                13 if node_count >= 4096 else 7, ImmSpan(parents)
            )
            staging.enqueue_copy_to(
                storage.create_sub_buffer[.uint32](0, starts[10])
            )
            if node_count >= 4096:
                gpu.enqueue_function[forest_parents_kernel](
                    _device_span[mut=False](self.nodes),
                    _device_span[mut=True](self.update_parents),
                    grid_dim=ceildiv(node_count, 256),
                    block_dim=256,
                )
        self.device_winding = {}
        if cache_winding or enable_winding:
            _device_span[mut=True](self.packed_triangles).fill(0)
            self._pack_triangles()
        comptime if not Self.target.is_cpu():
            var gpu = ctx.assert_default_target()
            if enable_winding:
                self.device_winding = Optional(
                    GpuWindingCache(gpu, self.winding)
                )
            gpu.synchronize()

    @inline(.always)
    def _host_span[
        slot: Int, dtype: DType = .float32, mut: Bool = False
    ](
        self,
    ) -> Span[
        mut=mut,
        Scalar[dtype],
        origin_of(self._host_storage).unsafe_mut_cast[mut](),
    ]:
        return Span(
            unsafe_ptr=self._host_storage.unsafe_ptr()
            .unsafe_bitcast[Scalar[dtype]]()
            .unsafe_offset(self._host_offsets[slot])
            .unsafe_mut_cast[mut](),
            length=self._host_lengths[slot],
        )

    def view[
        host: Bool = False
    ](self,) -> MeshQueryView[origin_of(self), Self.frame, Self.storage_width]:
        comptime if host or Self.target.is_cpu():
            var result = MeshQueryView[
                origin_of(self), Self.frame, Self.storage_width
            ](
                self._host_span[0](),
                self._host_span[1, .uint32](),
                self._host_span[2](),
                BoundsQueryView[origin_of(self), Self.frame](
                    ImmSpan(self.bvh.bounds).unsafe_origin_cast[
                        origin_of(self)
                    ](),
                    ImmSpan(self.bvh.nodes).unsafe_origin_cast[
                        origin_of(self)
                    ](),
                ),
                ImmSpan(
                    unsafe_ptr=self.packed_triangles.unsafe_ptr(),
                    length=self.winding.packed_size(),
                ),
                self.winding._view[origin_of(self)](),
            )
            result.adjacency = self._host_span[3, .uint32]()
            return result^
        else:
            var result = MeshQueryView[
                origin_of(self), Self.frame, Self.storage_width
            ](
                _device_span[mut=False](self.points),
                _device_span[mut=False](self.indices),
                _device_span[mut=False](self.velocities),
                BoundsQueryView[origin_of(self), Self.frame](
                    _device_span[mut=False](self.bounds),
                    _device_span[mut=False](self.nodes),
                ),
                device_winding=self.device_winding_view(),
            )
            result.adjacency = _device_span[mut=False](self.adjacency)
            return result^

    def group_root(self, group: UInt32) -> UInt32:
        return self.bvh.group_root(group)

    def _pack_triangles[update_bounds: Bool = False](mut self):
        var count = self._host_lengths[1] // 3
        var components = len(self.winding.bvh.item_bounds)
        if count >= 65536 and components == 0:
            var workers = _worker_count(8)

            def pack_open(task: Int) {mut self, count, workers}:
                self._pack_triangle_range[update_bounds](
                    count * task // workers, count * (task + 1) // workers
                )

            parallelize(pack_open, workers, workers)
        elif count >= 262144 and components <= 256:
            comptime if update_bounds:
                # Worker pools can flush subnormal operands. Preserve the
                # serial min/max result for these uncommon finite inputs.
                var words = (
                    self._host_span[0, .float32]()
                    .unsafe_ptr()
                    .unsafe_bitcast[UInt32]()
                )
                var end = self._host_lengths[0] // BUILD_WIDTH * BUILD_WIDTH
                var subnormal = False
                for first in range(0, end, BUILD_WIDTH):
                    var magnitude = words.unsafe_load[width=BUILD_WIDTH](
                        first
                    ) & UInt32(0x7FFFFFFF)
                    if (
                        magnitude.gt(0) & magnitude.lt(UInt32(0x00800000))
                    ).reduce_or():
                        subnormal = True
                        break
                if not subnormal:
                    for first in range(end, self._host_lengths[0]):
                        var magnitude = words.unsafe_load(first) & UInt32(
                            0x7FFFFFFF
                        )
                        subnormal = subnormal or (
                            magnitude > 0 and magnitude < UInt32(0x00800000)
                        )
                if subnormal:
                    self._pack_triangle_range[update_bounds](0, count)
                    return
            var workers = _worker_count(8)
            var partials = List[AABB[Self.frame]](
                length=workers * components, fill=AABB[Self.frame].invalid()
            )

            def pack(
                task: Int,
            ) {mut self, mut partials, count, workers, components}:
                self._pack_triangle_range[update_bounds, True](
                    count * task // workers,
                    count * (task + 1) // workers,
                    partials[task * components : (task + 1) * components],
                )

            parallelize(pack, workers, workers)
            comptime if update_bounds:
                for component in range(components):
                    var box = AABB[Self.frame].invalid()
                    for worker in range(workers):
                        box = AABB[Self.frame].merge(
                            box, partials[worker * components + component]
                        )
                    self.winding.bvh.item_bounds[component] = box
        else:
            self._pack_triangle_range[update_bounds](0, count)

    def _pack_triangle_range[
        update_bounds: Bool, partial_winding: Bool = False
    ](
        mut self,
        begin: Int,
        end: Int,
        partials: MutSpan[AABB[Self.frame], _] = MutSpan[
            AABB[Self.frame], MutUnsafeUntrackedOrigin
        ](),
    ):
        var has_cache = self.winding.packed_size() > 0
        comptime if not update_bounds:
            if not has_cache:
                return
        var points = TileTensor(
            self._host_span[0, .float32, False](),
            row_major(self._host_lengths[0] // 3, 3),
        )
        var indices = TileTensor(
            self._host_span[1, .uint32, False](),
            row_major(self._host_lengths[1] // 3, 3),
        )
        var packed = TileTensor(
            _device_span[mut=True](self.packed_triangles),
            row_major(
                Coord(
                    self.winding.packed_size() // (9 * Self.storage_width),
                    Idx[3],
                    Idx[3],
                    Idx[Int(Self.storage_width)],
                )
            ),
        )
        var slots = self.winding.face_slots.unsafe_ptr()
        var components = self.winding.face_components.unsafe_ptr()
        var winding_boxes = (
            partials.unsafe_ptr() if partial_winding else self.winding.bvh.item_bounds.unsafe_ptr()
        )
        comptime if update_bounds:
            for component in range(len(self.winding.bvh.item_bounds)):
                winding_boxes.unsafe_offset(component)[] = AABB[
                    Self.frame
                ].invalid()
        for face in range(begin, end):
            var a = Point3f32[Self.frame](
                points.ptr_at_offset((Int(indices[face, 0]), 0))
            )
            var b = Point3f32[Self.frame](
                points.ptr_at_offset((Int(indices[face, 1]), 0))
            )
            var c = Point3f32[Self.frame](
                points.ptr_at_offset((Int(indices[face, 2]), 0))
            )
            if has_cache:
                var slot = Int(slots.unsafe_load(face))
                var block = slot // Self.storage_width
                var lane = slot % Self.storage_width
                comptime for corner in range(3):
                    var vertex = a if corner == 0 else b if corner == 1 else c
                    comptime for axis in range(3):
                        packed[block, corner, axis, lane] = vertex[axis]
            comptime if update_bounds:
                var box = AABB[Self.frame](a, b, c)
                self.bvh.item_bounds.unsafe_get(face) = box
                if has_cache:
                    var component = components.unsafe_load(face)
                    if component != EMPTY_LANE:
                        winding_boxes.unsafe_offset(Int(component))[] = AABB[
                            Self.frame
                        ].merge(
                            winding_boxes.unsafe_offset(Int(component))[], box
                        )

    @staticmethod
    def _face_bounds(
        points: ImmSpan[Point3f32[Self.frame], _], indices: ImmSpan[UInt32, _]
    ) -> List[AABB[Self.frame]]:
        # Construction validates immutable vertex indices before every use.
        var count = len(indices) // 3
        var boxes = List[AABB[Self.frame]](unsafe_uninit_length=count)
        for face in range(count):
            var box = AABB[Self.frame].invalid()
            comptime for corner in range(3):
                box.grow(
                    points.unsafe_get(
                        Int(indices.unsafe_get(face * 3 + corner))
                    )
                )
            boxes.unsafe_get(face) = box
        return boxes^

    def _update[
        rebuild: Bool
    ](mut self, points: ImmSpan[Point3f32[Self.frame], _],) raises:
        var ctx = self.ctx.copy()
        comptime if not Self.target.is_cpu():
            ctx.synchronize()
        if len(points) * 3 != self._host_lengths[0]:
            raise Error("Mesh update requires unchanged vertex count")
        _validate_mesh_vectors[_, "Mesh vertices must be finite"](points)
        comptime if rebuild:
            self.bvh.rebuild(
                Self._face_bounds(points, self._host_span[1, .uint32]())
            )
            refresh_adjacency(
                self.bvh.nodes, self._host_span[3, .uint32, True]()
            )
        self._host_span[0, .float32, True]().copy_from(
            _packed_point3_span(points)
        )
        self._pack_triangles[True]()
        comptime if not rebuild:
            self.bvh._refit_nodes()
        self.winding.bvh._refit_nodes()
        comptime if not Self.target.is_cpu():
            var gpu = ctx.assert_default_target()
            copy_to_device(self.points, self._host_span[0]())
            comptime if rebuild:
                copy_to_device(self.bounds, self.bvh.bounds)
                copy_to_device(self.nodes, self.bvh.nodes)
                copy_to_device(self.adjacency, self._host_span[3, .uint32]())
                if case .some(ref winding) = self.device_winding:
                    with self.update_status.map_to_host() as status:
                        status[0] = 0
                    winding.enqueue_refit(
                        gpu, self.points, self.indices, self.update_status
                    )
                gpu.synchronize()
            else:
                self.refit_device(gpu, self.points)

    def refit(mut self, points: ImmSpan[Point3f32[Self.frame], _]) raises:
        self._update[False](points)

    def rebuild(mut self, points: ImmSpan[Point3f32[Self.frame], _]) raises:
        self._update[True](points)

    def set_velocities(
        mut self,
        velocities: ImmSpan[Vec3f32[Self.frame], _],
    ) raises:
        var ctx = self.ctx.copy()
        comptime if not Self.target.is_cpu():
            ctx.synchronize()
        if (
            len(velocities) != 0
            and len(velocities) * 3 != self._host_lengths[0]
        ):
            raise Error("Mesh velocity count must match vertex count")
        _validate_mesh_vectors[_, "Mesh velocities must be finite"](velocities)
        if len(velocities):
            self._host_span[2, .float32, True]().copy_from(
                _packed_point3_span(velocities)
            )
        else:
            self._host_span[2, .float32, True]().fill(0)
        comptime if not Self.target.is_cpu():
            copy_to_device(self.velocities, self._host_span[2]())
            ctx.synchronize()

    def _enqueue_adjacency(self, ctx: DeviceContext) raises:
        if len(self.adjacency) == 0:
            return
        ctx.enqueue_function[refresh_adjacency_kernel](
            _device_span[mut=False](self.nodes),
            _device_span[mut=True](self.adjacency),
            _device_span[mut=False](self.update_status),
            grid_dim=ceildiv(len(self.nodes) // 2, 256),
            block_dim=256,
        )

    def device_winding_view(
        self,
    ) -> DeviceWindingView[origin_of(self), Self.frame]:
        guard case .some(ref cache) = self.device_winding else:
            return {}
        return DeviceWindingView[origin_of(self), Self.frame](
            BoundsQueryView[origin_of(self), Self.frame](
                _device_span[mut=False](cache.tree.bounds).unsafe_origin_cast[
                    origin_of(self)
                ](),
                _device_span[mut=False](cache.tree.nodes).unsafe_origin_cast[
                    origin_of(self)
                ](),
            ),
            _device_span[mut=False](cache.offsets).unsafe_origin_cast[
                origin_of(self)
            ](),
            _device_span[mut=False](cache.faces).unsafe_origin_cast[
                origin_of(self)
            ](),
        )

    def enqueue_update[
        rebuild: Bool, block_size: Int = UPDATE_BLOCK_SIZE
    ](self, ctx: DeviceContext, points: DeviceBuffer[.float32]) raises:
        """Enqueue a validated device update using flat xyz input positions.

        No allocation, synchronization or host geometry transfer occurs here.
        Keep inputs and owner alive and serialize updates/queries on the context.
        Invalid data sets update_status[0]=1 without modifying published state.
        Device updates leave the last host snapshot unchanged.
        """
        self._enqueue_update[rebuild, block_size](ctx, points)

    def _enqueue_update[
        rebuild: Bool,
        block_size: Int,
        winding_block_size: Int = UPDATE_BLOCK_SIZE,
    ](self, ctx: DeviceContext, points: DeviceBuffer[.float32]) raises:
        comptime assert (
            block_size >= 32
            and block_size <= 1024
            and (block_size & (block_size - 1)) == 0
        )
        if len(points) != len(self.points):
            raise Error("Device mesh update requires unchanged vertex count")
        if len(self.indices) // 3 >= (256 if rebuild else 1024):
            self._enqueue_parallel_refit[block_size, rebuild](ctx, points)
            comptime if rebuild:
                self._enqueue_adjacency(ctx)
            if case .some(ref winding) = self.device_winding:
                winding.enqueue_refit[winding_block_size](
                    ctx, self.points, self.indices, self.update_status
                )
            return
        ctx.enqueue_function[mesh_update_kernel[rebuild, block_size]](
            _device_span[mut=False](points),
            _device_span[mut=True](self.points),
            _device_span[mut=False](self.indices),
            _device_span[mut=True](self.update_items),
            _device_span[mut=True](self.bounds),
            _device_span[mut=True](self.nodes),
            _device_span[mut=True](self.update_order),
            _device_span[mut=True](self.update_status),
            grid_dim=1,
            block_dim=block_size,
        )
        comptime if rebuild:
            if len(self.nodes) > 0:
                self._enqueue_adjacency(ctx)
        if case .some(ref winding) = self.device_winding:
            winding.enqueue_refit[winding_block_size](
                ctx, self.points, self.indices, self.update_status
            )

    def _enqueue_parallel_refit[
        block_size: Int, rebuild: Bool = False
    ](self, ctx: DeviceContext, input: DeviceBuffer[.float32]) raises:
        comptime chunk_block_size = min(block_size, 128)
        ctx.enqueue_function[clear_refit_kernel](
            _device_span[mut=True](self.update_order),
            _device_span[mut=True](self.update_status),
            grid_dim=ceildiv(len(self.update_order), block_size),
            block_dim=block_size,
        )
        ctx.enqueue_function[validate_mesh_refit_kernel[rebuild]](
            _device_span[mut=False](input),
            _device_span[mut=False](self.indices),
            _device_span[mut=True](self.update_items),
            _device_span[mut=True](self.update_status),
            grid_dim=ceildiv(
                max(len(input), len(self.indices) // 3), block_size
            ),
            block_dim=block_size,
        )
        comptime if rebuild:
            enqueue_forest_rebuild[True](
                ctx,
                self.update_items,
                self.nodes,
                self.rebuild_tiles,
                self.rebuild_scratch,
                self.update_order,
                self.update_status,
                len(self.indices) // 3,
            )
        ctx.enqueue_function[refit_mesh_chunks_kernel[chunk_block_size]](
            _device_span[mut=False](input),
            _device_span[mut=True](self.points),
            _device_span[mut=False](self.update_items),
            _device_span[mut=True](self.bounds),
            _device_span[mut=False](self.nodes),
            _device_span[mut=False](self.update_status),
            _device_span[mut=False](self.update_chunks),
            grid_dim=len(self.update_chunks),
            block_dim=chunk_block_size,
        )
        ctx.enqueue_function[publish_mesh_chunk_parents_kernel](
            _device_span[mut=True](self.bounds),
            _device_span[mut=False](self.nodes),
            _device_span[mut=False](self.update_parents),
            _device_span[mut=True](self.update_order),
            _device_span[mut=False](self.update_status),
            _device_span[mut=False](self.update_chunks),
            grid_dim=ceildiv(len(self.update_chunks), block_size),
            block_dim=block_size,
        )

    def check_update(self, ctx: DeviceContext) raises:
        var status = _download_u32(ctx, self.update_status)
        if status[0] != 0:
            raise Error("Device mesh update rejected nonfinite data")

    def refit_device(
        self, ctx: DeviceContext, points: DeviceBuffer[.float32]
    ) raises:
        self.enqueue_update[False](ctx, points)
        self.check_update(ctx)

    def rebuild_device(
        self, ctx: DeviceContext, points: DeviceBuffer[.float32]
    ) raises:
        self.enqueue_update[True](ctx, points)
        self.check_update(ctx)

    def enqueue_velocities[
        block_size: Int = 0
    ](self, ctx: DeviceContext, velocities: DeviceBuffer[.float32]) raises:
        """Validate and publish resident velocities; an empty input clears them.

        A zero thread count selects 1,024 threads for medium single-block
        updates (1,025..4,095 components), and 256 for other operations.
        An explicit positive thread count remains unchanged. Rejected inputs
        preserve every published velocity. Large aligned buffers process four
        components per thread, with scalar handling for incomplete final groups.
        Serialize updates and queries on
        this context and keep the owner and input alive.
        """
        comptime if block_size == 0:
            if 1024 < len(velocities) < 4096:
                self._enqueue_velocities_fixed[1024](ctx, velocities)
            else:
                self._enqueue_velocities_fixed[UPDATE_BLOCK_SIZE](
                    ctx, velocities
                )
        else:
            self._enqueue_velocities_fixed[block_size](ctx, velocities)

    def _enqueue_velocities_fixed[
        block_size: Int
    ](self, ctx: DeviceContext, velocities: DeviceBuffer[.float32]) raises:
        comptime assert (
            block_size >= 32
            and block_size <= 1024
            and (block_size & (block_size - 1)) == 0
        )
        if len(velocities) != 0 and len(velocities) != len(self.velocities):
            raise Error("Device mesh velocity count must match vertex count")
        if len(velocities) == 0:
            ctx.enqueue_function[clear_velocity_kernel](
                _device_span[mut=True](self.velocities),
                _device_span[mut=True](self.update_status),
                grid_dim=max(1, ceildiv(len(self.velocities), block_size)),
                block_dim=block_size,
            )
            return
        if len(velocities) >= 4096:
            if (
                len(velocities) >= 65536
                and Int(velocities.unsafe_ptr()) % 16 == 0
                and Int(self.velocities.unsafe_ptr()) % 16 == 0
            ):
                self._enqueue_velocity_blocks[block_size, 4](ctx, velocities)
            else:
                self._enqueue_velocity_blocks[block_size, 1](ctx, velocities)
            return
        ctx.enqueue_function[velocity_update_kernel[True, block_size]](
            _device_span[mut=False](velocities),
            _device_span[mut=True](self.velocities),
            _device_span[mut=True](self.update_status),
            grid_dim=1,
            block_dim=block_size,
        )

    def _enqueue_velocity_blocks[
        block_size: Int, width: SIMDLength
    ](self, ctx: DeviceContext, velocities: DeviceBuffer[.float32]) raises:
        # Packed loads/stores require width*4-byte alignment. The caller checks
        # this before selecting width=4; scalar operations accept every buffer.
        var blocks = ceildiv(len(velocities), block_size * Int(width))
        ctx.enqueue_function[validate_velocity_blocks[block_size, width]](
            _device_span[mut=False](velocities),
            _device_span[mut=True](self.velocity_counters),
            _device_span[mut=True](self.update_status),
            grid_dim=blocks,
            block_dim=block_size,
        )
        ctx.enqueue_function[publish_velocity_blocks[block_size, width]](
            _device_span[mut=False](velocities),
            _device_span[mut=True](self.velocities),
            _device_span[mut=False](self.update_status),
            grid_dim=blocks,
            block_dim=block_size,
        )

    def set_velocities_device(
        self, ctx: DeviceContext, velocities: DeviceBuffer[.float32]
    ) raises:
        self.enqueue_velocities(ctx, velocities)
        self.check_update(ctx)

    def create_update_graph[
        rebuild: Bool, block_size: Int = UPDATE_BLOCK_SIZE
    ](
        self, ctx: DeviceContext, input: DeviceBuffer[.float32]
    ) raises -> DeviceGraph:
        """Capture a reusable update graph; input/owner must outlive the graph.

        Replay reads current input contents; check_update reports validation
        status after execution. Buffers and scratch are allocated before capture.
        """
        if len(input) != len(self.points):
            raise Error("Device update graph requires unchanged input count")

        def build(mut builder: DeviceGraphBuilder) raises {imm}:
            var recording = builder.recording_context()
            # Graphs historically use the requested block size for small
            # winding refits; direct submissions retain the default size.
            self._enqueue_update[rebuild, block_size, block_size](
                recording, input
            )

        return DeviceGraph.create(ctx, build)
