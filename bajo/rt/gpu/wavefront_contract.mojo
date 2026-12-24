"""GPU arena and executable probe for the shared wavefront ABI."""

from .launch import enqueue_rt_function


from std.memory import bitcast
from bajo.rt.path_values import PathValues
from bajo.rt.path_store import store_path_values
from std.atomic import Atomic, Ordering
from max.gpu import global_idx
from std.math import ceildiv
from max.gpu.host import DeviceBuffer, DeviceContext

from bajo.rt.rays import RT_RAY_T_MIN
from bajo.rt.material_types import (
    Integrator,
    MaterialKind,
    SurfaceId,
)
from bajo.rt.wavefront_contract import (
    DeviceWavePath,
    DeviceWaveShade,
    DeviceWaveShadow,
    PackedWavePathQueue,
    WAVE_PATH_DELTA_BIT,
    WAVE_PATH_ID_MASK,
    WAVE_COUNTER,
    WAVE_STATUS,
    WavePathFloatAbi,
    WaveSampleFloatAbi,
    WaveShadowFloatAbi,
    load_device_wave_path,
    store_device_wave_path,
    store_device_wave_shade,
    wavefront_rng_subsequence,
)


comptime WAVEFRONT_CONTRACT_BLOCK_SIZE = 128
from bajo.rt.gpu.queue_layout import (
    GPU_SHADE_U,
    GPU_SHADE_V,
    GPU_SHADE_BOUNDARY,
    GPU_SHADE_GNX,
    GPU_SHADE_GNY,
    GPU_SHADE_GNZ,
    GPU_SHADE_TX,
    GPU_SHADE_TY,
    GPU_SHADE_TZ,
    GPU_SHADE_PLANES,
    gpu_rt_path_tile,
    gpu_rt_shadow_tile,
)


def load_gpu_rt_path[
    integrator: Integrator,
](
    path_ids: ImmPointer[UInt32, _],
    fields: ImmPointer[Float32, _],
    capacity: Int,
    idx: Int,
) -> DeviceWavePath:
    """Load only the path planes consumed by one compile-time integrator."""
    return load_device_wave_path[
        False,
        Integrator.is_path_tracing[integrator],
        integrator == .mis,
        Integrator.is_path_tracing[integrator],
        Integrator.uses_direct_lighting[integrator],
    ](path_ids, fields, capacity, idx)


def store_gpu_rt_path_values[
    Values: PathValues, //, integrator: Integrator
](
    path: Values,
    path_ids: MutPointer[UInt32, _],
    fields: MutPointer[Float32, _],
    capacity: Int,
    idx: Int,
):
    comptime assert Values.WIDTH == 1
    var tile = gpu_rt_path_tile(fields, capacity)
    var packed_id = path.ids()[0] & WAVE_PATH_ID_MASK
    comptime if Integrator.uses_direct_lighting[integrator]:
        if path.delta_events()[0]:
            packed_id |= WAVE_PATH_DELTA_BIT
    path_ids.unsafe_offset(idx)[] = packed_id
    tile[(WavePathFloatAbi.MEDIUM, idx)] = bitcast[.float32](path.media()[0])
    store_path_values[False, integrator == .mis](tile, path, idx)


def load_gpu_rt_shadow[
    LOAD_CONTRIBUTION: Bool,
](
    path_ids: ImmPointer[UInt32, _],
    fields: ImmPointer[Float32, _],
    capacity: Int,
    idx: Int,
) -> DeviceWaveShadow:
    """Load an RT shadow ray while reconstructing its invariant lower bound."""
    var shadow_tile = gpu_rt_shadow_tile(fields, capacity)
    var r = Float32(0.0)
    var g = Float32(0.0)
    var b = Float32(0.0)
    comptime if LOAD_CONTRIBUTION:
        r = shadow_tile[(WaveShadowFloatAbi.R, idx)]
        g = shadow_tile[(WaveShadowFloatAbi.G, idx)]
        b = shadow_tile[(WaveShadowFloatAbi.B, idx)]
    return DeviceWaveShadow(
        path_ids.unsafe_offset(idx)[],
        shadow_tile[(WaveShadowFloatAbi.OX, idx)],
        shadow_tile[(WaveShadowFloatAbi.OY, idx)],
        shadow_tile[(WaveShadowFloatAbi.OZ, idx)],
        RT_RAY_T_MIN,
        shadow_tile[(WaveShadowFloatAbi.DX, idx)],
        shadow_tile[(WaveShadowFloatAbi.DY, idx)],
        shadow_tile[(WaveShadowFloatAbi.DZ, idx)],
        shadow_tile[(WaveShadowFloatAbi.T_MAX, idx)],
        r,
        g,
        b,
    )


def store_gpu_rt_shadow[
    STORE_CONTRIBUTION: Bool,
](
    work: DeviceWaveShadow,
    path_ids: MutPointer[UInt32, _],
    fields: MutPointer[Float32, _],
    capacity: Int,
    idx: Int,
):
    """Store an RT shadow ray without writing its invariant lower bound."""
    var shadow_tile = gpu_rt_shadow_tile(fields, capacity)
    path_ids.unsafe_offset(idx)[] = work.path_id
    shadow_tile[(WaveShadowFloatAbi.OX, idx)] = work.ox
    shadow_tile[(WaveShadowFloatAbi.OY, idx)] = work.oy
    shadow_tile[(WaveShadowFloatAbi.OZ, idx)] = work.oz
    shadow_tile[(WaveShadowFloatAbi.DX, idx)] = work.dx
    shadow_tile[(WaveShadowFloatAbi.DY, idx)] = work.dy
    shadow_tile[(WaveShadowFloatAbi.DZ, idx)] = work.dz
    shadow_tile[(WaveShadowFloatAbi.T_MAX, idx)] = work.t_max
    comptime if STORE_CONTRIBUTION:
        shadow_tile[(WaveShadowFloatAbi.R, idx)] = work.r
        shadow_tile[(WaveShadowFloatAbi.G, idx)] = work.g
        shadow_tile[(WaveShadowFloatAbi.B, idx)] = work.b


struct _GpuWaveRayQueue[planes: Int]:
    var capacity: Int
    var path_ids: DeviceBuffer[.uint32]
    var fields: DeviceBuffer[.float32]

    def __init__(out self, mut ctx: DeviceContext, capacity: Int) raises:
        debug_assert["safe", _use_compiler_assume=True](capacity > 0)
        self.capacity = capacity
        var stride = ceildiv(capacity, 64) * 64
        var storage = ctx.enqueue_create_buffer[.float32](
            stride + capacity * Self.planes
        )
        self.path_ids = storage.create_sub_buffer[.uint32](0, capacity)
        self.fields = storage.create_sub_buffer[.float32](
            stride, capacity * Self.planes
        )


comptime GpuWavePathQueue = _GpuWaveRayQueue[WavePathFloatAbi.PLANES]
comptime GpuWaveShadowQueue = _GpuWaveRayQueue[WaveShadowFloatAbi.PLANES]


struct GpuWaveShadeQueue:
    var capacity: Int
    var path_refs: DeviceBuffer[.uint32]
    var surface_values: DeviceBuffer[.uint32]
    var fields: DeviceBuffer[.float32]

    def __init__(out self, mut ctx: DeviceContext, capacity: Int) raises:
        debug_assert["safe", _use_compiler_assume=True](capacity > 0)
        self.capacity = capacity
        var stride = ceildiv(capacity, 64) * 64
        var storage = ctx.enqueue_create_buffer[.float32](
            2 * stride + capacity * GPU_SHADE_PLANES
        )
        self.path_refs = storage.create_sub_buffer[.uint32](0, capacity)
        self.surface_values = storage.create_sub_buffer[.uint32](
            stride, capacity
        )
        self.fields = storage.create_sub_buffer[.float32](
            2 * stride, capacity * GPU_SHADE_PLANES
        )


struct GpuWavefrontArena:
    """Reusable bounded storage for one serially submitted GPU path chunk."""

    var capacity: Int
    var sample_base: UInt32
    var path_a: GpuWavePathQueue
    var path_b: GpuWavePathQueue
    var shade: GpuWaveShadeQueue
    var shadow: GpuWaveShadowQueue
    var counters: DeviceBuffer[.uint32]
    var sample_radiance: DeviceBuffer[.float32]
    var denoise_components: Optional[DeviceBuffer[.uint32]]

    def __init__(out self, mut ctx: DeviceContext, capacity: Int) raises:
        debug_assert["safe", _use_compiler_assume=True](capacity > 0)
        self.denoise_components = {}
        self.capacity = capacity
        self.sample_base = UInt32(0)
        self.path_a = GpuWavePathQueue(ctx, capacity)
        self.path_b = GpuWavePathQueue(ctx, capacity)
        self.shade = GpuWaveShadeQueue(ctx, capacity)
        self.shadow = GpuWaveShadowQueue(ctx, capacity)
        self.counters = ctx.enqueue_create_buffer[.uint32](WAVE_COUNTER.COUNT)
        self.sample_radiance = ctx.enqueue_create_buffer[.float32](
            capacity * WaveSampleFloatAbi.PLANES
        )

    def upload_active(
        mut self, ctx: DeviceContext, packed: PackedWavePathQueue
    ) raises:
        """Diagnostic adapter: upload a host-packed queue for ABI probes."""
        debug_assert["safe", _use_compiler_assume=True](
            packed.capacity == self.capacity,
            "host/device path capacities must match",
        )
        with self.path_a.path_ids.map_to_host() as ids:
            ids.as_span().copy_from(packed.path_ids)
        with self.path_a.fields.map_to_host() as fields:
            fields.as_span().copy_from(packed.fields)
        ctx.synchronize()

    def download_next(
        self, ctx: DeviceContext, count: Int
    ) raises -> PackedWavePathQueue:
        """Diagnostic adapter: download a queue after an ABI probe."""
        debug_assert["safe", _use_compiler_assume=True](
            count >= 0 and count <= self.capacity
        )
        ctx.synchronize()
        var packed = PackedWavePathQueue(self.capacity)
        packed.count = count
        with self.path_b.path_ids.map_to_host() as ids:
            Span(packed.path_ids).copy_from(ids.as_span())
        with self.path_b.fields.map_to_host() as fields:
            Span(packed.fields).copy_from(fields.as_span())
        return packed^


def _reset_wavefront_output_counters(
    counters: MutPointer[UInt32, _],
):
    counters.unsafe_offset(WAVE_COUNTER.NEXT)[] = UInt32(0)
    counters.unsafe_offset(WAVE_COUNTER.SHADE)[] = UInt32(0)
    counters.unsafe_offset(WAVE_COUNTER.SHADOW)[] = UInt32(0)


def _init_wavefront_contract_counters_kernel(
    counters: Pointer[UInt32, MutUnsafeUntrackedOrigin], active_count: UInt32
):
    counters.unsafe_offset(WAVE_COUNTER.ACTIVE)[] = active_count
    _reset_wavefront_output_counters(counters)
    counters.unsafe_offset(WAVE_COUNTER.STATUS)[] = WAVE_STATUS.OK


def _advance_wavefront_contract_counters_kernel(
    counters: Pointer[UInt32, MutUnsafeUntrackedOrigin],
):
    """Promote the compacted queue without a device-to-host synchronization."""
    counters.unsafe_offset(WAVE_COUNTER.ACTIVE)[] = counters.unsafe_offset(
        WAVE_COUNTER.NEXT
    )[]
    _reset_wavefront_output_counters(counters)


def _reserve_slot(counters: MutPointer[UInt32, _], counter_idx: Int) -> Int:
    return Int(
        Atomic.fetch_add[ordering=Ordering.relaxed](
            counters.unsafe_offset(counter_idx), UInt32(1)
        )
    )


def _mark_status(counters: MutPointer[UInt32, _], status: UInt32):
    Atomic.store[ordering=Ordering.relaxed](
        counters.unsafe_offset(WAVE_COUNTER.STATUS), status
    )


def wavefront_contract_probe_kernel(
    src_path_ids: Pointer[UInt32, ImmUnsafeUntrackedOrigin],
    src_path_fields: Pointer[Float32, ImmUnsafeUntrackedOrigin],
    dst_path_ids: Pointer[UInt32, MutUnsafeUntrackedOrigin],
    dst_path_fields: Pointer[Float32, MutUnsafeUntrackedOrigin],
    shade_path_refs: Pointer[UInt32, MutUnsafeUntrackedOrigin],
    shade_surfaces: Pointer[UInt32, MutUnsafeUntrackedOrigin],
    shade_fields: Pointer[Float32, MutUnsafeUntrackedOrigin],
    counters: Pointer[UInt32, MutUnsafeUntrackedOrigin],
    subsequences: Pointer[UInt64, MutUnsafeUntrackedOrigin],
    capacity_i32: Int32,
    active_count_i32: Int32,
    rng_stage: UInt32,
):
    """Diagnostic kernel covering atomic compaction and tagged shade ABI."""
    var idx = global_idx.x
    var active_count = Int(active_count_i32)
    if idx >= active_count:
        return
    var capacity = Int(capacity_i32)
    var path = load_device_wave_path(
        src_path_ids, src_path_fields, capacity, idx
    )

    # Queue order may change; path ID owns every stochastic stream.
    var next_slot = _reserve_slot(counters, WAVE_COUNTER.NEXT)
    if next_slot >= capacity:
        _mark_status(counters, WAVE_STATUS.PATH_OVERFLOW)
        return
    store_device_wave_path(
        path, dst_path_ids, dst_path_fields, capacity, next_slot
    )
    subsequences.unsafe_offset(next_slot)[] = wavefront_rng_subsequence(
        path.path_id, rng_stage
    )

    var kind = path.path_id % UInt32(3)
    var work = DeviceWaveShade(
        UInt32(idx),
        -path.dx,
        -path.dy,
        -path.dz,
        SurfaceId.pack_raw(
            MaterialKind(kind), SurfaceId.index_from_raw(path.path_id)
        ),
        path.t_min + Float32(idx),
        (path.path_id & UInt32(1)) == 0,
    )
    var shade_slot = _reserve_slot(counters, WAVE_COUNTER.SHADE)
    if shade_slot < capacity:
        store_device_wave_shade(
            work,
            shade_path_refs,
            shade_surfaces,
            shade_fields,
            capacity,
            shade_slot,
        )
    else:
        _mark_status(counters, WAVE_STATUS.SHADE_OVERFLOW)


def enqueue_wavefront_contract_probe(
    ctx: DeviceContext,
    mut arena: GpuWavefrontArena,
    subsequences: DeviceBuffer[.uint64],
    active_count: Int,
    rng_stage: UInt32,
) raises:
    """Enqueue the diagnostic wavefront ABI probe; not used by rendering."""
    debug_assert["safe", _use_compiler_assume=True](
        active_count >= 0 and active_count <= arena.capacity
    )
    debug_assert["safe", _use_compiler_assume=True](
        len(subsequences) >= arena.capacity
    )
    enqueue_rt_function[_init_wavefront_contract_counters_kernel](
        ctx,
        arena.counters,
        UInt32(active_count),
        grid_dim=1,
        block_dim=1,
    )
    if active_count == 0:
        return
    enqueue_rt_function[wavefront_contract_probe_kernel](
        ctx,
        arena.path_a.path_ids,
        arena.path_a.fields,
        arena.path_b.path_ids,
        arena.path_b.fields,
        arena.shade.path_refs,
        arena.shade.surface_values,
        arena.shade.fields,
        arena.counters,
        subsequences,
        Int32(arena.capacity),
        Int32(active_count),
        rng_stage,
        grid_dim=ceildiv(active_count, WAVEFRONT_CONTRACT_BLOCK_SIZE),
        block_dim=WAVEFRONT_CONTRACT_BLOCK_SIZE,
    )


def enqueue_wavefront_begin(
    ctx: DeviceContext, mut arena: GpuWavefrontArena, active_count: Int
) raises:
    """Reset device counters and publish the initial active path count."""
    debug_assert["safe", _use_compiler_assume=True](
        active_count >= 0 and active_count <= arena.capacity
    )
    enqueue_rt_function[_init_wavefront_contract_counters_kernel](
        ctx,
        arena.counters,
        UInt32(active_count),
        grid_dim=1,
        block_dim=1,
    )


def enqueue_wavefront_advance(
    ctx: DeviceContext, mut arena: GpuWavefrontArena
) raises:
    """Advance queue counters entirely on-device after all shade stages."""
    enqueue_rt_function[_advance_wavefront_contract_counters_kernel](
        ctx,
        arena.counters,
        grid_dim=1,
        block_dim=1,
    )
