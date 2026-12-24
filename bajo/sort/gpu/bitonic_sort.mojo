from std.bit import count_trailing_zeros
from max.gpu import (
    thread_idx,
    block_idx,
    global_idx,
    WARP_SIZE,
)
from max.gpu import barrier
from max.gpu.host import DeviceContext, DeviceBuffer
from max.gpu.memory import AddressSpace
from max.gpu.primitives import warp
from std.math import iota, ceildiv
from std.memory import stack_allocation
from .validation import validate_bitonic_size, require_sort_capacity


def _xor_lane_mask[width: Int, offset: Int]() -> Array[SIMDLength, width]:
    return Array[SIMDLength, width](
        fill_with=lambda (lane: Int) -> SIMDLength: SIMDLength(lane ^ offset)
    )


def bitonic_sort_shared[
    keys_dtype: DType,
    vals_dtype: DType,
    *,
    THREADS_PER_BLOCK: Int,
    ITEMS_PER_THREAD: Int,
    IS_MERGE_BLOCK: Bool,
](
    keys: Pointer[Scalar[keys_dtype], MutUnsafeUntrackedOrigin],
    values: Pointer[Scalar[vals_dtype], MutUnsafeUntrackedOrigin],
    k_merge: Int32,  # Target bitonic sequence length
    size: Int32,
):
    """
    Sorts a tile of data of size `PART_SIZE` within a block. It has three stages: 1) SIMD, 2) Warp 3) block
    Then a frouth stage if necessary to sort between blocks.
    """
    comptime PART_SIZE = THREADS_PER_BLOCK * ITEMS_PER_THREAD
    comptime MAX_WARP_K = ITEMS_PER_THREAD * WARP_SIZE
    comptime NUM_STAGES = count_trailing_zeros(PART_SIZE)
    var k_merge_int = Int(k_merge)
    var size_int = Int(size)

    var bid = block_idx.x
    var tid = thread_idx.x
    var block_start = bid * PART_SIZE

    var shared_keys = stack_allocation[
        PART_SIZE, Scalar[keys_dtype], address_space=.shared
    ]()
    var shared_vals = stack_allocation[
        PART_SIZE, Scalar[vals_dtype], address_space=.shared
    ]()

    var g_base = bid * PART_SIZE + (tid * ITEMS_PER_THREAD)
    var r_keys: SIMD[keys_dtype, ITEMS_PER_THREAD]
    var r_vals: SIMD[vals_dtype, ITEMS_PER_THREAD]

    if g_base < size_int:
        r_keys = keys.unsafe_load[width=ITEMS_PER_THREAD](g_base)
        r_vals = values.unsafe_load[width=ITEMS_PER_THREAD](g_base)
    else:
        r_keys = Scalar[keys_dtype].max
        r_vals = 0

    def _step(j: Int, k: Int) {imm}:
        comptime for i in range(ITEMS_PER_THREAD / 2):
            var pair_id = tid + i * THREADS_PER_BLOCK

            var idx_a = ((pair_id & -j) << 1) | (pair_id & (j - 1))
            var idx_b = idx_a ^ j

            var global_idx_a = block_start + idx_a
            var sort_dir = (global_idx_a & k) == 0

            var key_a = shared_keys.unsafe_offset(idx_a)[]
            var key_b = shared_keys.unsafe_offset(idx_b)[]
            var val_a = shared_vals.unsafe_offset(idx_a)[]
            var val_b = shared_vals.unsafe_offset(idx_b)[]

            var should_swap = (key_a > key_b) if sort_dir else (key_a < key_b)

            shared_keys.unsafe_offset(idx_a)[] = key_b if should_swap else key_a
            shared_keys.unsafe_offset(idx_b)[] = key_a if should_swap else key_b
            shared_vals.unsafe_offset(idx_a)[] = val_b if should_swap else val_a
            shared_vals.unsafe_offset(idx_b)[] = val_a if should_swap else val_b

        barrier()

    comptime if not IS_MERGE_BLOCK:
        # Stage 1 & 2: SIMD -> WARP
        comptime for stage in range(1, NUM_STAGES + 1):
            comptime k = 1 << stage
            if k <= MAX_WARP_K:
                comptime for step_idx in range(stage):
                    comptime j = 1 << (stage - 1 - step_idx)
                    comptime if j < ITEMS_PER_THREAD:
                        # Stage 1: SIMD sort
                        comptime i_vec = iota[.uint32, ITEMS_PER_THREAD]()
                        comptime is_lower_vec = (i_vec & UInt32(j)).eq(0)

                        comptime permutation = _xor_lane_mask[
                            ITEMS_PER_THREAD, j
                        ]()
                        var other_keys = r_keys.shuffle[permutation]()
                        var other_vals = r_vals.shuffle[permutation]()

                        var logical_i_vec = (
                            UInt32(tid * ITEMS_PER_THREAD) + i_vec
                        )

                        var sort_dir_vec = (logical_i_vec & UInt32(k)).eq(0)

                        var greater_mask = r_keys.gt(other_keys)
                        var less_mask = r_keys.lt(other_keys)

                        var should_swap = (sort_dir_vec & greater_mask) | (
                            ~sort_dir_vec & less_mask
                        )
                        var take_other = is_lower_vec.eq(should_swap)

                        r_keys = take_other.select(other_keys, r_keys)
                        r_vals = take_other.select(other_vals, r_vals)
                    else:
                        # Stage 2: Warp sort
                        comptime thread_j = j / ITEMS_PER_THREAD

                        var other_keys = SIMD[keys_dtype, ITEMS_PER_THREAD]()
                        var other_vals = SIMD[vals_dtype, ITEMS_PER_THREAD]()

                        comptime for i in range(ITEMS_PER_THREAD):
                            other_keys[i] = warp.shuffle_xor(
                                r_keys[i], UInt32(thread_j)
                            )
                            other_vals[i] = warp.shuffle_xor(
                                r_vals[i], UInt32(thread_j)
                            )

                        var thread_g_base = UInt32(
                            block_start + tid * ITEMS_PER_THREAD
                        )
                        comptime i_vec = iota[.uint32, ITEMS_PER_THREAD]()
                        var sort_dir_vec = (
                            (thread_g_base + i_vec) & UInt32(k)
                        ).eq(0)

                        var greater_mask = r_keys.gt(other_keys)
                        var less_mask = r_keys.lt(other_keys)
                        var should_swap = (sort_dir_vec & greater_mask) | (
                            ~sort_dir_vec & less_mask
                        )

                        var is_lower = SIMD[.bool, ITEMS_PER_THREAD](
                            fill=(tid & thread_j) == 0
                        )
                        var take_other = should_swap.eq(is_lower)

                        r_keys = take_other.select(other_keys, r_keys)
                        r_vals = take_other.select(other_vals, r_vals)

        # Stage 3: Block sort
        comptime if PART_SIZE > MAX_WARP_K:
            var _keys = shared_keys.unsafe_offset(tid * ITEMS_PER_THREAD)
            var _vals = shared_vals.unsafe_offset(tid * ITEMS_PER_THREAD)
            _keys.unsafe_store(r_keys)
            _vals.unsafe_store(r_vals)
            barrier()

            comptime start_stage = count_trailing_zeros(MAX_WARP_K) + 1
            comptime for stage in range(start_stage, NUM_STAGES + 1):
                comptime k = 1 << stage
                comptime for step_idx in range(stage):
                    comptime j = 1 << (stage - 1 - step_idx)
                    _step(j, k)

            r_keys = _keys.unsafe_load[width=ITEMS_PER_THREAD]()
            r_vals = _vals.unsafe_load[width=ITEMS_PER_THREAD]()

    else:
        # Stage 4: Cross-block merge
        var _keys = shared_keys.unsafe_offset(tid * ITEMS_PER_THREAD)
        var _vals = shared_vals.unsafe_offset(tid * ITEMS_PER_THREAD)
        _keys.unsafe_store(r_keys)
        _vals.unsafe_store(r_vals)
        barrier()

        var limit = min(PART_SIZE, size_int)
        var j = limit / 2
        while j > 0:
            _step(j, k_merge_int)
            j /= 2

        r_keys = _keys.unsafe_load[width=ITEMS_PER_THREAD]()
        r_vals = _vals.unsafe_load[width=ITEMS_PER_THREAD]()

    # write back to global memory
    if g_base < size_int:
        keys.unsafe_store[width=ITEMS_PER_THREAD](g_base, r_keys)
        values.unsafe_store[width=ITEMS_PER_THREAD](g_base, r_vals)


def bitonic_sort_step[
    keys_dtype: DType, vals_dtype: DType
](
    keys: Pointer[Scalar[keys_dtype], MutUnsafeUntrackedOrigin],
    values: Pointer[Scalar[vals_dtype], MutUnsafeUntrackedOrigin],
    j: Int32,
    k: Int32,
    size: Int32,
):
    var j_int = Int(j)
    var k_int = Int(k)
    var size_int = Int(size)
    var pair_id = global_idx.x
    var total_pairs = size_int / 2

    if pair_id >= total_pairs:
        return

    var idx_a = ((pair_id & -j_int) << 1) | (pair_id & (j_int - 1))
    var idx_b = idx_a ^ j_int

    var sort_dir = (idx_a & k_int) == 0

    var key_a = keys.unsafe_offset(idx_a)[]
    var key_b = keys.unsafe_offset(idx_b)[]
    var val_a = values.unsafe_offset(idx_a)[]
    var val_b = values.unsafe_offset(idx_b)[]

    var should_swap = (key_a > key_b) if sort_dir else (key_a < key_b)

    keys.unsafe_offset(idx_a)[] = key_b if should_swap else key_a
    keys.unsafe_offset(idx_b)[] = key_a if should_swap else key_b
    values.unsafe_offset(idx_a)[] = val_b if should_swap else val_a
    values.unsafe_offset(idx_b)[] = val_a if should_swap else val_b


def bitonic_sort_pairs[
    keys_dtype: DType,
    vals_dtype: DType,
    //,
    THREADS_PER_BLOCK: Int = 256,
    ITEMS_PER_THREAD: Int = 4,
](
    ctx: DeviceContext,
    mut keys: DeviceBuffer[keys_dtype],
    mut values: DeviceBuffer[vals_dtype],
    size: Int,
) raises:
    """
    Bitonic Sort.
    """
    validate_bitonic_size(size)
    require_sort_capacity(size, len(keys), "key input")
    require_sort_capacity(size, len(values), "value input")
    if size <= 1:
        return

    comptime assert (
        THREADS_PER_BLOCK > 0 and THREADS_PER_BLOCK.is_power_of_two()
    )
    comptime assert ITEMS_PER_THREAD > 0 and ITEMS_PER_THREAD.is_power_of_two()
    comptime PART_SIZE = THREADS_PER_BLOCK * ITEMS_PER_THREAD
    var blocks = ceildiv(size, PART_SIZE)

    # Phase 1: sort chunks of size PART_SIZE
    comptime shared_block_kernel = bitonic_sort_shared[
        keys_dtype,
        vals_dtype,
        THREADS_PER_BLOCK=THREADS_PER_BLOCK,
        ITEMS_PER_THREAD=ITEMS_PER_THREAD,
        IS_MERGE_BLOCK=False,
    ]
    ctx.enqueue_function[shared_block_kernel](
        keys.unsafe_ptr(),
        values.unsafe_ptr(),
        Int32(0),
        Int32(size),
        grid_dim=blocks,
        block_dim=THREADS_PER_BLOCK,
    )

    # Phase 2: merge across blocks
    var k = PART_SIZE * 2
    while k <= size:
        var j = k / 2
        while j > 0:
            if j >= PART_SIZE:
                var total_pairs = size / 2
                var global_blocks = (
                    total_pairs + THREADS_PER_BLOCK - 1
                ) / THREADS_PER_BLOCK

                comptime global_step_kernel = bitonic_sort_step[
                    keys_dtype, vals_dtype
                ]
                ctx.enqueue_function[global_step_kernel](
                    keys.unsafe_ptr(),
                    values.unsafe_ptr(),
                    Int32(j),
                    Int32(k),
                    Int32(size),
                    grid_dim=global_blocks,
                    block_dim=THREADS_PER_BLOCK,
                )
                j /= 2
            else:
                comptime shared_merge_kernel = bitonic_sort_shared[
                    keys_dtype,
                    vals_dtype,
                    THREADS_PER_BLOCK=THREADS_PER_BLOCK,
                    ITEMS_PER_THREAD=ITEMS_PER_THREAD,
                    IS_MERGE_BLOCK=True,
                ]
                ctx.enqueue_function[shared_merge_kernel](
                    keys.unsafe_ptr(),
                    values.unsafe_ptr(),
                    Int32(k),
                    Int32(size),
                    grid_dim=blocks,
                    block_dim=THREADS_PER_BLOCK,
                )
                break
        k *= 2


def naive_bitonic_sort_pairs[
    keys_dtype: DType, vals_dtype: DType, //, THREADS_PER_BLOCK: Int = 256
](
    ctx: DeviceContext,
    mut keys: DeviceBuffer[keys_dtype],
    mut values: DeviceBuffer[vals_dtype],
    size: Int,
) raises:
    """Enqueue an in-place pair sort without synchronizing the context."""
    validate_bitonic_size(size)
    require_sort_capacity(size, len(keys), "key input")
    require_sort_capacity(size, len(values), "value input")
    if size <= 1:
        return

    comptime assert THREADS_PER_BLOCK > 0

    # 1 thread maps to 1 pair
    var total_pairs = size / 2
    var blocks = ceildiv(total_pairs, THREADS_PER_BLOCK)

    var k = 2
    while k <= size:
        var j = k / 2
        while j > 0:
            ctx.enqueue_function[bitonic_sort_step[keys_dtype, vals_dtype]](
                keys.unsafe_ptr(),
                values.unsafe_ptr(),
                Int32(j),
                Int32(k),
                Int32(size),
                grid_dim=blocks,
                block_dim=THREADS_PER_BLOCK,
            )
            j /= 2
        k *= 2
