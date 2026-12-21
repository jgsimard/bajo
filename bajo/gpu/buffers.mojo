"""Device buffer uploads, retained-buffer copies, and device ABI views."""

from max.gpu.host import DeviceBuffer, DeviceContext, HostBuffer
from std.sys import align_of, size_of


@inline(.always)
def _packed_point3_span[
    T: TrivialRegisterPassable
](points: ImmSpan[T, _]) -> ImmSpan[Float32, points.origin]:
    """Borrow scalar XYZ words from tightly packed points, preserving bits."""
    comptime assert size_of[T]() == 3 * size_of[Float32]()
    comptime assert align_of[T]() >= align_of[Float32]()
    return ImmSpan(
        unsafe_ptr=points.unsafe_ptr().unsafe_bitcast[Float32](),
        length=len(points) * 3,
    )


def _copy_staging_slice[
    dtype: DType
](staging: MutSpan[UInt32, _], offset: Int, values: ImmSpan[Scalar[dtype], _]):
    """Copy four-byte scalars into a checked slice of host staging storage."""
    comptime assert size_of[Scalar[dtype]]() == size_of[UInt32]()
    comptime assert align_of[Scalar[dtype]]() <= align_of[UInt32]()
    var destination = staging[offset : offset + len(values)]
    # Word storage satisfies this scalar's size and alignment. Reinterpret
    # only after slicing the host view, preserving all payload bits.
    var typed_destination = MutSpan(
        unsafe_ptr=destination.unsafe_ptr().unsafe_bitcast[Scalar[dtype]](),
        length=len(destination),
    )
    typed_destination.copy_from(values)


def _device_span[
    mut: Bool,
    dtype: DType,
](
    buffer: DeviceBuffer[dtype],
) -> Span[
    mut=mut, Scalar[dtype], origin_of(buffer).unsafe_mut_cast[mut]()
]:
    """Borrow device storage while retaining the buffer owner's lifetime.

    CPU-context storage can be accessed on the host. For GPU storage, pass the
    span to a kernel and synchronize before releasing queued work's storage.
    Mutability authorizes writes without changing the buffer owner's lifetime.
    """
    return Span(
        unsafe_ptr=buffer.unsafe_ptr().unsafe_mut_cast[mut](),
        length=len(buffer),
    )


def upload_list[
    dtype: DType
](
    ctx: DeviceContext[_],
    a: ImmSpan[Scalar[dtype], _],
) raises -> DeviceBuffer[
    dtype
]:
    comptime if ctx.target.is_cpu():
        var result = ctx.create_buffer_sync[dtype](len(a))
        _device_span[mut=True](result).copy_from(a)
        return result^
    else:
        var h_a = ctx.enqueue_create_host_buffer[dtype](len(a))
        var d_a = ctx.enqueue_create_buffer[dtype](len(a))
        h_a.enqueue_copy_from(a)
        h_a.enqueue_copy_to(d_a)
        return d_a^


def copy_to_device[
    dtype: DType
](buffer: DeviceBuffer[dtype], values: ImmSpan[Scalar[dtype], _]) raises:
    """Copy into retained storage; the caller controls context synchronization.
    """
    if len(values) != len(buffer):
        raise Error("Device buffer copy requires matching lengths")
    with buffer.map_to_host() as data:
        data.as_span().copy_from(values)


def _download_u32(
    ctx: DeviceContext, buffer: DeviceBuffer[.uint32]
) raises -> HostBuffer[.uint32]:
    """Read a control table once; no reverse upload or host mapping is needed.
    """
    var host = ctx.enqueue_create_host_buffer[.uint32](len(buffer))
    host.enqueue_copy_from(buffer)
    ctx.synchronize()
    return host^


def _immut[
    dtype: DType
](buffer: DeviceBuffer[dtype]) -> Pointer[
    Scalar[dtype], ImmUnsafeUntrackedOrigin
]:
    return buffer.unsafe_ptr().unsafe_origin_cast[ImmUnsafeUntrackedOrigin]()


def _mut[
    dtype: DType
](buffer: DeviceBuffer[dtype]) -> Pointer[
    Scalar[dtype], MutUnsafeUntrackedOrigin
]:
    return (
        buffer.unsafe_ptr()
        .unsafe_mut_cast[True]()
        .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
    )
