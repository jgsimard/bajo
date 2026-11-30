"""Reference-based diffuse SVGF spatial reconstruction and firefly removal."""

from layout import TileTensor, Coord, Idx, row_major
from max.algorithm import parallelize
from std.math import iota, ceildiv
from std.sys import simd_width_of
from std.sys.info import size_of
from std.sys.intrinsics import masked_store
from bajo.core.vec import Vec3
from bajo.core.color import Color
from .types import AtrousSettings, DenoiseGuides, GuideLayout
from .common import _reconstruct_pixel, _filter_pixel, _albedo, _color
from .statistics import DenoiseStatistics


def _rgb_rg_mask[length: Int, part: Int]() -> Array[SIMDLength, length]:
    var mask = Array[SIMDLength, length](fill=0)
    comptime for lane in range(length):
        comptime offset = part * length + lane
        mask[lane] = SIMDLength(
            offset // 3 + (offset % 3) * length if offset % 3 < 2 else 0
        )
    return mask^


def _rgb_blue_mask[length: Int, part: Int]() -> Array[SIMDLength, length]:
    var mask = Array[SIMDLength, length](fill=0)
    comptime for lane in range(length):
        comptime offset = part * length + lane
        mask[lane] = SIMDLength(
            length + offset // 3 if offset % 3 == 2 else lane
        )
    return mask^


def _store_color_packet[
    length: SIMDLength
](
    target: MutPointer[Color, _],
    first: Int,
    color: Vec3[.float32, .WORLD, length],
    valid_count: Int,
):
    """Interleave RGB into contiguous stores, masking the final pixel packet."""
    comptime assert size_of[Color]() == 3 * size_of[Float32]()
    comptime if length == 1:
        if valid_count > 0:
            target[unsafe_offset=first] = Color(
                color.x[0], color.y[0], color.z[0]
            )
    else:
        var words = target.unsafe_offset(first).unsafe_bitcast[Float32]()
        comptime for part in range(3):
            var packed = color.x.shuffle[_rgb_rg_mask[Int(length), part]()](
                color.y
            ).shuffle[_rgb_blue_mask[Int(length), part]()](color.z)
            if valid_count == Int(length):
                words.unsafe_offset(part * Int(length)).unsafe_store(packed)
            elif part * Int(length) < 3 * valid_count:
                masked_store(
                    packed,
                    words.unsafe_offset(part * Int(length)),
                    (iota[.int, length]() + part * Int(length)).lt(
                        3 * valid_count
                    ),
                )


struct DenoiseFrame:
    var samples: Int
    var diffuse: List[Color]
    var glossy: List[Color]
    var passthrough: List[Color]
    var variance: List[Float32]

    def __init__(out self, count: Int, samples: Int):
        self.samples = samples
        self.diffuse = List[Color](length=count, fill=Color(0))
        self.glossy = List[Color](length=count, fill=Color(0))
        self.passthrough = List[Color](length=count, fill=Color(0))
        self.variance = List[Float32](length=count, fill=0)


def reconstruct_frame[
    packet_width: SIMDLength = simd_width_of[Float64]()
](
    stats: DenoiseStatistics, guides: DenoiseGuides, firefly: Bool = True
) raises -> DenoiseFrame:
    guides.validate(stats.width, stats.height)
    if stats.samples <= 0:
        raise Error("denoising requires complete camera-sample statistics")
    var count = stats.width * stats.height
    var frame = DenoiseFrame(count, stats.samples)
    var bins = stats.bins.unsafe_ptr()
    var meta = stats.meta.unsafe_ptr()
    var fields = TileTensor(
        guides.fields,
        layout=row_major(Coord(count, Idx[GuideLayout.STRIDE])),
    )
    var diffuse = frame.diffuse.unsafe_ptr()
    var glossy = frame.glossy.unsafe_ptr()
    var passthrough = frame.passthrough.unsafe_ptr()
    var variance = frame.variance.unsafe_ptr()

    def reconstruct(block: Int) {imm}:
        var indices = iota[.int, packet_width]() + block * Int(packet_width)
        var valid = indices.lt(count)
        var i = valid.select(indices, block * Int(packet_width))
        var albedo = _albedo(fields, i)
        var d, g, p, v = _reconstruct_pixel(
            bins,
            meta,
            i,
            stats.width,
            stats.height,
            stats.n_bins,
            stats.samples,
            albedo,
            firefly,
        )
        var first = block * Int(packet_width)
        var valid_count = min(Int(packet_width), count - first)
        _store_color_packet(diffuse, first, d, valid_count)
        _store_color_packet(glossy, first, g, valid_count)
        _store_color_packet(passthrough, first, p, valid_count)
        masked_store(v, variance.unsafe_offset(first), valid)

    parallelize(reconstruct, ceildiv(count, Int(packet_width)))
    return frame^


struct AtrousWorkspace(Defaultable):
    var ping: List[Color]
    var pong: List[Color]
    var variance: List[Float32]
    var variance_pong: List[Float32]


def atrous_denoise[
    packet_width: SIMDLength = simd_width_of[Float32]()
](
    frame: DenoiseFrame,
    guides: DenoiseGuides,
    mut workspace: AtrousWorkspace,
    settings: AtrousSettings = {},
) raises:
    """Filter diffuse only; glossy and passthrough never read neighbor colors.
    """
    settings.validate()
    guides.validate(guides.width, guides.height)
    var count = guides.width * guides.height
    if (
        frame.samples <= 0
        or len(frame.diffuse) != count
        or len(frame.glossy) != count
        or len(frame.passthrough) != count
        or len(frame.variance) != count
    ):
        raise Error(
            "denoising requires matching component images and sample variance"
        )
    workspace.ping.resize(unsafe_uninit_length=count)
    workspace.pong.resize(unsafe_uninit_length=count)
    workspace.variance.resize(unsafe_uninit_length=count)
    workspace.variance_pong.resize(unsafe_uninit_length=count)
    var fields = TileTensor(
        guides.fields,
        layout=row_major(Coord(count, Idx[GuideLayout.STRIDE])),
    )
    var surfaces = guides.surfaces.unsafe_ptr()
    var output = workspace.ping.unsafe_ptr()
    var var_out = workspace.variance.unsafe_ptr()

    var diffuse = TileTensor(
        ptr=frame.diffuse.unsafe_ptr().unsafe_bitcast[Float32](),
        layout=row_major(Coord(count, Idx[3])),
    )
    var glossy = TileTensor(
        ptr=frame.glossy.unsafe_ptr().unsafe_bitcast[Float32](),
        layout=row_major(Coord(count, Idx[3])),
    )
    var passthrough = TileTensor(
        ptr=frame.passthrough.unsafe_ptr().unsafe_bitcast[Float32](),
        layout=row_major(Coord(count, Idx[3])),
    )
    var sample_variance = frame.variance.unsafe_ptr()
    var packets = ceildiv(count, Int(packet_width))

    def initialize(block: Int) {imm}:
        var indices = iota[.int, packet_width]() + block * Int(packet_width)
        var valid = indices.lt(count)
        var i = valid.select(indices, block * Int(packet_width))
        var color = _color(diffuse, i) / _albedo(fields, i)
        var v = sample_variance.unsafe_gather(i)
        var first = block * Int(packet_width)
        _store_color_packet(
            output, first, color, min(Int(packet_width), count - first)
        )
        masked_store(v, var_out.unsafe_offset(first), valid)

    parallelize(initialize, packets)
    for iteration in range(-1 if frame.samples < 4 else 0, settings.passes):
        if settings.passes == 0:
            break
        var source = TileTensor(
            ptr=workspace.ping.unsafe_ptr().unsafe_bitcast[Float32](),
            layout=row_major(Coord(count, Idx[3])),
        )
        var variance = workspace.variance.unsafe_ptr()
        var target = workspace.pong.unsafe_ptr()
        var next_variance = workspace.variance_pong.unsafe_ptr()

        def filter_pixel(block: Int) {imm}:
            var indices = iota[.int, packet_width]() + block * Int(packet_width)
            var valid = indices.lt(count)
            var i = valid.select(indices, block * Int(packet_width))
            var color, v = _filter_pixel(
                source,
                variance,
                fields,
                surfaces,
                guides.width,
                guides.height,
                i,
                iteration,
                frame.samples,
                settings.phi_color,
                settings.phi_normal,
            )
            var first = block * Int(packet_width)
            _store_color_packet(
                target, first, color, min(Int(packet_width), count - first)
            )
            masked_store(v, next_variance.unsafe_offset(first), valid)

        parallelize(filter_pixel, packets)
        swap(workspace.ping, workspace.pong)
        swap(workspace.variance, workspace.variance_pong)
    var final_pixels = workspace.ping.unsafe_ptr()

    var final_words = TileTensor(
        ptr=final_pixels.unsafe_bitcast[Float32](),
        layout=row_major(Coord(count, Idx[3])),
    )

    # Discarded tail lanes read within their own packet, because composition
    # updates the final buffer in place while other packets run in parallel.
    def compose(block: Int) {imm}:
        var indices = iota[.int, packet_width]() + block * Int(packet_width)
        var valid = indices.lt(count)
        var i = valid.select(indices, block * Int(packet_width))
        var d = _color(diffuse, i)
        if settings.passes != 0:
            d = _color(final_words, i) * _albedo(fields, i)
        var color = d + _color(glossy, i) + _color(passthrough, i)
        var first = block * Int(packet_width)
        _store_color_packet(
            final_pixels, first, color, min(Int(packet_width), count - first)
        )

    parallelize(compose, packets)


def denoise(
    stats: DenoiseStatistics,
    guides: DenoiseGuides,
    mut workspace: AtrousWorkspace,
    settings: AtrousSettings = {},
) raises:
    """Reconstruct firefly-weighted components and filter diffuse illumination.
    """
    settings.validate()
    var frame = reconstruct_frame(stats, guides, settings.firefly)
    atrous_denoise(frame, guides, workspace, settings)
