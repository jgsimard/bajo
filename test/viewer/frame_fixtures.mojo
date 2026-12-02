"""Deterministic completed frames with signed-zero and subnormal pixels."""

from std.memory import bitcast
from bajo.core.color import Color
from bajo.rt.render_types import RenderResult, RenderSettings, RenderTimings
from bajo.viewer.worker import CompletedFrame


def _frame(
    count: Int, samples: Int, generation: UInt64, phase: Int
) -> CompletedFrame:
    var pixels = List[Color](capacity=count)
    for index in range(count):
        pixels.append(
            Color(
                Float32((index + 17 * phase) % 251 - 13) / 97.0,
                Float32((index + 11 * phase) % 97) / 97.0,
                Float32((index + 7 * phase) % 43) / 41.0,
            )
        )
    if count:
        pixels[0] = Color(
            bitcast[.float32](UInt32(0x80000000)),
            bitcast[.float32](UInt32(1)),
            bitcast[.float32](UInt32(0x80000001)),
        )
    var settings = RenderSettings(max(1, count), 1, samples, UInt64(2026))
    return CompletedFrame(
        RenderResult(
            pixels^, RenderTimings(0, 0, 0, count, count * samples, 0)
        ),
        generation,
        settings,
    )
