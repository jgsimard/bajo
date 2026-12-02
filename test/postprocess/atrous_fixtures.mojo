"""Flat denoise guides and sample batches for host/device checks."""

from bajo.core.color import Color
from bajo.postprocess import DenoiseGuides, GuideLayout, DenoiseSampleBatch


def flat_guides(width: Int, height: Int) raises -> DenoiseGuides:
    var result = DenoiseGuides(width, height)
    for i in range(width * height):
        var at = i * GuideLayout.STRIDE
        result.surfaces[i] = 0
        result.fields[at] = Float32(i % width)
        result.fields[at + 1] = Float32(i // width)
        result.fields[at + GuideLayout.NORMAL + 2] = 1
        comptime for c in range(3):
            result.fields[at + GuideLayout.ALBEDO + c] = 0.5
        result.fields[at + GuideLayout.FOOTPRINT] = 1
        result.fields[at + GuideLayout.DEPTH] = 1
        result.fields[at + GuideLayout.DIFFUSE] = 1
    return result^


def sample_fixture(width: Int, height: Int, spp: Int) -> DenoiseSampleBatch:
    var batch = DenoiseSampleBatch(width * height, spp)
    for i in range(len(batch.colors)):
        batch.colors[i] = Color(1)
        batch.components[i] = 1
    return batch^
