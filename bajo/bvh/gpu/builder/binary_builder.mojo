from max.gpu.host import DeviceContext

from bajo.bvh.gpu.builder.binary_layout import (
    GpuBinaryBoundsBvh,
    GpuBinaryBuildWorkspace,
)
from bajo.bvh.gpu.builder.hploc_binary import build_binary_bvh_with_hploc
from bajo.bvh.gpu.builder.lbvh import build_binary_bvh_with_lbvh
from bajo.bvh.gpu.utils import GpuBuildTimings


enum GpuBvhBuildMethod:
    """Compile-time GPU binary builder selector; LBVH remains the default."""

    case lbvh
    case hploc


def build_binary_bvh[
    method: GpuBvhBuildMethod = .lbvh,
](
    mut ctx: DeviceContext,
    mut binary: GpuBinaryBoundsBvh,
    mut workspace: GpuBinaryBuildWorkspace,
    measure_stages: Bool = False,
) raises -> GpuBuildTimings:
    """Select the binary topology builder at compile time; LBVH is default."""

    comptime match method:
        case .lbvh:
            return build_binary_bvh_with_lbvh(
                ctx, binary, workspace, measure_stages
            )
        case .hploc:
            return build_binary_bvh_with_hploc(
                ctx, binary, workspace, measure_stages
            )
