"""Enum-like compile-time selector for CPU BVH topology builders."""


from bajo.core.utils import enum_label


enum CpuBvhBuildMethod:
    """Typed CPU builder selector; SAH is the packed-BLAS default."""

    case median
    case sah
    case lbvh
    case hploc

    def name(self) -> String:
        return enum_label(self)


struct CpuBvhBuildTraits[method: CpuBvhBuildMethod]:
    """Compile-time inputs required by one CPU topology builder."""

    comptime needs_root_bounds = (Self.method == .median or Self.method == .sah)
    comptime needs_centroid_bounds = Self.method != .median
