"""Packed environment descriptors, weights and affine frames."""


struct GpuEnvironmentLayout:
    comptime metadata_stride = 5
    comptime kind = 0
    comptime texture = 1
    comptime spectrum = 2
    comptime alias_first = 3
    comptime alias_count = 4
    comptime fields_stride = 28
    comptime scale = 0
    comptime weight = 3
    comptime world_to_light = 4
    comptime light_to_world = 16
