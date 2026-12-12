"""Compile-time modes for CPU triangle packet traversal."""


from bajo.core.utils import enum_label


enum CpuTraversalMode:
    """Select the packet-dispatch mode, independent of packet sizes."""

    case fixed_packet
    case auto_coherent
    case adaptive

    def name(self) -> String:
        return enum_label(self)
