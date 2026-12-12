"""Compile-time CPU renderer scheduling modes."""


enum CpuSchedulerMode:
    """Select runtime-default or explicit worker partitioning."""

    case runtime_default
    case task_partitions
