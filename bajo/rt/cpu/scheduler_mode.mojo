"""Compile-time CPU renderer scheduling modes."""


enum CpuSchedulerMode:
    """Select runtime-default or explicit worker partitioning."""

    case RUNTIME_DEFAULT
    case TASK_PARTITIONS
