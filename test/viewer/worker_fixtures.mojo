"""Bounded wait for headless native viewer render workers."""

from std.ffi import external_call, c_int
from bajo.viewer.worker import CpuRenderWorker as RenderWorker


def _wait(worker: RenderWorker) raises:
    for _ in range(10000):
        if worker.ready():
            return
        _ = external_call["usleep", c_int](UInt32(1000))
    raise Error("native render worker did not complete")
