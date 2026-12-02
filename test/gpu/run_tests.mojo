"""Run the gpu Mojo tests in one process."""

from test.runner import TestRunner, module_selected

import test.gpu.test_buffers as test_buffers


def main() raises:
    var tests = TestRunner()
    comptime if module_selected["test_buffers"]():
        tests.run_functions[test_buffers.TEST_FUNCTIONS](
            "test/gpu/test_buffers.mojo"
        )
    tests^.finish()
