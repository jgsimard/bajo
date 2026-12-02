"""Run the viewer Mojo tests in one process."""

from test.runner import TestRunner, module_selected

import test.viewer.test_core as test_core
import test.viewer.test_timing as test_timing
import test.viewer.test_denoising as test_denoising
import test.viewer.test_batching as test_batching
import test.viewer.test_native as test_native
import test.viewer.test_accumulation as test_accumulation


def main() raises:
    var tests = TestRunner()
    comptime if module_selected["test_accumulation"]():
        tests.run_functions[test_accumulation.TEST_FUNCTIONS](
            "test/viewer/test_accumulation.mojo"
        )
    comptime if module_selected["test_core"]():
        tests.run_functions[test_core.TEST_FUNCTIONS](
            "test/viewer/test_core.mojo"
        )
    comptime if module_selected["test_native"]():
        tests.run_functions[test_native.TEST_FUNCTIONS](
            "test/viewer/test_native.mojo"
        )
    comptime if module_selected["test_batching"]():
        tests.run_functions[test_batching.TEST_FUNCTIONS](
            "test/viewer/test_batching.mojo"
        )
    comptime if module_selected["test_denoising"]():
        tests.run_functions[test_denoising.TEST_FUNCTIONS](
            "test/viewer/test_denoising.mojo"
        )
    comptime if module_selected["test_timing"]():
        tests.run_functions[test_timing.TEST_FUNCTIONS](
            "test/viewer/test_timing.mojo"
        )
    tests^.finish()
