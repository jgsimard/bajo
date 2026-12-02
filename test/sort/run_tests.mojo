"""Run the sort Mojo tests in one process."""

from test.runner import TestRunner, module_selected

import test.sort.cpu.test_validation as cpu_test_validation
import test.sort.gpu.test_bitonic_sort as gpu_test_bitonic_sort
import test.sort.gpu.test_decoupled_fallback as gpu_test_decoupled_fallback
import test.sort.gpu.test_onesweep as gpu_test_onesweep
import test.sort.gpu.test_radix_sort as gpu_test_radix_sort
import test.sort.gpu.test_sort_contracts as gpu_test_sort_contracts


def main() raises:
    var tests = TestRunner()
    comptime if module_selected["cpu_test_validation"]():
        tests.run_functions[cpu_test_validation.TEST_FUNCTIONS](
            "test/sort/cpu/test_validation.mojo"
        )
    comptime if module_selected["gpu_test_bitonic_sort"]():
        tests.run_functions[gpu_test_bitonic_sort.TEST_FUNCTIONS](
            "test/sort/gpu/test_bitonic_sort.mojo"
        )
    comptime if module_selected["gpu_test_decoupled_fallback"]():
        tests.run_functions[gpu_test_decoupled_fallback.TEST_FUNCTIONS](
            "test/sort/gpu/test_decoupled_fallback.mojo"
        )
    comptime if module_selected["gpu_test_onesweep"]():
        tests.run_functions[gpu_test_onesweep.TEST_FUNCTIONS](
            "test/sort/gpu/test_onesweep.mojo"
        )
    comptime if module_selected["gpu_test_radix_sort"]():
        tests.run_functions[gpu_test_radix_sort.TEST_FUNCTIONS](
            "test/sort/gpu/test_radix_sort.mojo"
        )
    comptime if module_selected["gpu_test_sort_contracts"]():
        tests.run_functions[gpu_test_sort_contracts.TEST_FUNCTIONS](
            "test/sort/gpu/test_sort_contracts.mojo"
        )
    tests^.finish()
