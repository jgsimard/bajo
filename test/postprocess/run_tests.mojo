"""Run CPU and device postprocess regression suites."""
from test.runner import TestRunner, module_selected
import test.postprocess.cpu.test_atrous as cpu_test_atrous
import test.postprocess.cpu.test_guides as cpu_test_guides
import test.postprocess.gpu.test_atrous as gpu_test_atrous
import test.postprocess.gpu.test_guides as gpu_test_guides


def main() raises:
    var tests = TestRunner()
    comptime if module_selected["cpu_test_atrous"]():
        tests.run_functions[cpu_test_atrous.TEST_FUNCTIONS](
            "test/postprocess/cpu/test_atrous.mojo"
        )
    comptime if module_selected["gpu_test_atrous"]():
        tests.run_functions[gpu_test_atrous.TEST_FUNCTIONS](
            "test/postprocess/gpu/test_atrous.mojo"
        )
    comptime if module_selected["gpu_test_guides"]():
        tests.run_functions[gpu_test_guides.TEST_FUNCTIONS](
            "test/postprocess/gpu/test_guides.mojo"
        )
    comptime if module_selected["cpu_test_guides"]():
        tests.run_functions[cpu_test_guides.TEST_FUNCTIONS](
            "test/postprocess/cpu/test_guides.mojo"
        )
    tests^.finish()
