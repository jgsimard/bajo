"""Collect module failures while allowing the remaining tests to run."""

from std.sys import has_accelerator, is_defined
from std.testing import TestSuite
from std.reflection import SourceLocation


def module_selected[name: StaticString]() -> Bool:
    return (
        not is_defined["BAJO_TEST_FILTERED"]()
        or is_defined["BAJO_TEST_" + name]()
    )


struct TestRunner(
    not Deinitable else "Call tests^.finish() to report all test results"
):
    var modules: Int
    var failures: Int

    def __init__(out self):
        self.modules = 0
        self.failures = 0

    def run[Fn: def() raises -> None](mut self, name: String, test: Fn):
        self.modules += 1
        print("\nRunning:", name)
        try:
            test()
        except error:
            self.failures += 1
            print("FAIL:", name, error)

    def run_functions[
        functions: Tuple,
        *,
        requires_accelerator: Bool = False,
        skip_if_no_accelerator: Bool = False,
    ](mut self, name: StaticString):
        """Discover a module's exported functions and retain its report path."""

        def run_discovered() raises {imm}:
            comptime if skip_if_no_accelerator and not has_accelerator():
                pass
            else:
                comptime if requires_accelerator and not has_accelerator():
                    raise Error("No accelerator found")
                TestSuite.discover_tests[functions](
                    location=SourceLocation(1, 1, name)
                ).run()

        self.run(String(name), run_discovered)

    def finish(deinit self) raises:
        print("\nRan", self.modules, "test modules;", self.failures, "failed.")
        if self.modules == 0:
            raise Error("No Mojo test modules selected")
        if self.failures > 0:
            raise Error("Mojo tests failed")
