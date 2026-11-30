"""Test executable caching, module selection, and failure propagation."""

import json
import importlib.util
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest import mock


class TestLauncherTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        for directory in ("scripts", "bajo", "examples", "test/core", "test/viewer", "bin"):
            (self.root / directory).mkdir(parents=True, exist_ok=True)
        source = Path(__file__).resolve().parents[2] / "scripts"
        for name in ("run_tests.sh", "run_tests.py"):
            shutil.copy(source / name, self.root / "scripts" / name)
        for group in ("core", "viewer"):
            (self.root / f"test/{group}/test_one.mojo").write_text("# test\n")
            (self.root / f"test/{group}/run_tests.mojo").write_text(
                f'import test.{group}.test_one as test_one\n'
                'comptime if module_selected["test_one"]():\n'
                f'    tests.run("test/{group}/test_one.mojo", test_one.run_tests[True])\n'
            )
        for name in ("pixi.toml", "pixi.lock"):
            (self.root / name).write_text("# dependency\n")
        self.log = self.root / "calls.jsonl"
        compiler = self.root / "bin/mojo"
        executable = f"#!{sys.executable}\nprint('ran executable')\n"
        compiler.write_text(
            f"#!{sys.executable}\n"
            "import json, os, pathlib, sys\n"
            "args = sys.argv[1:]\n"
            "if args == ['--version']: print('test compiler')\n"
            "elif '--print-effective-target' in args:\n"
            "    print('test target')\n"
            "    if accelerator := os.environ.get('MOCK_ACCELERATOR'): print('  --target-accelerator ' + accelerator)\n"
            "else:\n"
            "    source = next(pathlib.Path(arg).read_text() for arg in args if arg.endswith('.mojo'))\n"
            "    with open(os.environ['BUILD_LOG'], 'a') as log: log.write(json.dumps({'args': args, 'source': source}) + '\\n')\n"
            "    if os.environ.get('FAIL_BUILD'): sys.exit(1)\n"
            "    output = pathlib.Path(args[args.index('-o') + 1])\n"
            f"    output.write_text({executable!r})\n"
            "    output.chmod(0o755)\n"
        )
        compiler.chmod(0o755)
        self.env = dict(os.environ, PATH=f"{compiler.parent}:{os.environ['PATH']}", BUILD_LOG=str(self.log))
        self.env.pop("BAJO_GPU_ARCH", None)
        self.env.pop("BAJO_TEST_OPT_LEVEL", None)

    def run_launcher(self, *args, success=True):
        result = subprocess.run(
            ["bash", "scripts/run_tests.sh", *args], cwd=self.root,
            env=self.env, text=True, capture_output=True,
        )
        self.assertEqual(result.returncode, 0 if success else 1, result.stdout + result.stderr)
        return result.stdout

    def builds(self):
        return [json.loads(line)["args"] for line in self.log.read_text().splitlines()] if self.log.exists() else []

    def test_build_only_cache_and_selected_modules(self):
        self.assertNotIn("ran executable", self.run_launcher("--build-only", "test/core"))
        self.run_launcher("--build-only", "test/core/test_one.mojo", "test/core")
        self.assertEqual(len(self.builds()), 1)
        self.assertIn("BAJO_TEST_test_one=1", self.builds()[0])
        self.assertIn("-O3", self.builds()[0])
        self.assertIn("ran executable", self.run_launcher("test/core"))
        self.assertEqual(len(self.builds()), 1)

    def test_selected_runner_imports_only_requested_modules_in_registered_order(self):
        runner = self.root / "test/core/run_tests.mojo"
        (runner.parent / "test_other.mojo").write_text("# unrelated test\n")
        runner.write_text(
            'import test.core.test_other as test_other\n'
            'comptime if module_selected["test_other"]():\n'
            '    tests.run("test/core/test_other.mojo", test_other.run_tests[True])\n'
            + runner.read_text()
        )
        self.run_launcher("--build-only", "test/core/test_one.mojo")
        selected = json.loads(self.log.read_text().splitlines()[0])["source"]
        self.assertIn("import test.core.test_one as selected_0", selected)
        self.assertNotIn("test_other", selected)
        self.assertIn('tests.run("test/core/test_one.mojo", selected_0.run_tests[True])', selected)
        self.assertIn("tests^.finish()", selected)
        self.run_launcher("--build-only", "test/core")
        selected = json.loads(self.log.read_text().splitlines()[1])["source"]
        self.assertLess(selected.index("test_other"), selected.index("test_one"))

    def test_source_dependency_and_flags_invalidate_cache(self):
        (self.root / "bajo/new.mojo").write_text("# initial source\n")
        (self.root / "test/core/test_one.mojo").write_text("from bajo.new import value\n")
        self.run_launcher("--build-only", "test/core")
        (self.root / "bajo/new.mojo").write_text("# new source\n")
        self.run_launcher("--build-only", "test/core")
        (self.root / "pixi.lock").write_text("# new dependency\n")
        self.run_launcher("--build-only", "test/core")
        self.env["BAJO_GPU_ARCH"] = "sm_89"
        self.run_launcher("--build-only", "test/core")
        self.assertEqual(len(self.builds()), 4)
        self.assertIn("sm_89", self.builds()[-1])

    def test_explicit_registration_keeps_tests_and_original_suite_location(self):
        file = self.root / "test/core/test_one.mojo"
        source = '''"""
def test_string_is_not_a_function() raises:
    pass
"""
from std.testing import TestSuite
def helper() raises:
    pass
def test_alpha() raises:
    pass
def test_generic[T: DType]() raises:
    pass
def test_beta() raises -> None:
    pass
def run_tests[_discovery: Bool = True]() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
'''
        file.write_text(source)
        self.run_launcher("--build-only", str(file))
        generated = json.loads(self.log.read_text().splitlines()[0])["source"]
        self.assertIn("suite.test[selected_0.test_alpha]()", generated)
        self.assertIn("suite.test[selected_0.test_beta]()", generated)
        self.assertNotIn("selected_0.helper", generated)
        self.assertNotIn("selected_0.test_generic", generated)
        self.assertNotIn("selected_0.test_string", generated)
        self.assertNotIn("selected_0.run_tests[True]", generated)
        line = source.splitlines().index("    TestSuite.discover_tests[__functions_in_module()]().run()") + 1
        self.assertIn(f"SourceLocation({line}, 5, {json.dumps(str(file))})", generated)
        self.assertIn('tests.run("test/core/test_one.mojo", run_selected_0)', generated)

    def test_custom_test_entry_point_preserves_setup(self):
        file = self.root / "test/core/test_one.mojo"
        file.write_text('''from std.testing import TestSuite
def test_one() raises:
    pass
def run_tests[_discovery: Bool = True]() raises:
    print("custom setup")
    TestSuite.discover_tests[__functions_in_module()]().run()
''')
        self.run_launcher("--build-only", str(file))
        generated = json.loads(self.log.read_text().splitlines()[0])["source"]
        self.assertIn("selected_0.run_tests[True]", generated)
        self.assertNotIn("def run_selected_0", generated)

    def test_nonstandard_discovery_falls_back_to_module_entry_point(self):
        standard = '''from std.testing import TestSuite
def test_one() raises:
    pass
def run_tests[_discovery: Bool = True]() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
'''
        variants = [
            standard.replace("def test_one", "@inline(.never)\ndef test_one"),
            "comptime if True:\n    def test_conditional() raises:\n        pass\n" + standard,
            standard.replace("def test_one", "TestSuite = custom_suite\ndef test_one"),
            standard.replace("std.testing", "custom.testing"),
            standard.replace("_discovery: Bool = True", "_discovery: DType"),
            standard.replace("_discovery: Bool = True", "TestSuite: Bool = True"),
            standard.replace("_discovery: Bool = True", "__functions_in_module: Bool = True"),
            standard.replace("def test_one()", "def test_one(value: Some[Writable])"),
            standard.replace("def test_one() raises:", "def test_one():"),
            standard.replace("def test_one() raises:", "def test_one() raises -> Int:"),
            standard.replace("def test_one() raises:", "def test_one() raises -> NoneType:"),
            "comptime test_alias = another_function\n" + standard,
            "comptime (TestSuite, other) = custom_suites()\n" + standard,
            standard + "\ndef `test_quoted`() raises:\n    pass\n",
            "from helpers import *\n" + standard,
            standard + "\ndef test_one[T: DType]() raises:\n    pass\n",
            standard + "\n[",
        ]
        file = self.root / "test/core/test_one.mojo"
        for source in variants:
            with self.subTest(source=source):
                file.write_text(source)
                self.run_launcher("--build-only", str(file))
                generated = json.loads(self.log.read_text().splitlines()[-1])["source"]
                self.assertIn("selected_0.run_tests[True]", generated)
                self.assertNotIn("def run_selected_0", generated)

    def test_new_test_function_updates_registration_and_invalidates_binary(self):
        file = self.root / "test/core/test_one.mojo"
        source = '''from std.testing import TestSuite
def test_one() raises:
    pass
def run_tests[_discovery: Bool = True]() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
'''
        file.write_text(source)
        self.run_launcher("--build-only", str(file))
        file.write_text(source.replace("def run_tests", "def test_added() raises:\n    pass\ndef run_tests"))
        self.run_launcher("--build-only", str(file))
        calls = [json.loads(line) for line in self.log.read_text().splitlines()]
        self.assertEqual(len(calls), 2)
        self.assertNotIn("selected_0.test_added", calls[0]["source"])
        self.assertIn("selected_0.test_added", calls[1]["source"])

    def test_unrelated_edits_reuse_other_suite_binaries(self):
        (self.root / "bajo/core_data.mojo").write_text("# core data\n")
        (self.root / "bajo/viewer_data.mojo").write_text("# viewer data\n")
        (self.root / "test/core/test_one.mojo").write_text("import bajo.core_data as data\n")
        (self.root / "test/viewer/test_one.mojo").write_text("import bajo.viewer_data as data\n")
        args = ("--build-only", "test/core", "test/viewer")
        self.run_launcher(*args)
        self.assertEqual(len(self.builds()), 2)
        (self.root / "bajo/viewer_data.mojo").write_text("# changed viewer data\n")
        self.run_launcher(*args)
        self.assertEqual(len(self.builds()), 3)
        (self.root / "bajo/unused.mojo").write_text("# unrelated new module\n")
        self.run_launcher(*args)
        self.assertEqual(len(self.builds()), 3)
        (self.root / "test/core/test_one.mojo").write_text("import bajo.core_data as data\n# changed test\n")
        self.run_launcher(*args)
        self.assertEqual(len(self.builds()), 4)

    def test_relative_imports_track_dependencies_without_unused_parent_initializers(self):
        package = self.root / "bajo/package"
        package.mkdir()
        (package / "__init__.mojo").write_text("from .config import setting\n")
        (package / "config.mojo").write_text("# config\n")
        (package / "worker.mojo").write_text("from ..common import value\n")
        (self.root / "bajo/common.mojo").write_text("# common\n")
        (self.root / "test/core/test_one.mojo").write_text("from bajo.package.worker import work\n")
        self.run_launcher("--build-only", "test/core")
        (self.root / "bajo/common.mojo").write_text("# changed common\n")
        self.run_launcher("--build-only", "test/core")
        (package / "config.mojo").write_text("# changed config\n")
        self.run_launcher("--build-only", "test/core")
        self.assertEqual(len(self.builds()), 2)
        (package / "__init__.mojo").write_text("# changed unused initializer\n")
        self.run_launcher("--build-only", "test/core")
        self.assertEqual(len(self.builds()), 2)
        (package / "worker.mojo").write_text("from ..common import value\n# changed worker\n")
        self.run_launcher("--build-only", "test/core")
        self.assertEqual(len(self.builds()), 3)

    def test_explicit_parent_declarations_track_initializer_and_transitive_imports(self):
        package = self.root / "bajo/package"
        package.mkdir()
        (package / "__init__.mojo").write_text("from .config import setting\n")
        (package / "config.mojo").write_text("# config\n")
        (package / "worker.mojo").write_text("from . import setting\n")
        (self.root / "test/core/test_one.mojo").write_text("from bajo.package.worker import work\n")
        self.run_launcher("--build-only", "test/core")
        (package / "config.mojo").write_text("# changed config\n")
        self.run_launcher("--build-only", "test/core")
        (package / "__init__.mojo").write_text("from .config import setting\n# changed initializer\n")
        self.run_launcher("--build-only", "test/core")
        self.assertEqual(len(self.builds()), 3)

    def test_multiline_alias_imports_ignore_import_text_in_strings_and_comments(self):
        (self.root / "bajo/used.mojo").write_text("# used\n")
        (self.root / "bajo/decoy.mojo").write_text("# decoy\n")
        (self.root / "test/core/test_one.mojo").write_text(
            '\"\"\"from bajo.decoy import value\"\"\"\n'
            '# import bajo.decoy as ignored\n'
            'from bajo import (\n    used as actual,\n)\n'
        )
        self.run_launcher("--build-only", "test/core")
        (self.root / "bajo/decoy.mojo").write_text("# changed decoy\n")
        self.run_launcher("--build-only", "test/core")
        self.assertEqual(len(self.builds()), 1)
        (self.root / "bajo/used.mojo").write_text("# changed used\n")
        self.run_launcher("--build-only", "test/core")
        self.assertEqual(len(self.builds()), 2)

    def test_removed_dependency_invalidates_cached_executable(self):
        module = self.root / "bajo/dependency.mojo"
        module.write_text("# dependency\n")
        (self.root / "test/core/test_one.mojo").write_text("import bajo.dependency as dep\n")
        self.run_launcher("--build-only", "test/core")
        module.unlink()
        self.run_launcher("--build-only", "test/core")
        self.assertEqual(len(self.builds()), 2)

    def test_unrecognized_lexical_syntax_uses_conservative_source_fingerprint(self):
        (self.root / "test/core/test_one.mojo").write_text("from bajo import (\n")
        self.run_launcher("--build-only", "test/core")
        (self.root / "bajo/new_dependency.mojo").write_text("# conservatively included\n")
        self.run_launcher("--build-only", "test/core")
        self.assertEqual(len(self.builds()), 2)

    def test_failed_build_is_not_cached_and_other_suites_continue(self):
        self.env["FAIL_BUILD"] = "1"
        self.run_launcher("--build-only", "test/core", "test/viewer", success=False)
        self.assertEqual(len(self.builds()), 2)
        del self.env["FAIL_BUILD"]
        output = self.run_launcher("test/core", "test/viewer")
        self.assertEqual(len(self.builds()), 4)
        self.assertEqual(output.count("ran executable"), 2)

    def test_detected_gpu_is_pinned_and_explicit_architecture_overrides_it(self):
        self.run_launcher("--build-only", "test/core")
        self.env["MOCK_ACCELERATOR"] = "nvidia:sm_120a"
        self.run_launcher("--build-only", "test/core")
        self.assertEqual(len(self.builds()), 2)
        self.assertIn("nvidia:sm_120a", self.builds()[-1])
        self.run_launcher("--build-only", "test/core")
        self.assertEqual(len(self.builds()), 2)
        self.env["BAJO_GPU_ARCH"] = "sm_89"
        self.run_launcher("--build-only", "test/core")
        self.assertEqual(len(self.builds()), 3)
        self.assertIn("sm_89", self.builds()[-1])

    def test_default_jobs_count_reclaimable_memory_and_limit_optimization_contention(self):
        spec = importlib.util.spec_from_file_location("runner", self.root / "scripts/run_tests.py")
        runner = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(runner)
        # Only 1 GiB is free, but 32 GiB is available after reclaiming file cache.
        with mock.patch.object(runner.os, "cpu_count", return_value=16), \
             mock.patch.object(runner.os, "sysconf", side_effect=lambda key: 4096 if key == "SC_PAGE_SIZE" else 262144), \
             mock.patch.object(runner.Path, "read_text", return_value="MemFree: 1048576 kB\nMemAvailable: 33554432 kB\n"), \
             mock.patch.object(runner.sys, "platform", "linux"), \
             mock.patch.object(runner.shutil, "which", return_value="/usr/bin/nice"), \
             mock.patch.dict(runner.os.environ, {}, clear=True):
            self.assertEqual(runner.default_jobs(), 8)
            with mock.patch.dict(runner.os.environ, {"BAJO_TEST_THREADS": "4"}):
                self.assertEqual(runner.default_jobs(), 6)
            with mock.patch.object(runner.Path, "read_text", return_value="MemAvailable: 16777216 kB\n"):
                self.assertEqual(runner.default_jobs(), 4)
        with mock.patch.object(runner.os, "cpu_count", return_value=16), \
             mock.patch.object(runner.Path, "read_text", return_value="MemAvailable: 8388608 kB\n"):
            self.assertEqual(runner.default_jobs(), 2)

    @unittest.skipUnless(shutil.which("nice"), "requires nice")
    def test_per_suite_thread_changes_invalidate_the_native_binary(self):
        spec = importlib.util.spec_from_file_location("runner", self.root / "scripts/run_tests.py")
        runner = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(runner)
        args = (str(self.root / "bin/mojo"), ["-O3", "--num-threads", "4"],
                "same compiler and sources", "rt/gpu", "core",
                [self.root / "test/core/test_one.mojo"])
        with mock.patch.dict(runner.os.environ, self.env, clear=True):
            original = runner.build_suite(*args)
            weighted = runner.build_suite(*args, weighted=True)
            reused = runner.build_suite(*args, weighted=True)
        self.assertTrue(all(result[3] for result in (original, weighted, reused)))
        self.assertNotEqual(original[1], weighted[1])
        self.assertEqual(weighted[1], reused[1])
        self.assertEqual(len(self.builds()), 2)
        self.assertIn("Reusing", reused[2])
        self.assertEqual(self.builds()[0][self.builds()[0].index("--num-threads") + 1], "4")
        self.assertEqual(self.builds()[1][self.builds()[1].index("--num-threads") + 1], "16")

    def test_registration_and_missing_path_are_errors(self):
        self.run_launcher("test/missing", success=False)
        (self.root / "test/core/run_tests.mojo").write_text("# unregistered\n")
        self.run_launcher("--build-only", "test/core", success=False)
        self.assertEqual(self.builds(), [])

    def test_python_tests_run_after_builds_and_propagate_failure(self):
        (self.root / "test/core/test_python.py").write_text("raise SystemExit(1)\n")
        self.run_launcher("--build-only", "test/core")
        self.run_launcher("test/core", success=False)
        self.assertEqual(len(self.builds()), 1)

    def test_large_suites_select_each_module_once_across_binaries(self):
        runner = self.root / "test/core/run_tests.mojo"
        for index in range(4):
            name = f"test_big{index}"
            (runner.parent / f"{name}.mojo").write_text("#" * 70000)
            with runner.open("a") as output:
                output.write(
                    f'import test.core.{name} as {name}\n'
                    f'comptime if module_selected["{name}"]():\n'
                    f'    tests.run("test/core/{name}.mojo", {name}.run_tests[True])\n'
                )
        self.run_launcher("--build-only", "test/core")
        self.assertEqual(len(self.builds()), 3)
        selected = [arg for build in self.builds() for arg in build if arg.startswith("BAJO_TEST_test_")]
        self.assertCountEqual(selected, ["BAJO_TEST_test_one=1"] + [f"BAJO_TEST_test_big{i}=1" for i in range(4)])

    def test_large_backend_suites_share_one_binary_per_backend(self):
        root = self.root / "test/rt"
        root.mkdir()
        source = []
        expected = []
        for backend in ("cpu", "gpu"):
            (root / backend).mkdir()
            for index in range(2):
                name = f"test_case{index}"
                alias = f"{backend}_{name}"
                relative = f"test/rt/{backend}/{name}.mojo"
                (self.root / relative).write_text("#" * 70000)
                source.extend([
                    f"import test.rt.{backend}.{name} as {alias}",
                    f'comptime if module_selected["{alias}"]():',
                    f'    tests.run("{relative}", {alias}.run_tests[True])',
                ])
                expected.append(f"BAJO_TEST_{alias}=1")
        (root / "run_tests.mojo").write_text("\n".join(source))
        self.run_launcher("--build-only", "test/rt")
        builds = self.builds()
        self.assertEqual(len(builds), 2)
        selected = [arg for build in builds for arg in build if arg in expected]
        self.assertCountEqual(selected, expected)
        for build in builds:
            self.assertEqual(len([arg for arg in build if arg in expected]), 2)
            self.assertFalse(
                any(arg.startswith("BAJO_TEST_cpu_") for arg in build)
                and any(arg.startswith("BAJO_TEST_gpu_") for arg in build)
            )


if __name__ == "__main__":
    unittest.main()
