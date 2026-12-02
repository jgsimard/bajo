#!/usr/bin/env python3
"""Build independent suites concurrently, cache executables, then run tests."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
from functools import lru_cache
import io
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import time
import tokenize


ROOT = Path(__file__).resolve().parents[1]


def default_jobs():
    # Elaboration is largely serial within a compiler. Independent suites make
    # better use of the machine. Reserve 3–4 GiB for each active compiler;
    # large Linux hosts give the longest optimizer more threads below.
    memory = os.sysconf("SC_AVPHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
    try:
        # Linux's free-page count excludes reclaimable filesystem cache. Builds
        # should not become sequential just because earlier builds filled it.
        if match := re.search(r"(?m)^MemAvailable:\s+(\d+)\s+kB", Path("/proc/meminfo").read_text()):
            memory = int(match[1]) * 1024
    except OSError:
        pass
    weighted = weighted_builds_available() and memory >= 24 * 1024**3
    memory_jobs = memory // ((3 if weighted else 4) * 1024**3)
    cpus = os.cpu_count() or 2
    cpu_jobs = math.ceil(3 * cpus / 8)
    if weighted:
        cpu_jobs = math.ceil(cpus / 2)
    return max(1, min(8, cpu_jobs, memory_jobs))


def weighted_builds_available():
    # The long GPU optimizer benefits from more threads while the smaller
    # suites elaborate concurrently at lower priority. Keep the existing
    # policy on smaller machines and honor an explicit thread limit.
    return (sys.platform.startswith("linux") and (os.cpu_count() or 1) >= 16
            and "BAJO_TEST_THREADS" not in os.environ
            and shutil.which("nice") is not None)


def suite_build_options(label, flags, weighted):
    if not weighted:
        return flags, []
    threads, priority = ((16, 0) if label == "rt/gpu" else
                         (4, 5) if label == "rt/cpu" else (2, 15))
    flags = list(flags)
    flags[flags.index("--num-threads") + 1] = str(threads)
    return flags, [shutil.which("nice"), "-n", str(priority)]


def fingerprint(compiler, flags):
    digest = hashlib.sha256()
    for value in (
        compiler,
        subprocess.check_output([compiler, "--version"]),
        subprocess.check_output([compiler, "build", *flags, "--print-effective-target"]),
        str(Path(compiler).stat().st_mtime_ns),
        *flags,
    ):
        digest.update(str(value).encode() + b"\0")
    sources = [ROOT / name for name in (
        "pixi.toml", "pixi.lock", "scripts/run_tests.sh", "scripts/run_tests.py"
    )]
    for path in sources:
        digest.update(str(path.relative_to(ROOT)).encode() + b"\0")
        digest.update(path.read_bytes())
    return digest.hexdigest()



def local_module_sources(parts):
    """Resolve a module or its containing module for an imported declaration."""
    for end in range(len(parts), 0, -1):
        found = set()
        base = ROOT.joinpath(*parts[:end])
        package = base / "__init__.mojo"
        if package.is_file():
            found.add(package)
        for suffix in (".mojo", ".mojopkg"):
            module = base.with_suffix(suffix)
            if module.is_file():
                found.add(module)
        if found:
            return found
    return set()


def import_items(tokens):
    item = []
    for word in [*tokens, ","]:
        if word == ",":
            if item:
                yield "".join(item[:item.index("as")] if "as" in item else item)
            item = []
        elif word not in ("(", ")"):
            item.append(word)


@lru_cache(maxsize=None)
def module_tokens(path, modified_ns, size):
    data = path.read_bytes()
    if path.suffix != ".mojo":
        return data, ()
    return data, tuple(tokenize.generate_tokens(io.StringIO(data.decode()).readline))


@lru_cache(maxsize=None)
def module_contents(path, modified_ns, size):
    data, tokens = module_tokens(path, modified_ns, size)
    if path.suffix != ".mojo":
        return data, []
    # Python's lexer understands the import syntax shared by Mojo, including
    # aliases, multiline imports, comments and strings containing import text.
    ignored = {tokenize.COMMENT, tokenize.STRING, tokenize.NL,
               tokenize.INDENT, tokenize.DEDENT, tokenize.ENDMARKER}
    words = [(token.type, token.string) for token in tokens
             if token.type not in ignored]
    imports = []
    index = 0
    while index < len(words):
        kind, word = words[index]
        if kind != tokenize.NAME or word not in ("from", "import"):
            index += 1
            continue
        end = index + 1
        while end < len(words) and words[end][0] != tokenize.NEWLINE and words[end][1] != ";":
            end += 1
        statement = [value for _, value in words[index + 1:end]]
        if word == "from" and "import" in statement:
            split = statement.index("import")
            module = "".join(statement[:split])
            imports.append(module)
            imports.extend(module + ("" if module.endswith(".") else ".") + item
                           for item in import_items(statement[split + 1:]) if item != "*")
        elif word == "import":
            imports.extend(import_items(statement))
        index = end + 1
    return data, imports


def source_dependencies(files):
    pending = list(files) + list(local_module_sources(("test", "runner")))
    seen = {}
    while pending:
        path = pending.pop()
        if path in seen:
            continue
        info = path.stat()
        try:
            data, imports = module_contents(path, info.st_mtime_ns, info.st_size)
        except (tokenize.TokenError, IndentationError, UnicodeError):
            # Be conservative for any syntax the lexer cannot handle. A cache
            # hit must never hide a changed source dependency.
            return {p: p.read_bytes() for folder in ("bajo", "examples", "test")
                    for p in (ROOT / folder).rglob("*")
                    if p.is_file() and p.suffix in (".mojo", ".mojopkg")}
        seen[path] = data
        package = path.parent.relative_to(ROOT).parts
        for module in imports:
            level = len(module) - len(module.lstrip("."))
            parts = tuple(filter(None, module[level:].split(".")))
            if level:
                parts = package[:len(package) - level + 1] + parts
            pending.extend(p for p in local_module_sources(parts) if p not in seen)
    return seen


def suite_fingerprint(source_key, flags, main_source, files):
    digest = hashlib.sha256((source_key + repr(flags) + main_source).encode())
    for path, data in sorted(source_dependencies(files).items()):
        digest.update(path.relative_to(ROOT).as_posix().encode() + b"\0")
        digest.update(hashlib.sha256(data).digest())
    return digest.hexdigest()


def select_tests(paths):
    selected = set()
    for name in paths:
        path = Path(name)
        if not path.is_absolute() and (ROOT / "test" / path).exists():
            path = ROOT / "test" / path
        path = path.resolve()
        if not path.exists():
            raise ValueError(f"Test path does not exist: {name}")
        for file in ([path] if path.is_file() else path.rglob("test_*")):
            if file.name.startswith("test_") and file.suffix in (".mojo", ".py"):
                if not file.is_relative_to(ROOT / "test"):
                    raise ValueError(f"Test must be inside {ROOT / 'test'}: {file}")
                selected.add(file)
    if not selected:
        raise ValueError(f"No test files found in: {' '.join(paths)}")
    return sorted(selected)


def suite_flags(group, files):
    runner = ROOT / "test" / group / "run_tests.mojo"
    if not runner.is_file():
        raise ValueError(f"Missing Mojo test runner: {runner}")
    source = re.sub(r"\s+", "", runner.read_text())
    flags = ["-D", "BAJO_TEST_FILTERED=1"]
    for file in files:
        relative = file.relative_to(ROOT).as_posix()
        module = relative[:-5].replace("/", ".")
        alias = file.relative_to(runner.parent).as_posix()[:-5].replace("/", "_")
        if not all(part in source for part in (
            f"import{module}as{alias}",
            f'module_selected["{alias}"]()',
            f'tests.run("{relative}",{alias}.run_tests[True]',
        )):
            raise ValueError(f"Test missing from test/{group}/run_tests.mojo: {relative}")
        flags.extend(["-D", f"BAJO_TEST_{alias}=1"])
    return runner, flags


def explicit_test_registration(path):
    """Recognize the standard discovery entry point; otherwise keep its code."""
    try:
        info = path.stat()
        _, tokens = module_tokens(path, info.st_mtime_ns, info.st_size)
    except (tokenize.TokenError, IndentationError, UnicodeError):
        return None
    if any(token.type == tokenize.ERRORTOKEN or token.string == "`" for token in tokens):
        return None
    ignored = {tokenize.COMMENT, tokenize.NL, tokenize.NEWLINE,
               tokenize.INDENT, tokenize.DEDENT, tokenize.ENDMARKER}
    words = [token for token in tokens if token.type not in ignored]
    # Conditional declarations, decorators and nested test functions can change
    # what reflection discovers. Let those modules register themselves.
    for index, token in enumerate(words):
        if token.start[1] == 0 and (
            token.string in {"@", "if"}
            or (token.string == "comptime" and index + 1 < len(words)
                and words[index + 1].string == "if")
        ):
            return None
        if token.start[1] == 0 and index + 1 < len(words):
            declared = words[index + 1].string
            if token.string in {"comptime", "var", "alias"} and declared == "(":
                return None
            if token.string in {"comptime", "var", "alias", "struct", "class", "trait", "__enum"} and (
                declared == "TestSuite" or declared.startswith("test_")
            ):
                return None
    sdk_suite = False
    for index, token in enumerate(tokens):
        if token.type != tokenize.NAME or token.start[1] != 0:
            continue
        if token.string == "TestSuite" or token.string.startswith("test_"):
            # A module-level alias or assignment could affect discovery.
            return None
        if token.string not in {"from", "import"}:
            continue
        end = index
        while end < len(tokens) and tokens[end].type != tokenize.NEWLINE:
            end += 1
        statement = [item.string for item in tokens[index:end]
                     if item.type not in ignored]
        if "*" in statement:
            return None
        if "TestSuite" not in statement:
            continue
        if statement[:5] != ["from", "std", ".", "testing", "import"]:
            return None
        items = "".join(statement[5:]).strip("()").split(",")
        if "TestSuite" not in items:
            return None
        sdk_suite = True
    if not sdk_suite:
        return None
    names = []
    seen = set()
    location = None
    for index, token in enumerate(words[:-2]):
        if token.type != tokenize.NAME or token.string != "def":
            continue
        name = words[index + 1].string
        if name.startswith("test_"):
            if token.start[1] != 0 or name in seen:
                return None
            seen.add(name)
            if words[index + 2].string == "(":
                if index + 3 >= len(words) or words[index + 3].string != ")":
                    return None
                signature = tuple(item.string for item in words[index + 4:index + 8])
                if signature[:2] != ("raises", ":") and signature != ("raises", "->", "None", ":"):
                    return None
                names.append(name)
        if token.start[1] != 0:
            continue
        if name == "TestSuite":
            return None
        if name != "run_tests":
            continue
        if location is not None:
            return None
        start = next(i for i, item in enumerate(tokens) if item is token)
        end = start
        while end < len(tokens) and tokens[end].type != tokenize.NEWLINE:
            end += 1
        header = "".join(item.string for item in tokens[start:end]
                         if item.type not in ignored)
        match = re.fullmatch(r"defrun_tests\[([A-Za-z_]\w*):Bool(?:=True)?\]\(\)raises:", header)
        if match is None or match[1] in {"TestSuite", "__functions_in_module"}:
            return None
        end += 1
        while end < len(tokens) and tokens[end].type in {tokenize.COMMENT, tokenize.NL}:
            end += 1
        if end == len(tokens) or tokens[end].type != tokenize.INDENT:
            return None
        depth, body = 1, []
        end += 1
        while end < len(tokens) and depth:
            item = tokens[end]
            if item.type == tokenize.INDENT:
                depth += 1
            elif item.type == tokenize.DEDENT:
                depth -= 1
            if depth and item.type not in ignored:
                body.append(item)
            end += 1
        if "".join(item.string for item in body) != "TestSuite.discover_tests[__functions_in_module()]().run()":
            return None
        location = body[0].start
    return (names, location) if names and location else None


def selected_runner_source(registered_runner, files):
    # Compile only selected imports. Importing a module resolves declarations
    # even when its test call is disabled with a compile-time filter.
    registered_source = registered_runner.read_text()
    ordered = sorted(files, key=lambda file: registered_source.index(file.relative_to(ROOT).as_posix()))
    registrations = [explicit_test_registration(file) for file in ordered]
    lines = ["from test.runner import TestRunner", ""]
    if any(registrations):
        lines.extend(["from std.testing import TestSuite",
                      "from std.reflection import SourceLocation", ""])
    for index, file in enumerate(ordered):
        module = file.relative_to(ROOT).as_posix()[:-5].replace("/", ".")
        lines.append(f"import {module} as selected_{index}")
    for index, (file, registration) in enumerate(zip(ordered, registrations)):
        if registration is None:
            continue
        names, (line, column) = registration
        lines.extend(["", f"def run_selected_{index}() raises:",
                      f"    var suite = TestSuite(location=SourceLocation({line}, {column + 1}, {json.dumps(str(file), ensure_ascii=False)}))"])
        for name in names:
            lines.append(f"    suite.test[selected_{index}.{name}]()")
        lines.append("    suite^.run()")
    lines.extend(["", "def main() raises:", "    var tests = TestRunner()"])
    for index, file in enumerate(ordered):
        relative = file.relative_to(ROOT).as_posix()
        entry = (f"run_selected_{index}" if registrations[index] is not None
                 else f"selected_{index}.run_tests[True]")
        lines.append(f'    tests.run("{relative}", {entry})')
    lines.append("    tests^.finish()")
    return "\n".join(lines) + "\n"


def partition_suites(groups):
    # Keep large backend suites separate to compile CPU renderers, GPU kernels
    # and BVH builders independently. Other suites use a single binary.
    suites = []
    for group, files in groups.items():
        size = sum(file.stat().st_size for file in files)
        backends = {}
        for file in files:
            relative = file.relative_to(ROOT / "test" / group)
            backend = relative.parts[0] if len(relative.parts) > 1 else "shared"
            backends.setdefault(backend, []).append(file)
        if size > 131072 and set(backends) & {"cpu", "gpu"}:
            for backend, selected in backends.items():
                suites.append((f"{group}/{backend}", group, sorted(selected)))
            continue
        suites.append((group, group, sorted(files)))
    return sorted(suites, key=lambda item: -sum(file.stat().st_size for file in item[2]))


def build_suite(compiler, common_flags, source_key, label, group, files, weighted=False, cold=False):
    start = time.monotonic()
    common_flags, prefix = suite_build_options(label, common_flags, weighted)
    runner, flags = suite_flags(group, files)
    main_source = selected_runner_source(runner, files)
    key = suite_fingerprint(source_key, [*common_flags, *flags], main_source, files)
    cache = ROOT / "__mojocache__" / "tests" / group
    cache.mkdir(parents=True, exist_ok=True)
    executable = cache / key
    if not cold and os.access(executable, os.X_OK):
        return label, executable, f"Reusing test/{label}\n", True
    with tempfile.TemporaryDirectory(prefix="build.", dir=cache) as temporary:
        output = Path(temporary) / "run"
        selected_runner = Path(temporary) / "selected.mojo"
        selected_runner.write_text(main_source)
        env = None
        if cold:
            # Bypass both executable reuse and Mojo's persistent compiler cache.
            # Keep the new executable for subsequent ordinary test runs.
            env = dict(os.environ, MODULAR_CACHE_DIR=str(Path(temporary) / "compiler-cache"))
        result = subprocess.run(
            [*prefix, compiler, "build", "-I", str(ROOT), *common_flags, *flags,
             str(selected_runner), "-o", str(output)],
            cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
        )
        log = f"Building test/{label}: {time.monotonic() - start:.2f}s\n" + result.stdout
        if result.returncode:
            return label, executable, log, False
        # Readers can only see a complete executable, including concurrent builds.
        output.replace(executable)
    return label, executable, log, True


TEST_SUMMARY = re.compile(
    r"Summary\s+\[\s*[\d.]+\s*\]\s+(\d+) tests run:\s*"
    r"(\d+) passed\s*,\s*(\d+) failed\s*,\s*(\d+) skipped\s*"
)
PASS_LINE = re.compile(r"\s*pass\s+\[\s*[\d.]+\s*\]\s+.*")


def print_test_output(lines):
    summary = TEST_SUMMARY.fullmatch(lines[-1].strip()) if lines else None
    all_passed = False
    if summary:
        total, passed, failed, skipped = map(int, summary.groups())
        all_passed = total == passed and failed == skipped == 0
    for line in lines:
        if all_passed and (
            not line.strip()
            or re.fullmatch(r"Running \d+ tests for .+", line.strip())
            or PASS_LINE.fullmatch(line.rstrip())
            or re.fullmatch(r"-+", line.strip())
            or TEST_SUMMARY.fullmatch(line.strip())
        ):
            continue
        print(line, end="", flush=True)


def run_mojo_tests(executable, verbose=False):
    if verbose:
        return subprocess.run([str(executable)], cwd=ROOT).returncode
    # Keep progress visible and buffer each module until its result is known.
    # Incomplete output (including crashes) is always printed in full.
    pending = None
    with subprocess.Popen(
        [str(executable)], cwd=ROOT, stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT, text=True,
    ) as process:
        for line in process.stdout:
            if line.startswith("Running: "):
                if pending is not None:
                    print_test_output(pending)
                print(line, end="", flush=True)
                pending = []
            elif pending is not None:
                pending.append(line)
                if TEST_SUMMARY.fullmatch(line.strip()):
                    print_test_output(pending)
                    pending = None
            elif line.strip():
                print(line, end="", flush=True)
        if pending is not None:
            print_test_output(pending)
        return process.wait()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build-only", action="store_true", help="compile without running tests")
    parser.add_argument("--cold", action="store_true", help="rebuild using fresh executable and compiler caches")
    parser.add_argument("--verbose", action="store_true", help="show individual passing Mojo tests and summaries")
    parser.add_argument("--jobs", type=int, default=int(os.environ.get("BAJO_TEST_JOBS", str(default_jobs()))))
    parser.add_argument("paths", nargs="*", default=[str(ROOT / "test")])
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    try:
        files = select_tests(args.paths)
        groups = {}
        for file in files:
            if file.suffix == ".mojo":
                group = file.relative_to(ROOT / "test").parts[0]
                groups.setdefault(group, []).append(file)
        built = []
        failed = False
        if groups:
            compiler = shutil.which("mojo")
            if compiler is None:
                raise ValueError("Mojo compiler not found; run through pixi")
            suites = partition_suites(groups)
            jobs = min(args.jobs, len(suites))
            weighted = jobs == 8 and weighted_builds_available()
            if weighted:
                ranks = {"rt/gpu": 0, "rt/cpu": 1, "bvh/gpu": 2,
                         "viewer": 3, "postprocess": 4, "bvh/cpu": 5}
                suites.sort(key=lambda item: ranks.get(item[0], 6))
            threads = int(os.environ.get("BAJO_TEST_THREADS", str(max(1, min(4, os.cpu_count() or 1)))))
            if threads < 1:
                raise ValueError("BAJO_TEST_THREADS must be positive")
            flags = [f"-O{os.environ.get('BAJO_TEST_OPT_LEVEL', '3')}", "--num-threads", str(threads)]
            if arch := os.environ.get("BAJO_GPU_ARCH"):
                flags.extend(["--target-accelerator", arch])
            else:
                # Pin a detected accelerator, as the viewer does: implicit GPU
                # selection uses the native/JIT path instead of AOT offload.
                effective_target = subprocess.check_output(
                    [compiler, "build", *flags, "--print-effective-target"], text=True,
                )
                if match := re.search(r"(?m)^\s*--target-accelerator\s+(\S+)", effective_target):
                    flags.extend(["--target-accelerator", match[1]])
            key = fingerprint(compiler, flags)
            start = time.monotonic()
            thread_description = "2–16 threads by suite" if weighted else f"{threads} threads each"
            if args.cold:
                print("Cold build: bypassing executable and compiler caches", flush=True)
            print(f"Building {len(suites)} Mojo test binaries with {jobs} compilers, {thread_description}", flush=True)
            with ThreadPoolExecutor(max_workers=jobs) as pool:
                futures = [pool.submit(build_suite, compiler, flags, key, label, group, selected, weighted, args.cold)
                           for label, group, selected in suites]
                for future in as_completed(futures):
                    group, executable, log, success = future.result()
                    print(log, end="", flush=True)
                    if success:
                        built.append((group, executable))
                    else:
                        failed = True
            print(f"Mojo test builds: {time.monotonic() - start:.2f}s", flush=True)
        if not args.build_only:
            # Compile concurrently, execute sequentially: tests may share a GPU
            # or fixtures, and rendering tests should have the machine to themselves.
            for group, executable in sorted(built):
                print(f"Running Mojo tests in: test/{group}", flush=True)
                failed |= run_mojo_tests(executable, verbose=args.verbose) != 0
            for file in files:
                if file.suffix == ".py":
                    print(f"Running: {file.relative_to(ROOT)}", flush=True)
                    failed |= subprocess.run([sys.executable, str(file)], cwd=ROOT).returncode != 0
        return int(failed)
    except (ValueError, OSError, subprocess.CalledProcessError) as error:
        print(error, file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
