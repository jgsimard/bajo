"""Run the parser Mojo tests in one process."""

from test.runner import TestRunner, module_selected

import test.parser.exr.test_exr as exr_test_exr
import test.parser.obj.test_obj as obj_test_obj
import test.parser.pbrt.test_bistro as pbrt_test_bistro
import test.parser.pbrt.test_bmw as pbrt_test_bmw
import test.parser.pbrt.test_crown as pbrt_test_crown
import test.parser.pbrt.test_imagemap as pbrt_test_imagemap
import test.parser.pbrt.test_lights as pbrt_test_lights
import test.parser.pbrt.test_instancing as pbrt_test_instancing
import test.parser.pbrt.test_pbrt as pbrt_test_pbrt
import test.parser.ply.test_ply as ply_test_ply
import test.parser.png.test_png as png_test_png
import test.parser.test_deflate as test_deflate
import test.parser.test_deflate_interop as test_deflate_interop


def main() raises:
    var tests = TestRunner()
    comptime if module_selected["pbrt_test_lights"]():
        tests.run_functions[pbrt_test_lights.TEST_FUNCTIONS](
            "test/parser/pbrt/test_lights.mojo"
        )
    comptime if module_selected["exr_test_exr"]():
        tests.run_functions[exr_test_exr.TEST_FUNCTIONS](
            "test/parser/exr/test_exr.mojo"
        )
    comptime if module_selected["obj_test_obj"]():
        tests.run_functions[obj_test_obj.TEST_FUNCTIONS](
            "test/parser/obj/test_obj.mojo"
        )
    comptime if module_selected["pbrt_test_bistro"]():
        tests.run_functions[pbrt_test_bistro.TEST_FUNCTIONS](
            "test/parser/pbrt/test_bistro.mojo"
        )
    comptime if module_selected["pbrt_test_bmw"]():
        tests.run_functions[pbrt_test_bmw.TEST_FUNCTIONS](
            "test/parser/pbrt/test_bmw.mojo"
        )
    comptime if module_selected["pbrt_test_crown"]():
        tests.run_functions[pbrt_test_crown.TEST_FUNCTIONS](
            "test/parser/pbrt/test_crown.mojo"
        )
    comptime if module_selected["pbrt_test_imagemap"]():
        tests.run_functions[pbrt_test_imagemap.TEST_FUNCTIONS](
            "test/parser/pbrt/test_imagemap.mojo"
        )
    comptime if module_selected["pbrt_test_instancing"]():
        tests.run_functions[pbrt_test_instancing.TEST_FUNCTIONS](
            "test/parser/pbrt/test_instancing.mojo"
        )
    comptime if module_selected["pbrt_test_pbrt"]():
        tests.run_functions[pbrt_test_pbrt.TEST_FUNCTIONS](
            "test/parser/pbrt/test_pbrt.mojo"
        )
    comptime if module_selected["ply_test_ply"]():
        tests.run_functions[ply_test_ply.TEST_FUNCTIONS](
            "test/parser/ply/test_ply.mojo"
        )
    comptime if module_selected["png_test_png"]():
        tests.run_functions[png_test_png.TEST_FUNCTIONS](
            "test/parser/png/test_png.mojo"
        )
    comptime if module_selected["test_deflate"]():
        tests.run_functions[test_deflate.TEST_FUNCTIONS](
            "test/parser/test_deflate.mojo"
        )
    comptime if module_selected["test_deflate_interop"]():
        tests.run_functions[test_deflate_interop.TEST_FUNCTIONS](
            "test/parser/test_deflate_interop.mojo"
        )
    tests^.finish()
