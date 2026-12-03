"""Run the core Mojo tests in one process."""

from test.runner import TestRunner, module_selected
import test.core.test_texture_filter as test_texture_filter
import test.core.test_mipmap as test_mipmap

import test.core.test_aabb as test_aabb
import test.core.test_halton as test_halton
import test.core.test_intersect as test_intersect
import test.core.test_mat as test_mat
import test.core.test_morton as test_morton
import test.core.test_quat as test_quat
import test.core.test_ray as test_ray
import test.core.test_sampler as test_sampler
import test.core.test_segments as test_segments
import test.core.test_transform as test_transform
import test.core.test_vec as test_vec

import test.core.test_camera as test_camera
import test.core.test_geometry as test_geometry
import test.core.test_numerics as test_numerics


def main() raises:
    var tests = TestRunner()
    comptime if module_selected["test_mipmap"]():
        tests.run_functions[test_mipmap.TEST_FUNCTIONS](
            "test/core/test_mipmap.mojo"
        )
    comptime if module_selected["test_texture_filter"]():
        tests.run_functions[test_texture_filter.TEST_FUNCTIONS](
            "test/core/test_texture_filter.mojo"
        )
    comptime if module_selected["test_aabb"]():
        tests.run_functions[test_aabb.TEST_FUNCTIONS](
            "test/core/test_aabb.mojo"
        )
    comptime if module_selected["test_halton"]():
        tests.run_functions[test_halton.TEST_FUNCTIONS](
            "test/core/test_halton.mojo"
        )
    comptime if module_selected["test_intersect"]():
        tests.run_functions[test_intersect.TEST_FUNCTIONS](
            "test/core/test_intersect.mojo"
        )
    comptime if module_selected["test_mat"]():
        tests.run_functions[test_mat.TEST_FUNCTIONS]("test/core/test_mat.mojo")
    comptime if module_selected["test_morton"]():
        tests.run_functions[test_morton.TEST_FUNCTIONS](
            "test/core/test_morton.mojo"
        )
    comptime if module_selected["test_quat"]():
        tests.run_functions[test_quat.TEST_FUNCTIONS](
            "test/core/test_quat.mojo"
        )
    comptime if module_selected["test_ray"]():
        tests.run_functions[test_ray.TEST_FUNCTIONS]("test/core/test_ray.mojo")
    comptime if module_selected["test_sampler"]():
        tests.run_functions[test_sampler.TEST_FUNCTIONS](
            "test/core/test_sampler.mojo"
        )
    comptime if module_selected["test_segments"]():
        tests.run_functions[test_segments.TEST_FUNCTIONS](
            "test/core/test_segments.mojo"
        )
    comptime if module_selected["test_transform"]():
        tests.run_functions[test_transform.TEST_FUNCTIONS](
            "test/core/test_transform.mojo"
        )
    comptime if module_selected["test_vec"]():
        tests.run_functions[test_vec.TEST_FUNCTIONS]("test/core/test_vec.mojo")
    comptime if module_selected["test_camera"]():
        tests.run_functions[test_camera.TEST_FUNCTIONS](
            "test/core/test_camera.mojo"
        )
    comptime if module_selected["test_geometry"]():
        tests.run_functions[test_geometry.TEST_FUNCTIONS](
            "test/core/test_geometry.mojo"
        )
    comptime if module_selected["test_numerics"]():
        tests.run_functions[test_numerics.TEST_FUNCTIONS](
            "test/core/test_numerics.mojo"
        )
    tests^.finish()
