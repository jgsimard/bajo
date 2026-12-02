"""Run the bvh Mojo tests in one process."""

from test.runner import TestRunner, module_selected

import test.bvh.cpu.test_blas_assembly as cpu_test_blas_assembly
import test.bvh.cpu.test_bound_bvh as cpu_test_bound_bvh
import test.bvh.cpu.test_build_contract as cpu_test_build_contract
import test.bvh.cpu.test_gpu_triangle_math as cpu_test_gpu_triangle_math
import test.bvh.cpu.test_spatial as cpu_test_spatial
import test.bvh.cpu.test_spatial_batch as cpu_test_spatial_batch
import test.bvh.cpu.test_spatial_construction as cpu_test_spatial_construction
import test.bvh.cpu.test_spatial_distance as cpu_test_spatial_distance
import test.bvh.cpu.test_spatial_mesh as cpu_test_spatial_mesh
import test.bvh.cpu.test_spatial_subnormal_bounds as cpu_test_spatial_subnormal_bounds
import test.bvh.cpu.test_spatial_winding as cpu_test_spatial_winding
import test.bvh.cpu.test_tlas as cpu_test_tlas
import test.bvh.gpu.test_blas_tlas as gpu_test_blas_tlas
import test.bvh.gpu.test_bounds_bvh as gpu_test_bounds_bvh
import test.bvh.gpu.test_build_finalize as gpu_test_build_finalize
import test.bvh.gpu.test_bvh2_closest_tasks as gpu_test_bvh2_closest_tasks
import test.bvh.gpu.test_child_order as gpu_test_child_order
import test.bvh.gpu.test_cwbvh8_node_tasks as gpu_test_cwbvh8_node_tasks
import test.bvh.gpu.test_hit_store as gpu_test_hit_store
import test.bvh.gpu.test_instance_bounds as gpu_test_instance_bounds
import test.bvh.gpu.test_launch_contracts as gpu_test_launch_contracts
import test.bvh.gpu.test_ray_ordering as gpu_test_ray_ordering
import test.bvh.gpu.test_segmented_empty as gpu_test_segmented_empty
import test.bvh.gpu.test_spatial as gpu_test_spatial
import test.bvh.gpu.test_spatial_block as gpu_test_spatial_block
import test.bvh.gpu.test_spatial_bounds_parallel_updates as gpu_test_spatial_bounds_parallel_updates
import test.bvh.gpu.test_spatial_bounds_precision as gpu_test_spatial_bounds_precision
import test.bvh.gpu.test_spatial_device_updates as gpu_test_spatial_device_updates
import test.bvh.gpu.test_spatial_furthest_precision as gpu_test_spatial_furthest_precision
import test.bvh.gpu.test_spatial_gpu_geometry as gpu_test_spatial_gpu_geometry
import test.bvh.gpu.test_spatial_mesh as gpu_test_spatial_mesh
import test.bvh.gpu.test_spatial_nearest_precision as gpu_test_spatial_nearest_precision
import test.bvh.gpu.test_spatial_normal_sign_filter as gpu_test_spatial_normal_sign_filter
import test.bvh.gpu.test_spatial_parallel_refit as gpu_test_spatial_parallel_refit
import test.bvh.gpu.test_spatial_ray_precision as gpu_test_spatial_ray_precision
import test.bvh.gpu.test_spatial_sphere_precision as gpu_test_spatial_sphere_precision
import test.bvh.gpu.test_spatial_subnormal_bounds as gpu_test_spatial_subnormal_bounds
import test.bvh.gpu.test_spatial_velocity_updates as gpu_test_spatial_velocity_updates
import test.bvh.gpu.test_spatial_winding_cache as gpu_test_spatial_winding_cache
import test.bvh.gpu.test_tlas as gpu_test_tlas
import test.bvh.gpu.test_tlas_visibility as gpu_test_tlas_visibility
import test.bvh.gpu.test_triangle_shadow as gpu_test_triangle_shadow


def main() raises:
    var tests = TestRunner()
    comptime if module_selected["gpu_test_instance_bounds"]():
        tests.run_functions[
            gpu_test_instance_bounds.TEST_FUNCTIONS, skip_if_no_accelerator=True
        ]("test/bvh/gpu/test_instance_bounds.mojo")
    comptime if module_selected["cpu_test_blas_assembly"]():
        tests.run_functions[cpu_test_blas_assembly.TEST_FUNCTIONS](
            "test/bvh/cpu/test_blas_assembly.mojo"
        )
    comptime if module_selected["cpu_test_bound_bvh"]():
        tests.run_functions[cpu_test_bound_bvh.TEST_FUNCTIONS](
            "test/bvh/cpu/test_bound_bvh.mojo"
        )
    comptime if module_selected["cpu_test_build_contract"]():
        tests.run_functions[cpu_test_build_contract.TEST_FUNCTIONS](
            "test/bvh/cpu/test_build_contract.mojo"
        )
    comptime if module_selected["cpu_test_gpu_triangle_math"]():
        tests.run_functions[cpu_test_gpu_triangle_math.TEST_FUNCTIONS](
            "test/bvh/cpu/test_gpu_triangle_math.mojo"
        )
    comptime if module_selected["cpu_test_spatial"]():
        tests.run_functions[cpu_test_spatial.TEST_FUNCTIONS](
            "test/bvh/cpu/test_spatial.mojo"
        )
    comptime if module_selected["cpu_test_spatial_batch"]():
        tests.run_functions[cpu_test_spatial_batch.TEST_FUNCTIONS](
            "test/bvh/cpu/test_spatial_batch.mojo"
        )
    comptime if module_selected["cpu_test_spatial_construction"]():
        tests.run_functions[cpu_test_spatial_construction.TEST_FUNCTIONS](
            "test/bvh/cpu/test_spatial_construction.mojo"
        )
    comptime if module_selected["cpu_test_spatial_distance"]():
        tests.run_functions[cpu_test_spatial_distance.TEST_FUNCTIONS](
            "test/bvh/cpu/test_spatial_distance.mojo"
        )
    comptime if module_selected["cpu_test_spatial_mesh"]():
        tests.run_functions[cpu_test_spatial_mesh.TEST_FUNCTIONS](
            "test/bvh/cpu/test_spatial_mesh.mojo"
        )
    comptime if module_selected["cpu_test_spatial_subnormal_bounds"]():
        tests.run_functions[cpu_test_spatial_subnormal_bounds.TEST_FUNCTIONS](
            "test/bvh/cpu/test_spatial_subnormal_bounds.mojo"
        )
    comptime if module_selected["cpu_test_spatial_winding"]():
        tests.run_functions[cpu_test_spatial_winding.TEST_FUNCTIONS](
            "test/bvh/cpu/test_spatial_winding.mojo"
        )
    comptime if module_selected["cpu_test_tlas"]():
        tests.run_functions[cpu_test_tlas.TEST_FUNCTIONS](
            "test/bvh/cpu/test_tlas.mojo"
        )
    comptime if module_selected["gpu_test_blas_tlas"]():
        tests.run_functions[
            gpu_test_blas_tlas.TEST_FUNCTIONS, requires_accelerator=True
        ]("test/bvh/gpu/test_blas_tlas.mojo")
    comptime if module_selected["gpu_test_bounds_bvh"]():
        tests.run_functions[
            gpu_test_bounds_bvh.TEST_FUNCTIONS, requires_accelerator=True
        ]("test/bvh/gpu/test_bounds_bvh.mojo")
    comptime if module_selected["gpu_test_build_finalize"]():
        tests.run_functions[
            gpu_test_build_finalize.TEST_FUNCTIONS, requires_accelerator=True
        ]("test/bvh/gpu/test_build_finalize.mojo")
    comptime if module_selected["gpu_test_bvh2_closest_tasks"]():
        tests.run_functions[gpu_test_bvh2_closest_tasks.TEST_FUNCTIONS](
            "test/bvh/gpu/test_bvh2_closest_tasks.mojo"
        )
    comptime if module_selected["gpu_test_child_order"]():
        tests.run_functions[gpu_test_child_order.TEST_FUNCTIONS](
            "test/bvh/gpu/test_child_order.mojo"
        )
    comptime if module_selected["gpu_test_cwbvh8_node_tasks"]():
        tests.run_functions[
            gpu_test_cwbvh8_node_tasks.TEST_FUNCTIONS, requires_accelerator=True
        ]("test/bvh/gpu/test_cwbvh8_node_tasks.mojo")
    comptime if module_selected["gpu_test_hit_store"]():
        tests.run_functions[
            gpu_test_hit_store.TEST_FUNCTIONS, requires_accelerator=True
        ]("test/bvh/gpu/test_hit_store.mojo")
    comptime if module_selected["gpu_test_launch_contracts"]():
        tests.run_functions[gpu_test_launch_contracts.TEST_FUNCTIONS](
            "test/bvh/gpu/test_launch_contracts.mojo"
        )
    comptime if module_selected["gpu_test_ray_ordering"]():
        tests.run_functions[
            gpu_test_ray_ordering.TEST_FUNCTIONS, requires_accelerator=True
        ]("test/bvh/gpu/test_ray_ordering.mojo")
    comptime if module_selected["gpu_test_segmented_empty"]():
        tests.run_functions[gpu_test_segmented_empty.TEST_FUNCTIONS](
            "test/bvh/gpu/test_segmented_empty.mojo"
        )
    comptime if module_selected["gpu_test_spatial"]():
        tests.run_functions[gpu_test_spatial.TEST_FUNCTIONS](
            "test/bvh/gpu/test_spatial.mojo"
        )
    comptime if module_selected["gpu_test_spatial_block"]():
        tests.run_functions[gpu_test_spatial_block.TEST_FUNCTIONS](
            "test/bvh/gpu/test_spatial_block.mojo"
        )
    comptime if module_selected["gpu_test_spatial_bounds_parallel_updates"]():
        tests.run_functions[
            gpu_test_spatial_bounds_parallel_updates.TEST_FUNCTIONS
        ]("test/bvh/gpu/test_spatial_bounds_parallel_updates.mojo")
    comptime if module_selected["gpu_test_spatial_bounds_precision"]():
        tests.run_functions[gpu_test_spatial_bounds_precision.TEST_FUNCTIONS](
            "test/bvh/gpu/test_spatial_bounds_precision.mojo"
        )
    comptime if module_selected["gpu_test_spatial_device_updates"]():
        tests.run_functions[gpu_test_spatial_device_updates.TEST_FUNCTIONS](
            "test/bvh/gpu/test_spatial_device_updates.mojo"
        )
    comptime if module_selected["gpu_test_spatial_furthest_precision"]():
        tests.run_functions[gpu_test_spatial_furthest_precision.TEST_FUNCTIONS](
            "test/bvh/gpu/test_spatial_furthest_precision.mojo"
        )
    comptime if module_selected["gpu_test_spatial_gpu_geometry"]():
        tests.run_functions[gpu_test_spatial_gpu_geometry.TEST_FUNCTIONS](
            "test/bvh/gpu/test_spatial_gpu_geometry.mojo"
        )
    comptime if module_selected["gpu_test_spatial_mesh"]():
        tests.run_functions[gpu_test_spatial_mesh.TEST_FUNCTIONS](
            "test/bvh/gpu/test_spatial_mesh.mojo"
        )
    comptime if module_selected["gpu_test_spatial_nearest_precision"]():
        tests.run_functions[gpu_test_spatial_nearest_precision.TEST_FUNCTIONS](
            "test/bvh/gpu/test_spatial_nearest_precision.mojo"
        )
    comptime if module_selected["gpu_test_spatial_normal_sign_filter"]():
        tests.run_functions[gpu_test_spatial_normal_sign_filter.TEST_FUNCTIONS](
            "test/bvh/gpu/test_spatial_normal_sign_filter.mojo"
        )
    comptime if module_selected["gpu_test_spatial_parallel_refit"]():
        tests.run_functions[gpu_test_spatial_parallel_refit.TEST_FUNCTIONS](
            "test/bvh/gpu/test_spatial_parallel_refit.mojo"
        )
    comptime if module_selected["gpu_test_spatial_ray_precision"]():
        tests.run_functions[gpu_test_spatial_ray_precision.TEST_FUNCTIONS](
            "test/bvh/gpu/test_spatial_ray_precision.mojo"
        )
    comptime if module_selected["gpu_test_spatial_sphere_precision"]():
        tests.run_functions[gpu_test_spatial_sphere_precision.TEST_FUNCTIONS](
            "test/bvh/gpu/test_spatial_sphere_precision.mojo"
        )
    comptime if module_selected["gpu_test_spatial_subnormal_bounds"]():
        tests.run_functions[gpu_test_spatial_subnormal_bounds.TEST_FUNCTIONS](
            "test/bvh/gpu/test_spatial_subnormal_bounds.mojo"
        )
    comptime if module_selected["gpu_test_spatial_velocity_updates"]():
        tests.run_functions[gpu_test_spatial_velocity_updates.TEST_FUNCTIONS](
            "test/bvh/gpu/test_spatial_velocity_updates.mojo"
        )
    comptime if module_selected["gpu_test_spatial_winding_cache"]():
        tests.run_functions[gpu_test_spatial_winding_cache.TEST_FUNCTIONS](
            "test/bvh/gpu/test_spatial_winding_cache.mojo"
        )
    comptime if module_selected["gpu_test_tlas"]():
        tests.run_functions[
            gpu_test_tlas.TEST_FUNCTIONS, requires_accelerator=True
        ]("test/bvh/gpu/test_tlas.mojo")
    comptime if module_selected["gpu_test_tlas_visibility"]():
        tests.run_functions[gpu_test_tlas_visibility.TEST_FUNCTIONS](
            "test/bvh/gpu/test_tlas_visibility.mojo"
        )
    comptime if module_selected["gpu_test_triangle_shadow"]():
        tests.run_functions[
            gpu_test_triangle_shadow.TEST_FUNCTIONS, requires_accelerator=True
        ]("test/bvh/gpu/test_triangle_shadow.mojo")
    tests^.finish()
