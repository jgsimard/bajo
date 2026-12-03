"""Run the rt Mojo tests in one process."""

from test.runner import TestRunner, module_selected

import test.rt.cpu.test_bmw_materials as cpu_test_bmw_materials
import test.rt.cpu.test_coated_diffuse as cpu_test_coated_diffuse
import test.rt.cpu.test_coated_simd as cpu_test_coated_simd
import test.rt.cpu.test_cpu as cpu_test_cpu
import test.rt.cpu.test_delta_lights as cpu_test_delta_lights
import test.rt.cpu.test_environments as cpu_test_environments
import test.rt.gpu.test_environments_gpu as gpu_test_environments_gpu
import test.rt.cpu.test_rgb as cpu_test_rgb
import test.rt.cpu.test_dielectric as cpu_test_dielectric
import test.rt.cpu.test_opacity as cpu_test_opacity
import test.rt.cpu.test_texture_footprint as cpu_test_texture_footprint
import test.rt.cpu.test_specular_differentials as cpu_test_specular_differentials
import test.rt.cpu.test_texture_storage as cpu_test_texture_storage
import test.rt.cpu.test_coated_reflectance as cpu_test_coated_reflectance
import test.rt.cpu.test_emissive_bsdf as cpu_test_emissive_bsdf
import test.rt.cpu.test_film as cpu_test_film
import test.rt.cpu.test_image_output as cpu_test_image_output
import test.rt.cpu.test_filter as cpu_test_filter
import test.rt.cpu.test_spectra as cpu_test_spectra
import test.rt.cpu.test_spectral_transport as cpu_test_spectral_transport
import test.rt.cpu.test_crown as cpu_test_crown
import test.rt.cpu.test_gpu_material_layout as cpu_test_gpu_material_layout
import test.rt.cpu.test_gpu_path_continuation as cpu_test_gpu_path_continuation
import test.rt.cpu.test_gpu_spectral_state as cpu_test_gpu_spectral_state
import test.rt.cpu.test_instance_shading_simd as cpu_test_instance_shading_simd
import test.rt.cpu.test_packet_inputs as cpu_test_packet_inputs
import test.rt.cpu.test_packet_tiles as cpu_test_packet_tiles
import test.rt.cpu.test_sampling_simd as cpu_test_sampling_simd
import test.rt.cpu.test_scene_preparation as cpu_test_scene_preparation
import test.rt.cpu.test_scene_shapes as cpu_test_scene_shapes
import test.rt.cpu.test_wavefront_contract as cpu_test_wavefront_contract
import test.rt.gpu.test_bmw_materials_gpu as gpu_test_bmw_materials_gpu
import test.rt.gpu.test_bistro_gpu as gpu_test_bistro_gpu
import test.rt.gpu.test_delta_lights_gpu as gpu_test_delta_lights_gpu
import test.rt.gpu.test_opacity_gpu as gpu_test_opacity_gpu
import test.rt.gpu.test_texture_footprint_gpu as gpu_test_texture_footprint_gpu
import test.rt.gpu.test_specular_differentials_gpu as gpu_test_specular_differentials_gpu
import test.rt.gpu.test_texture_storage_gpu as gpu_test_texture_storage_gpu
import test.rt.gpu.test_emissive_bsdf_gpu as gpu_test_emissive_bsdf_gpu
import test.rt.gpu.test_film_gpu as gpu_test_film_gpu
import test.rt.gpu.test_filter_gpu as gpu_test_filter_gpu
import test.rt.gpu.test_spectra_gpu as gpu_test_spectra_gpu
import test.rt.gpu.test_spectral_transport_gpu as gpu_test_spectral_transport_gpu
import test.rt.gpu.test_zsobol_gpu as gpu_test_zsobol_gpu
import test.rt.gpu.test_coated_shading_gpu as gpu_test_coated_shading_gpu
import test.rt.gpu.test_crown_gpu as gpu_test_crown_gpu
import test.rt.gpu.test_cwbvh_call_gpu as gpu_test_cwbvh_call_gpu
import test.rt.gpu.test_delta_metal_gpu as gpu_test_delta_metal_gpu
import test.rt.gpu.test_gpu as gpu_test_gpu
import test.rt.gpu.test_launch_gpu as gpu_test_launch_gpu
import test.rt.gpu.test_primary_launch_gpu as gpu_test_primary_launch_gpu
import test.rt.gpu.test_ray_order_gpu as gpu_test_ray_order_gpu
import test.rt.gpu.test_target_capacity_gpu as gpu_test_target_capacity_gpu
import test.rt.gpu.test_wavefront_contract_gpu as gpu_test_wavefront_contract_gpu


def main() raises:
    var tests = TestRunner()
    comptime if module_selected["cpu_test_environments"]():
        tests.run_functions[cpu_test_environments.TEST_FUNCTIONS](
            "test/rt/cpu/test_environments.mojo"
        )
    comptime if module_selected["gpu_test_environments_gpu"]():
        tests.run_functions[gpu_test_environments_gpu.TEST_FUNCTIONS](
            "test/rt/gpu/test_environments_gpu.mojo"
        )
    comptime if module_selected["gpu_test_delta_lights_gpu"]():
        tests.run_functions[gpu_test_delta_lights_gpu.TEST_FUNCTIONS](
            "test/rt/gpu/test_delta_lights_gpu.mojo"
        )
    comptime if module_selected["cpu_test_delta_lights"]():
        tests.run_functions[cpu_test_delta_lights.TEST_FUNCTIONS](
            "test/rt/cpu/test_delta_lights.mojo"
        )
    comptime if module_selected["gpu_test_specular_differentials_gpu"]():
        tests.run_functions[gpu_test_specular_differentials_gpu.TEST_FUNCTIONS](
            "test/rt/gpu/test_specular_differentials_gpu.mojo"
        )
    comptime if module_selected["cpu_test_specular_differentials"]():
        tests.run_functions[cpu_test_specular_differentials.TEST_FUNCTIONS](
            "test/rt/cpu/test_specular_differentials.mojo"
        )
    comptime if module_selected["cpu_test_image_output"]():
        tests.run_functions[cpu_test_image_output.TEST_FUNCTIONS](
            "test/rt/cpu/test_image_output.mojo"
        )
    comptime if module_selected["cpu_test_rgb"]():
        tests.run_functions[cpu_test_rgb.TEST_FUNCTIONS](
            "test/rt/cpu/test_rgb.mojo"
        )
    comptime if module_selected["gpu_test_zsobol_gpu"]():
        tests.run_functions[gpu_test_zsobol_gpu.TEST_FUNCTIONS](
            "test/rt/gpu/test_zsobol_gpu.mojo"
        )
    comptime if module_selected["gpu_test_spectral_transport_gpu"]():
        tests.run_functions[gpu_test_spectral_transport_gpu.TEST_FUNCTIONS](
            "test/rt/gpu/test_spectral_transport_gpu.mojo"
        )
    comptime if module_selected["gpu_test_spectra_gpu"]():
        tests.run_functions[gpu_test_spectra_gpu.TEST_FUNCTIONS](
            "test/rt/gpu/test_spectra_gpu.mojo"
        )
    comptime if module_selected["cpu_test_spectral_transport"]():
        tests.run_functions[cpu_test_spectral_transport.TEST_FUNCTIONS](
            "test/rt/cpu/test_spectral_transport.mojo"
        )
    comptime if module_selected["cpu_test_spectra"]():
        tests.run_functions[cpu_test_spectra.TEST_FUNCTIONS](
            "test/rt/cpu/test_spectra.mojo"
        )
    comptime if module_selected["cpu_test_filter"]():
        tests.run_functions[cpu_test_filter.TEST_FUNCTIONS](
            "test/rt/cpu/test_filter.mojo"
        )
    comptime if module_selected["gpu_test_filter_gpu"]():
        tests.run_functions[gpu_test_filter_gpu.TEST_FUNCTIONS](
            "test/rt/gpu/test_filter_gpu.mojo"
        )
    comptime if module_selected["cpu_test_film"]():
        tests.run_functions[cpu_test_film.TEST_FUNCTIONS](
            "test/rt/cpu/test_film.mojo"
        )
    comptime if module_selected["gpu_test_film_gpu"]():
        tests.run_functions[gpu_test_film_gpu.TEST_FUNCTIONS](
            "test/rt/gpu/test_film_gpu.mojo"
        )
    comptime if module_selected["cpu_test_bmw_materials"]():
        tests.run_functions[cpu_test_bmw_materials.TEST_FUNCTIONS](
            "test/rt/cpu/test_bmw_materials.mojo"
        )
    comptime if module_selected["cpu_test_coated_diffuse"]():
        tests.run_functions[cpu_test_coated_diffuse.TEST_FUNCTIONS](
            "test/rt/cpu/test_coated_diffuse.mojo"
        )
    comptime if module_selected["cpu_test_coated_simd"]():
        tests.run_functions[cpu_test_coated_simd.TEST_FUNCTIONS](
            "test/rt/cpu/test_coated_simd.mojo"
        )
    comptime if module_selected["cpu_test_cpu"]():
        tests.run_functions[cpu_test_cpu.TEST_FUNCTIONS](
            "test/rt/cpu/test_cpu.mojo"
        )
    comptime if module_selected["cpu_test_dielectric"]():
        tests.run_functions[cpu_test_dielectric.TEST_FUNCTIONS](
            "test/rt/cpu/test_dielectric.mojo"
        )
    comptime if module_selected["cpu_test_opacity"]():
        tests.run_functions[cpu_test_opacity.TEST_FUNCTIONS](
            "test/rt/cpu/test_opacity.mojo"
        )
    comptime if module_selected["cpu_test_texture_footprint"]():
        tests.run_functions[cpu_test_texture_footprint.TEST_FUNCTIONS](
            "test/rt/cpu/test_texture_footprint.mojo"
        )
    comptime if module_selected["cpu_test_texture_storage"]():
        tests.run_functions[cpu_test_texture_storage.TEST_FUNCTIONS](
            "test/rt/cpu/test_texture_storage.mojo"
        )
    comptime if module_selected["cpu_test_coated_reflectance"]():
        tests.run_functions[cpu_test_coated_reflectance.TEST_FUNCTIONS](
            "test/rt/cpu/test_coated_reflectance.mojo"
        )
    comptime if module_selected["cpu_test_emissive_bsdf"]():
        tests.run_functions[cpu_test_emissive_bsdf.TEST_FUNCTIONS](
            "test/rt/cpu/test_emissive_bsdf.mojo"
        )
    comptime if module_selected["cpu_test_crown"]():
        tests.run_functions[cpu_test_crown.TEST_FUNCTIONS](
            "test/rt/cpu/test_crown.mojo"
        )
    comptime if module_selected["cpu_test_gpu_material_layout"]():
        tests.run_functions[cpu_test_gpu_material_layout.TEST_FUNCTIONS](
            "test/rt/cpu/test_gpu_material_layout.mojo"
        )
    comptime if module_selected["cpu_test_gpu_path_continuation"]():
        tests.run_functions[cpu_test_gpu_path_continuation.TEST_FUNCTIONS](
            "test/rt/cpu/test_gpu_path_continuation.mojo"
        )
    comptime if module_selected["cpu_test_gpu_spectral_state"]():
        tests.run_functions[cpu_test_gpu_spectral_state.TEST_FUNCTIONS](
            "test/rt/cpu/test_gpu_spectral_state.mojo"
        )
    comptime if module_selected["cpu_test_instance_shading_simd"]():
        tests.run_functions[cpu_test_instance_shading_simd.TEST_FUNCTIONS](
            "test/rt/cpu/test_instance_shading_simd.mojo"
        )
    comptime if module_selected["cpu_test_packet_inputs"]():
        tests.run_functions[cpu_test_packet_inputs.TEST_FUNCTIONS](
            "test/rt/cpu/test_packet_inputs.mojo"
        )
    comptime if module_selected["cpu_test_packet_tiles"]():
        tests.run_functions[cpu_test_packet_tiles.TEST_FUNCTIONS](
            "test/rt/cpu/test_packet_tiles.mojo"
        )
    comptime if module_selected["cpu_test_sampling_simd"]():
        tests.run_functions[cpu_test_sampling_simd.TEST_FUNCTIONS](
            "test/rt/cpu/test_sampling_simd.mojo"
        )
    comptime if module_selected["cpu_test_scene_preparation"]():
        tests.run_functions[cpu_test_scene_preparation.TEST_FUNCTIONS](
            "test/rt/cpu/test_scene_preparation.mojo"
        )
    comptime if module_selected["cpu_test_scene_shapes"]():
        tests.run_functions[cpu_test_scene_shapes.TEST_FUNCTIONS](
            "test/rt/cpu/test_scene_shapes.mojo"
        )
    comptime if module_selected["cpu_test_wavefront_contract"]():
        tests.run_functions[cpu_test_wavefront_contract.TEST_FUNCTIONS](
            "test/rt/cpu/test_wavefront_contract.mojo"
        )
    comptime if module_selected["gpu_test_opacity_gpu"]():
        tests.run_functions[gpu_test_opacity_gpu.TEST_FUNCTIONS](
            "test/rt/gpu/test_opacity_gpu.mojo"
        )
    comptime if module_selected["gpu_test_texture_footprint_gpu"]():
        tests.run_functions[gpu_test_texture_footprint_gpu.TEST_FUNCTIONS](
            "test/rt/gpu/test_texture_footprint_gpu.mojo"
        )
    comptime if module_selected["gpu_test_texture_storage_gpu"]():
        tests.run_functions[gpu_test_texture_storage_gpu.TEST_FUNCTIONS](
            "test/rt/gpu/test_texture_storage_gpu.mojo"
        )
    comptime if module_selected["gpu_test_emissive_bsdf_gpu"]():
        tests.run_functions[gpu_test_emissive_bsdf_gpu.TEST_FUNCTIONS](
            "test/rt/gpu/test_emissive_bsdf_gpu.mojo"
        )
    comptime if module_selected["gpu_test_bistro_gpu"]():
        tests.run_functions[gpu_test_bistro_gpu.TEST_FUNCTIONS](
            "test/rt/gpu/test_bistro_gpu.mojo"
        )
    comptime if module_selected["gpu_test_bmw_materials_gpu"]():
        tests.run_functions[gpu_test_bmw_materials_gpu.TEST_FUNCTIONS](
            "test/rt/gpu/test_bmw_materials_gpu.mojo"
        )
    comptime if module_selected["gpu_test_coated_shading_gpu"]():
        tests.run_functions[gpu_test_coated_shading_gpu.TEST_FUNCTIONS](
            "test/rt/gpu/test_coated_shading_gpu.mojo"
        )
    comptime if module_selected["gpu_test_crown_gpu"]():
        tests.run_functions[gpu_test_crown_gpu.TEST_FUNCTIONS](
            "test/rt/gpu/test_crown_gpu.mojo"
        )
    comptime if module_selected["gpu_test_cwbvh_call_gpu"]():
        tests.run_functions[gpu_test_cwbvh_call_gpu.TEST_FUNCTIONS](
            "test/rt/gpu/test_cwbvh_call_gpu.mojo"
        )
    comptime if module_selected["gpu_test_delta_metal_gpu"]():
        tests.run_functions[gpu_test_delta_metal_gpu.TEST_FUNCTIONS](
            "test/rt/gpu/test_delta_metal_gpu.mojo"
        )
    comptime if module_selected["gpu_test_gpu"]():
        tests.run_functions[gpu_test_gpu.TEST_FUNCTIONS](
            "test/rt/gpu/test_gpu.mojo"
        )
    comptime if module_selected["gpu_test_primary_launch_gpu"]():
        tests.run_functions[gpu_test_primary_launch_gpu.TEST_FUNCTIONS](
            "test/rt/gpu/test_primary_launch_gpu.mojo"
        )
    comptime if module_selected["gpu_test_ray_order_gpu"]():
        tests.run_functions[gpu_test_ray_order_gpu.TEST_FUNCTIONS](
            "test/rt/gpu/test_ray_order_gpu.mojo"
        )
    comptime if module_selected["gpu_test_target_capacity_gpu"]():
        tests.run_functions[gpu_test_target_capacity_gpu.TEST_FUNCTIONS](
            "test/rt/gpu/test_target_capacity_gpu.mojo"
        )
    comptime if module_selected["gpu_test_wavefront_contract_gpu"]():
        tests.run_functions[gpu_test_wavefront_contract_gpu.TEST_FUNCTIONS](
            "test/rt/gpu/test_wavefront_contract_gpu.mojo"
        )
    comptime if module_selected["gpu_test_launch_gpu"]():
        tests.run_functions[gpu_test_launch_gpu.TEST_FUNCTIONS](
            "test/rt/gpu/test_launch_gpu.mojo"
        )
    tests^.finish()
