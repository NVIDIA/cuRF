# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Checks of the land-clutter physics tables (land_physics) against
# an independent FP64 reference (reference.hpp). The tables and laws are described in
# docs/explanation/simulation/physics/land-clutter.md.

add_executable(curf_land_clutter_physics_test physics_test.cpp)
target_link_libraries(curf_land_clutter_physics_test PRIVATE cuRF::land_physics)
target_include_directories(curf_land_clutter_physics_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
target_compile_options(curf_land_clutter_physics_test PRIVATE -Wall -Wextra -Wpedantic)
set_target_properties(curf_land_clutter_physics_test PROPERTIES CXX_STANDARD 20 CXX_STANDARD_REQUIRED YES)

foreach(check IN ITEMS
    billingsley_table
    gamma_table
    preset_names
    band_selection
    band_refusals
    preset_curves
    transition_continuity
    monotone_curves
    worked_example
    constant_gamma
    user_table
    grazing_span
    internal_motion_formulas
    internal_motion_published
    internal_motion_refusals
    ac_velocity_host
    ac_velocity_guards
    nan_grazing
    lookup_bounds
    preset_default_distribution)
  add_test(NAME land_clutter.${check} COMMAND curf_land_clutter_physics_test ${check})
  set_tests_properties(land_clutter.${check} PROPERTIES TIMEOUT 120 LABELS land_clutter)
endforeach()

add_executable(curf_land_clutter_device_test device_test.cu device_tables.cpp)
target_link_libraries(curf_land_clutter_device_test PRIVATE cuRF::land_physics)
target_include_directories(curf_land_clutter_device_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
set_target_properties(curf_land_clutter_device_test PROPERTIES
  CUDA_STANDARD 20 CUDA_STANDARD_REQUIRED YES)
# Warnings on for both the host and the __device__ compilation of sigma0() and
# billingsley_ac_velocity(): GCC's -Wall -Wextra on the host pass, nvcc's own checks on
# the device pass.
target_compile_options(curf_land_clutter_device_test PRIVATE
  "$<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-Wall,-Wextra;--Wreorder;--Wdefault-stream-launch;-Xptxas=-warn-spills,-warn-lmem-usage>")

foreach(check IN ITEMS
    device_reflectivity
    device_ac_velocity
    device_upload_refusals
    device_nan_and_guards)
  add_test(NAME land_clutter.${check} COMMAND curf_land_clutter_device_test ${check})
  set_tests_properties(land_clutter.${check} PROPERTIES
    RESOURCE_LOCK curf_gpu TIMEOUT 300 LABELS land_clutter)
endforeach()

# Checks of the curf.land_clutter.clutter mechanism (src/simulator/plugins/land_clutter/stage and
# clutter).
add_executable(curf_land_clutter_mechanism_test mechanism_test.cpp)
target_link_libraries(curf_land_clutter_mechanism_test PRIVATE
  cuRF::land_clutter_core cuRF::config)
target_include_directories(curf_land_clutter_mechanism_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
target_compile_options(curf_land_clutter_mechanism_test PRIVATE -Wall -Wextra -Wpedantic)
set_target_properties(curf_land_clutter_mechanism_test PROPERTIES
  CXX_STANDARD 20 CXX_STANDARD_REQUIRED YES)

foreach(check IN ITEMS grid_counts auto_spacing refusals contract_info)
  add_test(NAME land_clutter.${check} COMMAND curf_land_clutter_mechanism_test ${check})
  set_tests_properties(land_clutter.${check} PROPERTIES TIMEOUT 300 LABELS land_clutter)
endforeach()
foreach(check IN ITEMS
    carrier_layout
    determinism
    default_distribution
    sigma0_per_terrain
    mean_power
    distribution_fit
    motion_autocorrelation
    motion_spectrum
    motion_off
    receive_span
    distribution_with_wind
    block_bounds)
  add_test(NAME land_clutter.${check} COMMAND curf_land_clutter_mechanism_test ${check})
  set_tests_properties(land_clutter.${check} PROPERTIES
    RESOURCE_LOCK curf_gpu TIMEOUT 900 LABELS land_clutter)
endforeach()

# The pipeline check runs curf-run from this build's installed SDK, like the
# physics_pipeline tests.
find_package(Python3 COMPONENTS Interpreter REQUIRED)
add_test(NAME physics.pipeline.land_clutter
  COMMAND ${Python3_EXECUTABLE} -m pytest -q -p no:cacheprovider
    ${CMAKE_CURRENT_SOURCE_DIR}/test_land_clutter_pipeline.py)
set_tests_properties(physics.pipeline.land_clutter PROPERTIES
  ENVIRONMENT "CURF_SDK=${CMAKE_INSTALL_PREFIX}"
  FIXTURES_REQUIRED physics_sdk RESOURCE_LOCK curf_gpu TIMEOUT 1800 LABELS physics)

# The example scenarios through curf-run (clutter-to-noise ratio
# against the radar-equation integral, receiver noise, MTI attenuation against the
# Billingsley spectrum, the airborne clutter ridge, minimal PD history).
add_test(NAME physics.pipeline.ground_clutter_examples
  COMMAND ${Python3_EXECUTABLE} -m pytest -q -s -p no:cacheprovider
    ${CMAKE_CURRENT_SOURCE_DIR}/test_ground_clutter_examples.py)
set_tests_properties(physics.pipeline.ground_clutter_examples PROPERTIES
  ENVIRONMENT "CURF_SDK=${CMAKE_INSTALL_PREFIX}"
  FIXTURES_REQUIRED physics_sdk RESOURCE_LOCK curf_gpu TIMEOUT 900 LABELS physics)
