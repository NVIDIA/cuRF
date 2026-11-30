# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# wake.calibration.*: the global Kelvin amplitude calibration (docs/explanation/simulation/physics/wake.md).
# Included at the end of tests/wake/CMakeLists.txt, after kelvin.cmake, whose helpers
# (kelvin_support.hpp, calm_sea.cu) and asset path it reuses:
#   include(${CMAKE_CURRENT_SOURCE_DIR}/calibration.cmake)
# - wake.calibration.<check>: the GPU checks through the built plug-ins. real_hulls loads the
#   tug.

add_executable(curf_wake_calibration_test calibration_test.cpp calm_sea.cu)
target_link_libraries(curf_wake_calibration_test PRIVATE cuRF::ocean_surface_core cuRF::runtime)
target_include_directories(curf_wake_calibration_test PRIVATE
  "${CMAKE_CURRENT_SOURCE_DIR}" "${CMAKE_CURRENT_SOURCE_DIR}/../ocean_surface")
set_target_properties(curf_wake_calibration_test PROPERTIES
  CXX_STANDARD 20 CXX_STANDARD_REQUIRED YES CUDA_STANDARD 20 CUDA_STANDARD_REQUIRED YES)
add_dependencies(curf_wake_calibration_test curf_wake_plugin curf_ocean_surface_plugin)

# Check and its runtime budget in seconds.
foreach(entry IN ITEMS linearity:30 schema:10 block_coefficient:15 warnings:15 real_hulls:15)
  string(REPLACE ":" ";" _wake_calibration_pair "${entry}")
  list(GET _wake_calibration_pair 0 _wake_calibration_check)
  list(GET _wake_calibration_pair 1 _wake_calibration_budget)
  add_test(NAME wake.calibration.${_wake_calibration_check}
    COMMAND $<TARGET_FILE:curf_wake_calibration_test> ${_wake_calibration_check}
      $<TARGET_FILE:curf_ocean_surface_plugin> $<TARGET_FILE:curf_wake_plugin> "${_wake_kelvin_assets}")
  set_tests_properties(wake.calibration.${_wake_calibration_check} PROPERTIES
    RESOURCE_LOCK curf_gpu TIMEOUT 600 LABELS "wake;wake_calibration"
    ENVIRONMENT "CURF_CALIBRATION_BUDGET_S=${_wake_calibration_budget}")
endforeach()
