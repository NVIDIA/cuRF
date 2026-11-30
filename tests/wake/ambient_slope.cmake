# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# wake.ambient_slope.*: breakers placed by the ambient sea's slope.
# Included at the end of tests/wake/CMakeLists.txt, after kelvin.cmake and calibration.cmake, whose
# helpers (kelvin_support.hpp, calm_sea.cu) it reuses:
#   include(${CMAKE_CURRENT_SOURCE_DIR}/ambient_slope.cmake)
# - wake.ambient_slope.contract: host only (the EnvField bit).
# - wake.ambient_slope.<check>: the ambient-slope field of curf.wake.vessels through the built plug-ins.
# - wake.ambient_slope.clutter_twin: the sea-clutter mechanism library over the built wake plug-in against
#   the bare sea twin; it reuses the sea-clutter test harness by include.
# The sea-clutter checks of the ambient slope are registered from tests/sea_clutter/ambient_slope.cmake.

add_executable(curf_wake_ambient_slope_test ambient_slope_test.cpp ambient_layer.cu calm_sea.cu)
target_link_libraries(curf_wake_ambient_slope_test PRIVATE cuRF::ocean_surface_core cuRF::runtime)
target_include_directories(curf_wake_ambient_slope_test PRIVATE
  "${CMAKE_CURRENT_SOURCE_DIR}" "${CMAKE_CURRENT_SOURCE_DIR}/../ocean_surface")
set_target_properties(curf_wake_ambient_slope_test PROPERTIES
  CXX_STANDARD 20 CXX_STANDARD_REQUIRED YES CUDA_STANDARD 20 CUDA_STANDARD_REQUIRED YES)
add_dependencies(curf_wake_ambient_slope_test curf_wake_plugin curf_ocean_surface_plugin)

add_test(NAME wake.ambient_slope.contract COMMAND curf_wake_ambient_slope_test contract)
set_tests_properties(wake.ambient_slope.contract PROPERTIES
  TIMEOUT 60 LABELS "wake;wake_ambient_slope" ENVIRONMENT "CURF_AMBIENT_SLOPE_BUDGET_S=5")

# Check and its runtime budget in seconds.
foreach(entry IN ITEMS fields:20 copy:30 stacked:30 grid:20 capture:15)
  string(REPLACE ":" ";" _wake_ambient_slope_pair "${entry}")
  list(GET _wake_ambient_slope_pair 0 _wake_ambient_slope_check)
  list(GET _wake_ambient_slope_pair 1 _wake_ambient_slope_budget)
  add_test(NAME wake.ambient_slope.${_wake_ambient_slope_check}
    COMMAND $<TARGET_FILE:curf_wake_ambient_slope_test> ${_wake_ambient_slope_check}
      $<TARGET_FILE:curf_ocean_surface_plugin> $<TARGET_FILE:curf_wake_plugin>)
  set_tests_properties(wake.ambient_slope.${_wake_ambient_slope_check} PROPERTIES
    RESOURCE_LOCK curf_gpu TIMEOUT 600 LABELS "wake;wake_ambient_slope"
    ENVIRONMENT "CURF_AMBIENT_SLOPE_BUDGET_S=${_wake_ambient_slope_budget}")
endforeach()

# The sea-clutter mechanism (its static library, as the sea-clutter tests link it) over the
# wake plug-in against the bare sea twin.
add_executable(curf_wake_ambient_slope_clutter_test ambient_slope_clutter_test.cu)
target_link_libraries(curf_wake_ambient_slope_clutter_test PRIVATE
  curf_sea_clutter_mechanism curf_sea_clutter_physics cuRF::runtime cuRF::common cuRF::internal)
target_include_directories(curf_wake_ambient_slope_clutter_test PRIVATE
  "${CMAKE_CURRENT_SOURCE_DIR}" "${CMAKE_CURRENT_SOURCE_DIR}/../sea_clutter")
set_target_properties(curf_wake_ambient_slope_clutter_test PROPERTIES
  CXX_STANDARD 20 CXX_STANDARD_REQUIRED YES CUDA_STANDARD 20 CUDA_STANDARD_REQUIRED YES)
add_dependencies(curf_wake_ambient_slope_clutter_test curf_wake_plugin)
add_test(NAME wake.ambient_slope.clutter_twin
  COMMAND $<TARGET_FILE:curf_wake_ambient_slope_clutter_test>
    $<TARGET_FILE:curf_wake_plugin>)
set_tests_properties(wake.ambient_slope.clutter_twin PROPERTIES
  RESOURCE_LOCK curf_gpu TIMEOUT 600 LABELS "wake;wake_ambient_slope" ENVIRONMENT "CURF_AMBIENT_SLOPE_BUDGET_S=60")
