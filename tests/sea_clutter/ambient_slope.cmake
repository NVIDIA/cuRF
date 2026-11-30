# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# The sea-clutter mechanism places its breakers by the ambient sea's slope (kEnvAmbientSlope)
# when the sea provides it (docs/explanation/simulation/physics/wake.md). Included at the end of
# tests/sea_clutter/CMakeLists.txt, after wake_film.cmake (whose harness wake_film_support.hpp it reuses):
#   include(${CMAKE_CURRENT_SOURCE_DIR}/ambient_slope.cmake)
# Like every sea_clutter.* GPU test these hold RESOURCE_LOCK curf_gpu.

_sea_clutter_test_executable(curf_sea_clutter_ambient_slope_mechanism_test ambient_slope_mechanism_test.cu)
target_link_libraries(curf_sea_clutter_ambient_slope_mechanism_test PRIVATE
  curf_sea_clutter_mechanism curf_sea_clutter_physics cuRF::runtime cuRF::common)
target_include_directories(curf_sea_clutter_ambient_slope_mechanism_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
set_target_properties(curf_sea_clutter_ambient_slope_mechanism_test PROPERTIES CUDA_STANDARD 20 CUDA_STANDARD_REQUIRED YES)
# Check and its runtime budget in seconds.
foreach(entry IN ITEMS requests:20 identity:30 ambient_places:40 mean_fraction:40 graph_capture:15)
  string(REPLACE ":" ";" _sea_clutter_ambient_slope_pair "${entry}")
  list(GET _sea_clutter_ambient_slope_pair 0 _sea_clutter_ambient_slope_check)
  list(GET _sea_clutter_ambient_slope_pair 1 _sea_clutter_ambient_slope_budget)
  add_test(NAME sea_clutter.ambient_slope.mechanism.${_sea_clutter_ambient_slope_check}
    COMMAND curf_sea_clutter_ambient_slope_mechanism_test ${_sea_clutter_ambient_slope_check})
  set_tests_properties(sea_clutter.ambient_slope.mechanism.${_sea_clutter_ambient_slope_check} PROPERTIES
    RESOURCE_LOCK curf_gpu TIMEOUT 600 LABELS "sea_clutter;sea_clutter_ambient_slope"
    ENVIRONMENT "CURF_AMBIENT_SLOPE_BUDGET_S=${_sea_clutter_ambient_slope_budget}")
endforeach()
