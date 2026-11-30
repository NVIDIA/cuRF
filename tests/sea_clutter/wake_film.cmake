# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# The film elasticity axis of the sigma0 tables, the per-patch film, bubble and foam physics, and
# the mechanism over a sea with the wake fields (docs/explanation/simulation/physics/wake.md). Included at the end of
# tests/sea_clutter/CMakeLists.txt:
#   include(${CMAKE_CURRENT_SOURCE_DIR}/wake_film.cmake)
# Like every sea_clutter.* GPU test these hold RESOURCE_LOCK curf_gpu.

set(_sea_clutter_wake_film_study_reference
  "${CMAKE_CURRENT_SOURCE_DIR}/../../examples/simulation/scenarios/maritime/wake-sar/study/reference")

_sea_clutter_test_executable(curf_sea_clutter_wake_film_sigma0_test wake_film_sigma0_test.cu)
target_link_libraries(curf_sea_clutter_wake_film_sigma0_test PRIVATE curf_sea_clutter_physics cuRF::common)
target_include_directories(curf_sea_clutter_wake_film_sigma0_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
set_target_properties(curf_sea_clutter_wake_film_sigma0_test PROPERTIES CUDA_STANDARD 20 CUDA_STANDARD_REQUIRED YES)
# Check and its runtime budget in seconds.
foreach(entry IN ITEMS identity:20 axis:120 damped_statistics:40 bragg_closed_form:30 bubbles:20 foam:15
    band_order:10 same_spectrum:15 determinism:20 error_paths:10 published_contrasts:90)
  string(REPLACE ":" ";" _sea_clutter_wake_film_pair "${entry}")
  list(GET _sea_clutter_wake_film_pair 0 _sea_clutter_wake_film_check)
  list(GET _sea_clutter_wake_film_pair 1 _sea_clutter_wake_film_budget)
  add_test(NAME sea_clutter.wake_film.${_sea_clutter_wake_film_check}
    COMMAND curf_sea_clutter_wake_film_sigma0_test ${_sea_clutter_wake_film_check} "${_sea_clutter_wake_film_study_reference}")
  set_tests_properties(sea_clutter.wake_film.${_sea_clutter_wake_film_check} PROPERTIES
    RESOURCE_LOCK curf_gpu TIMEOUT 600 LABELS "sea_clutter;sea_clutter_wake_film"
    ENVIRONMENT "CURF_SHARED_PHYSICS_BUDGET_S=${_sea_clutter_wake_film_budget}")
endforeach()

# The unchanged axis check takes about 601 s on DGX Spark.
if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(aarch64|arm64)$")
  set_tests_properties(sea_clutter.wake_film.axis PROPERTIES TIMEOUT 1200)
endif()

_sea_clutter_test_executable(curf_sea_clutter_wake_film_mechanism_test wake_film_mechanism_test.cu)
target_link_libraries(curf_sea_clutter_wake_film_mechanism_test PRIVATE
  curf_sea_clutter_mechanism curf_sea_clutter_physics cuRF::runtime cuRF::common)
target_include_directories(curf_sea_clutter_wake_film_mechanism_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
set_target_properties(curf_sea_clutter_wake_film_mechanism_test PROPERTIES CUDA_STANDARD 20 CUDA_STANDARD_REQUIRED YES)
foreach(entry IN ITEMS requests:20 zero_identity:30 patch_film:30 foam_breakers:40 determinism:20 graph_capture:15)
  string(REPLACE ":" ";" _sea_clutter_wake_film_pair "${entry}")
  list(GET _sea_clutter_wake_film_pair 0 _sea_clutter_wake_film_check)
  list(GET _sea_clutter_wake_film_pair 1 _sea_clutter_wake_film_budget)
  add_test(NAME sea_clutter.wake_film.mechanism.${_sea_clutter_wake_film_check}
    COMMAND curf_sea_clutter_wake_film_mechanism_test ${_sea_clutter_wake_film_check})
  set_tests_properties(sea_clutter.wake_film.mechanism.${_sea_clutter_wake_film_check} PROPERTIES
    RESOURCE_LOCK curf_gpu TIMEOUT 600 LABELS "sea_clutter;sea_clutter_wake_film"
    ENVIRONMENT "CURF_SHARED_PHYSICS_BUDGET_S=${_sea_clutter_wake_film_budget}")
endforeach()
