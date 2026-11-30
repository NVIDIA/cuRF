# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# X-band breaking calibrated at C band (docs/explanation/simulation/physics/sea-clutter.md, "Calibration to the
# empirical mean"). Included at the end of tests/sea_clutter/CMakeLists.txt:
#   include(${CMAKE_CURRENT_SOURCE_DIR}/clean_sea_x.cmake)
# Host checks on the FP64 reference (no GPU), and GPU checks of the tables (RESOURCE_LOCK
# curf_gpu). Each entry is check:budget, the
# runtime budget in seconds; the ctest TIMEOUT is twice it.

_sea_clutter_test_executable(curf_sea_clutter_clean_sea_x_reference_test clean_sea_x_reference_test.cpp)
# Its repeated calibration evaluations assert exact factor identity. Match the
# production tables' separate multiply/add rounding on FMA-capable ARM hosts.
target_link_libraries(curf_sea_clutter_clean_sea_x_reference_test PRIVATE cuRF::strict_math)
target_include_directories(curf_sea_clutter_clean_sea_x_reference_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
foreach(entry IN ITEMS carried_level:60 carried_split:90 tsx_polarization:60 x_resolution:60 dark_wake_report:30 factor_condition:60)
  string(REPLACE ":" ";" _sea_clutter_x_pair "${entry}")
  list(GET _sea_clutter_x_pair 0 _sea_clutter_x_check)
  list(GET _sea_clutter_x_pair 1 _sea_clutter_x_budget)
  math(EXPR _sea_clutter_x_timeout "2 * ${_sea_clutter_x_budget}")
  add_test(NAME sea_clutter.clean_sea_x.${_sea_clutter_x_check}
    COMMAND curf_sea_clutter_clean_sea_x_reference_test ${_sea_clutter_x_check})
  set_tests_properties(sea_clutter.clean_sea_x.${_sea_clutter_x_check} PROPERTIES
    TIMEOUT ${_sea_clutter_x_timeout} LABELS "sea_clutter;sea_clutter_clean_sea_x")
endforeach()

_sea_clutter_test_executable(curf_sea_clutter_clean_sea_x_tables_test clean_sea_x_tables_test.cu)
target_link_libraries(curf_sea_clutter_clean_sea_x_tables_test PRIVATE curf_sea_clutter_physics)
target_include_directories(curf_sea_clutter_clean_sea_x_tables_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
set_target_properties(curf_sea_clutter_clean_sea_x_tables_test PROPERTIES CUDA_STANDARD 20 CUDA_STANDARD_REQUIRED YES)
foreach(entry IN ITEMS x_nodes:120)
  string(REPLACE ":" ";" _sea_clutter_x_pair "${entry}")
  list(GET _sea_clutter_x_pair 0 _sea_clutter_x_check)
  list(GET _sea_clutter_x_pair 1 _sea_clutter_x_budget)
  math(EXPR _sea_clutter_x_timeout "2 * ${_sea_clutter_x_budget}")
  add_test(NAME sea_clutter.clean_sea_x.${_sea_clutter_x_check}
    COMMAND curf_sea_clutter_clean_sea_x_tables_test ${_sea_clutter_x_check})
  set_tests_properties(sea_clutter.clean_sea_x.${_sea_clutter_x_check} PROPERTIES
    RESOURCE_LOCK curf_gpu TIMEOUT ${_sea_clutter_x_timeout} LABELS "sea_clutter;sea_clutter_clean_sea_x")
endforeach()
