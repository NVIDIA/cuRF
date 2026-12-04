# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
add_executable(curf_scatterer_table_format_test format.cpp)
target_link_libraries(curf_scatterer_table_format_test PRIVATE cuRF::scatterer_table)
set_target_properties(curf_scatterer_table_format_test PROPERTIES
  CXX_STANDARD 20 CXX_STANDARD_REQUIRED YES CXX_EXTENSIONS NO)
add_test(NAME scatterer_table.format COMMAND curf_scatterer_table_format_test
  "${CMAKE_CURRENT_BINARY_DIR}/format-scratch")
set_tests_properties(scatterer_table.format PROPERTIES TIMEOUT 30)

# The baker (tools/curf_bake_scatterers) is built only with the complex-scene solvers (OptiX).
if(TARGET curf_bake_scatterers_core)
  add_executable(curf_scatterer_table_bake_merge_test bake_merge.cpp)
  target_link_libraries(curf_scatterer_table_bake_merge_test PRIVATE curf_bake_scatterers_core)
  set_target_properties(curf_scatterer_table_bake_merge_test PROPERTIES
    CXX_STANDARD 20 CXX_STANDARD_REQUIRED YES CXX_EXTENSIONS NO)
  add_test(NAME scatterer_table.bake_merge COMMAND curf_scatterer_table_bake_merge_test)
  set_tests_properties(scatterer_table.bake_merge PROPERTIES TIMEOUT 30)

  add_executable(curf_scatterer_table_bake_test bake.cpp)
  target_link_libraries(curf_scatterer_table_bake_test PRIVATE curf_bake_scatterers_core)
  set_target_properties(curf_scatterer_table_bake_test PROPERTIES
    CXX_STANDARD 20 CXX_STANDARD_REQUIRED YES CXX_EXTENSIONS NO)
  add_test(NAME scatterer_table.bake COMMAND curf_scatterer_table_bake_test
    "${CMAKE_CURRENT_BINARY_DIR}/bake-scratch")
  set_tests_properties(scatterer_table.bake PROPERTIES TIMEOUT 600 RESOURCE_LOCK curf_gpu)
endif()
