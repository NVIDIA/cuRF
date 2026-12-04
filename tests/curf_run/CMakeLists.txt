# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# curf-run behavior seen from the command line: one test per case of check.cmake,
# each run with this build's installed SDK and plug-ins.
set(_curf_repository_root "${CMAKE_CURRENT_SOURCE_DIR}/../..")
cmake_path(NORMAL_PATH _curf_repository_root)

# Cases that stop before preparation.
foreach(case IN ITEMS planning_contract memory_plan_unknown_key missing_plugin
    derived_run_context describe_slots validate_configure validate_no_cuda
    range_doppler_channels detection_writer_bare_map describe_defaults)
  add_test(NAME curf_run.${case}
    COMMAND "${CMAKE_COMMAND}" "-DSDK=${CMAKE_INSTALL_PREFIX}" "-DROOT=${_curf_repository_root}"
      "-DWORK=${CMAKE_CURRENT_BINARY_DIR}/${case}" "-DCASE=${case}"
      -P "${CMAKE_CURRENT_SOURCE_DIR}/check.cmake")
  set_tests_properties(curf_run.${case} PROPERTIES FIXTURES_REQUIRED physics_sdk TIMEOUT 120)
endforeach()

# Without the OptiX headers the complex-scene plug-in runs scatterer tables only: a mesh for a
# solver is refused, with a message naming the OptiX build.
if(NOT TARGET cuRF::complex_scene_core)
  add_test(NAME curf_run.meshes_without_solvers
    COMMAND "${CMAKE_COMMAND}" "-DSDK=${CMAKE_INSTALL_PREFIX}" "-DROOT=${_curf_repository_root}"
      "-DWORK=${CMAKE_CURRENT_BINARY_DIR}/meshes_without_solvers" "-DCASE=meshes_without_solvers"
      -P "${CMAKE_CURRENT_SOURCE_DIR}/check.cmake")
  set_tests_properties(curf_run.meshes_without_solvers PROPERTIES
    FIXTURES_REQUIRED physics_sdk TIMEOUT 120)
endif()

# Shipped configs satisfy --json-schema in their stage and model entries. The
# custom-cfar configs need the example plug-in that custom_cfar.build installs
# (tests/custom_cfar).
find_package(Python3 COMPONENTS Interpreter REQUIRED)
cmake_path(GET CMAKE_BINARY_DIR FILENAME _curf_build_name)
add_test(NAME curf_run.schema_conformance
  COMMAND ${Python3_EXECUTABLE} -I "${CMAKE_CURRENT_SOURCE_DIR}/schema_conformance.py"
    "${CMAKE_INSTALL_PREFIX}" "${_curf_repository_root}"
    "${_curf_repository_root}/examples/simulation/plugins/custom-cfar/data/output/ctest-${_curf_build_name}/install/lib/curf/plugins"
    "${CMAKE_CURRENT_BINARY_DIR}/schema_conformance")
set_tests_properties(curf_run.schema_conformance PROPERTIES
  FIXTURES_REQUIRED "physics_sdk;custom_cfar_plugin" TIMEOUT 300)

# SIGINT and SIGTERM during a paced --overlap run exit 130 (interrupt.py).
add_test(NAME curf_run.interrupt
  COMMAND ${Python3_EXECUTABLE} -I "${CMAKE_CURRENT_SOURCE_DIR}/interrupt.py"
    "${CMAKE_INSTALL_PREFIX}" "${_curf_repository_root}"
    "${CMAKE_CURRENT_BINARY_DIR}/interrupt")
set_tests_properties(curf_run.interrupt PROPERTIES
  FIXTURES_REQUIRED physics_sdk RESOURCE_LOCK curf_gpu TIMEOUT 300)

# --validate refuses the custom-cfar example's out-of-range fa_prob.
add_test(NAME curf_run.validate_custom_cfar
  COMMAND "${CMAKE_COMMAND}" "-DSDK=${CMAKE_INSTALL_PREFIX}" "-DROOT=${_curf_repository_root}"
    "-DWORK=${CMAKE_CURRENT_BINARY_DIR}/validate_custom_cfar" "-DCASE=validate_custom_cfar"
    "-DEXAMPLE_PLUGINS=${_curf_repository_root}/examples/simulation/plugins/custom-cfar/data/output/ctest-${_curf_build_name}/install/lib/curf/plugins"
    -P "${CMAKE_CURRENT_SOURCE_DIR}/check.cmake")
set_tests_properties(curf_run.validate_custom_cfar PROPERTIES
  FIXTURES_REQUIRED "physics_sdk;custom_cfar_plugin" TIMEOUT 120)

# Cases that run a pipeline on the GPU.
set(_curf_run_gpu_cases block_writer_parents unplanned_persistent memory_plan_flag
  memory_plan_latency memory_plan_sort_storage plugin_refusal)
foreach(case IN LISTS _curf_run_gpu_cases)
  add_test(NAME curf_run.${case}
    COMMAND "${CMAKE_COMMAND}" "-DSDK=${CMAKE_INSTALL_PREFIX}" "-DROOT=${_curf_repository_root}"
      "-DWORK=${CMAKE_CURRENT_BINARY_DIR}/${case}" "-DCASE=${case}"
      -P "${CMAKE_CURRENT_SOURCE_DIR}/check.cmake")
  set_tests_properties(curf_run.${case} PROPERTIES
    FIXTURES_REQUIRED physics_sdk RESOURCE_LOCK curf_gpu TIMEOUT 300)
endforeach()
