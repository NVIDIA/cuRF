# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# The custom-cfar example plug-in (examples/simulation/plugins/custom-cfar): a third-party
# CFAR stage swapped in for the shipped one and a gate stage added after it.
# It is built out of tree against this build's installed SDK, then its pipeline
# runs are checked against the scene geometry.
find_package(Python3 COMPONENTS Interpreter REQUIRED)
set(_curf_repository_root "${CMAKE_CURRENT_SOURCE_DIR}/../..")
cmake_path(NORMAL_PATH _curf_repository_root)
set(_custom_cfar_source "${_curf_repository_root}/examples/simulation/plugins/custom-cfar")

cmake_path(GET CMAKE_BINARY_DIR FILENAME _curf_build_name)
string(REPLACE ";" ":" _curf_dependency_path "${CMAKE_PREFIX_PATH}")
set(_custom_cfar_work "${_custom_cfar_source}/data/output/ctest-${_curf_build_name}")

# The sealed plug-in loader needs absolute RUNPATHs, so both tests use this
# build's installed SDK. physics.pipeline.install (tests/physics_pipeline)
# installs it once as the physics_sdk fixture.
add_test(NAME custom_cfar.build
  COMMAND "${CMAKE_COMMAND}" "-DSDK=${CMAKE_INSTALL_PREFIX}" "-DSOURCE=${_custom_cfar_source}"
    "-DWORK=${_custom_cfar_work}" "-DPREFIX_PATH=${_curf_dependency_path}"
    "-DPLUGIN_FILE=libcustom_cfar_plugin.so:libcustom_cfar_override_plugin.so"
    "-DCXX=${CMAKE_CXX_COMPILER}" "-DCUDA_HOST=${CMAKE_CXX_COMPILER}"
    "-DGENERATOR=${CMAKE_GENERATOR}" "-DMAKE_PROGRAM=${CMAKE_MAKE_PROGRAM}"
    -P "${CMAKE_CURRENT_SOURCE_DIR}/../support/build_sdk_plugin.cmake")
set_tests_properties(custom_cfar.build PROPERTIES
  FIXTURES_REQUIRED physics_sdk FIXTURES_SETUP custom_cfar_plugin TIMEOUT 600 LABELS custom_cfar)

add_test(NAME custom_cfar.runs
  COMMAND ${Python3_EXECUTABLE} -I "${CMAKE_CURRENT_SOURCE_DIR}/run_example.py"
    "${CMAKE_INSTALL_PREFIX}" "${_custom_cfar_source}" "${_custom_cfar_work}")
set_tests_properties(custom_cfar.runs PROPERTIES
  FIXTURES_REQUIRED "physics_sdk;custom_cfar_plugin" RESOURCE_LOCK curf_gpu TIMEOUT 600
  LABELS custom_cfar)
