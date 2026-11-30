# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Scenario files: expansion and error paths (no GPU), then composition of every
# example scenario through this build's installed curf-run --validate.
set(_curf_repository_root "${CMAKE_CURRENT_SOURCE_DIR}/../..")
cmake_path(NORMAL_PATH _curf_repository_root)

add_executable(curf_scenario_test expansion.cpp)
target_link_libraries(curf_scenario_test PRIVATE cuRF::scenario cuRF::strict_math)
target_compile_options(curf_scenario_test PRIVATE -Wall -Wextra -Wpedantic)
add_test(NAME scenario.expansion
  COMMAND curf_scenario_test "${_curf_repository_root}")

# The sealed plug-in loader needs the installed SDK; reuse the physics install fixture.
add_test(NAME scenario.compose
  COMMAND "${CMAKE_COMMAND}" "-DSDK=${CMAKE_INSTALL_PREFIX}"
    "-DROOT=${_curf_repository_root}" "-DWORK=${CMAKE_CURRENT_BINARY_DIR}/compose"
    -P "${CMAKE_CURRENT_SOURCE_DIR}/compose.cmake")
set_tests_properties(scenario.compose PROPERTIES
  FIXTURES_REQUIRED physics_sdk RESOURCE_LOCK curf_gpu TIMEOUT 300)
# Plausibility warnings and the zero-length-leg refusal at --validate.
add_test(NAME scenario.plausibility
  COMMAND "${CMAKE_COMMAND}" "-DSDK=${CMAKE_INSTALL_PREFIX}"
    "-DROOT=${_curf_repository_root}" "-DWORK=${CMAKE_CURRENT_BINARY_DIR}/plausibility"
    -P "${CMAKE_CURRENT_SOURCE_DIR}/plausibility.cmake")
set_tests_properties(scenario.plausibility PROPERTIES
  FIXTURES_REQUIRED physics_sdk RESOURCE_LOCK curf_gpu TIMEOUT 300)

# An FD SAR scenario run end to end with the expander's default reference setup limits: the
# sea-clutter SAR example's 32 m case, whose raw directory docs/reference/simulation/scenario.md quotes.
add_test(NAME scenario.sea_sar_run
  COMMAND "${CMAKE_COMMAND}" "-DSDK=${CMAKE_INSTALL_PREFIX}"
    "-DROOT=${_curf_repository_root}" "-DWORK=${CMAKE_CURRENT_BINARY_DIR}/sea_sar_run"
    -P "${CMAKE_CURRENT_SOURCE_DIR}/sea_sar_run.cmake")
set_tests_properties(scenario.sea_sar_run PROPERTIES
  FIXTURES_REQUIRED physics_sdk RESOURCE_LOCK curf_gpu TIMEOUT 300)

# The sea-clutter SAR example's case x-ss3-upwind-vv, with a 32 m patch region and at its
# documented size, written by sea_example_case.py (the example's own sar_case.py steps) with
# this build's curf-run: the example's pipeline and the same collection as a scenario with a
# `sea` section. tests/simulator (simulator.sea.example_script, simulator.sea.full_size) reads
# them too.
find_package(Python3 COMPONENTS Interpreter REQUIRED)
set(CURF_SEA_EXAMPLE_CASES "${PROJECT_BINARY_DIR}/tests/scenario/sea_example")
add_test(NAME scenario.sea_example_cases
  COMMAND "${CMAKE_COMMAND}" "-DPYTHON=${Python3_EXECUTABLE}" "-DRUNNER=$<TARGET_FILE:curf_run>"
    "-DROOT=${_curf_repository_root}" "-DWORK=${CURF_SEA_EXAMPLE_CASES}"
    -P "${CMAKE_CURRENT_SOURCE_DIR}/sea_example_cases.cmake")
set_tests_properties(scenario.sea_example_cases PROPERTIES
  FIXTURES_SETUP sea_example_cases TIMEOUT 300)
# The sea scenario's expansion against the example's own pipeline, for both cases, and the
# scenario file of simulator.sea.example against the 32 m case's.
add_test(NAME scenario.sea_example
  COMMAND curf_scenario_test "${_curf_repository_root}" --sea-example
    "${CURF_SEA_EXAMPLE_CASES}/x-ss3-upwind-vv-32m"
    "${_curf_repository_root}/tests/simulator/sea_x_ss3_32m.yaml")
# Run from the repository root, as the fixture expands the scenarios: their relative output.dir
# resolves the same way.
set_tests_properties(scenario.sea_example PROPERTIES
  FIXTURES_REQUIRED sea_example_cases TIMEOUT 120
  WORKING_DIRECTORY "${_curf_repository_root}")
add_test(NAME scenario.sea_example_full
  COMMAND curf_scenario_test "${_curf_repository_root}" --sea-example
    "${CURF_SEA_EXAMPLE_CASES}/x-ss3-upwind-vv")
set_tests_properties(scenario.sea_example_full PROPERTIES
  FIXTURES_REQUIRED sea_example_cases TIMEOUT 120
  WORKING_DIRECTORY "${_curf_repository_root}")

# The wake SAR example's case fdr7-u7-xvv30, with a 96 m patch region and at its documented size,
# written by wake_example_case.py (the example's own w5.py steps) with this build's curf-run:
# the example's pipeline and the same collection as a scenario with `sea`, `kinematics`, `meshes`
# and `wakes`. tests/simulator (simulator.wakes.example) reads the 96 m case too.
set(CURF_WAKE_EXAMPLE_CASES "${PROJECT_BINARY_DIR}/tests/scenario/wake_example")
add_test(NAME scenario.wake_example_cases
  COMMAND "${CMAKE_COMMAND}" "-DPYTHON=${Python3_EXECUTABLE}" "-DRUNNER=$<TARGET_FILE:curf_run>"
    "-DROOT=${_curf_repository_root}" "-DWORK=${CURF_WAKE_EXAMPLE_CASES}"
    -P "${CMAKE_CURRENT_SOURCE_DIR}/wake_example_cases.cmake")
set_tests_properties(scenario.wake_example_cases PROPERTIES
  FIXTURES_SETUP wake_example_cases TIMEOUT 300)
# The wake scenario's expansion against the example's own pipeline, for both cases.
foreach(name IN ITEMS fdr7-u7-xvv30-96m fdr7-u7-xvv30)
  add_test(NAME scenario.wake_example.${name}
    COMMAND curf_scenario_test "${_curf_repository_root}" --wake-example
      "${CURF_WAKE_EXAMPLE_CASES}/${name}")
  set_tests_properties(scenario.wake_example.${name} PROPERTIES
    FIXTURES_REQUIRED wake_example_cases TIMEOUT 120
    WORKING_DIRECTORY "${_curf_repository_root}")
endforeach()

# Runs of the ship-sea SAR example (ship_sea_case.py, the example's own ss5.py steps) with this
# build's curf-run: the pose run p-ss3-30-up with a 20 s record and at its documented size,
# and the SAR run c-ss3-30-up-rest with a 128 m patch region and its scenario. tests/simulator
# (simulator.seakeeping.pose, pose_full and example) reads them.
set(CURF_SHIP_SEA_CASES "${PROJECT_BINARY_DIR}/tests/scenario/ship_sea")
add_test(NAME scenario.ship_sea_cases
  COMMAND "${CMAKE_COMMAND}" "-DPYTHON=${Python3_EXECUTABLE}" "-DRUNNER=$<TARGET_FILE:curf_run>"
    "-DROOT=${_curf_repository_root}" "-DWORK=${CURF_SHIP_SEA_CASES}"
    -P "${CMAKE_CURRENT_SOURCE_DIR}/ship_sea_cases.cmake")
set_tests_properties(scenario.ship_sea_cases PROPERTIES
  FIXTURES_SETUP ship_sea_cases TIMEOUT 300)
