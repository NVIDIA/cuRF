# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Seakeeping and the one-sea rule with a vessel wake, included at the end of this directory's
# CMakeLists.txt (it uses Python3 found there):
# - wake.seakeeping.*: curf.simulation.platform.seakeeping implements IBaseKinematics and refuses a
#   wake (any IEnvironmentLayer) as its sea, with the plug-ins of the installed SDK
#   (physics_sdk fixture) and the test models of tests/wake/fakes.hpp;
# - wake.one_sea.*: the one-sea rule with wake layers in scene_sbr and sea clutter,
#   pytest -k selections of test_wake_one_sea.py; the pipeline groups run curf-run from the
#   installed SDK; wake.one_sea.setup is host only.

add_executable(curf_wake_seakeeping_test wake_seakeeping_test.cpp)
target_link_libraries(curf_wake_seakeeping_test PRIVATE
  cuRF::ocean_surface_core cuRF::runtime)
target_include_directories(curf_wake_seakeeping_test PRIVATE
  "${CMAKE_CURRENT_SOURCE_DIR}/../wake" "${CMAKE_CURRENT_SOURCE_DIR}/../ocean_surface")
set_target_properties(curf_wake_seakeeping_test PROPERTIES
  CXX_STANDARD 20 CXX_STANDARD_REQUIRED YES)
add_dependencies(curf_wake_seakeeping_test
  curf_ocean_surface_plugin curf_simulation_plugin curf_wake_plugin)
set(_wake_seakeeping_sdk_plugins "${CMAKE_INSTALL_PREFIX}/lib/curf/plugins")
foreach(check IN ITEMS base_kinematics refuses_wake refuses_layer)
  add_test(NAME wake.seakeeping.${check}
    COMMAND $<TARGET_FILE:curf_wake_seakeeping_test> ${check}
      "${_wake_seakeeping_sdk_plugins}/libcurf_ocean_surface_plugin.so"
      "${_wake_seakeeping_sdk_plugins}/libcurf_simulation_plugin.so"
      "${_wake_seakeeping_sdk_plugins}/libcurf_wake_plugin.so")
  set_tests_properties(wake.seakeeping.${check} PROPERTIES
    FIXTURES_REQUIRED physics_sdk RESOURCE_LOCK curf_gpu TIMEOUT 600 LABELS wake)
endforeach()

set(_wake_one_sea "${CMAKE_CURRENT_SOURCE_DIR}/test_wake_one_sea.py")
add_test(NAME wake.one_sea.setup
  COMMAND ${Python3_EXECUTABLE} -m pytest -q -p no:cacheprovider ${_wake_one_sea} -k test_setup_)
set_tests_properties(wake.one_sea.setup PROPERTIES TIMEOUT 600 LABELS wake)
foreach(check IN ITEMS scene_sbr sea_clutter)
  add_test(NAME wake.one_sea.${check}
    COMMAND ${Python3_EXECUTABLE} -m pytest -q -p no:cacheprovider ${_wake_one_sea} -k test_${check}_)
  set_tests_properties(wake.one_sea.${check} PROPERTIES
    ENVIRONMENT "CURF_SDK=${CMAKE_INSTALL_PREFIX}"
    FIXTURES_REQUIRED physics_sdk RESOURCE_LOCK curf_gpu TIMEOUT 1800 LABELS "wake;physics")
endforeach()
