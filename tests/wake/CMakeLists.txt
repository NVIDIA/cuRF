# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Vessel wakes (docs/explanation/simulation/physics/wake.md, docs/reference/simulation/plugins/wake.md).
#
# wake.contract.* and wake.model.*: the contract additions (host only), and curf.wake.vessels made
# by the built plug-in's registered factory over curf.ocean_surface.sea: the pass-through,
# the span and region rules, the slot binding, graph capture and the schema. The seakeeping and
# one-sea checks are registered from tests/ship_sea/wake_seakeeping.cmake.

# The contract additions: the EnvField bits, EnvSampleCapacity's region, root_environment and
# IBaseKinematics.
add_executable(curf_wake_contract_test contract_test.cpp)
target_link_libraries(curf_wake_contract_test PRIVATE cuRF::contracts cuRF::runtime)
target_include_directories(curf_wake_contract_test PRIVATE
  "${CMAKE_CURRENT_SOURCE_DIR}" "${CMAKE_CURRENT_SOURCE_DIR}/../ocean_surface")
set_target_properties(curf_wake_contract_test PROPERTIES CXX_STANDARD 20 CXX_STANDARD_REQUIRED YES)
foreach(check IN ITEMS bits capacity_defaults root_environment base_kinematics)
  add_test(NAME wake.contract.${check} COMMAND curf_wake_contract_test ${check})
  set_tests_properties(wake.contract.${check} PROPERTIES TIMEOUT 60 LABELS wake)
endforeach()

# The model through the built plug-ins: the pass-through, the span and region rules, the slot
# bindings, the base track, diagnostics off, graph capture, the schema and the vessel overrides.
add_executable(curf_wake_model_test model_test.cpp)
target_link_libraries(curf_wake_model_test PRIVATE
  cuRF::ocean_surface_core cuRF::runtime)
target_include_directories(curf_wake_model_test PRIVATE
  "${CMAKE_CURRENT_SOURCE_DIR}" "${CMAKE_CURRENT_SOURCE_DIR}/../ocean_surface")
set_target_properties(curf_wake_model_test PROPERTIES CXX_STANDARD 20 CXX_STANDARD_REQUIRED YES)
add_dependencies(curf_wake_model_test curf_wake_plugin curf_ocean_surface_plugin)
foreach(check IN ITEMS
    pass_through_fields
    pass_through_plain
    pass_through_band_limited
    pass_through_multi_time
    pass_through_grid_moments
    span
    bindings
    base_track
    region
    region_capped
    diagnostics_off
    capture
    schema
    vessel_overrides)
  add_test(NAME wake.model.${check}
    COMMAND $<TARGET_FILE:curf_wake_model_test> ${check}
      $<TARGET_FILE:curf_ocean_surface_plugin> $<TARGET_FILE:curf_wake_plugin>)
  set_tests_properties(wake.model.${check} PROPERTIES
    RESOURCE_LOCK curf_gpu TIMEOUT 600 LABELS wake)
endforeach()
include(${CMAKE_CURRENT_SOURCE_DIR}/kelvin.cmake)
include(${CMAKE_CURRENT_SOURCE_DIR}/film.cmake)
include(${CMAKE_CURRENT_SOURCE_DIR}/shared_physics.cmake)
include(${CMAKE_CURRENT_SOURCE_DIR}/calibration.cmake)
include(${CMAKE_CURRENT_SOURCE_DIR}/ambient_slope.cmake)
