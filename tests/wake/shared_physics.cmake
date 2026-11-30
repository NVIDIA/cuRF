# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# wake.shared_physics.*: the shared sea-surface physics of the consumers (docs/explanation/simulation/physics/wake.md).
# Included at the end of tests/wake/CMakeLists.txt:
#   include(${CMAKE_CURRENT_SOURCE_DIR}/shared_physics.cmake)
# - wake.shared_physics.reference.<check>: host only; the FP64 references (shared_physics_reference.hpp, on the KHCC
#   reference of tests/sea_clutter) against the wake study's stored values.
# - wake.shared_physics.source_rules: one place for the shared physics; a CMake script.
# - wake.shared_physics.core.<check>: the core sea_surface functions on the host and the device.
# The sea-clutter and complex_scene checks of the shared physics are registered from
# tests/sea_clutter/wake_film.cmake and tests/complex_scene/sea_face.cmake.

set(_wake_shared_physics_sea_clutter_tests "${CMAKE_CURRENT_LIST_DIR}/../sea_clutter")

add_executable(curf_wake_shared_physics_reference_test "${CMAKE_CURRENT_LIST_DIR}/shared_physics_reference_test.cpp")
target_link_libraries(curf_wake_shared_physics_reference_test PRIVATE cuRF::common)
target_include_directories(curf_wake_shared_physics_reference_test PRIVATE
  "${CMAKE_CURRENT_LIST_DIR}" "${_wake_shared_physics_sea_clutter_tests}")
set_target_properties(curf_wake_shared_physics_reference_test PROPERTIES CXX_STANDARD 20 CXX_STANDARD_REQUIRED YES)
foreach(entry IN ITEMS eos:5 damping:10 water:5 roughness:60 resonance:5 axis_ends:10 clean_spectrum:20)
  string(REPLACE ":" ";" _wake_shared_physics_pair "${entry}")
  list(GET _wake_shared_physics_pair 0 _wake_shared_physics_check)
  list(GET _wake_shared_physics_pair 1 _wake_shared_physics_budget)
  add_test(NAME wake.shared_physics.reference.${_wake_shared_physics_check}
    COMMAND curf_wake_shared_physics_reference_test ${_wake_shared_physics_check})
  set_tests_properties(wake.shared_physics.reference.${_wake_shared_physics_check} PROPERTIES
    TIMEOUT 600 LABELS "wake;wake_shared_physics" ENVIRONMENT "CURF_SHARED_PHYSICS_BUDGET_S=${_wake_shared_physics_budget}")
endforeach()

add_test(NAME wake.shared_physics.source_rules
  COMMAND ${CMAKE_COMMAND} -DCURF_SOURCE_ROOT=${PROJECT_SOURCE_DIR}
    -P "${CMAKE_CURRENT_LIST_DIR}/shared_physics_source_rules.cmake")
set_tests_properties(wake.shared_physics.source_rules PROPERTIES TIMEOUT 60 LABELS "wake;wake_shared_physics")

add_executable(curf_wake_shared_physics_core_test "${CMAKE_CURRENT_LIST_DIR}/shared_physics_test.cu")
# The shared complex arithmetic requires separate multiply/add rounding on both
# host and device. ARM hosts can otherwise contract products into FMA while the
# device's product helper explicitly rounds them, invalidating the parity check.
target_link_libraries(curf_wake_shared_physics_core_test PRIVATE cuRF::strict_math CUDA::cudart)
target_include_directories(curf_wake_shared_physics_core_test PRIVATE
  "${CMAKE_CURRENT_LIST_DIR}" "${_wake_shared_physics_sea_clutter_tests}")
set_target_properties(curf_wake_shared_physics_core_test PROPERTIES
  CXX_STANDARD 20 CXX_STANDARD_REQUIRED YES CUDA_STANDARD 20 CUDA_STANDARD_REQUIRED YES)
foreach(entry IN ITEMS eos:5 damping:5 permittivity:5 reflectivity:5 khcc:60 host_device:60)
  string(REPLACE ":" ";" _wake_shared_physics_pair "${entry}")
  list(GET _wake_shared_physics_pair 0 _wake_shared_physics_check)
  list(GET _wake_shared_physics_pair 1 _wake_shared_physics_budget)
  add_test(NAME wake.shared_physics.core.${_wake_shared_physics_check}
    COMMAND $<TARGET_FILE:curf_wake_shared_physics_core_test> ${_wake_shared_physics_check})
  set_tests_properties(wake.shared_physics.core.${_wake_shared_physics_check} PROPERTIES
    RESOURCE_LOCK curf_gpu TIMEOUT 600 LABELS "wake;wake_shared_physics"
    ENVIRONMENT "CURF_SHARED_PHYSICS_BUDGET_S=${_wake_shared_physics_budget}")
endforeach()
