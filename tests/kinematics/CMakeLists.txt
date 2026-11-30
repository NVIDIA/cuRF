# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Motion-law checks: the header-only laws behind the kinematics models, against
# closed forms, finite differences and the body-axis sign conventions. The laws are
# described in docs/explanation/simulation/physics/ship-motion-and-ship-sea.md. Host only.

add_executable(curf_kinematics_motion_laws_test motion_laws_test.cpp)
target_include_directories(curf_kinematics_motion_laws_test PRIVATE
  "${PROJECT_SOURCE_DIR}/src/simulator/plugins/simulation")
set_target_properties(curf_kinematics_motion_laws_test PROPERTIES
  CXX_STANDARD 20 CXX_STANDARD_REQUIRED YES)
target_compile_options(curf_kinematics_motion_laws_test PRIVATE -Wall -Wextra -Wpedantic)

foreach(check IN ITEMS
    track_stationary
    track_constant_velocity
    track_turn
    track_turn_limit
    track_serpentine
    oscillation_identity
    oscillation_roll_sign
    oscillation_pitch_sign
    oscillation_heave
    oscillation_combined
    sampled_omega)
  add_test(NAME kinematics.${check} COMMAND curf_kinematics_motion_laws_test ${check})
  set_tests_properties(kinematics.${check} PROPERTIES TIMEOUT 60 LABELS kinematics)
endforeach()

# Callable implementation headers used by this adapter or its tests.
target_include_directories(curf_kinematics_motion_laws_test PRIVATE
  "${PROJECT_SOURCE_DIR}/src/simulation/builtin"
  "${PROJECT_SOURCE_DIR}/src/signal")

# Knot replacement of curf.simulation.platform.sampled (IKnotMotion): replaced knots pose
# as a model constructed from them, bit for bit, and every refusal changes nothing. The
# models are prepared with a run context, which selects the CUDA device.
add_executable(curf_kinematics_knots_test knots_test.cpp)
target_link_libraries(curf_kinematics_knots_test PRIVATE
  cuRF::simulator_models cuRF::runtime cuRF::config)
set_target_properties(curf_kinematics_knots_test PROPERTIES
  CXX_STANDARD 20 CXX_STANDARD_REQUIRED YES)
target_compile_options(curf_kinematics_knots_test PRIVATE -Wall -Wextra -Wpedantic)
foreach(check IN ITEMS replace refusals)
  add_test(NAME kinematics.knots_${check} COMMAND curf_kinematics_knots_test ${check})
  set_tests_properties(kinematics.knots_${check} PROPERTIES
    TIMEOUT 120 LABELS kinematics RESOURCE_LOCK curf_gpu)
endforeach()
