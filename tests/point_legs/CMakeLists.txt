# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Point-target checks behind the device carrier path:
# - receiver_sphere_test (host): the receive-leg fast path
#   (synthesis/receiver_sphere.hpp) never accepts what the exact per-receiver
#   test rejects.
# - point_device_test (CUDA): the scene-state, trajectory-state and Swerling kernels
#   (scene/point_kernels.cu) against the host reference arithmetic.
# - forward_scatter_test: the forward-scatter RCS law against an independent
#   closed form (host), curf.simulation.rcs.forward_scatter on a Swerling base
#   (host), its device sample against the host (CUDA) and its refusals
#   (docs/explanation/simulation/physics/bistatic.md).

set(_simulation "${PROJECT_SOURCE_DIR}/src/simulator/plugins/simulation")

add_executable(curf_point_legs_test receiver_sphere_test.cpp)
target_include_directories(curf_point_legs_test PRIVATE "${_simulation}")
set_target_properties(curf_point_legs_test PROPERTIES
  CXX_STANDARD 20 CXX_STANDARD_REQUIRED YES)
target_compile_options(curf_point_legs_test PRIVATE
  -Wall -Wextra -Wpedantic -fno-fast-math -ffp-contract=off)

foreach(check IN ITEMS far_targets_clear coincident_rejected underflow_rejected
                       overflow_rejected never_accepts_a_rejected_target)
  add_test(NAME point_legs.${check} COMMAND curf_point_legs_test ${check})
  set_tests_properties(point_legs.${check} PROPERTIES TIMEOUT 60 LABELS point_legs)
endforeach()

add_executable(curf_point_device_test point_device_test.cu "${PROJECT_SOURCE_DIR}/src/simulation/builtin/scene/point_kernels.cu")
target_include_directories(curf_point_device_test PRIVATE
  "${_simulation}" "${_simulation}/include")
set_target_properties(curf_point_device_test PROPERTIES
  CUDA_STANDARD 20 CUDA_STANDARD_REQUIRED YES)
target_link_libraries(curf_point_device_test PRIVATE cuRF::common CUDA::cudart)
# As the plug-in builds point_kernels.cu: no FMA contraction on either side.
target_compile_options(curf_point_device_test PRIVATE
  "$<$<COMPILE_LANGUAGE:CUDA>:--fmad=false;--expt-relaxed-constexpr;-Xcompiler=-fno-fast-math,-ffp-contract=off>")
foreach(check IN ITEMS states_match_host trajectory_states_match_host swerling_matches_host
                       swerling_split_matches)
  add_test(NAME point_legs.${check} COMMAND curf_point_device_test ${check})
  set_tests_properties(point_legs.${check} PROPERTIES
    TIMEOUT 120 LABELS point_legs RESOURCE_LOCK curf_gpu)
endforeach()

add_executable(curf_forward_scatter_test forward_scatter_test.cpp)
target_link_libraries(curf_forward_scatter_test PRIVATE
  cuRF::simulator_models cuRF::runtime cuRF::config CUDA::cudart)
set_target_properties(curf_forward_scatter_test PROPERTIES
  CXX_STANDARD 20 CXX_STANDARD_REQUIRED YES)
target_compile_options(curf_forward_scatter_test PRIVATE
  -Wall -Wextra -Wpedantic -fno-fast-math -ffp-contract=off)
foreach(check IN ITEMS law model_host params)
  add_test(NAME point_legs.forward_scatter_${check}
           COMMAND curf_forward_scatter_test ${check})
  set_tests_properties(point_legs.forward_scatter_${check} PROPERTIES
    TIMEOUT 60 LABELS point_legs)
endforeach()
add_test(NAME point_legs.forward_scatter_model_device
         COMMAND curf_forward_scatter_test model_device)
set_tests_properties(point_legs.forward_scatter_model_device PROPERTIES
  TIMEOUT 120 LABELS point_legs RESOURCE_LOCK curf_gpu)

# Callable implementation headers used by this adapter or its tests.
target_include_directories(curf_point_legs_test PRIVATE
  "${PROJECT_SOURCE_DIR}/src/simulation/builtin"
  "${PROJECT_SOURCE_DIR}/src/signal")

# Callable implementation headers used by this adapter or its tests.
target_include_directories(curf_point_device_test PRIVATE
  "${PROJECT_SOURCE_DIR}/src/simulation/builtin"
  "${PROJECT_SOURCE_DIR}/src/signal")

# Body-bound targets of curf.simulation.scene.points through the registered models
# prepared by an executor (GPU): batched body poses equal one-time evaluation and the host
# snapshot bit for bit, and a failing call reports the first failing time. Trajectory targets
# (scene_trajectory): device states equal the host snapshot bit for bit, equal one sampled
# body per target (byte for byte on x86-64, else within a tolerance), agree with constant-velocity targets, refuse
# uncovered times, and ITrajectoryScene replacement equals a fresh scene and changes nothing
# when refused. scene_trajectory_limits: a huge knot_capacity refused at prepare (trajectory
# scene and sampled body), the interpolation bound, and capacity and single-knot edge cases.
# scene_shared_ids: targets sharing an ID are accepted with one warning per configuration.
add_executable(curf_point_scene_bodies_test point_scene_bodies_test.cpp)
target_link_libraries(curf_point_scene_bodies_test PRIVATE
  cuRF::simulator_models cuRF::runtime cuRF::config CUDA::cudart)
set_target_properties(curf_point_scene_bodies_test PROPERTIES
  CXX_STANDARD 20 CXX_STANDARD_REQUIRED YES)
target_compile_options(curf_point_scene_bodies_test PRIVATE -Wall -Wextra -Wpedantic)
foreach(check IN ITEMS batching trajectory trajectory_limits shared_ids)
  add_test(NAME point_legs.scene_${check} COMMAND curf_point_scene_bodies_test ${check})
  set_tests_properties(point_legs.scene_${check} PROPERTIES
    TIMEOUT 120 LABELS point_legs RESOURCE_LOCK curf_gpu)
endforeach()

# The same source with CURF_TEST_TOLERANCE_COMPARISON, so the tolerance comparison of the
# trajectory states with the sampled-body route (1e-12 max(1, |value|), used off x86-64) also
# runs here (scene_trajectory_tolerance): that comparison alone, which must pass, a state moved
# beyond the tolerance that it must report, and one moved within it that it must accept.
add_executable(curf_point_scene_bodies_tolerance_test point_scene_bodies_test.cpp)
target_link_libraries(curf_point_scene_bodies_tolerance_test PRIVATE
  cuRF::simulator_models cuRF::runtime cuRF::config CUDA::cudart)
set_target_properties(curf_point_scene_bodies_tolerance_test PROPERTIES
  CXX_STANDARD 20 CXX_STANDARD_REQUIRED YES)
target_compile_definitions(curf_point_scene_bodies_tolerance_test PRIVATE
  CURF_TEST_TOLERANCE_COMPARISON)
target_compile_options(curf_point_scene_bodies_tolerance_test PRIVATE
  -Wall -Wextra -Wpedantic)
add_test(NAME point_legs.scene_trajectory_tolerance
  COMMAND curf_point_scene_bodies_tolerance_test trajectory_tolerance)
set_tests_properties(point_legs.scene_trajectory_tolerance PROPERTIES
  TIMEOUT 120 LABELS point_legs RESOURCE_LOCK curf_gpu)
