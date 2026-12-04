# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Closed-loop dwells through one prepared Session, with start times, targets and phase codes
# changed per dwell. rearm_check drives the Session; check_rearm.py builds the pipelines from
# an expanded PD scenario, runs the closed loop and the fresh per-dwell references, and
# compares their bytes. The sealed plug-in loader needs the installed SDK, so rearm_check
# installs beside it (lib/curf/test-bin) and the runs reuse the physics install fixture.
find_package(Python3 COMPONENTS Interpreter REQUIRED)
set(_curf_repository_root "${CMAKE_CURRENT_SOURCE_DIR}/../..")
cmake_path(NORMAL_PATH _curf_repository_root)

add_executable(curf_rearm_check rearm_check.cpp)
set_target_properties(curf_rearm_check PROPERTIES OUTPUT_NAME rearm_check)
target_link_libraries(curf_rearm_check PRIVATE cuRF::runtime)
file(RELATIVE_PATH _rearm_library_path "/${CMAKE_INSTALL_LIBDIR}/curf/test-bin"
  "/${CMAKE_INSTALL_LIBDIR}")
set_target_properties(curf_rearm_check PROPERTIES INSTALL_RPATH "$ORIGIN/${_rearm_library_path}")
install(TARGETS curf_rearm_check RUNTIME DESTINATION "${CMAKE_INSTALL_LIBDIR}/curf/test-bin")

foreach(mode equivalence generated ids codes codes_taper refusals params motions trajectories combined
    id_offset)
  add_test(NAME session_rearm.${mode}
    COMMAND ${Python3_EXECUTABLE} "${CMAKE_CURRENT_SOURCE_DIR}/check_rearm.py"
      "${CMAKE_INSTALL_PREFIX}" "${_curf_repository_root}" ${mode})
  set_tests_properties(session_rearm.${mode} PROPERTIES
    FIXTURES_REQUIRED physics_sdk RESOURCE_LOCK curf_gpu TIMEOUT 900
    LABELS "cpi;session")
endforeach()

# The sampled-body comparison of session_rearm.trajectories alone with --tolerance-comparison,
# so its tolerance comparison (raw IQ within 1e-6 of the peak, used off x86-64) also runs here,
# with a sample moved beyond the tolerance that it must report and one within it that it must
# accept.
add_test(NAME session_rearm.trajectories_tolerance
  COMMAND ${Python3_EXECUTABLE} "${CMAKE_CURRENT_SOURCE_DIR}/check_rearm.py"
    "${CMAKE_INSTALL_PREFIX}" "${_curf_repository_root}" trajectory_bodies
    --tolerance-comparison)
set_tests_properties(session_rearm.trajectories_tolerance PROPERTIES
  FIXTURES_REQUIRED physics_sdk RESOURCE_LOCK curf_gpu TIMEOUT 900
  LABELS "cpi;session")
