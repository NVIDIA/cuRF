# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# The agent skills (skills/), run from this build's installed SDK as a user's agent runs them.
# skills.curf_plugin.scatterer_host, .scatterer_kernel and .receiver_sample each create a
# project from the unmodified template of that track, build it against the installed SDK only
# and run every check of the skill. They then require the skill's safeguards to act: an edited
# locked file, a stale build, a model with a case value written into it, and a wrong port.
find_package(Python3 COMPONENTS Interpreter REQUIRED)
set(_curf_repository_root "${CMAKE_CURRENT_SOURCE_DIR}/../..")
cmake_path(NORMAL_PATH _curf_repository_root)
string(REPLACE ";" ":" _curf_dependency_path "${CMAKE_PREFIX_PATH}")

foreach(track IN ITEMS scatterer-host scatterer-kernel receiver-sample)
  string(REPLACE "-" "_" _name "${track}")
  add_test(NAME skills.curf_plugin.${_name}
    COMMAND ${Python3_EXECUTABLE} "${CMAKE_CURRENT_SOURCE_DIR}/run_track.py"
      --track ${track} --sdk "${CMAKE_INSTALL_PREFIX}"
      --work "${CMAKE_CURRENT_BINARY_DIR}/${track}"
      --repository "${_curf_repository_root}")
  set_tests_properties(skills.curf_plugin.${_name} PROPERTIES
    ENVIRONMENT "PYTHONDONTWRITEBYTECODE=1;CURF_DEPS=${_curf_dependency_path}"
    FIXTURES_REQUIRED physics_sdk RESOURCE_LOCK curf_gpu TIMEOUT 900)
endforeach()
