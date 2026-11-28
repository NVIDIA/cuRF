# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# One CPI spanning several blocks,
# run through the installed curf-run on generated PD scenarios. The sealed plug-in loader
# needs the installed SDK, so the runs reuse the physics install fixture.
find_package(Python3 COMPONENTS Interpreter REQUIRED)
set(_curf_repository_root "${CMAKE_CURRENT_SOURCE_DIR}/../..")
cmake_path(NORMAL_PATH _curf_repository_root)
foreach(mode equivalence reference errors)
  add_test(NAME cpi_blocks.${mode}
    COMMAND ${Python3_EXECUTABLE} "${CMAKE_CURRENT_SOURCE_DIR}/check_cpi.py"
      "${CMAKE_INSTALL_PREFIX}" "${_curf_repository_root}" ${mode})
  set_tests_properties(cpi_blocks.${mode} PROPERTIES
    FIXTURES_REQUIRED physics_sdk RESOURCE_LOCK curf_gpu TIMEOUT 900 LABELS cpi)
endforeach()
