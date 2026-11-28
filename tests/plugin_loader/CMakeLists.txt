# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
add_executable(curf_registry_tests registry.cpp)
target_link_libraries(curf_registry_tests PRIVATE cuRF::runtime)
add_test(NAME registry_ownership COMMAND curf_registry_tests)
set_tests_properties(registry_ownership PROPERTIES TIMEOUT 30)

# The runtime loads without an NVIDIA driver: libcuda.so.1 is not among its required libraries.
if(CMAKE_SYSTEM_NAME STREQUAL "Linux" AND CMAKE_READELF)
  add_test(NAME registry_ownership.no_driver_dependency
    COMMAND "${CMAKE_COMMAND}" "-DREADELF=${CMAKE_READELF}"
      "-DLIBRARY=$<TARGET_FILE:curf_runtime>"
      -P "${CMAKE_CURRENT_SOURCE_DIR}/check_needed.cmake")
  set_tests_properties(registry_ownership.no_driver_dependency PROPERTIES TIMEOUT 30)
endif()
