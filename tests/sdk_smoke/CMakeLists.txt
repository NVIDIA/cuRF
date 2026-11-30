# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

curf_add_plugin(curf_sdk_smoke_plugin SOURCES plugin.cu VERSION 0.1.0
                   PLUGIN_NAME curf.sdk_smoke INSTALL_DESTINATION lib/curf/test-plugins)
add_executable(curf_sdk_smoke_loader loader.cpp)
target_link_libraries(curf_sdk_smoke_loader PRIVATE cuRF::common "${CMAKE_DL_LIBS}")
target_compile_options(curf_sdk_smoke_loader PRIVATE -Wall -Wextra -Wpedantic)
add_test(NAME sdk.build_metadata COMMAND curf_sdk_smoke_loader)
add_test(NAME sdk.plugin_build_load_cuda
         COMMAND curf_sdk_smoke_loader "$<TARGET_FILE:curf_sdk_smoke_plugin>")
set_tests_properties(sdk.build_metadata PROPERTIES LABELS sdk)
set_tests_properties(sdk.plugin_build_load_cuda PROPERTIES LABELS "sdk;cuda" RESOURCE_LOCK curf_gpu)

# Reconfiguring a consumer against the SDK at a new prefix (installed by physics.pipeline.install).
string(REPLACE ";" ":" _curf_dependency_path "${CMAKE_PREFIX_PATH}")
add_test(NAME sdk.reconfigure_new_prefix
  COMMAND "${CMAKE_COMMAND}" "-DSDK=${CMAKE_INSTALL_PREFIX}" "-DWORK=${CMAKE_CURRENT_BINARY_DIR}/reconfigure"
    "-DPREFIX_PATH=${_curf_dependency_path}" "-DCXX=${CMAKE_CXX_COMPILER}"
    -P "${CMAKE_CURRENT_SOURCE_DIR}/reconfigure_prefix.cmake")
set_tests_properties(sdk.reconfigure_new_prefix PROPERTIES
  FIXTURES_REQUIRED physics_sdk LABELS sdk TIMEOUT 300)
