# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# The bake loop as a static library, so tests/scatterer_table can call it, and the command.
add_library(curf_bake_scatterers_core STATIC bake.cpp)
target_include_directories(curf_bake_scatterers_core PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}")
target_link_libraries(curf_bake_scatterers_core
  PUBLIC cuRF::complex_scene_core cuRF::scatterer_table)
target_compile_definitions(curf_bake_scatterers_core
  PRIVATE CURF_BAKE_SCATTERERS_VERSION="${CURF_SDK_VERSION}")
target_compile_options(curf_bake_scatterers_core PRIVATE -Wall -Wextra -Wpedantic)
set_target_properties(curf_bake_scatterers_core PROPERTIES
  CXX_STANDARD 20 CXX_STANDARD_REQUIRED YES CXX_EXTENSIONS NO POSITION_INDEPENDENT_CODE ON)

add_executable(curf_bake_scatterers main.cpp)
set_target_properties(curf_bake_scatterers PROPERTIES OUTPUT_NAME curf-bake-scatterers
  CXX_STANDARD 20 CXX_STANDARD_REQUIRED YES CXX_EXTENSIONS NO)
target_link_libraries(curf_bake_scatterers PRIVATE curf_bake_scatterers_core)
target_compile_options(curf_bake_scatterers PRIVATE -Wall -Wextra -Wpedantic)
install(TARGETS curf_bake_scatterers RUNTIME DESTINATION "${CMAKE_INSTALL_BINDIR}")
