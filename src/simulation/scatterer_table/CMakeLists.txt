# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Scattering-center table files (scatterer_table.hpp): host-only, no CUDA or OptiX, so the baker,
# the complex-scene table target and importers for other tools' data can all link it. Internal:
# not installed or exported; the file format, not this library, is the producer interface.
add_library(curf_scatterer_table STATIC scatterer_table.cpp)
add_library(cuRF::scatterer_table ALIAS curf_scatterer_table)
target_include_directories(curf_scatterer_table PUBLIC "${PROJECT_SOURCE_DIR}/src/simulation")
target_link_libraries(curf_scatterer_table PUBLIC cuRF::internal)
target_compile_options(curf_scatterer_table PRIVATE -Wall -Wextra -Wpedantic)
set_target_properties(curf_scatterer_table PROPERTIES
  CXX_STANDARD 20 CXX_STANDARD_REQUIRED YES CXX_EXTENSIONS NO
  POSITION_INDEPENDENT_CODE ON CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN YES)
