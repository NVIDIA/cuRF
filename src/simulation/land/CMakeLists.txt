# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Shared land physics: cited tables, the
# band rule and the host/device lookups, as a static library shared by the land_clutter
# and terrain plug-ins and their unit tests. It is internal and is not installed.
# Its sources are host C++; the host/device lookups are header-only and compile in the
# CUDA translation units that include them. Users write #include <curf/land_physics/...>.
add_library(curf_land_physics STATIC
  ${PROJECT_SOURCE_DIR}/src/simulation/land/src/bands.cpp
  ${PROJECT_SOURCE_DIR}/src/simulation/land/src/terrain_presets.cpp
  ${PROJECT_SOURCE_DIR}/src/simulation/land/src/reflectivity.cpp
  ${PROJECT_SOURCE_DIR}/src/simulation/land/src/internal_motion.cpp)
add_library(cuRF::land_physics ALIAS curf_land_physics)
target_include_directories(curf_land_physics PUBLIC "${PROJECT_SOURCE_DIR}/include")
target_link_libraries(curf_land_physics PUBLIC cuRF::common CUDA::cudart)
target_compile_options(curf_land_physics PRIVATE
  "$<$<COMPILE_LANGUAGE:CXX>:-Wall;-Wextra;-Wpedantic>")
set_target_properties(curf_land_physics PROPERTIES
  CXX_STANDARD 20 CXX_STANDARD_REQUIRED YES CXX_EXTENSIONS NO
  POSITION_INDEPENDENT_CODE ON
  CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN YES)
