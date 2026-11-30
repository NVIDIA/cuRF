# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Physics: the sigma0 tables built on the GPU and their inline device lookups (physics/), as a
# static library linked into the core and the unit tests. New files in physics/ need no CMake
# edit. The arithmetic flags are public so the inline lookups round alike in every caller.
file(GLOB _terrain_physics_sources CONFIGURE_DEPENDS
  "${PROJECT_SOURCE_DIR}/src/simulation/terrain/physics/*.cpp" "${PROJECT_SOURCE_DIR}/src/simulation/terrain/physics/*.cu")

add_library(curf_terrain_physics STATIC ${_terrain_physics_sources})
add_library(cuRF::terrain_physics ALIAS curf_terrain_physics)
target_include_directories(curf_terrain_physics PUBLIC "${PROJECT_SOURCE_DIR}/src/simulation/terrain")
target_link_libraries(curf_terrain_physics PUBLIC cuRF::common cuRF::internal CUDA::cudart)
target_compile_options(curf_terrain_physics
  PRIVATE
    "$<$<COMPILE_LANGUAGE:CXX>:-Wall;-Wextra;-Wpedantic;-Wno-missing-field-initializers>"
    "$<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-Wall,-Wextra>"
  PUBLIC
    "$<$<COMPILE_LANGUAGE:CXX>:-fno-fast-math;-ffp-contract=off>"
    "$<$<COMPILE_LANGUAGE:CUDA>:--fmad=false;--ftz=false;--prec-div=true;--prec-sqrt=true>"
    "$<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-fno-fast-math,-ffp-contract=off>")
set_target_properties(curf_terrain_physics PROPERTIES
  CXX_STANDARD 20 CXX_STANDARD_REQUIRED YES CXX_EXTENSIONS NO
  CUDA_STANDARD 20 CUDA_STANDARD_REQUIRED YES CUDA_EXTENSIONS NO
  CUDA_ARCHITECTURES "${CURF_CUDA_ARCHITECTURES}" CUDA_RUNTIME_LIBRARY Shared
  POSITION_INDEPENDENT_CODE ON
  CXX_VISIBILITY_PRESET hidden CUDA_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN YES)
