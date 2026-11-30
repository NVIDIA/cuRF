# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Sea-clutter plugin (docs/reference/simulation/plugins/sea_clutter.md): radar returns of the sea from
# the Kudryavtsev composite sigma0 model. It links the public SDK targets, cudart and the internal
# helpers (the water models), and, for the hulls, the complex-scene tracer library (its mesh
# occlusion header only).

# Physics core: the sigma0 tables built on the GPU, as a static library linked into the unit
# tests (tests/sea_clutter) and the mechanism. New files in physics/ need no CMake edit.
file(GLOB _sea_clutter_physics_sources CONFIGURE_DEPENDS
  "${PROJECT_SOURCE_DIR}/src/simulation/sea_clutter/physics/*.cpp" "${PROJECT_SOURCE_DIR}/src/simulation/sea_clutter/physics/*.cu")

add_library(curf_sea_clutter_physics STATIC ${_sea_clutter_physics_sources})
add_library(cuRF::sea_clutter_physics ALIAS curf_sea_clutter_physics)
target_include_directories(curf_sea_clutter_physics PUBLIC "${PROJECT_SOURCE_DIR}/src/simulation/sea_clutter")
target_link_libraries(curf_sea_clutter_physics
  PUBLIC cuRF::common CUDA::cudart
  PRIVATE cuRF::internal)
# Arithmetic flags as in the ocean-surface core: no contraction or FTZ. They are public so the
# lookups, which are inline host/device functions, round alike in every caller.
target_compile_options(curf_sea_clutter_physics
  PRIVATE
    "$<$<COMPILE_LANGUAGE:CXX>:-Wall;-Wextra;-Wpedantic;-Wno-missing-field-initializers>"
  PUBLIC
    "$<$<COMPILE_LANGUAGE:CXX>:-fno-fast-math;-ffp-contract=off>"
    "$<$<COMPILE_LANGUAGE:CUDA>:--fmad=false;--ftz=false;--prec-div=true;--prec-sqrt=true>"
    "$<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-fno-fast-math,-ffp-contract=off>")
set_target_properties(curf_sea_clutter_physics PROPERTIES
  CXX_STANDARD 20 CXX_STANDARD_REQUIRED YES CXX_EXTENSIONS NO
  CUDA_STANDARD 20 CUDA_STANDARD_REQUIRED YES CUDA_EXTENSIONS NO
  CUDA_RUNTIME_LIBRARY Shared
  POSITION_INDEPENDENT_CODE ON
  CXX_VISIBILITY_PRESET hidden CUDA_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN YES)
