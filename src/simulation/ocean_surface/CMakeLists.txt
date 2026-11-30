# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Ocean-surface plugin: a deep-water open-ocean sea registered as the IEnvironmentModel
# curf.ocean_surface.sea, and curf.ocean_surface.components, a sea from an explicit list of
# linear waves. It links only the public SDK targets, cudart and cuFFT.

# Solver core: inputs, spectrum, cascade, evolution, choppy geometry, sampling, the
# second-order bound waves and the explicit wave sum, as a static library linked into the
# plugin and into the unit tests (tests/ocean_surface).
# New files in these module directories need no CMake edit.
file(GLOB _ocean_surface_core_sources CONFIGURE_DEPENDS
  "${PROJECT_SOURCE_DIR}/src/simulation/ocean_surface/spectrum/*.cpp" "${PROJECT_SOURCE_DIR}/src/simulation/ocean_surface/spectrum/*.cu"
  "${PROJECT_SOURCE_DIR}/src/simulation/ocean_surface/cascade/*.cpp" "${PROJECT_SOURCE_DIR}/src/simulation/ocean_surface/cascade/*.cu"
  "${PROJECT_SOURCE_DIR}/src/simulation/ocean_surface/evolution/*.cpp" "${PROJECT_SOURCE_DIR}/src/simulation/ocean_surface/evolution/*.cu"
  "${PROJECT_SOURCE_DIR}/src/simulation/ocean_surface/choppy/*.cpp" "${PROJECT_SOURCE_DIR}/src/simulation/ocean_surface/choppy/*.cu"
  "${PROJECT_SOURCE_DIR}/src/simulation/ocean_surface/sampling/*.cpp" "${PROJECT_SOURCE_DIR}/src/simulation/ocean_surface/sampling/*.cu"
  "${PROJECT_SOURCE_DIR}/src/simulation/ocean_surface/second_order/*.cpp" "${PROJECT_SOURCE_DIR}/src/simulation/ocean_surface/second_order/*.cu"
  "${PROJECT_SOURCE_DIR}/src/simulation/ocean_surface/components/*.cpp" "${PROJECT_SOURCE_DIR}/src/simulation/ocean_surface/components/*.cu")
# The core uses the plugin's CUDA architectures.
set(_ocean_surface_cuda_architectures "${CURF_CUDA_ARCHITECTURES}")

add_library(curf_ocean_surface_core STATIC ${_ocean_surface_core_sources})
add_library(cuRF::ocean_surface_core ALIAS curf_ocean_surface_core)
target_include_directories(curf_ocean_surface_core PUBLIC "${PROJECT_SOURCE_DIR}/src/simulation/ocean_surface")
target_link_libraries(curf_ocean_surface_core
  PUBLIC cuRF::common cuRF::contracts cuRF::internal CUDA::cudart CUDA::cufft)
# The arithmetic flags are public so the tests evaluate their references the same way.
target_compile_options(curf_ocean_surface_core
  PRIVATE
    "$<$<COMPILE_LANGUAGE:CXX>:-Wall;-Wextra;-Wpedantic;-Wno-missing-field-initializers>"
  PUBLIC
    "$<$<COMPILE_LANGUAGE:CXX>:-fno-fast-math;-ffp-contract=off>"
    "$<$<COMPILE_LANGUAGE:CUDA>:--fmad=false;--ftz=false;--prec-div=true;--prec-sqrt=true>"
    "$<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-fno-fast-math,-ffp-contract=off>")
set_target_properties(curf_ocean_surface_core PROPERTIES
  CXX_STANDARD 20 CXX_STANDARD_REQUIRED YES CXX_EXTENSIONS NO
  CUDA_STANDARD 20 CUDA_STANDARD_REQUIRED YES CUDA_EXTENSIONS NO
  CUDA_ARCHITECTURES "${_ocean_surface_cuda_architectures}" CUDA_RUNTIME_LIBRARY Shared
  POSITION_INDEPENDENT_CODE ON
  CXX_VISIBILITY_PRESET hidden CUDA_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN YES)
