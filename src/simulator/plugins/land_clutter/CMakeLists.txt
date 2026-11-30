# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Land-clutter plug-in (curf.land_clutter): statistical ground clutter for PD and FMCW
# scenes. It links only the public SDK targets and registers the curf.land_clutter.clutter
# scattering mechanism.
curf_add_plugin(curf_land_clutter_plugin VERSION "${CURF_SDK_VERSION}"
  PLUGIN_NAME curf.land_clutter
  SOURCES plugin_entry.cpp
  LINK_LIBRARIES cuRF::common cuRF::contracts cuRF::runtime)
target_include_directories(curf_land_clutter_plugin PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
target_compile_options(curf_land_clutter_plugin PRIVATE
  "$<$<COMPILE_LANGUAGE:CXX>:-Wall;-Wextra;-Wpedantic>")

# Mechanism core: regions and the patch lattice (host), the device field and kernels, the
# schema and the curf.land_clutter.clutter model, as a static library linked into the plug-in and
# into the mechanism tests. It uses the shared land physics (land_physics) and
# the plug-in's CUDA architectures. No FMA contraction or flush-to-zero, so the host
# references of the tests round as the kernels do.
get_target_property(_land_clutter_cuda_architectures curf_land_clutter_plugin CUDA_ARCHITECTURES)
add_library(curf_land_clutter_core STATIC
  ${PROJECT_SOURCE_DIR}/src/simulation/land_clutter/clutter/regions.cpp
  ${PROJECT_SOURCE_DIR}/src/simulation/land_clutter/clutter/field.cu
  ${PROJECT_SOURCE_DIR}/src/simulator/plugins/land_clutter/stage/mechanism.cpp
  ${PROJECT_SOURCE_DIR}/src/simulator/plugins/land_clutter/stage/schema.cpp
  ${PROJECT_SOURCE_DIR}/src/simulator/plugins/land_clutter/stage/regions.cpp)
add_library(cuRF::land_clutter_core ALIAS curf_land_clutter_core)
target_include_directories(curf_land_clutter_core PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}")
target_link_libraries(curf_land_clutter_core
  PUBLIC cuRF::land_physics cuRF::common cuRF::contracts cuRF::runtime
    cuRF::strict_math CUDA::cudart)
target_compile_options(curf_land_clutter_core
  PRIVATE
    "$<$<COMPILE_LANGUAGE:CXX>:-Wall;-Wextra;-Wpedantic;-Wno-missing-field-initializers>"
    "$<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-Wall,-Wextra;--Wreorder;--Wdefault-stream-launch;-Xptxas=-warn-spills,-warn-lmem-usage>"
  PUBLIC
    "$<$<COMPILE_LANGUAGE:CXX>:-fno-fast-math;-ffp-contract=off>"
    "$<$<COMPILE_LANGUAGE:CUDA>:--fmad=false;--ftz=false;--prec-div=true;--prec-sqrt=true>"
    "$<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-fno-fast-math,-ffp-contract=off>")
set_target_properties(curf_land_clutter_core PROPERTIES
  CXX_STANDARD 20 CXX_STANDARD_REQUIRED YES CXX_EXTENSIONS NO
  CUDA_STANDARD 20 CUDA_STANDARD_REQUIRED YES CUDA_EXTENSIONS NO
  CUDA_ARCHITECTURES "${_land_clutter_cuda_architectures}" CUDA_RUNTIME_LIBRARY Shared
  POSITION_INDEPENDENT_CODE ON
  CXX_VISIBILITY_PRESET hidden CUDA_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN YES)

target_link_libraries(curf_land_clutter_plugin PRIVATE cuRF::land_clutter_core)

# Callable implementation headers used by this adapter or its tests.
target_include_directories(curf_land_clutter_plugin PRIVATE
  "${PROJECT_SOURCE_DIR}/src/simulation/land_clutter")

# Callable implementation headers used by this adapter or its tests.
target_include_directories(curf_land_clutter_core PUBLIC
  "${PROJECT_SOURCE_DIR}/src/simulation/land_clutter")
