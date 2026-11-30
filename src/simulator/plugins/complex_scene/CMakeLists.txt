# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

if(NOT TARGET cuRF::complex_scene_core)
  return()
endif()

# The models and mechanisms (stage/): curf.complex_scene.mesh, .points, .po, .sbr and
# .scene_sbr with their registration functions, as a static library linked into the plug-in and
# into curf::Simulator's library (which registers them as built-ins).
add_library(curf_complex_scene_models STATIC
  ${CMAKE_CURRENT_SOURCE_DIR}/stage/models.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/stage/mechanism.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/stage/mesh_carrier_scene.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/stage/sbr_path_slots.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/stage/sbr_anchors.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/stage/carrier_checks.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/stage/scene_carriers.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/stage/scene_mechanism.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/stage/surface_patches.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/stage/schemas.cpp)
add_library(cuRF::complex_scene_models ALIAS curf_complex_scene_models)
target_include_directories(curf_complex_scene_models PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}"
  "${PROJECT_SOURCE_DIR}/src/simulation/complex_scene")
target_link_libraries(curf_complex_scene_models
  PUBLIC cuRF::common cuRF::contracts cuRF::runtime cuRF::complex_scene_core
         cuRF::internal)
# Arithmetic flags copied from src/common/strict_math/CMakeLists.txt: carriers must
# round exactly as the point scatter path does, so no contraction or FTZ.
# Designated schema initializers leave the other ParamSchema members zero.
target_compile_options(curf_complex_scene_models PRIVATE
  "$<$<COMPILE_LANGUAGE:CXX>:-Wall;-Wextra;-Wpedantic;-Wno-missing-field-initializers>"
  "$<$<COMPILE_LANGUAGE:CXX>:-fno-fast-math;-ffp-contract=off>")
set_target_properties(curf_complex_scene_models PROPERTIES
  CXX_STANDARD 20 CXX_STANDARD_REQUIRED YES CXX_EXTENSIONS NO
  POSITION_INDEPENDENT_CODE ON
  CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN YES)

curf_add_plugin(curf_complex_scene_plugin VERSION "${CURF_SDK_VERSION}"
  PLUGIN_NAME curf.complex_scene
  SOURCES plugin_entry.cpp
  LINK_LIBRARIES cuRF::common cuRF::contracts cuRF::runtime)
target_include_directories(curf_complex_scene_plugin PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
target_compile_options(curf_complex_scene_plugin PRIVATE
  "$<$<COMPILE_LANGUAGE:CXX>:-Wall;-Wextra;-Wpedantic;-Wno-missing-field-initializers>"
  "$<$<COMPILE_LANGUAGE:CXX>:-fno-fast-math;-ffp-contract=off>"
  "$<$<COMPILE_LANGUAGE:CUDA>:--fmad=false;--ftz=false;--prec-div=true;--prec-sqrt=true>"
  "$<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-fno-fast-math,-ffp-contract=off>")

target_link_libraries(curf_complex_scene_plugin
  PRIVATE curf_complex_scene_models cuRF::complex_scene_core cuRF::internal)

# Callable implementation headers used by this adapter or its tests.
target_include_directories(curf_complex_scene_plugin PRIVATE
  "${PROJECT_SOURCE_DIR}/src/simulation/complex_scene")
