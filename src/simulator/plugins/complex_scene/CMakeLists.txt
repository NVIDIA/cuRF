# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# The plug-in is always built. Without the OptiX headers (no cuRF::complex_scene_core) it keeps
# the mesh model and the scatterer-table mechanism, which need only cuRF::complex_scene_mesh,
# and its PO, SBR and scene types refuse at creation (stage/solvers_unavailable.cpp).
if(TARGET cuRF::complex_scene_core)
  set(_complex_scene_solvers ON)
else()
  set(_complex_scene_solvers OFF)
endif()
set(_complex_scene_model_sources
  ${CMAKE_CURRENT_SOURCE_DIR}/stage/models.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/stage/mechanism.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/stage/carrier_checks.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/stage/collection_looks.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/stage/mesh_poses.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/stage/schemas.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/stage/table_carriers.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/stage/table_source.cpp)
if(_complex_scene_solvers)
  list(APPEND _complex_scene_model_sources
    ${CMAKE_CURRENT_SOURCE_DIR}/stage/mesh_carrier_scene.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/stage/sbr_path_slots.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/stage/sbr_anchors.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/stage/scene_carriers.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/stage/scene_mechanism.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/stage/surface_patches.cpp)
else()
  list(APPEND _complex_scene_model_sources
    ${CMAKE_CURRENT_SOURCE_DIR}/stage/solvers_unavailable.cpp)
endif()

# The models and mechanisms (stage/): curf.complex_scene.mesh, .points, .po, .sbr, .table and
# .scene_sbr with their registration functions, as a static library linked into the plug-in and
# into curf::Simulator's library (which registers them as built-ins).
add_library(curf_complex_scene_models STATIC ${_complex_scene_model_sources})
add_library(cuRF::complex_scene_models ALIAS curf_complex_scene_models)
target_include_directories(curf_complex_scene_models PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}"
  "${PROJECT_SOURCE_DIR}/src/simulation/complex_scene")
target_link_libraries(curf_complex_scene_models
  PUBLIC cuRF::common cuRF::contracts cuRF::runtime cuRF::complex_scene_mesh
         cuRF::internal cuRF::scatterer_table)
if(_complex_scene_solvers)
  target_link_libraries(curf_complex_scene_models PUBLIC cuRF::complex_scene_core)
  target_compile_definitions(curf_complex_scene_models PUBLIC CURF_COMPLEX_SCENE_SOLVERS=1)
else()
  target_compile_definitions(curf_complex_scene_models PUBLIC CURF_COMPLEX_SCENE_SOLVERS=0)
endif()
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
  PRIVATE curf_complex_scene_models cuRF::internal)

# Callable implementation headers used by this adapter or its tests.
target_include_directories(curf_complex_scene_plugin PRIVATE
  "${PROJECT_SOURCE_DIR}/src/simulation/complex_scene")
