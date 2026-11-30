# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# The models (model/: the sea, the explicit-components sea and the probe stage), as a static
# library linked into the plug-in and into curf::Simulator's library; plugin_entry.cpp binds
# them to the runtime registry.
file(GLOB _ocean_surface_plugin_sources CONFIGURE_DEPENDS
  "${CMAKE_CURRENT_SOURCE_DIR}/model/*.cpp")

add_library(curf_ocean_surface_model STATIC ${_ocean_surface_plugin_sources})
add_library(cuRF::ocean_surface_model ALIAS curf_ocean_surface_model)
target_include_directories(curf_ocean_surface_model PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}")
target_link_libraries(curf_ocean_surface_model
  PUBLIC cuRF::common cuRF::contracts cuRF::runtime cuRF::ocean_surface_core CUDA::cudart)
# Arithmetic flags copied from src/common/strict_math/CMakeLists.txt: no contraction or FTZ, so
# the GPU and host evaluations round alike.
# Designated schema initializers leave the other ParamSchema members zero.
target_compile_options(curf_ocean_surface_model PRIVATE
  "$<$<COMPILE_LANGUAGE:CXX>:-Wall;-Wextra;-Wpedantic;-Wno-missing-field-initializers>"
  "$<$<COMPILE_LANGUAGE:CXX>:-fno-fast-math;-ffp-contract=off>")
set_target_properties(curf_ocean_surface_model PROPERTIES
  CXX_STANDARD 20 CXX_STANDARD_REQUIRED YES CXX_EXTENSIONS NO
  POSITION_INDEPENDENT_CODE ON
  CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN YES)

curf_add_plugin(curf_ocean_surface_plugin VERSION "${CURF_SDK_VERSION}"
  PLUGIN_NAME curf.ocean_surface
  SOURCES "${PROJECT_SOURCE_DIR}/src/simulator/plugins/ocean_surface/plugin_entry.cpp"
  LINK_LIBRARIES cuRF::common cuRF::contracts cuRF::runtime)
target_include_directories(curf_ocean_surface_plugin PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
target_compile_options(curf_ocean_surface_plugin PRIVATE
  "$<$<COMPILE_LANGUAGE:CXX>:-Wall;-Wextra;-Wpedantic;-Wno-missing-field-initializers>"
  "$<$<COMPILE_LANGUAGE:CXX>:-fno-fast-math;-ffp-contract=off>")

target_link_libraries(curf_ocean_surface_plugin
  PRIVATE curf_ocean_surface_model cuRF::ocean_surface_core)

# Callable implementation headers used by this adapter or its tests.
target_include_directories(curf_ocean_surface_plugin PRIVATE
  "${PROJECT_SOURCE_DIR}/src/simulation/ocean_surface")
