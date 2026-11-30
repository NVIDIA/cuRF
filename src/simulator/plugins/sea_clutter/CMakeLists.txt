# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# The mechanism curf.sea_clutter.ocean (mechanism/), as a static library linked into the
# plug-in and into the unit tests. It inherits the physics core's arithmetic flags.
file(GLOB _sea_clutter_mechanism_sources CONFIGURE_DEPENDS
  "${CMAKE_CURRENT_SOURCE_DIR}/mechanism/*.cpp" "${CMAKE_CURRENT_SOURCE_DIR}/mechanism/*.cu")

# The hulls trace with the complex-scene mesh occlusion
# (<curf/simulation/complex_scene/mesh_occlusion.hpp>). cuRF::complex_scene_trace exists in every
# build: without OptiX it is the occlusion stub, and binding a hull is refused. It needs
# complex_scene added first (src/simulator/plugins/CMakeLists.txt adds it before sea_clutter).
list(APPEND _sea_clutter_mechanism_sources
  "${PROJECT_SOURCE_DIR}/src/simulation/sea_clutter/hulls/hull_masks.cpp"
  "${PROJECT_SOURCE_DIR}/src/simulation/sea_clutter/hulls/hull_kernels.cu")

add_library(curf_sea_clutter_mechanism STATIC ${_sea_clutter_mechanism_sources}
  "${PROJECT_SOURCE_DIR}/src/simulation/sea_clutter/mechanism/patch_kernels.cu")
add_library(cuRF::sea_clutter_mechanism ALIAS curf_sea_clutter_mechanism)
target_include_directories(curf_sea_clutter_mechanism PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}")
# The trace library is public: hull_masks.hpp, which the plug-in includes, names its header.
target_link_libraries(curf_sea_clutter_mechanism
  PUBLIC curf_sea_clutter_physics cuRF::common cuRF::contracts cuRF::runtime CUDA::cudart
         cuRF::complex_scene_trace)
target_compile_options(curf_sea_clutter_mechanism PRIVATE
  "$<$<COMPILE_LANGUAGE:CXX>:-Wall;-Wextra;-Wpedantic;-Wno-missing-field-initializers>")
set_target_properties(curf_sea_clutter_mechanism PROPERTIES
  CXX_STANDARD 20 CXX_STANDARD_REQUIRED YES CXX_EXTENSIONS NO
  CUDA_STANDARD 20 CUDA_STANDARD_REQUIRED YES CUDA_EXTENSIONS NO
  CUDA_RUNTIME_LIBRARY Shared
  POSITION_INDEPENDENT_CODE ON
  CXX_VISIBILITY_PRESET hidden CUDA_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN YES)

# The plug-in curf.sea_clutter, installed with the SDK like the ocean-surface plug-in.
curf_add_plugin(curf_sea_clutter_plugin VERSION "${CURF_SDK_VERSION}"
  PLUGIN_NAME curf.sea_clutter
  SOURCES "${PROJECT_SOURCE_DIR}/src/simulator/plugins/sea_clutter/plugin_entry.cpp"
  LINK_LIBRARIES cuRF::common cuRF::contracts cuRF::runtime)
target_include_directories(curf_sea_clutter_plugin PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
target_compile_options(curf_sea_clutter_plugin PRIVATE
  "$<$<COMPILE_LANGUAGE:CXX>:-Wall;-Wextra;-Wpedantic;-Wno-missing-field-initializers>")
target_link_libraries(curf_sea_clutter_plugin PRIVATE curf_sea_clutter_mechanism)

# Callable implementation headers used by this adapter or its tests.
target_include_directories(curf_sea_clutter_plugin PRIVATE
  "${PROJECT_SOURCE_DIR}/src/simulation/sea_clutter")
