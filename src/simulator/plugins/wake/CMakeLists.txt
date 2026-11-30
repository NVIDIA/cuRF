# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Vessel-wake plugin: curf.wake.vessels, an
# IEnvironmentModel layered over a base sea that adds every bound ship's wake. It links only
# the public SDK targets, cudart and cuFFT, so it loads from the build tree like the
# ocean-surface plugin. Each wake component has its own directory: kelvin/ joins the glob,
# film/ (the film, bubble and foam fields) its own fragment.
#
# The model and its components are a static library, curf_wake_model, linked into the
# plug-in and into curf::Simulator's library (which registers the model as a built-in);
# plugin_entry.cpp binds it to the runtime registry.
file(GLOB _wake_plugin_sources CONFIGURE_DEPENDS
  "${PROJECT_SOURCE_DIR}/src/simulation/wake/model/*.cpp"
  "${PROJECT_SOURCE_DIR}/src/simulation/wake/model/*.cu"
  "${CMAKE_CURRENT_SOURCE_DIR}/model/*.cpp" "${CMAKE_CURRENT_SOURCE_DIR}/model/*.cu"
  "${PROJECT_SOURCE_DIR}/src/simulation/wake/sampling/*.cpp" "${PROJECT_SOURCE_DIR}/src/simulation/wake/sampling/*.cu"
  "${PROJECT_SOURCE_DIR}/src/simulation/wake/kelvin/*.cpp" "${PROJECT_SOURCE_DIR}/src/simulation/wake/kelvin/*.cu")

# The plug-in's compile settings (cmake/cuRFPlugin.cmake and the options below), so the
# library's objects are those the plug-in had.
add_library(curf_wake_model STATIC ${_wake_plugin_sources})
add_library(cuRF::wake_model ALIAS curf_wake_model)
target_link_libraries(curf_wake_model
  PUBLIC cuRF::common cuRF::contracts cuRF::runtime CUDA::cufft CUDA::cudart
  PRIVATE cuRF::internal)
target_include_directories(curf_wake_model PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}")
target_compile_features(curf_wake_model PRIVATE cxx_std_20)
set_target_properties(curf_wake_model PROPERTIES
  CXX_STANDARD 20 CXX_STANDARD_REQUIRED YES CXX_EXTENSIONS NO
  CUDA_STANDARD 20 CUDA_STANDARD_REQUIRED YES CUDA_EXTENSIONS NO
  CUDA_ARCHITECTURES "${CURF_SDK_CUDA_ARCHITECTURES}" CUDA_RUNTIME_LIBRARY Shared
  CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN YES
  POSITION_INDEPENDENT_CODE YES)
# Designated schema initializers leave the other ParamSchema members zero.
target_compile_options(curf_wake_model PRIVATE
  "$<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-fvisibility=hidden>"
  "$<$<COMPILE_LANGUAGE:CXX>:-Wall;-Wextra;-Wpedantic;-Wno-missing-field-initializers>"
  "$<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-Wall,-Wextra;--Wreorder;--Wdefault-stream-launch;-Xptxas=-warn-spills,-warn-lmem-usage>")
include(${PROJECT_SOURCE_DIR}/src/simulator/plugins/wake/film/film.cmake)

# Callable implementation headers used by this adapter or its tests.
target_include_directories(curf_wake_model PUBLIC
  "${PROJECT_SOURCE_DIR}/src/simulation/wake")

curf_add_plugin(curf_wake_plugin VERSION "${CURF_SDK_VERSION}"
  PLUGIN_NAME curf.wake
  SOURCES "${PROJECT_SOURCE_DIR}/src/simulator/plugins/wake/plugin_entry.cpp"
  LINK_LIBRARIES cuRF::common cuRF::contracts cuRF::runtime CUDA::cufft)
target_include_directories(curf_wake_plugin PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
target_link_libraries(curf_wake_plugin PRIVATE curf_wake_model cuRF::internal)
target_compile_options(curf_wake_plugin PRIVATE
  "$<$<COMPILE_LANGUAGE:CXX>:-Wall;-Wextra;-Wpedantic;-Wno-missing-field-initializers>")

# Callable implementation headers used by this adapter or its tests.
target_include_directories(curf_wake_plugin PRIVATE
  "${PROJECT_SOURCE_DIR}/src/simulation/wake")
