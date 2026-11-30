# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Terrain plugin (docs/reference/simulation/plugins/terrain.md): procedural rural terrain on raster layers,
# registered as the IEnvironmentModel curf.terrain.surface. It links only the public SDK
# targets, cudart, cuFFT, the shared land physics and the complex-scene mesh occlusion.

# Core: the layer set and its file format (layers/), the generator (generator/) and the surface
# model (model/), as a static library linked into the plug-in and available to unit tests.
# New files in layers/ and model/ need no CMake edit; the generator sources are listed, so a
# file of a stage under construction never joins the build by accident.
file(GLOB _terrain_core_sources CONFIGURE_DEPENDS
  "${PROJECT_SOURCE_DIR}/src/simulation/terrain/layers/*.cpp" "${PROJECT_SOURCE_DIR}/src/simulation/terrain/layers/*.cu"
  "${CMAKE_CURRENT_SOURCE_DIR}/model/*.cpp" "${CMAKE_CURRENT_SOURCE_DIR}/model/*.cu")
list(APPEND _terrain_core_sources
  "${PROJECT_SOURCE_DIR}/src/simulation/terrain/generator/generator.cu"
  "${PROJECT_SOURCE_DIR}/src/simulation/terrain/generator/spectral_field.cu"
  "${PROJECT_SOURCE_DIR}/src/simulation/terrain/generator/elevation.cu"
  "${PROJECT_SOURCE_DIR}/src/simulation/terrain/generator/water.cu"
  "${PROJECT_SOURCE_DIR}/src/simulation/terrain/generator/stands.cu"
  "${PROJECT_SOURCE_DIR}/src/simulation/terrain/generator/parcels.cu"
  "${PROJECT_SOURCE_DIR}/src/simulation/terrain/generator/soil.cu"
  "${PROJECT_SOURCE_DIR}/src/simulation/terrain/generator/vegetation.cpp"
  "${PROJECT_SOURCE_DIR}/src/simulation/terrain/generator/vegetation_placement.cu"
  "${PROJECT_SOURCE_DIR}/src/simulation/terrain/generator/vegetation_stamping.cu")

# The plug-in curf.terrain, installed with the SDK like the other plug-ins.
curf_add_plugin(curf_terrain_plugin VERSION "${CURF_SDK_VERSION}"
  PLUGIN_NAME curf.terrain
  SOURCES "${PROJECT_SOURCE_DIR}/src/simulator/plugins/terrain/plugin_entry.cpp"
  LINK_LIBRARIES cuRF::common cuRF::contracts cuRF::runtime)
target_include_directories(curf_terrain_plugin PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
target_compile_options(curf_terrain_plugin PRIVATE
  "$<$<COMPILE_LANGUAGE:CXX>:-Wall;-Wextra;-Wpedantic;-Wno-missing-field-initializers>")

# The core uses the plug-in's CUDA architectures.
get_target_property(_terrain_cuda_architectures curf_terrain_plugin CUDA_ARCHITECTURES)

add_library(curf_terrain_core STATIC ${_terrain_core_sources}
  "${PROJECT_SOURCE_DIR}/src/simulation/terrain/model/surface_sampling.cu"
  "${PROJECT_SOURCE_DIR}/src/simulation/terrain/model/surface_reflectivity.cu")
add_library(cuRF::terrain_core ALIAS curf_terrain_core)
target_include_directories(curf_terrain_core PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}")
target_link_libraries(curf_terrain_core
  PUBLIC cuRF::common cuRF::contracts cuRF::runtime cuRF::land_physics
         cuRF::internal CUDA::cudart CUDA::cufft)
# No contraction or FTZ, as in the ocean-surface core: the device sampling rounds like an FP64
# host evaluation. Public so tests built against the core evaluate alike.
target_compile_options(curf_terrain_core
  PRIVATE
    "$<$<COMPILE_LANGUAGE:CXX>:-Wall;-Wextra;-Wpedantic;-Wno-missing-field-initializers>"
    "$<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-Wall,-Wextra>"
  PUBLIC
    "$<$<COMPILE_LANGUAGE:CXX>:-fno-fast-math;-ffp-contract=off>"
    "$<$<COMPILE_LANGUAGE:CUDA>:--fmad=false;--ftz=false;--prec-div=true;--prec-sqrt=true>"
    "$<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-fno-fast-math,-ffp-contract=off>")
set_target_properties(curf_terrain_core PROPERTIES
  CXX_STANDARD 20 CXX_STANDARD_REQUIRED YES CXX_EXTENSIONS NO
  CUDA_STANDARD 20 CUDA_STANDARD_REQUIRED YES CUDA_EXTENSIONS NO
  CUDA_ARCHITECTURES "${_terrain_cuda_architectures}" CUDA_RUNTIME_LIBRARY Shared
  POSITION_INDEPENDENT_CODE ON
  CXX_VISIBILITY_PRESET hidden CUDA_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN YES)

target_link_libraries(curf_terrain_plugin PRIVATE curf_terrain_core)

target_link_libraries(curf_terrain_core PUBLIC curf_terrain_physics)

# Placement (placement/): curf.terrain.placement, the static IKinematics that sets an
# object on the terrain surface, as a static library linked into the plug-in. It takes the
# core's arithmetic flags through the core. New files in placement/ need no CMake edit.
file(GLOB _terrain_placement_sources CONFIGURE_DEPENDS
  "${CMAKE_CURRENT_SOURCE_DIR}/placement/*.cpp" "${CMAKE_CURRENT_SOURCE_DIR}/placement/*.cu")

add_library(curf_terrain_placement STATIC ${_terrain_placement_sources}
  "${PROJECT_SOURCE_DIR}/src/simulation/terrain/placement/terrain_fit.cu")
target_link_libraries(curf_terrain_placement PUBLIC curf_terrain_core)
target_compile_options(curf_terrain_placement PRIVATE
  "$<$<COMPILE_LANGUAGE:CXX>:-Wall;-Wextra;-Wpedantic;-Wno-missing-field-initializers>"
  "$<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-Wall,-Wextra>")
set_target_properties(curf_terrain_placement PROPERTIES
  CXX_STANDARD 20 CXX_STANDARD_REQUIRED YES CXX_EXTENSIONS NO
  CUDA_STANDARD 20 CUDA_STANDARD_REQUIRED YES CUDA_EXTENSIONS NO
  CUDA_ARCHITECTURES "${_terrain_cuda_architectures}" CUDA_RUNTIME_LIBRARY Shared
  POSITION_INDEPENDENT_CODE ON
  CXX_VISIBILITY_PRESET hidden CUDA_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN YES)

target_link_libraries(curf_terrain_plugin PRIVATE curf_terrain_placement)

# Clutter mechanism (mechanism/): curf.terrain.clutter, the IScatteringMechanism of the
# bound surface, as a static library linked into the plug-in. It takes the core's arithmetic
# flags through the core. New files in mechanism/ need no CMake edit.
file(GLOB _terrain_mechanism_sources CONFIGURE_DEPENDS
  "${CMAKE_CURRENT_SOURCE_DIR}/mechanism/*.cpp" "${CMAKE_CURRENT_SOURCE_DIR}/mechanism/*.cu")

add_library(curf_terrain_mechanism STATIC
  "${PROJECT_SOURCE_DIR}/src/simulation/terrain/mechanism/clutter_kernels.cu" ${_terrain_mechanism_sources})
target_link_libraries(curf_terrain_mechanism PUBLIC curf_terrain_core)
# The clutter's meshes trace with the complex-scene mesh occlusion
# (<curf/simulation/complex_scene/mesh_occlusion.hpp>). cuRF::complex_scene_trace exists in every
# build: without OptiX it is the occlusion stub, and binding a mesh is refused. It needs
# complex_scene added first (src/simulator/plugins/CMakeLists.txt adds it before terrain).
target_link_libraries(curf_terrain_mechanism PRIVATE cuRF::complex_scene_trace)
target_compile_options(curf_terrain_mechanism PRIVATE
  "$<$<COMPILE_LANGUAGE:CXX>:-Wall;-Wextra;-Wpedantic;-Wno-missing-field-initializers>"
  "$<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-Wall,-Wextra>")
set_target_properties(curf_terrain_mechanism PROPERTIES
  CXX_STANDARD 20 CXX_STANDARD_REQUIRED YES CXX_EXTENSIONS NO
  CUDA_STANDARD 20 CUDA_STANDARD_REQUIRED YES CUDA_EXTENSIONS NO
  CUDA_ARCHITECTURES "${_terrain_cuda_architectures}" CUDA_RUNTIME_LIBRARY Shared
  POSITION_INDEPENDENT_CODE ON
  CXX_VISIBILITY_PRESET hidden CUDA_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN YES)

target_link_libraries(curf_terrain_plugin PRIVATE curf_terrain_mechanism)

# Callable implementation headers used by this adapter or its tests.
target_include_directories(curf_terrain_plugin PRIVATE
  "${PROJECT_SOURCE_DIR}/src/simulation/terrain")

# Callable implementation headers used by this adapter or its tests.
target_include_directories(curf_terrain_core PUBLIC
  "${PROJECT_SOURCE_DIR}/src/simulation/terrain")
