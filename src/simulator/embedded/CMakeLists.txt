# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# curf::Simulator (include/curf/simulator/simulator.hpp): a typed, YAML-free radar
# simulator over Session (pulse-Doppler, SAR in fast time and stepped frequency, FMCW). Its
# public link interface is what simulator.hpp includes (core and config); the runtime, the
# scenario builders, the simulation models, land clutter, terrain, the ocean surface, sea clutter,
# the vessel wakes, the complex scene (meshes, in a build with OptiX) and the receiver hardware
# effects are private.

set(_simulator_receiver_hw "$<$<BOOL:${CURF_BUILD_RECEIVER_HW}>:CURF_SIMULATOR_RECEIVER_HW>")

# The typed checks, the dwell rules per mode and the pipeline build: host code without CUDA or
# a Session, compiled into the library and into the tests that compare the generated pipeline
# with the scenario path.
add_library(curf_simulator_objects OBJECT
  "${CMAKE_CURRENT_SOURCE_DIR}/src/check.cpp" "${CMAKE_CURRENT_SOURCE_DIR}/src/clutter.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/src/dwell.cpp" "${CMAKE_CURRENT_SOURCE_DIR}/src/motion.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/src/pipeline.cpp" "${CMAKE_CURRENT_SOURCE_DIR}/src/sar_fd.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/src/seakeeping.cpp" "${CMAKE_CURRENT_SOURCE_DIR}/src/terrain.cpp")
set_target_properties(curf_simulator_objects PROPERTIES
  CXX_STANDARD 20 CXX_STANDARD_REQUIRED YES CXX_EXTENSIONS NO
  CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN YES
  POSITION_INDEPENDENT_CODE YES)
target_compile_definitions(curf_simulator_objects PRIVATE
  CURF_SIMULATOR_BUILD "${_simulator_receiver_hw}")
target_compile_options(curf_simulator_objects PRIVATE -Wall -Wextra -Wpedantic)
# src/simulation/builtin: the header-only knot rules the typed checks share with the models
# (radio/knot_rules.hpp).
target_include_directories(curf_simulator_objects PRIVATE
  "${PROJECT_SOURCE_DIR}/include" "${PROJECT_SOURCE_DIR}/src/simulator/scenario/src"
  "${PROJECT_SOURCE_DIR}/src/simulation/builtin")
# cuRF::radio: the FMCW ramp law and schedule functions the FMCW models call, so the typed
# checks and the dwell timing compute what the models compute. cuRF::land_clutter_core: the
# land clutter model's own parameter reading, patch lattice and geometry checks, which the
# typed land clutter checks call (clutter.cpp). cuRF::terrain_core and
# curf_terrain_mechanism: the terrain models' own parameter reading and band rule, which the
# typed terrain checks call (terrain.cpp). cuRF::runtime and cuRF::simulator_models: a
# registry with the simulation models, whose seakeeping factory the typed seakeeping checks run
# on the host (seakeeping.cpp).
target_link_libraries(curf_simulator_objects PUBLIC cuRF::config cuRF::common
  PRIVATE cuRF::radio cuRF::land_clutter_core cuRF::terrain_core
          curf_terrain_mechanism curf_terrain_placement cuRF::runtime
          cuRF::simulator_models)
# The typed sea checks (sea.cpp), apart from the objects above because the terrain and the sea
# libraries name different headers with the same include path (physics/sigma0_tables.hpp):
# cuRF::ocean_surface_model and cuRF::sea_clutter_mechanism give the sea models' own
# factories, which the checks call on the host.
add_library(curf_simulator_sea_objects OBJECT "${CMAKE_CURRENT_SOURCE_DIR}/src/sea.cpp")
set_target_properties(curf_simulator_sea_objects PROPERTIES
  CXX_STANDARD 20 CXX_STANDARD_REQUIRED YES CXX_EXTENSIONS NO
  CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN YES
  POSITION_INDEPENDENT_CODE YES)
target_compile_definitions(curf_simulator_sea_objects PRIVATE
  CURF_SIMULATOR_BUILD "${_simulator_receiver_hw}")
target_compile_options(curf_simulator_sea_objects PRIVATE -Wall -Wextra -Wpedantic)
target_include_directories(curf_simulator_sea_objects PRIVATE
  "${PROJECT_SOURCE_DIR}/include" "${PROJECT_SOURCE_DIR}/src/simulator/scenario/src"
  "${PROJECT_SOURCE_DIR}/src/simulation/builtin")
target_link_libraries(curf_simulator_sea_objects PUBLIC cuRF::config cuRF::common
  PRIVATE cuRF::ocean_surface_model cuRF::sea_clutter_mechanism cuRF::strict_math)

# The typed mesh checks (meshes.cpp), apart from the objects above because the complex scene's
# headers and land clutter's share an include path for different files (stage/mechanism.hpp):
# with the complex scene built (a build with OptiX), cuRF::complex_scene_models gives the mesh
# model, its loaders and the solver settings, which the checks call on the host, and
# CURF_SIMULATOR_COMPLEX_SCENE turns them on; without it the meshes are refused.
set(_simulator_complex_scene "")
if(TARGET cuRF::complex_scene_models)
  set(_simulator_complex_scene CURF_SIMULATOR_COMPLEX_SCENE)
endif()
add_library(curf_simulator_mesh_objects OBJECT "${CMAKE_CURRENT_SOURCE_DIR}/src/meshes.cpp")
set_target_properties(curf_simulator_mesh_objects PROPERTIES
  CXX_STANDARD 20 CXX_STANDARD_REQUIRED YES CXX_EXTENSIONS NO
  CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN YES
  POSITION_INDEPENDENT_CODE YES)
target_compile_definitions(curf_simulator_mesh_objects PRIVATE
  CURF_SIMULATOR_BUILD "${_simulator_receiver_hw}" "${_simulator_complex_scene}")
target_compile_options(curf_simulator_mesh_objects PRIVATE -Wall -Wextra -Wpedantic)
target_include_directories(curf_simulator_mesh_objects PRIVATE
  "${PROJECT_SOURCE_DIR}/include" "${PROJECT_SOURCE_DIR}/src/simulator/scenario/src"
  "${PROJECT_SOURCE_DIR}/src/simulation/builtin")
target_link_libraries(curf_simulator_mesh_objects PUBLIC cuRF::config cuRF::common
  PRIVATE cuRF::strict_math)
if(TARGET cuRF::complex_scene_models)
  target_link_libraries(curf_simulator_mesh_objects PRIVATE cuRF::complex_scene_models)
endif()

# The typed wake checks (wakes.cpp), apart from the objects above so that only they see the wake
# model's headers: cuRF::wake_model gives the wake model's own parameter reading, which the
# checks call on the host, and its registration.
add_library(curf_simulator_wake_objects OBJECT "${CMAKE_CURRENT_SOURCE_DIR}/src/wakes.cpp")
set_target_properties(curf_simulator_wake_objects PROPERTIES
  CXX_STANDARD 20 CXX_STANDARD_REQUIRED YES CXX_EXTENSIONS NO
  CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN YES
  POSITION_INDEPENDENT_CODE YES)
target_compile_definitions(curf_simulator_wake_objects PRIVATE
  CURF_SIMULATOR_BUILD "${_simulator_receiver_hw}")
target_compile_options(curf_simulator_wake_objects PRIVATE -Wall -Wextra -Wpedantic)
target_include_directories(curf_simulator_wake_objects PRIVATE
  "${PROJECT_SOURCE_DIR}/include" "${PROJECT_SOURCE_DIR}/src/simulator/scenario/src"
  "${PROJECT_SOURCE_DIR}/src/simulation/builtin")
target_link_libraries(curf_simulator_wake_objects PUBLIC cuRF::config cuRF::common
  PRIVATE cuRF::wake_model cuRF::strict_math)

# The Simulator's host arithmetic (the typed checks, the dwell timing, the host poses and the
# values it writes into the pipeline) uses the repository's strict floating-point settings
# (no contraction), so its results do not depend on which content libraries happen to be linked.
target_link_libraries(curf_simulator_objects PRIVATE cuRF::strict_math)

add_library(curf_simulator SHARED "${CMAKE_CURRENT_SOURCE_DIR}/src/simulator.cpp"
  $<TARGET_OBJECTS:curf_simulator_objects> $<TARGET_OBJECTS:curf_simulator_sea_objects>
  $<TARGET_OBJECTS:curf_simulator_mesh_objects> $<TARGET_OBJECTS:curf_simulator_wake_objects>
  $<TARGET_OBJECTS:curf_scenario_builders>)
add_library(cuRF::simulator ALIAS curf_simulator)
set_target_properties(curf_simulator PROPERTIES
  EXPORT_NAME simulator OUTPUT_NAME curf_simulator
  VERSION "${CURF_SDK_VERSION}" SOVERSION "${CURF_SDK_ABI_MAJOR}"
  CXX_STANDARD 20 CXX_STANDARD_REQUIRED YES CXX_EXTENSIONS NO
  CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN YES
  POSITION_INDEPENDENT_CODE YES INSTALL_RPATH "$ORIGIN")
target_compile_features(curf_simulator PUBLIC cxx_std_20)
target_compile_definitions(curf_simulator PRIVATE
  CURF_SIMULATOR_BUILD "${_simulator_receiver_hw}")
target_compile_options(curf_simulator PRIVATE -Wall -Wextra -Wpedantic)
# src/simulator/plugins: land clutter's registration by its unambiguous path
# (land_clutter/stage/mechanism.hpp; the complex scene has a stage/mechanism.hpp too).
target_include_directories(curf_simulator
  PUBLIC "$<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/include>"
         "$<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>"
  PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src" "${PROJECT_SOURCE_DIR}/src/simulator/plugins")
target_link_libraries(curf_simulator
  PUBLIC cuRF::common cuRF::config
  PRIVATE cuRF::runtime cuRF::simulator_models CUDA::cudart)
# The same strict floating-point settings as the objects above.
target_link_libraries(curf_simulator PRIVATE cuRF::strict_math)
# Land clutter (curf.land_clutter.clutter), always built: static and hidden, its model
# becomes part of this library and register_builtins registers it.
target_link_libraries(curf_simulator PRIVATE cuRF::land_clutter_core)
# Terrain (curf.terrain.surface and curf.terrain.clutter), always built: the terrain core
# and the clutter mechanism are static and hidden, their models become part of this library and
# register_builtins registers them. The mechanism brings the complex-scene mesh occlusion (the
# OptiX tracer when the build has OptiX, otherwise its stub), which a Simulator never binds.
target_link_libraries(curf_simulator
  PRIVATE cuRF::terrain_core curf_terrain_mechanism curf_terrain_placement)
# The ocean surface (curf.ocean_surface.sea) and sea clutter (curf.sea_clutter.ocean),
# always built: the ocean-surface model library with its core and the sea-clutter mechanism
# with its physics are static and hidden, their models become part of this library and
# register_builtins registers them. The mechanism brings the same complex-scene mesh occlusion
# as terrain's, for hulls, which a Simulator never binds.
target_link_libraries(curf_simulator
  PRIVATE cuRF::ocean_surface_model cuRF::sea_clutter_mechanism)
# The vessel wakes (curf.wake.vessels), always built: the wake model library (the model, the
# Kelvin waves and the film, bubble and foam fields) is static and hidden, its model becomes part
# of this library and register_builtins registers it.
target_link_libraries(curf_simulator PRIVATE cuRF::wake_model)
# The complex scene (curf.complex_scene.mesh and its mechanisms), in a build with OptiX: the
# models library with the solver core and the tracer is static and hidden, its models become part
# of this library and register_builtins registers them.
if(TARGET cuRF::complex_scene_models)
  target_link_libraries(curf_simulator PRIVATE cuRF::complex_scene_models)
endif()
if(CURF_BUILD_RECEIVER_HW)
  # Static and hidden: the effects become part of this library.
  target_link_libraries(curf_simulator PRIVATE cuRF::receiver_hw_core)
endif()
# Symbols of the static libraries linked in stay local, so the library exports only
# curf::Simulator's members (tests/simulator: simulator.exports).
target_link_options(curf_simulator PRIVATE "LINKER:--exclude-libs,ALL")
# Keep the simulator's documented taper dependency when the linker defaults to
# --as-needed. Other link items keep their normal dependency admission.
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
  set(CMAKE_LINK_LIBRARY_USING_CURF_TAPER_NEEDED_SUPPORTED TRUE)
  set(CMAKE_LINK_LIBRARY_USING_CURF_TAPER_NEEDED
    "LINKER:--push-state,--no-as-needed" "<LINK_ITEM>" "LINKER:--pop-state")
  set_property(TARGET curf_simulator PROPERTY
    LINK_LIBRARY_OVERRIDE "CURF_TAPER_NEEDED,curf_taper")
endif()
install(TARGETS curf_simulator EXPORT cuRFTargets
  LIBRARY DESTINATION "${CMAKE_INSTALL_LIBDIR}"
  ARCHIVE DESTINATION "${CMAKE_INSTALL_LIBDIR}"
  RUNTIME DESTINATION "${CMAKE_INSTALL_BINDIR}")
