# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Scenario files: expand a short point-target radar description into pipeline YAML.

# The scenario parser and the pipeline builders, compiled once and linked into
# curf_scenario and into curf_simulator, which builds the same pipelines
# from typed values. Their symbols stay hidden in both libraries.
add_library(curf_scenario_builders OBJECT
  ${PROJECT_SOURCE_DIR}/src/simulator/scenario/src/parse.cpp ${PROJECT_SOURCE_DIR}/src/simulator/scenario/src/reader.cpp ${PROJECT_SOURCE_DIR}/src/simulator/scenario/src/node.cpp ${PROJECT_SOURCE_DIR}/src/simulator/scenario/src/scene.cpp ${PROJECT_SOURCE_DIR}/src/simulator/scenario/src/radar.cpp
  ${PROJECT_SOURCE_DIR}/src/simulator/scenario/src/simulation.cpp ${PROJECT_SOURCE_DIR}/src/simulator/scenario/src/clutter.cpp ${PROJECT_SOURCE_DIR}/src/simulator/scenario/src/execution.cpp
  ${PROJECT_SOURCE_DIR}/src/simulator/scenario/src/meshes.cpp
  ${PROJECT_SOURCE_DIR}/src/simulator/scenario/src/plausibility.cpp)
set_target_properties(curf_scenario_builders PROPERTIES
  CXX_STANDARD 20 CXX_STANDARD_REQUIRED YES CXX_EXTENSIONS NO
  CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN YES
  POSITION_INDEPENDENT_CODE YES)
target_compile_definitions(curf_scenario_builders PRIVATE CURF_SCENARIO_BUILD)
target_compile_options(curf_scenario_builders PRIVATE -Wall -Wextra -Wpedantic)
target_link_libraries(curf_scenario_builders PUBLIC cuRF::config cuRF::common)
target_include_directories(curf_scenario_builders
  PUBLIC "$<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/include>"
  PRIVATE "${PROJECT_SOURCE_DIR}/src/simulation/builtin")

add_library(curf_scenario SHARED
  ${PROJECT_SOURCE_DIR}/src/simulator/scenario/src/expand.cpp ${PROJECT_SOURCE_DIR}/src/simulator/scenario/src/pd.cpp ${PROJECT_SOURCE_DIR}/src/simulator/scenario/src/fmcw.cpp ${PROJECT_SOURCE_DIR}/src/simulator/scenario/src/sar.cpp
  $<TARGET_OBJECTS:curf_scenario_builders>)
add_library(cuRF::scenario ALIAS curf_scenario)
set_target_properties(curf_scenario PROPERTIES
  EXPORT_NAME scenario OUTPUT_NAME curf_scenario
  VERSION "${CURF_SDK_VERSION}" SOVERSION "${CURF_SDK_ABI_MAJOR}"
  CXX_STANDARD 20 CXX_STANDARD_REQUIRED YES CXX_EXTENSIONS NO
  CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN YES
  POSITION_INDEPENDENT_CODE YES INSTALL_RPATH "$ORIGIN")
target_compile_definitions(curf_scenario PRIVATE CURF_SCENARIO_BUILD)
target_compile_options(curf_scenario PRIVATE -Wall -Wextra -Wpedantic)
# FD Doppler declarations must use the same separately rounded linear platform
# positions as src/simulation/builtin/radio/platform.cpp, including near broadside on ARM.
# The property covers every target of this directory, the builders object library included.
set_source_files_properties(src/radar.cpp PROPERTIES COMPILE_OPTIONS -ffp-contract=off)
target_link_libraries(curf_scenario PUBLIC cuRF::config cuRF::common)
target_include_directories(curf_scenario PUBLIC
  "$<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/include>"
  "$<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>")
install(TARGETS curf_scenario EXPORT cuRFTargets
  LIBRARY DESTINATION "${CMAKE_INSTALL_LIBDIR}"
  ARCHIVE DESTINATION "${CMAKE_INSTALL_LIBDIR}"
  RUNTIME DESTINATION "${CMAKE_INSTALL_BINDIR}")
