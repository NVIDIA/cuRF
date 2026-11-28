# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# A cuRF plug-in built against an installed cuRF SDK. Build it
# with the skill's build.py; the names below are set by new_project.py.
# DO NOT EDIT. Extra sources and libraries go in cmake/user_sources.cmake.
cmake_minimum_required(VERSION 3.30)
project(template_scatterer LANGUAGES CXX CUDA)

find_package(cuRF CONFIG REQUIRED)
include(cmake/track.cmake)
include(cmake/user_sources.cmake)

set(_link_libraries)
if(PLUGIN_MODEL_LINK_LIBRARIES)
  set(_link_libraries LINK_LIBRARIES ${PLUGIN_MODEL_LINK_LIBRARIES})
endif()
curf_add_plugin(template_scatterer_plugin
  VERSION 0.1.0
  PLUGIN_NAME template.scatterer
  SOURCES ${PLUGIN_MODEL_SOURCES} ${PLUGIN_TRACK_SOURCES} src/plugin.cpp
  ${_link_libraries})
target_include_directories(template_scatterer_plugin PRIVATE
  "${CMAKE_CURRENT_SOURCE_DIR}/src" ${PLUGIN_MODEL_INCLUDE_DIRECTORIES})
# A function that runs on the GPU calling one that exists only on the host is a
# warning to nvcc, and the kernel then does nothing at run time. Make it an error.
target_compile_options(template_scatterer_plugin PRIVATE
  "$<$<COMPILE_LANGUAGE:CUDA>:SHELL:--diag-error 20011,20013,20014>")
