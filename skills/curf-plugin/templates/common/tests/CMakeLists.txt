# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# The check tool: the model alone, without cuRF. DO NOT EDIT.
cmake_minimum_required(VERSION 3.30)
set(_root "${CMAKE_CURRENT_SOURCE_DIR}/..")
include("${_root}/cmake/track.cmake")
if("CUDA" IN_LIST PLUGIN_DUMP_LANGUAGES AND NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
  set(CMAKE_CUDA_ARCHITECTURES native)
endif()
project(model_dump LANGUAGES ${PLUGIN_DUMP_LANGUAGES})
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

include("${_root}/cmake/user_sources.cmake")
set(_sources)
foreach(source IN LISTS PLUGIN_MODEL_SOURCES)
  cmake_path(ABSOLUTE_PATH source BASE_DIRECTORY "${_root}" OUTPUT_VARIABLE source)
  list(APPEND _sources "${source}")
endforeach()
set(_includes)
foreach(directory IN LISTS PLUGIN_MODEL_INCLUDE_DIRECTORIES)
  cmake_path(ABSOLUTE_PATH directory BASE_DIRECTORY "${_root}" OUTPUT_VARIABLE directory)
  list(APPEND _includes "${directory}")
endforeach()

add_executable(model_dump "${_root}/${PLUGIN_DUMP_SOURCE}" ${_sources})
target_include_directories(model_dump PRIVATE
  "${_root}/src" "${CMAKE_CURRENT_SOURCE_DIR}" ${_includes})
target_link_libraries(model_dump PRIVATE ${PLUGIN_MODEL_LINK_LIBRARIES})
if("CUDA" IN_LIST PLUGIN_DUMP_LANGUAGES)
  find_package(CUDAToolkit REQUIRED)
  target_link_libraries(model_dump PRIVATE CUDA::cudart)
endif()
