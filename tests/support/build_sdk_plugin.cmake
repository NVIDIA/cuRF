# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Configure, build and install one out-of-tree plug-in project, finding cuRF only through the
# installed SDK.
# Inputs: SDK (install prefix), SOURCE (plug-in project), WORK (scratch directory owned by this
# test), PLUGIN_FILE (the installed library file names, ':'-separated), PREFIX_PATH
# (':'-separated third-party dependency prefixes), compilers (CXX, CUDA_HOST), and optional parent
# build-tool selection (GENERATOR, MAKE_PROGRAM).
foreach(required SDK SOURCE WORK)
  if(NOT DEFINED ${required} OR NOT IS_ABSOLUTE "${${required}}")
    message(FATAL_ERROR "${required} must be an absolute path")
  endif()
endforeach()
if(NOT DEFINED PLUGIN_FILE OR PLUGIN_FILE STREQUAL "")
  message(FATAL_ERROR "PLUGIN_FILE is required")
endif()
file(REMOVE_RECURSE "${WORK}")
file(MAKE_DIRECTORY "${WORK}")

function(run_checked step)
  execute_process(COMMAND ${ARGN} RESULT_VARIABLE result
    OUTPUT_FILE "${WORK}/${step}.log" ERROR_FILE "${WORK}/${step}.log")
  if(NOT result EQUAL 0)
    file(READ "${WORK}/${step}.log" output)
    message(FATAL_ERROR "${step} failed (${result}):\n${output}")
  endif()
endfunction()

# A list argument would split at its semicolons; the environment variable takes the platform
# path separator instead.
set(ENV{CMAKE_PREFIX_PATH} "${SDK}:${PREFIX_PATH}")
# Match the parent build instead of adding an unadvertised Ninja dependency.
set(_build_tool_args)
if(DEFINED GENERATOR AND NOT "${GENERATOR}" STREQUAL "")
  list(APPEND _build_tool_args -G "${GENERATOR}")
endif()
if(DEFINED MAKE_PROGRAM AND NOT "${MAKE_PROGRAM}" STREQUAL "")
  list(APPEND _build_tool_args "-DCMAKE_MAKE_PROGRAM:FILEPATH=${MAKE_PROGRAM}")
endif()
run_checked(configure "${CMAKE_COMMAND}" -S "${SOURCE}" -B "${WORK}/build" ${_build_tool_args}
  "-DCMAKE_INSTALL_PREFIX=${WORK}/install"
  "-DCMAKE_CXX_COMPILER=${CXX}" "-DCMAKE_CUDA_HOST_COMPILER=${CUDA_HOST}"
  -DCMAKE_BUILD_TYPE=Release)
run_checked(build "${CMAKE_COMMAND}" --build "${WORK}/build" --parallel 2)
run_checked(install "${CMAKE_COMMAND}" --install "${WORK}/build")
string(REPLACE ":" ";" _plugin_files "${PLUGIN_FILE}")
foreach(library IN LISTS _plugin_files)
  if(NOT EXISTS "${WORK}/install/lib/curf/plugins/${library}")
    message(FATAL_ERROR "the plugin was not installed: ${library}")
  endif()
endforeach()
