# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# A consumer build configured against the SDK at one prefix, then reconfigured
# against the SDK at another after the first is removed (an SDK reinstalled
# elsewhere), must configure. Inputs: SDK (install prefix), WORK (scratch
# directory owned by this test), PREFIX_PATH (':'-separated dependency prefixes), CXX.
file(REMOVE_RECURSE "${WORK}")
file(MAKE_DIRECTORY "${WORK}/consumer")
file(WRITE "${WORK}/consumer/CMakeLists.txt" "cmake_minimum_required(VERSION 3.30)
project(curf_reconfigure_consumer LANGUAGES CXX)
find_package(cuRF CONFIG REQUIRED COMPONENTS common)
")
foreach(prefix old new)
  file(CREATE_LINK "${SDK}" "${WORK}/${prefix}" SYMBOLIC)
  set(ENV{CMAKE_PREFIX_PATH} "${WORK}/${prefix}:${PREFIX_PATH}")
  execute_process(COMMAND "${CMAKE_COMMAND}" -S "${WORK}/consumer" -B "${WORK}/build"
    "-DCMAKE_CXX_COMPILER=${CXX}" RESULT_VARIABLE result OUTPUT_VARIABLE out ERROR_VARIABLE out)
  if(NOT result EQUAL 0)
    message(FATAL_ERROR "configure against the ${prefix} prefix failed (${result}):\n${out}")
  endif()
  file(REMOVE "${WORK}/${prefix}")
endforeach()
file(REMOVE_RECURSE "${WORK}")
