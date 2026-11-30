# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Fails when LIBRARY (the shipped libcurf_simulator) needs (readelf -d, its NEEDED entries) a
# library it must not, or lacks one it must:
# - absent: the CUDA driver library libcuda (the content linked in, land clutter, terrain, the
#   ocean surface, sea clutter, the vessel wakes and the complex scene, links the OptiX tracer,
#   which reaches the driver through the CUDA runtime), the OptiX library libnvoptix (loaded with
#   dlopen), any
#   plug-in library and any other cuRF shared library: the content is linked in statically;
# - present: the SDK libraries the Simulator is documented to need (libcurf_simulation,
#   _runtime, _radio, _contracts, _taper, _common, and _config, which cuRF::simulator links
#   publicly and the linked wake model calls to validate its params), the CUDA runtime and
#   cuFFT.
# The toolchain's own libraries (C, C++, math, the dynamic loader) are not checked.
# Usage: cmake -DLIBRARY=<path> -P check_needed.cmake
cmake_minimum_required(VERSION 3.20)
find_program(READELF readelf REQUIRED)
execute_process(COMMAND "${READELF}" -d "${LIBRARY}"
  OUTPUT_VARIABLE dynamic RESULT_VARIABLE result ERROR_VARIABLE errors)
if(NOT result EQUAL 0)
  message(FATAL_ERROR "readelf failed on ${LIBRARY}: ${errors}")
endif()
string(REGEX MATCHALL "Shared library: \\[[^]]+\\]" entries "${dynamic}")
set(needed)
foreach(entry IN LISTS entries)
  string(REGEX REPLACE "^Shared library: \\[([^].]+)\\..*\\]$" "\\1" name "${entry}")
  list(APPEND needed "${name}")
endforeach()
set(sdk libcurf_simulation libcurf_runtime libcurf_radio libcurf_contracts
  libcurf_taper libcurf_common libcurf_config)
foreach(name IN LISTS needed)
  if(name MATCHES "^libcuda$" OR name MATCHES "^libnvoptix")
    message(FATAL_ERROR "${LIBRARY} needs ${name}, which it must reach without a NEEDED entry")
  endif()
  if(name MATCHES "^libcurf_" AND NOT name IN_LIST sdk)
    message(FATAL_ERROR
      "${LIBRARY} needs ${name}: a plug-in or content library, which must be linked in")
  endif()
endforeach()
foreach(name IN LISTS sdk ITEMS libcudart libcufft)
  if(NOT name IN_LIST needed)
    message(FATAL_ERROR "${LIBRARY} no longer needs ${name} ([${needed}])")
  endif()
endforeach()
message(STATUS "${LIBRARY} needs [${needed}]")
