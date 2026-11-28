# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# The processing libraries must load on a host with no NVIDIA driver: the SDK libraries that need
# them are loaded by tests that run without a GPU. They call the few driver functions they use
# through the CUDA runtime, so no library may list libcuda among its required libraries.
# Arguments: READELF, LIBRARIES (a list).

foreach(library IN LISTS LIBRARIES)
  execute_process(COMMAND "${READELF}" -d "${library}"
    RESULT_VARIABLE result OUTPUT_VARIABLE dynamic ERROR_VARIABLE error)
  if(NOT result EQUAL 0)
    message(FATAL_ERROR "readelf -d ${library} failed: ${error}")
  endif()
  string(REGEX MATCHALL "\\(NEEDED\\)[^\n]*" needed "${dynamic}")
  if(needed MATCHES "libcuda\\.so")
    message(FATAL_ERROR "${library} requires the driver library:\n${needed}")
  endif()
endforeach()
