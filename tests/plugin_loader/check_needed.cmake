# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# The runtime library must load on a host with no NVIDIA driver, so it must not list the driver
# library among its required libraries. It must still list the SDK core, which a sealed plug-in
# expects to find loaded. Arguments: READELF, LIBRARY.

execute_process(COMMAND "${READELF}" -d "${LIBRARY}"
  RESULT_VARIABLE result OUTPUT_VARIABLE dynamic ERROR_VARIABLE error)
if(NOT result EQUAL 0)
  message(FATAL_ERROR "readelf -d ${LIBRARY} failed: ${error}")
endif()
string(REGEX MATCHALL "\\(NEEDED\\)[^\n]*" needed "${dynamic}")
if(needed MATCHES "libcuda\\.so")
  message(FATAL_ERROR "${LIBRARY} requires the driver library:\n${needed}")
endif()
if(NOT needed MATCHES "libcurf_common\\.so")
  message(FATAL_ERROR "${LIBRARY} no longer requires libcurf_common:\n${needed}")
endif()
