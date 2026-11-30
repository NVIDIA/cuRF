# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

execute_process(COMMAND "${READELF}" -d "${LIBRARY}"
  RESULT_VARIABLE result OUTPUT_VARIABLE dynamic ERROR_VARIABLE error)
if(NOT result EQUAL 0)
  message(FATAL_ERROR "readelf -d ${LIBRARY} failed: ${error}")
endif()
string(REGEX MATCHALL "\\(NEEDED\\)[^\n]*" needed "${dynamic}")
if(NOT needed MATCHES "libcurf_common\\.so")
  message(FATAL_ERROR "${LIBRARY} is missing the expected libcurf_common dependency:\n${needed}")
endif()
if(needed MATCHES "libcublas(Lt)?\\.so")
  message(FATAL_ERROR "${LIBRARY} has a direct cuBLAS dependency:\n${needed}")
endif()
