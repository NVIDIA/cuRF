# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

include_guard(GLOBAL)

function(curf_validate_cccl_headers)
  # Recreate dependency targets in a standalone project. Source-file probes
  # export imported target interfaces but miss CCCL's internal Thrust aliases.
  # The project uses Common's actual link order and selected package directories.
  file(REAL_PATH "${CUDAToolkit_BIN_DIR}/.." probe_cuda_root)
  # One probe build per probe source: a consumer build reconfigured against an SDK at
  # another prefix must not reuse a probe cache that names the old source directory.
  string(MD5 probe_key "${CMAKE_CURRENT_FUNCTION_LIST_DIR}")
  string(SUBSTRING "${probe_key}" 0 12 probe_key)
  try_compile(CURF_CCCL_HEADERS_3_3_4
    PROJECT cuRFCCCLHeaderProbe
    SOURCE_DIR "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/cccl_probe"
    BINARY_DIR "${CMAKE_CURRENT_BINARY_DIR}/CMakeFiles/curf-cccl-headers-${probe_key}"
    TARGET curf_cccl_header_probe
    NO_CACHE
    CMAKE_FLAGS
      "-DCMAKE_CXX_COMPILER:FILEPATH=${CMAKE_CXX_COMPILER}"
      "-DCMAKE_CXX_FLAGS:STRING=${CMAKE_CXX_FLAGS}"
      "-DCMAKE_CXX_FLAGS_DEBUG:STRING=${CMAKE_CXX_FLAGS_DEBUG}"
      "-DCMAKE_CXX_FLAGS_RELEASE:STRING=${CMAKE_CXX_FLAGS_RELEASE}"
      "-DCMAKE_CXX_FLAGS_RELWITHDEBINFO:STRING=${CMAKE_CXX_FLAGS_RELWITHDEBINFO}"
      "-DCMAKE_CXX_FLAGS_MINSIZEREL:STRING=${CMAKE_CXX_FLAGS_MINSIZEREL}"
      "-DCMAKE_BUILD_TYPE:STRING=${CMAKE_BUILD_TYPE}"
      "-DCMAKE_PREFIX_PATH:STRING=${CMAKE_PREFIX_PATH}"
      "-DCUDAToolkit_ROOT:PATH=${probe_cuda_root}"
      "-DMatX_DIR:PATH=${MatX_DIR}"
      "-DCCCL_DIR:PATH=${CCCL_DIR}"
    OUTPUT_VARIABLE probe_output)
  file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/cuRFCCCLHeaders.log" "${probe_output}")
  if(NOT CURF_CCCL_HEADERS_3_3_4)
    message(FATAL_ERROR
      "cuRF requires matching CCCL/libcu++/Thrust/CUB 3.3.4 and MatX 1.1.0 active headers, "
      "64-bit MatX indices, and MATX_DISABLE_CUB_CACHE enabled for qualified normalization capture. "
      "Supply MatX 1.1.0 and CCCL 3.3.4 packages from the same dependency prefix; "
      "remove older include paths that shadow them. See "
      "${CMAKE_CURRENT_BINARY_DIR}/cuRFCCCLHeaders.log and CMakeFiles/CMakeConfigureLog.yaml.")
  endif()
endfunction()
