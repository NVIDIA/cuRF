# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

include_guard(GLOBAL)

function(curf_validate_architectures architectures)
  if("${architectures}" STREQUAL "")
    message(FATAL_ERROR "cuRF requires a nonempty explicit CUDA architecture list.")
  endif()
  foreach(architecture IN LISTS architectures)
    if(NOT architecture MATCHES "^([0-9]+)(-real|-virtual)?$")
      message(FATAL_ERROR
        "cuRF CUDA architecture '${architecture}' is not an explicit numeric target. "
        "Use a list such as 87;90;100. native, all, all-major, and OFF are not SDK targets.")
    endif()
    if(CMAKE_MATCH_1 LESS 80)
      message(FATAL_ERROR "cuRF requires Ampere or newer (sm_80+); found '${architecture}'.")
    endif()
  endforeach()
endfunction()

function(curf_validate_cxx_toolchain)
  if(CMAKE_VERSION VERSION_LESS 3.30)
    message(FATAL_ERROR "cuRF requires CMake 3.30 or newer.")
  endif()
  if(DEFINED CMAKE_CXX_STANDARD AND CMAKE_CXX_STANDARD LESS 20)
    message(FATAL_ERROR "cuRF requires C++20 or newer; requested ${CMAKE_CXX_STANDARD}.")
  endif()
  if(NOT CMAKE_CXX_COMPILER_ID STREQUAL "GNU" OR
     CMAKE_CXX_COMPILER_VERSION VERSION_LESS 13 OR
     NOT CMAKE_CXX_COMPILER_VERSION VERSION_LESS 14)
    message(FATAL_ERROR
      "cuRF's supported SDK ABI requires GCC 13.x; found "
      "${CMAKE_CXX_COMPILER_ID} ${CMAKE_CXX_COMPILER_VERSION}.")
  endif()
  foreach(flags IN ITEMS CMAKE_CXX_FLAGS CMAKE_CUDA_FLAGS)
    if("${${flags}}" MATCHES "_GLIBCXX_USE_CXX11_ABI[= ]+0")
      message(FATAL_ERROR "cuRF requires _GLIBCXX_USE_CXX11_ABI=1; ${flags} selects ABI 0.")
    endif()
    if("${${flags}}" MATCHES "MATX_INDEX_32_BIT")
      message(FATAL_ERROR "cuRF requires 64-bit MatX indices; ${flags} defines MATX_INDEX_32_BIT.")
    endif()
  endforeach()
endfunction()

function(curf_validate_cuda_toolchain)
  if(DEFINED CMAKE_CUDA_STANDARD AND CMAKE_CUDA_STANDARD LESS 20)
    message(FATAL_ERROR "cuRF requires CUDA C++20 or newer; requested ${CMAKE_CUDA_STANDARD}.")
  endif()
  if(NOT CMAKE_CUDA_COMPILER_ID STREQUAL "NVIDIA" OR
     CMAKE_CUDA_COMPILER_VERSION VERSION_LESS 13 OR
     NOT CMAKE_CUDA_COMPILER_VERSION VERSION_LESS 14)
    message(FATAL_ERROR
      "cuRF requires nvcc 13.x; found ${CMAKE_CUDA_COMPILER_ID} ${CMAKE_CUDA_COMPILER_VERSION}.")
  endif()

  # nvcc's host compiler can differ from CMAKE_CXX_COMPILER, or be selected by
  # nvcc's environment when CMAKE_CUDA_HOST_COMPILER is empty. Check actual code.
  string(SHA256 host_check_key
    "${CMAKE_CUDA_COMPILER}|${CMAKE_CUDA_HOST_COMPILER}|${CMAKE_CUDA_FLAGS}|${CMAKE_CUDA_FLAGS_DEBUG}|${CMAKE_CUDA_FLAGS_RELEASE}|${CMAKE_CUDA_FLAGS_RELWITHDEBINFO}|${CMAKE_CUDA_FLAGS_MINSIZEREL}")
  get_property(checked_host_key GLOBAL PROPERTY CURF_CUDA_HOST_CHECK_KEY)
  if(NOT host_check_key STREQUAL checked_host_key)
    include(CheckSourceCompiles)
    unset(CURF_CUDA_HOST_GCC_13 CACHE)
    check_source_compiles(CUDA [=[
      #if !defined(__GNUC__) || __GNUC__ != 13 || defined(__clang__)
      #error "The supported cuRF CUDA host compiler is GCC 13.x."
      #endif
      int main() { return 0; }
    ]=] CURF_CUDA_HOST_GCC_13)
    if(NOT CURF_CUDA_HOST_GCC_13)
      message(FATAL_ERROR
        "cuRF requires nvcc's actual host compiler to be GCC 13.x. "
        "Set CMAKE_CUDA_HOST_COMPILER to the supported GCC compiler before "
        "enabling CUDA. See CMakeFiles/CMakeConfigureLog.yaml.")
    endif()
    set_property(GLOBAL PROPERTY CURF_CUDA_HOST_CHECK_KEY "${host_check_key}")
  endif()
endfunction()
