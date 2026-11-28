# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

cmake_minimum_required(VERSION 3.30.4)
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    message(FATAL_ERROR "Supply an explicit CMAKE_CUDA_ARCHITECTURES, for example 90")
endif()
project(cuRFDependencyProbe LANGUAGES CXX CUDA)
find_package(CUDAToolkit 13 REQUIRED)

# Reuse the SDK's qualified installed dependency profile. Provisioning is explicit;
# configuring this separate developer project never fetches upstream sources.
find_package(CCCL 3.3.4 EXACT CONFIG REQUIRED)
find_package(MatX 1.1.0 EXACT CONFIG REQUIRED)
include("${CMAKE_CURRENT_SOURCE_DIR}/../../../cmake/cuRFDependencies.cmake")
curf_validate_cccl_headers()

enable_testing()
foreach(_order IN ITEMS canonical_first matx_first)
    add_executable(${_order} probe.cu)
    set_target_properties(${_order} PROPERTIES CUDA_RUNTIME_LIBRARY Shared)
    target_compile_features(${_order} PRIVATE cuda_std_20)
    target_compile_options(${_order} PRIVATE --default-stream=per-thread)
    target_include_directories(${_order} PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/../../../third_party/dlpack/include")
    if(_order STREQUAL canonical_first)
        target_compile_definitions(${_order} PRIVATE CURF_CANONICAL_FIRST=1)
    endif()
    target_link_libraries(${_order} PRIVATE matx::matx)
    add_test(NAME ${_order} COMMAND ${_order})
endforeach()

# Resource qualification stays separate from the public cuRF implementation.
add_executable(fft_resources fft_resources.cu)
target_compile_features(fft_resources PRIVATE cuda_std_20)
target_compile_options(fft_resources PRIVATE --extended-lambda)
target_link_libraries(fft_resources PRIVATE matx::matx)
set_target_properties(fft_resources PROPERTIES CUDA_RUNTIME_LIBRARY Shared)
add_test(NAME fft_resources COMMAND fft_resources)
