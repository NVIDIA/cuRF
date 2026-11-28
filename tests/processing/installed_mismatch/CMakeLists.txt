# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

cmake_minimum_required(VERSION 3.30.4)
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES AND "$ENV{CUDAARCHS}" STREQUAL "")
    set(CMAKE_CUDA_ARCHITECTURES native)
endif()
project(cuRFInstalledMismatch LANGUAGES C CXX CUDA)
find_package(cuRF CONFIG REQUIRED COMPONENTS processing bootstrap)

add_executable(mismatch_c mismatch.c)
set_target_properties(mismatch_c PROPERTIES C_STANDARD 11 C_STANDARD_REQUIRED ON C_EXTENSIONS OFF)
target_compile_options(mismatch_c PRIVATE -Wall -Wextra -Werror -pedantic-errors)

add_executable(mismatch_cpp mismatch.cpp)
target_compile_features(mismatch_cpp PRIVATE cxx_std_20)
set_target_properties(mismatch_cpp PROPERTIES CXX_EXTENSIONS OFF)
target_compile_options(mismatch_cpp PRIVATE -Wall -Wextra -Werror -pedantic-errors)

# Exercise the same public bootstrap when the convenience is compiled by nvcc.
configure_file(mismatch.cpp "${CMAKE_CURRENT_BINARY_DIR}/mismatch.cu" COPYONLY)
add_executable(mismatch_cuda "${CMAKE_CURRENT_BINARY_DIR}/mismatch.cu")
target_compile_features(mismatch_cuda PRIVATE cuda_std_20)
set_target_properties(mismatch_cuda PROPERTIES CUDA_EXTENSIONS OFF CUDA_RUNTIME_LIBRARY Shared)
target_compile_options(mismatch_cuda PRIVATE --default-stream=per-thread)

enable_testing()
foreach(_language IN ITEMS c cpp cuda)
    target_link_libraries(mismatch_${_language} PRIVATE cuRF::curf)
    add_test(NAME contract_mismatch_${_language} COMMAND mismatch_${_language})
endforeach()
