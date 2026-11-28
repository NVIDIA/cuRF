# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0
cmake_minimum_required(VERSION 3.30.4)
project(cuRFImageSmoke LANGUAGES CXX CUDA)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
find_package(CUDAToolkit 13 REQUIRED)
find_package(yaml-cpp CONFIG REQUIRED)
find_package(spdlog CONFIG REQUIRED)
find_package(OpenSSL 3 REQUIRED COMPONENTS Crypto)
find_package(CCCL 3.3.4 EXACT CONFIG REQUIRED)
find_package(MatX 1.1.0 EXACT CONFIG REQUIRED)
find_path(OPTIX_INCLUDE_DIR optix.h
  HINTS "$ENV{CURF_OPTIX_INCLUDE_DIR}" REQUIRED)

add_executable(host_dependencies host_dependencies.cpp)
target_link_libraries(host_dependencies PRIVATE yaml-cpp::yaml-cpp spdlog::spdlog OpenSSL::Crypto)
add_executable(cuda_dependencies cuda_dependencies.cu)
target_include_directories(cuda_dependencies PRIVATE "${OPTIX_INCLUDE_DIR}")
target_link_libraries(cuda_dependencies PRIVATE
  matx::matx CCCL::CCCL CUDA::cudart CUDA::cufft CUDA::cublas "${CMAKE_DL_LIBS}")
enable_testing()
add_test(NAME image_host_dependencies COMMAND host_dependencies)
add_test(NAME image_cuda_dependencies COMMAND cuda_dependencies)
set_tests_properties(image_cuda_dependencies PROPERTIES RUN_SERIAL TRUE)
