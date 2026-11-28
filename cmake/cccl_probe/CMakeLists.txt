# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

cmake_minimum_required(VERSION 3.30)
project(cuRFCCCLHeaderProbe LANGUAGES CXX)

find_package(CUDAToolkit 13.0 REQUIRED)
find_package(CCCL 3.3.4 EXACT REQUIRED CONFIG)
find_package(MatX 1.1.0 EXACT REQUIRED CONFIG)
add_library(curf_cccl_header_probe STATIC cccl_headers.cpp)
target_compile_features(curf_cccl_header_probe PRIVATE cxx_std_20)
target_compile_definitions(curf_cccl_header_probe PRIVATE _GLIBCXX_USE_CXX11_ABI=1)
target_link_libraries(curf_cccl_header_probe PRIVATE CUDA::cudart matx::matx CCCL::CCCL)
