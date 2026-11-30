# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
cmake_minimum_required(VERSION 3.25)
project(curf_sicd_example LANGUAGES CXX)

if(NOT TARGET cuRF::sicd)
  find_package(cuRF CONFIG REQUIRED COMPONENTS sicd)
endif()
add_executable(curf_sicd_example main.cpp)
target_compile_features(curf_sicd_example PRIVATE cxx_std_20)
target_link_libraries(curf_sicd_example PRIVATE cuRF::sicd)
