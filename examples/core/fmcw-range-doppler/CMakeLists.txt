# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

cmake_minimum_required(VERSION 3.30)
project(curf_fmcw_range_doppler_example LANGUAGES CXX)

find_package(cuRF CONFIG REQUIRED COMPONENTS core)
add_executable(fmcw_range_doppler main.cpp)
target_compile_features(fmcw_range_doppler PRIVATE cxx_std_20)
target_link_libraries(fmcw_range_doppler PRIVATE cuRF::core)
