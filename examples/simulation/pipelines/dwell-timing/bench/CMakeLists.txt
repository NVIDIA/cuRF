# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Standalone consumer of the installed SDK:
#   cmake -S bench -B BUILD -DCMAKE_PREFIX_PATH="SDK_PREFIX;/opt/curf/deps" && cmake --build BUILD
cmake_minimum_required(VERSION 3.26)
project(dwell_bench LANGUAGES CXX)
find_package(cuRF REQUIRED)
find_package(CUDAToolkit REQUIRED)
add_executable(dwell_bench dwell_bench.cpp)
target_compile_features(dwell_bench PRIVATE cxx_std_20)
target_link_libraries(dwell_bench PRIVATE cuRF::runtime CUDA::cudart)
