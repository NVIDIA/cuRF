# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
cmake_minimum_required(VERSION 3.24)
project(curf_ddm_example LANGUAGES CXX)
find_package(CUDAToolkit REQUIRED)
find_package(cuRF CONFIG REQUIRED COMPONENTS core)
add_executable(ddm_replay replay.cpp)
target_compile_features(ddm_replay PRIVATE cxx_std_20)
target_link_libraries(ddm_replay PRIVATE cuRF::core CUDA::cudart)
