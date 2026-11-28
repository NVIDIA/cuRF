# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
cmake_minimum_required(VERSION 3.30.4)
project(cuRFImageFormation LANGUAGES CXX CUDA)
find_package(cuRF REQUIRED CONFIG COMPONENTS processing cphd matx OPTIONAL_COMPONENTS sicd)
set(CURF_EXAMPLE_OUTPUT_DIR "${CMAKE_CURRENT_BINARY_DIR}")
add_subdirectory(cpp)
