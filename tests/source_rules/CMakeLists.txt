# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Source rules checked on the tree. No stage may convert a bound model to a
# concrete class: stages reach models only through their I* contract
# interfaces.
find_package(Python3 COMPONENTS Interpreter REQUIRED)
set(_curf_repository_root "${CMAKE_CURRENT_SOURCE_DIR}/../..")
cmake_path(NORMAL_PATH _curf_repository_root)

add_test(NAME source_rules.model_casts
  COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/check_model_casts.py
    ${_curf_repository_root}/src/simulator/plugins ${_curf_repository_root}/src/simulation ${_curf_repository_root}/examples/simulation/plugins)
