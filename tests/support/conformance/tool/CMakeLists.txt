# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
add_executable(curf_conformance main.cpp)
target_link_libraries(curf_conformance PRIVATE cuRF::testing)
set_target_properties(curf_conformance PROPERTIES OUTPUT_NAME curf-conformance
  CXX_STANDARD 20 CXX_STANDARD_REQUIRED YES CXX_EXTENSIONS NO)
target_compile_options(curf_conformance PRIVATE -Wall -Wextra -Wpedantic)
