# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Schema bounds of the simulation types: each value the constructor refuses (zero where it
# requires a positive value, an unsupported ID or enumerated value) is refused at validation
# with the key's path, and a valid value passes. Host only; no model is created.
add_executable(curf_schema_bounds_test schema_bounds.cpp)
target_link_libraries(curf_schema_bounds_test PRIVATE
  cuRF::simulator_models cuRF::runtime cuRF::config)
target_compile_options(curf_schema_bounds_test PRIVATE -Wall -Wextra -Wpedantic)
set_target_properties(curf_schema_bounds_test PROPERTIES
  CXX_STANDARD 20 CXX_STANDARD_REQUIRED YES)

add_test(NAME schema_bounds.simulation COMMAND curf_schema_bounds_test)
set_tests_properties(schema_bounds.simulation PROPERTIES TIMEOUT 60 LABELS schema)
