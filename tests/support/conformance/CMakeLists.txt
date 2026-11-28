# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Plug-in conformance checker and its curf-conformance tool, for tests only.
find_package(Threads REQUIRED)
add_library(curf_testing STATIC
  src/allocator.cpp src/conformance.cpp src/case_support.cpp src/schema_checks.cpp
  src/signal_cases.cpp src/explicit_setup.cpp src/harness.cpp src/output_grading.cpp
  src/ownership.cpp src/concurrency.cpp src/signal_domain.cpp src/variants.cpp
  src/producer_cases.cpp src/ordered_replay.cpp)
add_library(cuRF::testing ALIAS curf_testing)
set_target_properties(curf_testing PROPERTIES
  CXX_STANDARD 20 CXX_STANDARD_REQUIRED YES CXX_EXTENSIONS NO POSITION_INDEPENDENT_CODE YES)
target_compile_definitions(curf_testing PRIVATE CURF_TESTING_BUILD)
target_include_directories(curf_testing PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include")
target_link_libraries(curf_testing PUBLIC cuRF::runtime PRIVATE cuRF::validation Threads::Threads)
target_compile_options(curf_testing PRIVATE -Wall -Wextra -Wpedantic)
add_subdirectory(tool)
