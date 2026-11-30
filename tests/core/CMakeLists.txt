# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
find_package(Threads REQUIRED)
add_executable(curf_core_tensor_test tensor_checked.cpp)
target_link_libraries(curf_core_tensor_test PRIVATE cuRF::common)
add_test(NAME core.checked_tensor COMMAND curf_core_tensor_test)
add_executable(curf_core_lifetime_test lifetime.cpp)
target_link_libraries(curf_core_lifetime_test PRIVATE cuRF::common Threads::Threads)
add_test(NAME core.cuda_lifetime COMMAND curf_core_lifetime_test)
set_tests_properties(core.cuda_lifetime PROPERTIES TIMEOUT 60 RESOURCE_LOCK curf_gpu)
add_executable(curf_core_matx_test matx_bridge.cu)
target_link_libraries(curf_core_matx_test PRIVATE cuRF::common)
set_target_properties(curf_core_matx_test PROPERTIES CUDA_STANDARD 20 CUDA_STANDARD_REQUIRED YES)
add_test(NAME core.matx_lease_bridge COMMAND curf_core_matx_test)
set_tests_properties(core.matx_lease_bridge PROPERTIES TIMEOUT 60 RESOURCE_LOCK curf_gpu)
add_executable(curf_core_registration_failure_test registration_failure.cpp)
target_link_libraries(curf_core_registration_failure_test PRIVATE cuRF::common Threads::Threads)
add_test(NAME core.registration_failure COMMAND curf_core_registration_failure_test)
set_tests_properties(core.registration_failure PROPERTIES TIMEOUT 60 RESOURCE_LOCK curf_gpu)

# The FD geometry proof depends on the host's binary64 environment. Check both
# its refusal behavior and its enclosures against an independent exact oracle.
find_package(Python3 REQUIRED COMPONENTS Interpreter)
add_executable(curf_fd_sar_environment_test fd_sar_environment.cpp)
target_link_libraries(curf_fd_sar_environment_test PRIVATE cuRF::strict_math)
target_compile_options(curf_fd_sar_environment_test PRIVATE
  -Wall -Wextra -Wpedantic -fno-fast-math -frounding-math)
add_test(NAME core.fd_sar_environment COMMAND curf_fd_sar_environment_test environment)
add_test(NAME core.fd_sar_intervals
  COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/test_fd_sar_intervals.py"
          "$<TARGET_FILE:curf_fd_sar_environment_test>")
set_tests_properties(core.fd_sar_environment core.fd_sar_intervals PROPERTIES TIMEOUT 120)

add_executable(curf_core_stream_capture_test stream_capture.cpp)
target_link_libraries(curf_core_stream_capture_test PRIVATE cuRF::common CUDA::cuda_driver)
add_test(NAME core.stream_capture COMMAND curf_core_stream_capture_test)
set_tests_properties(core.stream_capture PROPERTIES TIMEOUT 60 RESOURCE_LOCK curf_gpu)
