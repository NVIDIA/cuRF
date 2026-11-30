# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

add_executable(curf_rng_host_test host.cpp)
target_link_libraries(curf_rng_host_test PRIVATE cuRF::common)
add_test(NAME rng.host COMMAND curf_rng_host_test)

add_executable(curf_rng_registry_failure_test registry_failure.cpp)
target_link_libraries(curf_rng_registry_failure_test PRIVATE cuRF::common)
add_test(NAME rng.registry_failure COMMAND curf_rng_registry_failure_test)

add_executable(curf_rng_device_test device.cu)
set_target_properties(curf_rng_device_test PROPERTIES CUDA_STANDARD 20 CUDA_STANDARD_REQUIRED YES)
target_link_libraries(curf_rng_device_test PRIVATE cuRF::common)
add_test(NAME rng.device COMMAND curf_rng_device_test)
set_tests_properties(rng.device PROPERTIES RESOURCE_LOCK curf_gpu)

add_executable(curf_rng_matx_test matx.cu)
set_target_properties(curf_rng_matx_test PROPERTIES CUDA_STANDARD 20 CUDA_STANDARD_REQUIRED YES)
target_link_libraries(curf_rng_matx_test PRIVATE cuRF::common)
add_test(NAME rng.matx COMMAND curf_rng_matx_test)
set_tests_properties(rng.matx PROPERTIES RESOURCE_LOCK curf_gpu)
