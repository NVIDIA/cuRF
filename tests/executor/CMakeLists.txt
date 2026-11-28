# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
find_package(Threads REQUIRED)
add_executable(curf_executor_test executor.cu)
target_link_libraries(curf_executor_test PRIVATE cuRF::runtime Threads::Threads)
set_target_properties(curf_executor_test PROPERTIES CUDA_STANDARD 20 CUDA_STANDARD_REQUIRED YES)
add_test(NAME executor.one_slot COMMAND curf_executor_test)
add_executable(curf_carrier_sink_test carrier.cpp)
target_link_libraries(curf_carrier_sink_test PRIVATE cuRF::runtime Threads::Threads)
add_test(NAME executor.carrier_sink COMMAND curf_carrier_sink_test)
add_executable(curf_model_planning_test model_planning.cpp)
target_link_libraries(curf_model_planning_test PRIVATE cuRF::runtime Threads::Threads)
add_test(NAME executor.model_planning COMMAND curf_model_planning_test)
set_tests_properties(executor.one_slot executor.carrier_sink executor.model_planning PROPERTIES TIMEOUT 90 RESOURCE_LOCK curf_gpu)
