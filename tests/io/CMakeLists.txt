# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
add_executable(curf_raw_writer_inputs_test raw_writer_inputs.cpp)
target_link_libraries(curf_raw_writer_inputs_test PRIVATE cuRF::io)
add_test(NAME io.raw_writer_inputs COMMAND curf_raw_writer_inputs_test
  "${CMAKE_CURRENT_BINARY_DIR}/unused-output")
set_tests_properties(io.raw_writer_inputs PROPERTIES TIMEOUT 30)

add_executable(curf_mechanism_list_test mechanism_list.cpp)
target_link_libraries(curf_mechanism_list_test PRIVATE cuRF::io)
add_test(NAME io.mechanism_list COMMAND curf_mechanism_list_test)
set_tests_properties(io.mechanism_list PROPERTIES TIMEOUT 30)
