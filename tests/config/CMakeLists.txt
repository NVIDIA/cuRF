# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
add_executable(curf_config_test validation.cpp)
target_link_libraries(curf_config_test PRIVATE cuRF::config)
target_compile_options(curf_config_test PRIVATE -Wall -Wextra -Wpedantic)
add_test(NAME config.validation COMMAND curf_config_test)
add_executable(curf_config_copy_test copy.cpp)
target_link_libraries(curf_config_copy_test PRIVATE cuRF::config)
target_compile_options(curf_config_copy_test PRIVATE -Wall -Wextra -Wpedantic)
add_test(NAME config.copy_params COMMAND curf_config_copy_test)
add_executable(curf_config_tree_test tree.cpp)
target_link_libraries(curf_config_tree_test PRIVATE cuRF::config)
target_compile_options(curf_config_tree_test PRIVATE -Wall -Wextra -Wpedantic)
add_test(NAME config.param_tree COMMAND curf_config_tree_test)
