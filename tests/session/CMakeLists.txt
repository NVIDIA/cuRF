# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
add_executable(curf_session_test session.cpp)
target_link_libraries(curf_session_test PRIVATE cuRF::runtime)
add_test(NAME session.public COMMAND curf_session_test)
set_tests_properties(session.public PROPERTIES TIMEOUT 30 RESOURCE_LOCK curf_gpu)
add_executable(curf_session_stop_test stop.cpp)
target_link_libraries(curf_session_stop_test PRIVATE cuRF::runtime)
add_test(NAME session.stop COMMAND curf_session_stop_test)
set_tests_properties(session.stop PROPERTIES TIMEOUT 30 RESOURCE_LOCK curf_gpu)
# Session::configure from a pipeline tree: equivalence with the YAML text, no YAML work on the
# tree path, and the one-configuration lifecycle.
add_executable(curf_session_tree_test tree.cpp)
target_link_libraries(curf_session_tree_test PRIVATE cuRF::runtime)
target_compile_options(curf_session_tree_test PRIVATE -Wall -Wextra -Wpedantic)
add_test(NAME session.tree COMMAND curf_session_tree_test)
set_tests_properties(session.tree PROPERTIES TIMEOUT 30 RESOURCE_LOCK curf_gpu)
# A point-target pulse-Doppler pipeline and its run context from trees, against the YAML text,
# with the simulation types registered as built-ins; RunContextOwner::from_params.
add_executable(curf_session_tree_pd_test tree_pd.cpp)
target_link_libraries(curf_session_tree_pd_test PRIVATE cuRF::runtime cuRF::simulator_models)
target_compile_options(curf_session_tree_pd_test PRIVATE -Wall -Wextra -Wpedantic)
add_test(NAME session.tree_pd COMMAND curf_session_tree_pd_test)
set_tests_properties(session.tree_pd PROPERTIES TIMEOUT 300 RESOURCE_LOCK curf_gpu)
# Positional aggregate initializers of the re-arm types that omit an optional member compile
# without -Wmissing-field-initializers (an error here); the program checks the omitted members.
add_executable(curf_session_aggregates_test aggregates.cpp)
target_link_libraries(curf_session_aggregates_test PRIVATE cuRF::runtime)
target_compile_options(curf_session_aggregates_test PRIVATE
  -Wall -Wextra -Wpedantic -Werror=missing-field-initializers)
set_target_properties(curf_session_aggregates_test PROPERTIES
  CXX_STANDARD 20 CXX_STANDARD_REQUIRED YES)
add_test(NAME session.aggregates COMMAND curf_session_aggregates_test)
set_tests_properties(session.aggregates PROPERTIES TIMEOUT 30)
