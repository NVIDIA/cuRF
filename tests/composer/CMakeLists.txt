# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
curf_add_plugin(composer_fixture VERSION 1.0.0 PLUGIN_NAME fixture.composer
  SOURCES fixture_plugin.cu INSTALL_DESTINATION lib/curf/test-plugins)
target_link_options(composer_fixture PRIVATE "LINKER:--version-script=${CMAKE_CURRENT_SOURCE_DIR}/fixture_symbols.map")
add_executable(curf_composer_test public.cpp)
target_link_libraries(curf_composer_test PRIVATE cuRF::runtime)
add_test(NAME composer.public
  COMMAND "${CMAKE_COMMAND}" "-DCOMPOSER_CONSUMER=$<TARGET_FILE:curf_composer_test>"
    "-DCOMPOSER_PLUGIN=$<TARGET_FILE:composer_fixture>"
    "-DCOMPOSER_EVIDENCE_ROOT=${CMAKE_CURRENT_BINARY_DIR}/evidence"
    -P "${CMAKE_CURRENT_SOURCE_DIR}/run_focused.cmake")
set_tests_properties(composer.public PROPERTIES TIMEOUT 90 RESOURCE_LOCK curf_gpu)

# A stage registration's derives_capacity must agree with its instance.
add_executable(curf_composer_capacity_declaration_test capacity_declaration.cpp)
target_link_libraries(curf_composer_capacity_declaration_test PRIVATE cuRF::runtime)
target_compile_options(curf_composer_capacity_declaration_test PRIVATE -Wall -Wextra -Wpedantic)
add_test(NAME composer.capacity_declaration COMMAND curf_composer_capacity_declaration_test)
set_tests_properties(composer.capacity_declaration PROPERTIES TIMEOUT 60)

# A stage registration's needs_run_context names the stage before prepare.
add_executable(curf_composer_run_context_declaration_test run_context_declaration.cpp)
target_link_libraries(curf_composer_run_context_declaration_test PRIVATE cuRF::runtime)
target_compile_options(curf_composer_run_context_declaration_test PRIVATE -Wall -Wextra -Wpedantic)
add_test(NAME composer.run_context_declaration
  COMMAND curf_composer_run_context_declaration_test)
set_tests_properties(composer.run_context_declaration PROPERTIES TIMEOUT 60)

# Composition::configure from a pipeline tree: equivalence with the YAML text, refusals and
# the one-configuration lifecycle, with the fixture plug-in.
add_executable(curf_composer_tree_test tree.cpp)
target_link_libraries(curf_composer_tree_test PRIVATE cuRF::runtime)
target_compile_options(curf_composer_tree_test PRIVATE -Wall -Wextra -Wpedantic)
add_test(NAME composer.tree
  COMMAND curf_composer_tree_test "$<TARGET_FILE:composer_fixture>"
    "${CMAKE_CURRENT_BINARY_DIR}/tree-counters.log")
set_tests_properties(composer.tree PROPERTIES TIMEOUT 90 RESOURCE_LOCK curf_gpu)
