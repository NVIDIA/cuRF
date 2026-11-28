# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Conformance checker acceptance: candidate, fault and provider packs graded
# by an independent consumer and by the curf-conformance tool.
find_package(Python3 COMPONENTS Interpreter REQUIRED)
set(CMAKE_CXX_VISIBILITY_PRESET hidden)
set(CMAKE_CUDA_VISIBILITY_PRESET hidden)
set(CMAKE_VISIBILITY_INLINES_HIDDEN ON)

function(acceptance_pack name source mode plugin_name)
  curf_add_plugin(${name}
    VERSION 1.0.0 PLUGIN_NAME ${plugin_name}
    INSTALL_DESTINATION lib/acceptance
    SOURCES ${source} LINK_LIBRARIES cuRF::testing)
  target_compile_definitions(${name} PRIVATE ACCEPTANCE_MODE=${mode})
  target_link_options(${name} PRIVATE
    "LINKER:--version-script=${CMAKE_CURRENT_SOURCE_DIR}/exports.map")
  set_target_properties(${name} PROPERTIES CUDA_SEPARABLE_COMPILATION OFF)
endfunction()
acceptance_pack(acceptance_candidate candidate.cu 0 acceptance-candidate)
acceptance_pack(acceptance_faults candidate.cu 1 acceptance-faults)
acceptance_pack(acceptance_provider provider.cpp 0 acceptance-independent-provider)
acceptance_pack(acceptance_provider_major provider.cpp 1 acceptance-independent-provider)
acceptance_pack(acceptance_provider_size provider.cpp 2 acceptance-independent-provider)
acceptance_pack(acceptance_provider_pointer provider.cpp 3 acceptance-independent-provider)
add_executable(acceptance_consumer consumer.cpp manual.cpp)
target_link_libraries(acceptance_consumer PRIVATE cuRF::testing CUDA::cudart)

set(acceptance_packs)
foreach(pack IN ITEMS candidate faults provider provider_major provider_size provider_pointer)
  list(APPEND acceptance_packs "$<TARGET_FILE:acceptance_${pack}>")
endforeach()
foreach(mode IN ITEMS good manual faults missing limits allocator provider-major provider-size provider-pointer)
  add_test(NAME independent.conformance.${mode}
    COMMAND acceptance_consumer ${mode} ${acceptance_packs})
  set_tests_properties(independent.conformance.${mode} PROPERTIES TIMEOUT 90 RESOURCE_LOCK curf_gpu)
endforeach()
add_test(NAME independent.conformance.cli COMMAND ${Python3_EXECUTABLE}
  ${CMAKE_CURRENT_SOURCE_DIR}/check_cli.py $<TARGET_FILE:curf_conformance>
  ${acceptance_packs} ${CMAKE_CURRENT_BINARY_DIR}/cli-report)
set_tests_properties(independent.conformance.cli PROPERTIES TIMEOUT 180 RESOURCE_LOCK curf_gpu)
