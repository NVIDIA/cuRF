# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# curf.dsp_cluster.detection_cluster on a PD CPI cut into two blocks and under a memory plan: the
# custom-cfar example's baseline config through the installed plug-ins, against the same CPI
# in one block. The
# Session runs the installed plug-ins, so the checker installs beside the SDK
# (lib/curf/test-bin) and reuses the physics install fixture. Writer output goes under the
# example's data/output.
set(_curf_repository_root "${CMAKE_CURRENT_SOURCE_DIR}/../..")
cmake_path(NORMAL_PATH _curf_repository_root)
get_filename_component(_cluster_build_name "${CMAKE_BINARY_DIR}" NAME)

add_executable(curf_detection_cluster_blocks_test cluster_blocks.cpp)
set_target_properties(curf_detection_cluster_blocks_test PROPERTIES OUTPUT_NAME cluster_blocks)
target_link_libraries(curf_detection_cluster_blocks_test PRIVATE cuRF::runtime)
target_compile_options(curf_detection_cluster_blocks_test PRIVATE -Wall -Wextra -Wpedantic)
file(RELATIVE_PATH _cluster_library_path "/${CMAKE_INSTALL_LIBDIR}/curf/test-bin"
  "/${CMAKE_INSTALL_LIBDIR}")
set_target_properties(curf_detection_cluster_blocks_test PROPERTIES
  INSTALL_RPATH "$ORIGIN/${_cluster_library_path}")
install(TARGETS curf_detection_cluster_blocks_test
  RUNTIME DESTINATION "${CMAKE_INSTALL_LIBDIR}/curf/test-bin")
set(_cluster_plugins "${CMAKE_INSTALL_PREFIX}/${CMAKE_INSTALL_LIBDIR}/curf/plugins")
set(_cluster_example "${_curf_repository_root}/examples/simulation/plugins/custom-cfar")
add_test(NAME detection_cluster.multi_block
  COMMAND "${CMAKE_INSTALL_PREFIX}/${CMAKE_INSTALL_LIBDIR}/curf/test-bin/cluster_blocks"
    "${_cluster_example}/config/baseline.yaml"
    "${_curf_repository_root}/tests/data/run-context/five-swerling.yaml"
    "${_cluster_example}/data/output/ctest-${_cluster_build_name}-cluster-blocks"
    --plugin "${_cluster_plugins}/libcurf_simulation_plugin.so"
    --plugin "${_cluster_plugins}/libcurf_dsp_pc_rd_plugin.so"
    --plugin "${_cluster_plugins}/libcurf_dsp_cfar_plugin.so"
    --plugin "${_cluster_plugins}/libcurf_dsp_cluster_plugin.so"
    --plugin "${_cluster_plugins}/libcurf_signal_io_plugin.so")
set_tests_properties(detection_cluster.multi_block PROPERTIES
  FIXTURES_REQUIRED physics_sdk RESOURCE_LOCK curf_gpu TIMEOUT 300)


add_executable(curf_cluster_stage_test stage_frames.cpp)
target_compile_features(curf_cluster_stage_test PRIVATE cxx_std_20)
target_include_directories(curf_cluster_stage_test PRIVATE "${PROJECT_SOURCE_DIR}/tests")
target_link_libraries(curf_cluster_stage_test PRIVATE
  curf_dsp_cluster_stage cuRF::config CUDA::cudart)
add_test(NAME detection_cluster.stage_frames COMMAND curf_cluster_stage_test)
set_tests_properties(detection_cluster.stage_frames PROPERTIES
  LABELS "detection_cluster;gpu" RESOURCE_LOCK curf_gpu TIMEOUT 90)
