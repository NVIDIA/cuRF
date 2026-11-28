# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Absent per-block outputs: a map source that publishes only on odd blocks feeds
# curf.dsp_cfar.cfar and curf.signal_io.detection_writer through the installed curf-run, one block
# at a time and with --overlap. The sealed plug-in loader needs the installed SDK, so the test
# plug-in installs beside it and the run reuses the physics install fixture.
find_package(Python3 COMPONENTS Interpreter REQUIRED)
curf_add_plugin(curf_sparse_map_test VERSION 0.1.0 PLUGIN_NAME test.sparse_map
  SOURCES sparse_map.cu INSTALL_DESTINATION lib/curf/test-plugins)
add_test(NAME absent_outputs.cfar_writer_run
  COMMAND ${Python3_EXECUTABLE} "${CMAKE_CURRENT_SOURCE_DIR}/check_run.py"
    "${CMAKE_INSTALL_PREFIX}"
    "${CMAKE_INSTALL_PREFIX}/lib/curf/test-plugins/$<TARGET_FILE_NAME:curf_sparse_map_test>"
    "${CMAKE_CURRENT_BINARY_DIR}/run")
set_tests_properties(absent_outputs.cfar_writer_run PROPERTIES
  FIXTURES_REQUIRED physics_sdk RESOURCE_LOCK curf_gpu TIMEOUT 300)
