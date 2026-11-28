# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Map axes: stages that keep the bins forward their input's MapAxes, and a
# detection writer whose input lacks an axis is refused at composition.
set(_curf_repository_root "${CMAKE_CURRENT_SOURCE_DIR}/../..")
cmake_path(NORMAL_PATH _curf_repository_root)

add_executable(curf_map_axes_forward_test forward.cpp)
target_link_libraries(curf_map_axes_forward_test PRIVATE
  curf_dsp_cfar_stage curf_dsp_mti_stage cuRF::runtime cuRF::config)
target_compile_options(curf_map_axes_forward_test PRIVATE -Wall -Wextra -Wpedantic)
add_test(NAME map_axes.forward COMMAND curf_map_axes_forward_test)

# The sealed plug-in loader needs the installed SDK; reuse the physics install fixture.
add_test(NAME map_axes.compose
  COMMAND "${CMAKE_COMMAND}" "-DSDK=${CMAKE_INSTALL_PREFIX}"
    "-DROOT=${_curf_repository_root}" -P "${CMAKE_CURRENT_SOURCE_DIR}/compose.cmake")
set_tests_properties(map_axes.compose PROPERTIES
  FIXTURES_REQUIRED physics_sdk RESOURCE_LOCK curf_gpu TIMEOUT 300)

# Bistatic axes from test.sparse_map (tests/absent_outputs) through CFAR into
# clustering keep their geometry, and the cluster coordinates are range sums and range-rate
# sums. The Session runs the installed plug-ins, so the checker installs beside the SDK
# (lib/curf/test-bin), as session_rearm's does, and reuses the physics install fixture.
add_executable(curf_map_axes_cluster_test cluster_axes.cpp)
set_target_properties(curf_map_axes_cluster_test PROPERTIES OUTPUT_NAME map_axes_cluster)
target_link_libraries(curf_map_axes_cluster_test PRIVATE cuRF::runtime)
target_compile_options(curf_map_axes_cluster_test PRIVATE -Wall -Wextra -Wpedantic)
file(RELATIVE_PATH _map_axes_library_path "/${CMAKE_INSTALL_LIBDIR}/curf/test-bin"
  "/${CMAKE_INSTALL_LIBDIR}")
set_target_properties(curf_map_axes_cluster_test PROPERTIES
  INSTALL_RPATH "$ORIGIN/${_map_axes_library_path}")
install(TARGETS curf_map_axes_cluster_test
  RUNTIME DESTINATION "${CMAKE_INSTALL_LIBDIR}/curf/test-bin")
set(_map_axes_plugins "${CMAKE_INSTALL_PREFIX}/${CMAKE_INSTALL_LIBDIR}/curf/plugins")
add_test(NAME map_axes.cluster_bistatic
  COMMAND "${CMAKE_INSTALL_PREFIX}/${CMAKE_INSTALL_LIBDIR}/curf/test-bin/map_axes_cluster"
    --plugin "${_map_axes_plugins}/libcurf_dsp_cfar_plugin.so"
    --plugin "${_map_axes_plugins}/libcurf_dsp_cluster_plugin.so"
    --plugin "${CMAKE_INSTALL_PREFIX}/lib/curf/test-plugins/$<TARGET_FILE_NAME:curf_sparse_map_test>")
set_tests_properties(map_axes.cluster_bistatic PROPERTIES
  FIXTURES_REQUIRED physics_sdk RESOURCE_LOCK curf_gpu TIMEOUT 300)
