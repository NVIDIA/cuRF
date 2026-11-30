# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Doppler windows and the range taper against SciPy. weights reads the cores' device weights
# back through a small tool; endtoend and errors run the installed curf-run, so they reuse
# the physics install fixture.
find_package(Python3 COMPONENTS Interpreter REQUIRED)
set(_curf_repository_root "${CMAKE_CURRENT_SOURCE_DIR}/../..")
cmake_path(NORMAL_PATH _curf_repository_root)

add_executable(curf_cpi_window_weights weights.cu)
set_target_properties(curf_cpi_window_weights PROPERTIES
  CUDA_STANDARD 20 CUDA_STANDARD_REQUIRED YES)
target_link_libraries(curf_cpi_window_weights PRIVATE cuRF::dsp cuRF::common)

# Host checks of the blackman and custom tapers and their contract records.
add_executable(curf_cpi_window_records records.cpp)
target_link_libraries(curf_cpi_window_records PRIVATE cuRF::radio cuRF::contracts)
target_compile_options(curf_cpi_window_records PRIVATE -Wall -Wextra -Wpedantic)
add_test(NAME cpi_windows.records COMMAND curf_cpi_window_records)

add_test(NAME cpi_windows.weights
  COMMAND ${Python3_EXECUTABLE} "${CMAKE_CURRENT_SOURCE_DIR}/check_windows.py"
    "${CMAKE_INSTALL_PREFIX}" "${_curf_repository_root}" weights
    "$<TARGET_FILE:curf_cpi_window_weights>")
set_tests_properties(cpi_windows.weights PROPERTIES
  RESOURCE_LOCK curf_gpu TIMEOUT 900 LABELS cpi)
# FMCW range and Doppler windows through curf-run, against the PD cores' weights.
add_test(NAME cpi_windows.fmcw
  COMMAND ${Python3_EXECUTABLE} "${CMAKE_CURRENT_SOURCE_DIR}/check_windows.py"
    "${CMAKE_INSTALL_PREFIX}" "${_curf_repository_root}" fmcw
    "$<TARGET_FILE:curf_cpi_window_weights>")
set_tests_properties(cpi_windows.fmcw PROPERTIES
  FIXTURES_REQUIRED physics_sdk RESOURCE_LOCK curf_gpu TIMEOUT 900 LABELS cpi)
foreach(mode endtoend errors)
  add_test(NAME cpi_windows.${mode}
    COMMAND ${Python3_EXECUTABLE} "${CMAKE_CURRENT_SOURCE_DIR}/check_windows.py"
      "${CMAKE_INSTALL_PREFIX}" "${_curf_repository_root}" ${mode})
  set_tests_properties(cpi_windows.${mode} PROPERTIES
    FIXTURES_REQUIRED physics_sdk RESOURCE_LOCK curf_gpu TIMEOUT 900 LABELS cpi)
endforeach()
