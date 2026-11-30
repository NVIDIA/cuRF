# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

add_executable(curf_sicd_c test_sicd.c)
set_target_properties(curf_sicd_c PROPERTIES
  C_STANDARD 11 C_STANDARD_REQUIRED ON C_EXTENSIONS OFF)
target_compile_options(curf_sicd_c PRIVATE -Wall -Wextra -Werror -pedantic-errors)
target_link_libraries(curf_sicd_c PRIVATE cuRF::sicd)

add_executable(curf_sicd_device_test test_sicd_device.cpp)
target_compile_features(curf_sicd_device_test PRIVATE cxx_std_20)
target_compile_options(curf_sicd_device_test PRIVATE -Wall -Wextra -Werror -pedantic-errors)
target_link_libraries(curf_sicd_device_test PRIVATE cuRF::sicd CUDA::cudart)

add_executable(curf_sicd_matx_test test_sicd_matx.cu)
set_target_properties(curf_sicd_matx_test PROPERTIES
  CUDA_STANDARD 20 CUDA_STANDARD_REQUIRED ON CUDA_ARCHITECTURES "${CURF_CUDA_ARCHITECTURES}")
target_link_libraries(curf_sicd_matx_test PRIVATE cuRF::sicd cuRF::matx)

set(_sicd_fixture "${cuRF_BINARY_DIR}/sicd-fixtures")
add_subdirectory("${cuRF_SOURCE_DIR}/examples/core/sicd" "${CMAKE_CURRENT_BINARY_DIR}/sicd-example")
add_test(NAME curf.sicd_fixtures COMMAND "${Python3_EXECUTABLE}"
  "${CMAKE_CURRENT_SOURCE_DIR}/sicd_fixture.py" "${_sicd_fixture}")
set_tests_properties(curf.sicd_fixtures PROPERTIES
  FIXTURES_SETUP sicd_files LABELS "processing;host;sicd")
foreach(_width IN ITEMS native wide-9000 wide-10000)
  add_test(NAME curf.sicd_c_${_width}
    COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/sicd_run.py"
      "${_sicd_fixture}/host-${_width}.nitf" $<TARGET_FILE:curf_sicd_c>
      "${_sicd_fixture}/${_width}.nitf" "${_sicd_fixture}/host-${_width}.nitf" 1)
  set_tests_properties(curf.sicd_c_${_width} PROPERTIES
    FIXTURES_REQUIRED sicd_files LABELS "processing;host;sicd")
endforeach()
add_test(NAME curf.sicd_example COMMAND curf_sicd_example "${_sicd_fixture}/native.nitf")
add_test(NAME curf.sicd_rectangle_crop
  COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/sicd_run.py"
    "${_sicd_fixture}/rectangle-crop.nitf" $<TARGET_FILE:curf_sicd_example>
    "${_sicd_fixture}/native.nitf" "${_sicd_fixture}/rectangle-crop.nitf"
    10 10 20 20 0 0 0 1 1 1 1 0)
set_tests_properties(curf.sicd_example curf.sicd_rectangle_crop PROPERTIES
  FIXTURES_REQUIRED sicd_files LABELS "processing;host;sicd")
add_test(NAME curf.sicd_matx COMMAND curf_sicd_matx_test "${_sicd_fixture}/native.nitf")
add_test(NAME curf.sicd_device
  COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/sicd_run.py"
    "${_sicd_fixture}/device.nitf" $<TARGET_FILE:curf_sicd_device_test>
    "${_sicd_fixture}/native.nitf" "${_sicd_fixture}/device.nitf")
set_tests_properties(curf.sicd_matx curf.sicd_device PROPERTIES
  FIXTURES_REQUIRED sicd_files LABELS "processing;gpu;sicd" RESOURCE_LOCK curf_gpu)
add_test(NAME curf.sicd_device_wide
  COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/sicd_run.py"
    "${_sicd_fixture}/device-wide.nitf" $<TARGET_FILE:curf_sicd_device_test>
    "${_sicd_fixture}/wide-10000.nitf" "${_sicd_fixture}/device-wide.nitf")
set_tests_properties(curf.sicd_device_wide PROPERTIES
  FIXTURES_REQUIRED sicd_files LABELS "processing;gpu;sicd" RESOURCE_LOCK curf_gpu)
foreach(_tool IN ITEMS memcheck racecheck initcheck synccheck)
  add_test(NAME curf.sicd_${_tool}
    COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/sicd_run.py"
      "${_sicd_fixture}/device-${_tool}.nitf" "${CURF_COMPUTE_SANITIZER}"
      --tool ${_tool} --error-exitcode 86 $<TARGET_FILE:curf_sicd_device_test>
      "${_sicd_fixture}/native.nitf" "${_sicd_fixture}/device-${_tool}.nitf")
  set_tests_properties(curf.sicd_${_tool} PROPERTIES FIXTURES_REQUIRED sicd_files
    LABELS "processing;sanitizer;gpu;sicd" RESOURCE_LOCK curf_gpu TIMEOUT 120)
endforeach()

set(CURF_SICD_INTEROP_PYTHON "" CACHE FILEPATH "Python with pinned SICD interoperability tools")
set(CURF_SICD_MONO_XML "" CACHE FILEPATH "Independent SICD 1.3.0 mono metadata")
set(CURF_SICD_BISTATIC_XML "" CACHE FILEPATH "Independent SICD 1.4.0 bistatic metadata")

if(CURF_SICD_INTEROP_PYTHON AND CURF_SICD_MONO_XML AND CURF_SICD_BISTATIC_XML)
  add_test(NAME curf.sicd_interop COMMAND "${CURF_SICD_INTEROP_PYTHON}"
    "${cuRF_SOURCE_DIR}/tests/processing/qualify_sicd.py"
    --mono-xml "${CURF_SICD_MONO_XML}" --bistatic-xml "${CURF_SICD_BISTATIC_XML}"
    --host $<TARGET_FILE:curf_sicd_c> --device $<TARGET_FILE:curf_sicd_device_test>
    --example $<TARGET_FILE:curf_sicd_example>
    --matx $<TARGET_FILE:curf_sicd_matx_test> --sarpy)
  set_tests_properties(curf.sicd_interop PROPERTIES
    LABELS "processing;gpu;sicd" RESOURCE_LOCK curf_gpu TIMEOUT 180)
endif()

add_test(NAME curf.sicd_sdk
  COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/verify_sicd_sdk.py"
    "--cmake=${CMAKE_COMMAND}" "--build=${cuRF_BINARY_DIR}" "--source=${cuRF_SOURCE_DIR}"
    "--libdir=${CMAKE_INSTALL_LIBDIR}" "--datadir=${CMAKE_INSTALL_DATADIR}"
    "--matx-package=${MatX_DIR}" "--cccl-package=${CCCL_DIR}")
set_tests_properties(curf.sicd_sdk PROPERTIES
  LABELS "processing;gpu;sicd" RESOURCE_LOCK curf_gpu TIMEOUT 300)

add_executable(curf_sicd_coverage_test test_sicd_coverage.cpp)
target_compile_features(curf_sicd_coverage_test PRIVATE cxx_std_20)
target_include_directories(curf_sicd_coverage_test PRIVATE "${cuRF_SOURCE_DIR}/src")
add_test(NAME curf.sicd_coverage COMMAND curf_sicd_coverage_test)
set_tests_properties(curf.sicd_coverage PROPERTIES LABELS "processing;host;sicd")
