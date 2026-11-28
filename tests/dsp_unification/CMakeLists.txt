# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Cross-domain checks also run with simulator orchestration disabled.
find_package(Python3 COMPONENTS Interpreter REQUIRED)
add_executable(curf_dsp_unification_windows windows.cpp)
target_link_libraries(curf_dsp_unification_windows PRIVATE cuRF::taper cuRF::processing)
target_compile_features(curf_dsp_unification_windows PRIVATE cxx_std_20)
add_test(NAME dsp_unification.windows COMMAND curf_dsp_unification_windows)
set_tests_properties(dsp_unification.windows PROPERTIES LABELS "processing;host;dsp_unification")

add_executable(curf_dsp_unification_zadoff_chu zadoff_chu.cpp)
target_link_libraries(curf_dsp_unification_zadoff_chu PRIVATE cuRF::radio cuRF::processing)
target_compile_features(curf_dsp_unification_zadoff_chu PRIVATE cxx_std_20)
add_test(NAME dsp_unification.zadoff_chu COMMAND curf_dsp_unification_zadoff_chu)
set_tests_properties(dsp_unification.zadoff_chu PROPERTIES LABELS "processing;host;dsp_unification")

add_executable(curf_dsp_unification_sar sar.cpp)
target_link_libraries(curf_dsp_unification_sar PRIVATE cuRF::sar cuRF::processing cuRF::internal)
target_include_directories(curf_dsp_unification_sar PRIVATE "${PROJECT_SOURCE_DIR}"
  "${PROJECT_SOURCE_DIR}/src/signal")
target_compile_features(curf_dsp_unification_sar PRIVATE cxx_std_20)
add_test(NAME dsp_unification.sar COMMAND curf_dsp_unification_sar)
set_tests_properties(dsp_unification.sar PROPERTIES LABELS "processing;gpu;dsp_unification"
  RESOURCE_LOCK curf_gpu TIMEOUT 180)

add_executable(curf_dsp_unification_fmcw fmcw.cpp)
target_link_libraries(curf_dsp_unification_fmcw PRIVATE cuRF::dsp cuRF::processing)
target_compile_features(curf_dsp_unification_fmcw PRIVATE cxx_std_20)
add_test(NAME dsp_unification.fmcw COMMAND curf_dsp_unification_fmcw)
set_tests_properties(dsp_unification.fmcw PROPERTIES LABELS "processing;gpu;dsp_unification"
  RESOURCE_LOCK curf_gpu TIMEOUT 120)

add_executable(curf_dsp_unification_pc_rd pc_rd.cpp)
target_link_libraries(curf_dsp_unification_pc_rd PRIVATE cuRF::dsp curf_compact_fft CUDA::cufft)
target_compile_features(curf_dsp_unification_pc_rd PRIVATE cxx_std_20)
add_test(NAME dsp_unification.pc_rd COMMAND curf_dsp_unification_pc_rd)
set_tests_properties(dsp_unification.pc_rd PROPERTIES LABELS "processing;gpu;dsp_unification"
  RESOURCE_LOCK curf_gpu TIMEOUT 120)

if(CMAKE_SYSTEM_NAME STREQUAL "Linux" AND CMAKE_READELF)
  add_test(NAME dsp_unification.dsp_dependencies
    COMMAND "${CMAKE_COMMAND}" "-DREADELF=${CMAKE_READELF}"
      "-DLIBRARY=$<TARGET_FILE:curf_dsp>"
      -P "${CMAKE_CURRENT_SOURCE_DIR}/check_dsp_needed.cmake")
  set_tests_properties(dsp_unification.dsp_dependencies PROPERTIES
    LABELS "processing;host;dsp_unification")
endif()


add_executable(curf_dsp_unification_native_admission native_admission.cpp)
target_link_libraries(curf_dsp_unification_native_admission PRIVATE
  cuRF::core cuRF::internal)
target_compile_features(curf_dsp_unification_native_admission PRIVATE cxx_std_20)
add_test(NAME dsp_unification.native_admission_host COMMAND curf_dsp_unification_native_admission)
set_tests_properties(dsp_unification.native_admission_host PROPERTIES
  LABELS "processing;host;dsp_unification")
add_test(NAME dsp_unification.native_admission_gpu
  COMMAND curf_dsp_unification_native_admission gpu)
set_tests_properties(dsp_unification.native_admission_gpu PROPERTIES
  LABELS "processing;gpu;dsp_unification" RESOURCE_LOCK curf_gpu TIMEOUT 120)

add_test(NAME dsp_unification.ownership
  COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/check_ownership.py" "${PROJECT_SOURCE_DIR}")
set_tests_properties(dsp_unification.ownership PROPERTIES LABELS "processing;host;source_rules;dsp_unification")

if(CURF_BUILD_PROCESSING_TESTS)
  foreach(tool IN ITEMS memcheck racecheck initcheck synccheck)
    foreach(suite IN ITEMS sar fmcw pc_rd)
      add_test(NAME dsp_unification.${suite}_${tool}
        COMMAND "${CURF_COMPUTE_SANITIZER}" --tool ${tool} --error-exitcode 86
          "$<TARGET_FILE:curf_dsp_unification_${suite}>")
      set_tests_properties(dsp_unification.${suite}_${tool} PROPERTIES
        LABELS "processing;sanitizer;gpu;dsp_unification" RESOURCE_LOCK curf_gpu TIMEOUT 180)
    endforeach()
  endforeach()
endif()

add_test(NAME dsp_unification.ownership_fixture
  COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/check_ownership_fixture.py")
set_tests_properties(dsp_unification.ownership_fixture PROPERTIES
  LABELS "processing;host;source_rules;dsp_unification")
