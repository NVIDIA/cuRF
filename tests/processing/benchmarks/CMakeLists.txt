# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

add_executable(curf_sar_benchmark ../benchmark_sar.cpp)
target_compile_features(curf_sar_benchmark PRIVATE cxx_std_20)
target_link_libraries(curf_sar_benchmark PRIVATE cuRF::curf CUDA::cudart)
set_target_properties(curf_sar_benchmark PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${cuRF_BINARY_DIR}")

add_executable(curf_transform_benchmark transform.cpp)
target_compile_features(curf_transform_benchmark PRIVATE cxx_std_20)
target_compile_options(curf_transform_benchmark PRIVATE -Wall -Wextra -Werror -pedantic-errors)
target_link_libraries(curf_transform_benchmark PRIVATE cuRF::curf CUDA::cudart)
set_target_properties(curf_transform_benchmark PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${cuRF_BINARY_DIR}")

# Unmodified MatX versus the current public compression path; no timing acceptance threshold.
add_executable(curf_compression_resources compression_resources.cu)
target_compile_features(curf_compression_resources PRIVATE cuda_std_20)
target_link_libraries(curf_compression_resources PRIVATE cuRF::matx CUDA::cufft)
set_target_properties(curf_compression_resources PROPERTIES
    CUDA_RUNTIME_LIBRARY Shared RUNTIME_OUTPUT_DIRECTORY "${cuRF_BINARY_DIR}")

# Before/after resource diagnostics; allocation tracing is outside timed iterations.
add_executable(curf_sar_resources sar_resources.cpp)
target_compile_features(curf_sar_resources PRIVATE cxx_std_20)
target_include_directories(curf_sar_resources PRIVATE "${cuRF_SOURCE_DIR}")
target_compile_options(curf_sar_resources PRIVATE -Wall -Wextra -Werror -pedantic-errors)
target_link_libraries(curf_sar_resources PRIVATE cuRF::curf CUDA::cudart ${CMAKE_DL_LIBS})
set_target_properties(curf_sar_resources PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${cuRF_BINARY_DIR}")

add_executable(curf_midpoint_suite midpoint_suite.cu)
target_compile_features(curf_midpoint_suite PRIVATE cuda_std_20)
target_include_directories(curf_midpoint_suite PRIVATE
    "${cuRF_SOURCE_DIR}" "${cuRF_SOURCE_DIR}/src/signal")
target_link_libraries(curf_midpoint_suite PRIVATE cuRF::matx cuRF::sar cuRF::internal CUDA::cufft)
set_target_properties(curf_midpoint_suite PROPERTIES
    CUDA_RUNTIME_LIBRARY Shared RUNTIME_OUTPUT_DIRECTORY "${cuRF_BINARY_DIR}")

# F1 first/warm latency and untimed allocation diagnostics, with changing shape and taps.
add_executable(curf_fmcw_resources fmcw_resources.cpp)
target_compile_features(curf_fmcw_resources PRIVATE cxx_std_20)
target_compile_options(curf_fmcw_resources PRIVATE -Wall -Wextra -Werror -pedantic-errors)
target_link_libraries(curf_fmcw_resources PRIVATE cuRF::processing CUDA::cudart ${CMAKE_DL_LIBS})
set_target_properties(curf_fmcw_resources PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${cuRF_BINARY_DIR}")

add_executable(curf_fmcw_native_resources fmcw_native_resources.cpp)
target_compile_features(curf_fmcw_native_resources PRIVATE cxx_std_20)
target_compile_options(curf_fmcw_native_resources PRIVATE -Wall -Wextra -Werror -pedantic-errors)
target_link_libraries(curf_fmcw_native_resources PRIVATE cuRF::dsp CUDA::cudart ${CMAKE_DL_LIBS})
set_target_properties(curf_fmcw_native_resources PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${cuRF_BINARY_DIR}")

add_executable(curf_mimo_resources mimo_resources.cpp)
target_include_directories(curf_mimo_resources PRIVATE "${cuRF_SOURCE_DIR}")
target_compile_features(curf_mimo_resources PRIVATE cxx_std_20)
target_compile_options(curf_mimo_resources PRIVATE -Wall -Wextra -Werror -pedantic-errors)
target_link_libraries(curf_mimo_resources PRIVATE cuRF::processing CUDA::cudart)
set_target_properties(curf_mimo_resources PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${cuRF_BINARY_DIR}")

add_executable(curf_pulse_compression_benchmark pulse_compression.cpp)
target_compile_features(curf_pulse_compression_benchmark PRIVATE cxx_std_20)
target_compile_options(curf_pulse_compression_benchmark PRIVATE
    -Wall -Wextra -Werror -pedantic-errors)
target_link_libraries(curf_pulse_compression_benchmark PRIVATE cuRF::processing CUDA::cudart)
set_target_properties(curf_pulse_compression_benchmark PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${cuRF_BINARY_DIR}")
