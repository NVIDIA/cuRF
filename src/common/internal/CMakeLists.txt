# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Helpers shared by several plug-ins. Not installed and not exported: link it PRIVATE from
# installed targets; non-installed static plug-in libraries may link it PUBLIC.
add_library(curf_internal STATIC ${PROJECT_SOURCE_DIR}/src/signal/fft/fft.cpp ${PROJECT_SOURCE_DIR}/src/io/json.cpp)
add_library(cuRF::internal ALIAS curf_internal)
target_include_directories(curf_internal PUBLIC "${PROJECT_SOURCE_DIR}/src/common/detail"
  "${PROJECT_SOURCE_DIR}/src/coordinates/detail" "${PROJECT_SOURCE_DIR}/src/signal/detail"
  "${PROJECT_SOURCE_DIR}/src/io/detail" "${PROJECT_SOURCE_DIR}/src/simulation/detail"
  "${PROJECT_SOURCE_DIR}/third_party/dlpack/include")
target_link_libraries(curf_internal PUBLIC cuRF::common CUDA::cudart curf_compact_fft)
target_compile_options(curf_internal
  PRIVATE "$<$<COMPILE_LANGUAGE:CXX>:-Wall;-Wextra;-Wpedantic>")
# No FMA contraction or fast math in the FFT, so its rounding is the same on every host.
set_source_files_properties(${PROJECT_SOURCE_DIR}/src/signal/fft/fft.cpp PROPERTIES COMPILE_OPTIONS "-fno-fast-math;-ffp-contract=off")
set_target_properties(curf_internal PROPERTIES
  CXX_STANDARD 20 CXX_STANDARD_REQUIRED YES CXX_EXTENSIONS NO
  POSITION_INDEPENDENT_CODE ON CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN YES)
