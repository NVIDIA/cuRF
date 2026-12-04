# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

add_library(curf_io SHARED raw_writer.cpp product_writer.cpp)
add_library(cuRF::io ALIAS curf_io)
set_target_properties(curf_io PROPERTIES
  EXPORT_NAME io OUTPUT_NAME curf_io
  VERSION "${CURF_SDK_VERSION}" SOVERSION "${CURF_SDK_ABI_MAJOR}"
  CXX_STANDARD 20 CXX_STANDARD_REQUIRED YES CXX_EXTENSIONS NO
  CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN YES
  POSITION_INDEPENDENT_CODE YES INSTALL_RPATH "$ORIGIN")
target_compile_definitions(curf_io PRIVATE CURF_IO_BUILD)
# Header-only internal helpers (curf_internal/sha256.hpp); nothing from them is exported.
target_include_directories(curf_io PRIVATE "${PROJECT_SOURCE_DIR}/src/io/detail")
target_link_libraries(curf_io PUBLIC cuRF::radio cuRF::contracts)
target_compile_options(curf_io PRIVATE -Wall -Wextra -Wpedantic -ffp-contract=off)
install(TARGETS curf_io EXPORT cuRFTargets LIBRARY DESTINATION "${CMAKE_INSTALL_LIBDIR}")

if(TARGET curf_cphd)
  target_link_libraries(curf_io PUBLIC cuRF::cphd)
endif()
