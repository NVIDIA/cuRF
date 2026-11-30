# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

add_library(curf_validation SHARED ${PROJECT_SOURCE_DIR}/src/common/validation/src/comparison.cpp)
add_library(cuRF::validation ALIAS curf_validation)
set_target_properties(curf_validation PROPERTIES
  EXPORT_NAME validation OUTPUT_NAME curf_validation
  VERSION "${CURF_SDK_VERSION}" SOVERSION "${CURF_SDK_ABI_MAJOR}"
  CXX_STANDARD 20 CXX_STANDARD_REQUIRED YES CXX_EXTENSIONS NO
  CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN YES
  POSITION_INDEPENDENT_CODE YES INSTALL_RPATH "$ORIGIN")
target_compile_features(curf_validation PUBLIC cxx_std_20)
target_compile_definitions(curf_validation PRIVATE CURF_VALIDATION_BUILD)
target_include_directories(curf_validation PUBLIC
  "$<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/include>"
  "$<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>")
target_link_libraries(curf_validation PUBLIC cuRF::common)
target_compile_options(curf_validation PRIVATE -Wall -Wextra -Wpedantic)
install(TARGETS curf_validation EXPORT cuRFTargets
  LIBRARY DESTINATION "${CMAKE_INSTALL_LIBDIR}"
  ARCHIVE DESTINATION "${CMAKE_INSTALL_LIBDIR}"
  RUNTIME DESTINATION "${CMAKE_INSTALL_BINDIR}")
