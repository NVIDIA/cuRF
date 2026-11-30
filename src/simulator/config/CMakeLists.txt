# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
find_package(yaml-cpp 0.8 CONFIG REQUIRED)
add_library(curf_config SHARED ${PROJECT_SOURCE_DIR}/src/simulator/config/src/schema.cpp)
add_library(cuRF::config ALIAS curf_config)
set_target_properties(curf_config PROPERTIES
  EXPORT_NAME config OUTPUT_NAME curf_config
  VERSION "${CURF_SDK_VERSION}" SOVERSION "${CURF_SDK_ABI_MAJOR}"
  CXX_STANDARD 20 CXX_STANDARD_REQUIRED YES CXX_EXTENSIONS NO
  CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN YES
  POSITION_INDEPENDENT_CODE YES INSTALL_RPATH "$ORIGIN")
target_compile_definitions(curf_config PRIVATE CURF_CONFIG_BUILD)
target_compile_options(curf_config PRIVATE -Wall -Wextra -Wpedantic)
target_link_libraries(curf_config PUBLIC cuRF::common PRIVATE yaml-cpp::yaml-cpp)
target_include_directories(curf_config PUBLIC
  "$<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/include>"
  "$<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>")
install(TARGETS curf_config EXPORT cuRFTargets
  LIBRARY DESTINATION "${CMAKE_INSTALL_LIBDIR}"
  ARCHIVE DESTINATION "${CMAKE_INSTALL_LIBDIR}"
  RUNTIME DESTINATION "${CMAKE_INSTALL_BINDIR}")
