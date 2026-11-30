# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

add_library(curf_contracts SHARED ${PROJECT_SOURCE_DIR}/src/simulation/contracts/interfaces.cpp ${PROJECT_SOURCE_DIR}/src/simulation/contracts/conventions.cpp ${PROJECT_SOURCE_DIR}/src/simulation/contracts/validation.cpp
  ${PROJECT_SOURCE_DIR}/src/signal/validation.cpp
  ${PROJECT_SOURCE_DIR}/src/common/block_validation.cpp
  ${PROJECT_SOURCE_DIR}/src/coordinates/time.cpp)
add_library(cuRF::contracts ALIAS curf_contracts)
set_target_properties(curf_contracts PROPERTIES EXPORT_NAME contracts
  OUTPUT_NAME curf_contracts VERSION "${CURF_SDK_VERSION}" SOVERSION "${CURF_SDK_ABI_MAJOR}"
  CXX_STANDARD 20 CXX_STANDARD_REQUIRED YES CXX_EXTENSIONS NO
  CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN YES
  POSITION_INDEPENDENT_CODE YES INSTALL_RPATH "$ORIGIN")
target_include_directories(curf_contracts PRIVATE "${PROJECT_SOURCE_DIR}")
target_compile_definitions(curf_contracts PRIVATE CURF_CONTRACTS_BUILD)
target_compile_options(curf_contracts PRIVATE -Wall -Wextra -Wpedantic -ffp-contract=off)
target_link_libraries(curf_contracts PUBLIC cuRF::common)
target_include_directories(curf_contracts PUBLIC
  "$<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/include>"
  "$<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>")
install(TARGETS curf_contracts EXPORT cuRFTargets
  LIBRARY DESTINATION "${CMAKE_INSTALL_LIBDIR}" ARCHIVE DESTINATION "${CMAKE_INSTALL_LIBDIR}"
  RUNTIME DESTINATION "${CMAKE_INSTALL_BINDIR}")
