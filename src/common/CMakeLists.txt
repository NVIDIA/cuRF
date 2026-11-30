# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

set(_curf_generated_include "${CMAKE_CURRENT_BINARY_DIR}/include")
configure_file(${PROJECT_SOURCE_DIR}/include/curf/sdk/build_config.hpp.in
               "${_curf_generated_include}/curf/sdk/build_config.hpp" @ONLY)

find_package(spdlog CONFIG REQUIRED)
find_package(Threads REQUIRED)

add_library(curf_common SHARED ${PROJECT_SOURCE_DIR}/src/common/src/version.cpp ${PROJECT_SOURCE_DIR}/src/common/src/completion.cpp ${PROJECT_SOURCE_DIR}/src/common/src/allocator.cpp
            ${PROJECT_SOURCE_DIR}/src/common/src/tensor.cpp ${PROJECT_SOURCE_DIR}/src/common/src/stream_pool.cpp ${PROJECT_SOURCE_DIR}/src/common/src/diagnostics.cpp ${PROJECT_SOURCE_DIR}/src/common/src/rng.cpp)
add_library(cuRF::common ALIAS curf_common)
set_target_properties(curf_common PROPERTIES
  EXPORT_NAME common OUTPUT_NAME curf_common
  VERSION "${CURF_SDK_VERSION}" SOVERSION "${CURF_SDK_ABI_MAJOR}"
  CXX_STANDARD 20 CXX_STANDARD_REQUIRED YES CXX_EXTENSIONS NO
  CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN YES
  POSITION_INDEPENDENT_CODE YES INSTALL_RPATH "$ORIGIN")
target_compile_features(curf_common PUBLIC cxx_std_20)
target_compile_definitions(curf_common PUBLIC _GLIBCXX_USE_CXX11_ABI=1)
target_compile_definitions(curf_common PRIVATE CURF_COMMON_BUILD)
target_include_directories(curf_common PUBLIC
  "$<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/include>"
  "$<BUILD_INTERFACE:${_curf_generated_include}>"
  "$<BUILD_INTERFACE:${PROJECT_BINARY_DIR}/include>"
  "$<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/third_party/dlpack/include>"
  "$<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>")
target_link_libraries(curf_common PUBLIC CUDA::cudart matx::matx CCCL::CCCL)
target_link_libraries(curf_common PRIVATE spdlog::spdlog Threads::Threads)
target_compile_options(curf_common PRIVATE -Wall -Wextra -Wpedantic)
target_link_options(curf_common PRIVATE "LINKER:--build-id=sha1")

install(TARGETS curf_common EXPORT cuRFTargets
  LIBRARY DESTINATION "${CMAKE_INSTALL_LIBDIR}"
  ARCHIVE DESTINATION "${CMAKE_INSTALL_LIBDIR}"
  RUNTIME DESTINATION "${CMAKE_INSTALL_BINDIR}")
install(FILES "${_curf_generated_include}/curf/sdk/build_config.hpp"
        DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}/curf/sdk")

add_subdirectory(strict_math)
