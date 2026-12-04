# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

cmake_minimum_required(VERSION 3.30)

project(cuRF VERSION 0.1.0 LANGUAGES C CXX)

include(GNUInstallDirs)
include(CMakePackageConfigHelpers)

include(CTest)

set(CURF_SDK_VERSION "${PROJECT_VERSION}")
# The native C++ ABI major is independent of the SDK package version.
set(CURF_SDK_ABI_MAJOR 1)
set(CURF_SDK_MATX_VERSION "1.1.0")
set(CURF_SDK_CCCL_VERSION "3.3.4")
set(CURF_BUILD_REVISION "unknown" CACHE STRING "Source revision recorded in SDK build metadata")
# Generated documentation links repository files as <CURF_SOURCE_URL>/<revision>/<path>, for
# example https://github.com/<owner>/curf/blob. Empty leaves those links as plain text.
set(CURF_SOURCE_URL "" CACHE STRING
  "Web prefix for viewing a repository file at a revision; empty leaves documentation links unlinked")
option(CURF_BUILD_TESTS "Build the standalone SDK tests" "${BUILD_TESTING}")
option(CURF_BUILD_SIMULATOR "Build orchestration, plug-ins and CLI" ON)
option(CURF_BUILD_RECEIVER_HW "Build the receiver hardware plug-in (STC, filter, ADC)" ON)
option(CURF_BUILD_API_DOCS "Add the curf-api-docs target (needs Doxygen)" OFF)

# The shipped plug-ins' RUNPATH is the configured <prefix>/lib (the sealed loader accepts only an
# absolute RUNPATH). At another prefix they can load dependencies from the configured prefix.
# Warn before copying. The libraries with an $ORIGIN RUNPATH can move independently.
# A relative --prefix is taken from the directory cmake --install runs in.
if(CURF_BUILD_SIMULATOR)
  get_filename_component(_curf_configured_prefix "${CMAKE_INSTALL_PREFIX}" ABSOLUTE
    BASE_DIR "${CMAKE_BINARY_DIR}")
  install(CODE "
    get_filename_component(_curf_prefix \"\${CMAKE_INSTALL_PREFIX}\" ABSOLUTE)
    if(NOT _curf_prefix STREQUAL \"${_curf_configured_prefix}\")
      message(WARNING \"cuRF was configured for CMAKE_INSTALL_PREFIX \"
        \"${_curf_configured_prefix}. Plug-ins installed at \${_curf_prefix} may load \"
        \"SDK libraries from the configured prefix or fail to load if those libraries are absent. \"
        \"Reconfigure with -DCMAKE_INSTALL_PREFIX=\${_curf_prefix} for an independent install.\")
    endif()")
endif()

# Licensing is installed for every SDK profile, independently of optional components.
install(FILES LICENSE NOTICE DESTINATION "${CMAKE_INSTALL_DATADIR}/curf")
install(DIRECTORY third_party/notices/ DESTINATION "${CMAKE_INSTALL_DATADIR}/curf/licenses/backend")

# An explicit, reproducible list is exported to plug-ins. Never query all GPUs.
if(DEFINED CMAKE_CUDA_ARCHITECTURES)
  set(_curf_architectures_default "${CMAKE_CUDA_ARCHITECTURES}")
else()
  set(_curf_architectures_default "80;86;87;89;90;100;120")
endif()
set(CURF_CUDA_ARCHITECTURES "${_curf_architectures_default}" CACHE STRING
    "Explicit Ampere-or-newer CUDA architectures for the SDK and its plug-ins")
set(CMAKE_CUDA_ARCHITECTURES "${CURF_CUDA_ARCHITECTURES}")
set(CMAKE_CUDA_RUNTIME_LIBRARY Shared)

include(cmake/cuRFToolchain.cmake)
curf_validate_architectures("${CURF_CUDA_ARCHITECTURES}")
curf_validate_cxx_toolchain()
enable_language(CUDA)
curf_validate_cuda_toolchain()

find_package(CUDAToolkit 13.0 REQUIRED)
if(NOT CUDAToolkit_VERSION_MAJOR EQUAL 13)
  message(FATAL_ERROR "cuRF requires CUDA Toolkit 13.x; found ${CUDAToolkit_VERSION}.")
endif()
find_package(CCCL ${CURF_SDK_CCCL_VERSION} EXACT REQUIRED CONFIG)
if(NOT TARGET CCCL::CCCL)
  message(FATAL_ERROR "CCCL ${CURF_SDK_CCCL_VERSION} must provide the CCCL::CCCL target.")
endif()
find_package(MatX ${CURF_SDK_MATX_VERSION} EXACT REQUIRED CONFIG)
if(NOT TARGET matx::matx)
  message(FATAL_ERROR "MatX ${CURF_SDK_MATX_VERSION} must provide the matx::matx target.")
endif()
include(cmake/cuRFDependencies.cmake)
curf_validate_cccl_headers()

set(CURF_SDK_CUDA_ARCHITECTURES "${CURF_CUDA_ARCHITECTURES}")
set(CURF_SDK_CUDA_VERSION "${CUDAToolkit_VERSION}")
set(CURF_SDK_COMPILER_VERSION "${CMAKE_CXX_COMPILER_VERSION}")
set(CURF_SDK_COMPILER_ID "${CMAKE_CXX_COMPILER_ID}")
set(CURF_SDK_SOURCE_REVISION "${CURF_BUILD_REVISION}")
set(CURF_SDK_CONFIG_ID_INPUT
    "${CURF_SDK_VERSION}|nativeabi${CURF_SDK_ABI_MAJOR}|${CURF_SDK_SOURCE_REVISION}|${CURF_SDK_CUDA_VERSION}|${CURF_SDK_COMPILER_ID}|${CURF_SDK_COMPILER_VERSION}|${CURF_SDK_CUDA_ARCHITECTURES}|${CURF_SDK_MATX_VERSION}|${CURF_SDK_CCCL_VERSION}|index64|cxx11abi1")
string(SHA256 CURF_SDK_CONFIG_ID "${CURF_SDK_CONFIG_ID_INPUT}")
if(NOT CURF_BUILD_REVISION MATCHES "^[A-Za-z0-9._+-]+$")
  message(FATAL_ERROR "CURF_BUILD_REVISION must contain only letters, digits, '.', '_', '+', or '-'.")
endif()
if(NOT CURF_SOURCE_URL STREQUAL "" AND NOT CURF_SOURCE_URL MATCHES "^https://[^ ()]*[^ ()/]$")
  message(FATAL_ERROR "CURF_SOURCE_URL must be an https:// URL without spaces, parentheses, or a trailing '/'.")
endif()

install(DIRECTORY include/ DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}"
  FILES_MATCHING PATTERN "*.hpp" PATTERN "*.cuh" PATTERN "*.h"
  PATTERN "sicd*" EXCLUDE PATTERN "cphd*" EXCLUDE)

include(cmake/cuRFPlugin.cmake)
add_subdirectory(src/common)
include(cmake/cuRFCore.cmake)
add_subdirectory(src/coordinates)
add_subdirectory(src/simulation/contracts)
add_subdirectory(src/common/internal)
add_subdirectory(src/common/validation)
add_subdirectory(src/signal)
add_subdirectory(src/simulation)
add_subdirectory(src/io)
add_subdirectory(tools/ocean_surface)
# The baker needs the complex-scene solvers, which are built only with the OptiX headers.
if(TARGET curf_complex_scene_core)
  add_subdirectory(tools/curf_bake_scatterers)
endif()
if(CURF_BUILD_SIMULATOR)
  add_subdirectory(src/simulator/config)
  add_subdirectory(src/simulator/scenario)
  add_subdirectory(src/simulator/runtime)
  add_subdirectory(src/simulator/plugins)
  add_subdirectory(src/simulator/embedded)
  add_subdirectory(tools/curf_run)
endif()
if(CURF_BUILD_TESTS AND CURF_BUILD_SIMULATOR)
  enable_testing()
  add_subdirectory(tests)
endif()
if(CURF_BUILD_IMAGE_FORMATION)
  if(NOT CURF_BUILD_CPHD)
    message(FATAL_ERROR "The image-formation example needs CURF_BUILD_CPHD=ON.")
  endif()
  set(CURF_EXAMPLE_OUTPUT_DIR "${PROJECT_BINARY_DIR}/examples/core/sar")
  add_subdirectory(examples/core/sar/cpp)
endif()
if(CURF_BUILD_CORE_TESTS OR CURF_BUILD_BENCHMARKS)
  enable_testing()
  add_subdirectory(tests/processing)
endif()
if(CURF_BUILD_TESTS OR CURF_BUILD_CORE_TESTS)
  enable_testing()
  add_subdirectory(tests/dsp_unification)
endif()
include(cmake/cuRFQuality.cmake)
if(CURF_BUILD_API_DOCS)
  include(cmake/cuRFApiDocs.cmake)
endif()

set(_curf_package_dir "${CMAKE_INSTALL_LIBDIR}/cmake/cuRF")
configure_package_config_file(
  cmake/cuRFConfig.cmake.in "${CMAKE_CURRENT_BINARY_DIR}/cuRFConfig.cmake"
  INSTALL_DESTINATION "${_curf_package_dir}")
write_basic_package_version_file(
  "${CMAKE_CURRENT_BINARY_DIR}/cuRFConfigVersion.cmake"
  VERSION "${CURF_SDK_VERSION}" COMPATIBILITY SameMinorVersion)
install(EXPORT cuRFTargets FILE cuRFTargets.cmake NAMESPACE cuRF::
        DESTINATION "${_curf_package_dir}")
install(DIRECTORY cmake/cccl_probe DESTINATION "${_curf_package_dir}"
        FILES_MATCHING PATTERN "CMakeLists.txt" PATTERN "*.cpp")
install(FILES "${CMAKE_CURRENT_BINARY_DIR}/cuRFConfig.cmake"
              "${CMAKE_CURRENT_BINARY_DIR}/cuRFConfigVersion.cmake"
              cmake/cuRFPlugin.cmake cmake/cuRFToolchain.cmake
              cmake/cuRFPluginBuild.hpp.in cmake/cuRFDependencies.cmake
        DESTINATION "${_curf_package_dir}")

# Agent skills for working with the SDK (skills/README.md): each is a folder with a SKILL.md,
# scripts and templates that build against this install.
install(DIRECTORY skills/ DESTINATION "${CMAKE_INSTALL_DATADIR}/curf/skills"
        USE_SOURCE_PERMISSIONS PATTERN "__pycache__" EXCLUDE)

message(STATUS "cuRF standalone SDK ${CURF_SDK_VERSION}")
message(STATUS "  CUDA architectures: ${CURF_SDK_CUDA_ARCHITECTURES}")
message(STATUS "  CUDA runtime: shared; MatX indices: 64-bit; libstdc++ ABI: 1")
message(STATUS "  Checked Core SDK and shared native infrastructure.")
