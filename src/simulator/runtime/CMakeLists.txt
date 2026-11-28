# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

find_package(OpenSSL 3 REQUIRED COMPONENTS Crypto)
add_library(curf_runtime SHARED stage.cpp)
add_library(cuRF::runtime ALIAS curf_runtime)
set_target_properties(curf_runtime PROPERTIES
  EXPORT_NAME runtime OUTPUT_NAME curf_runtime
  VERSION "${CURF_SDK_VERSION}" SOVERSION "${CURF_SDK_ABI_MAJOR}"
  CXX_STANDARD 20 CXX_STANDARD_REQUIRED YES CXX_EXTENSIONS NO
  CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN YES
  POSITION_INDEPENDENT_CODE YES INSTALL_RPATH "$ORIGIN")
target_compile_features(curf_runtime PUBLIC cxx_std_20)
target_compile_definitions(curf_runtime PRIVATE CURF_RUNTIME_BUILD CURF_CONTRACTS_BUILD)
target_include_directories(curf_runtime PUBLIC
  "$<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/include>"
  "$<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>")
target_link_libraries(curf_runtime
  PUBLIC cuRF::contracts cuRF::config
  PRIVATE OpenSSL::Crypto "${CMAKE_DL_LIBS}")
# A registry-only host still needs the SDK libraries before opening a sealed
# plug-in. Keep these declared shared dependencies even without symbol uses.
target_link_options(curf_runtime PRIVATE
  "$<$<PLATFORM_ID:Linux>:LINKER:--no-as-needed>")
# The driver library is the exception. MatX's target puts CUDA::cuda_driver on this link line, the
# runtime calls nothing in it, and a required libcuda.so.1 keeps a host with no NVIDIA driver from
# loading the runtime at all, even for --validate. Link it as needed, so it drops out.
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
  set(CMAKE_LINK_LIBRARY_USING_CURF_AS_NEEDED_SUPPORTED TRUE)
  set(CMAKE_LINK_LIBRARY_USING_CURF_AS_NEEDED
    "LINKER:--push-state,--as-needed" "<LINK_ITEM>" "LINKER:--pop-state")
  set_property(TARGET curf_runtime PROPERTY
    LINK_LIBRARY_OVERRIDE "CURF_AS_NEEDED,CUDA::cuda_driver")
endif()
target_compile_options(curf_runtime PRIVATE -Wall -Wextra -Wpedantic)
add_subdirectory(registry)
add_subdirectory(loader)
add_subdirectory(executor)
add_subdirectory(composer)
install(TARGETS curf_runtime EXPORT cuRFTargets
  LIBRARY DESTINATION "${CMAKE_INSTALL_LIBDIR}"
  ARCHIVE DESTINATION "${CMAKE_INSTALL_LIBDIR}"
  RUNTIME DESTINATION "${CMAKE_INSTALL_BINDIR}")
