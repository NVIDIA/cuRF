# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

include_guard(GLOBAL)
include("${CMAKE_CURRENT_LIST_DIR}/cuRFToolchain.cmake")

function(curf_add_plugin target)
  cmake_parse_arguments(PARSE_ARGV 1 PLUGIN "" "VERSION;PLUGIN_NAME;INSTALL_DESTINATION"
                        "SOURCES;LINK_LIBRARIES")
  if(PLUGIN_UNPARSED_ARGUMENTS)
    message(FATAL_ERROR "curf_add_plugin(${target}): unknown arguments: ${PLUGIN_UNPARSED_ARGUMENTS}")
  endif()
  if(PLUGIN_KEYWORDS_MISSING_VALUES)
    message(FATAL_ERROR "curf_add_plugin(${target}): missing values: ${PLUGIN_KEYWORDS_MISSING_VALUES}")
  endif()
  if(NOT target MATCHES "^[A-Za-z_][A-Za-z0-9_.+-]*$" OR TARGET "${target}")
    message(FATAL_ERROR "curf_add_plugin: target '${target}' is invalid or already exists.")
  endif()
  if(NOT PLUGIN_SOURCES)
    message(FATAL_ERROR "curf_add_plugin(${target}): SOURCES is required.")
  endif()
  if(NOT PLUGIN_VERSION MATCHES "^[0-9]+\\.[0-9]+\\.[0-9]+$")
    message(FATAL_ERROR "curf_add_plugin(${target}): VERSION must be numeric major.minor.patch.")
  endif()
  if(NOT DEFINED PLUGIN_PLUGIN_NAME)
    set(PLUGIN_PLUGIN_NAME "${target}")
  endif()
  if(NOT PLUGIN_PLUGIN_NAME MATCHES "^[A-Za-z0-9_.+-]+$")
    message(FATAL_ERROR "curf_add_plugin(${target}): PLUGIN_NAME contains unsupported characters.")
  endif()
  if(NOT TARGET cuRF::runtime)
    message(FATAL_ERROR "curf_add_plugin(${target}): find_package(cuRF CONFIG REQUIRED) first.")
  endif()
  foreach(dependency IN LISTS PLUGIN_LINK_LIBRARIES)
    if(dependency STREQUAL "CUDA::cudart_static")
      message(FATAL_ERROR
        "curf_add_plugin(${target}): CUDA::cudart_static is incompatible with the shared cudart SDK.")
    endif()
  endforeach()
  curf_validate_cxx_toolchain()
  get_property(enabled_languages GLOBAL PROPERTY ENABLED_LANGUAGES)
  if("CUDA" IN_LIST enabled_languages)
    curf_validate_cuda_toolchain()
  else()
    foreach(source IN LISTS PLUGIN_SOURCES)
      if(source MATCHES "\\.cu$")
        message(FATAL_ERROR
          "curf_add_plugin(${target}): CUDA sources require project(... LANGUAGES CXX CUDA).")
      endif()
    endforeach()
  endif()

  set(plugin_cuda_version "${CUDAToolkit_VERSION}")
  if("CUDA" IN_LIST enabled_languages)
    set(plugin_cuda_compiler_version "${CMAKE_CUDA_COMPILER_VERSION}")
  else()
    set(plugin_cuda_compiler_version "none")
  endif()
  if(DEFINED cuRF_SDK_CUDA_ARCHITECTURES)
    set(sdk_architectures "${cuRF_SDK_CUDA_ARCHITECTURES}")
    set(sdk_version "${cuRF_VERSION}")
    set(sdk_config_id "${cuRF_SDK_CONFIG_ID}")
    set(sdk_cuda_version "${cuRF_SDK_CUDA_VERSION}")
    set(sdk_revision "${cuRF_SDK_SOURCE_REVISION}")
    set(sdk_matx_version "${cuRF_SDK_MATX_VERSION}")
    set(sdk_cccl_version "${cuRF_SDK_CCCL_VERSION}")
    set(sdk_libdir "${cuRF_INSTALL_LIBDIR}")
  else()
    set(sdk_architectures "${CURF_SDK_CUDA_ARCHITECTURES}")
    set(sdk_version "${CURF_SDK_VERSION}")
    set(sdk_config_id "${CURF_SDK_CONFIG_ID}")
    set(sdk_cuda_version "${CURF_SDK_CUDA_VERSION}")
    set(sdk_revision "${CURF_SDK_SOURCE_REVISION}")
    set(sdk_matx_version "${CURF_SDK_MATX_VERSION}")
    set(sdk_cccl_version "${CURF_SDK_CCCL_VERSION}")
    set(sdk_libdir "${CMAKE_INSTALL_LIBDIR}")
  endif()
  curf_validate_architectures("${sdk_architectures}")
  if(NOT DEFINED PLUGIN_INSTALL_DESTINATION)
    set(PLUGIN_INSTALL_DESTINATION "${sdk_libdir}/curf/plugins")
  endif()
  if(IS_ABSOLUTE "${PLUGIN_INSTALL_DESTINATION}" OR
     PLUGIN_INSTALL_DESTINATION MATCHES "(^|/)\\.\\.(/|$)" OR
     PLUGIN_INSTALL_DESTINATION MATCHES "[;$\\\\]")
    message(FATAL_ERROR "curf_add_plugin(${target}): INSTALL_DESTINATION must be a relative install path.")
  endif()

  set(generated_dir "${CMAKE_CURRENT_BINARY_DIR}/curf-plugin/${target}")
  file(MAKE_DIRECTORY "${generated_dir}")
  string(SHA256 plugin_config_id
    "${sdk_config_id}|${PLUGIN_PLUGIN_NAME}|${PLUGIN_VERSION}|${CMAKE_CXX_COMPILER_ID}|${CMAKE_CXX_COMPILER_VERSION}|${plugin_cuda_version}|${plugin_cuda_compiler_version}")
  configure_file("${CMAKE_CURRENT_FUNCTION_LIST_DIR}/cuRFPluginBuild.hpp.in"
                 "${generated_dir}/curf_plugin_build.hpp" @ONLY)

  add_library("${target}" SHARED ${PLUGIN_SOURCES})
  target_link_libraries("${target}" PRIVATE cuRF::runtime ${PLUGIN_LINK_LIBRARIES} CUDA::cudart)
  target_include_directories("${target}" PRIVATE "${generated_dir}")
  target_compile_features("${target}" PRIVATE cxx_std_20)
  set_target_properties("${target}" PROPERTIES
    CXX_STANDARD 20 CXX_STANDARD_REQUIRED YES CXX_EXTENSIONS NO
    CUDA_STANDARD 20 CUDA_STANDARD_REQUIRED YES CUDA_EXTENSIONS NO
    CUDA_ARCHITECTURES "${sdk_architectures}" CUDA_RUNTIME_LIBRARY Shared
    CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN YES
    POSITION_INDEPENDENT_CODE YES
    CURF_PLUGIN_METADATA_HEADER "${generated_dir}/curf_plugin_build.hpp"
    CURF_PLUGIN_CONFIG_ID "${plugin_config_id}")
  target_compile_options("${target}" PRIVATE "$<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-fvisibility=hidden>")
  target_link_options("${target}" PRIVATE "LINKER:--build-id=sha1")
  # The sealed loader requires an absolute RUNPATH for SDK dependencies: the
  # install prefix in the SDK tree, or the imported SDK's library directory.
  get_target_property(sdk_imported cuRF::runtime IMPORTED)
  if(sdk_imported)
    set(sdk_runpath "$<TARGET_FILE_DIR:cuRF::runtime>")
  else()
    set(sdk_runpath "${CMAKE_INSTALL_PREFIX}/${CMAKE_INSTALL_LIBDIR}")
  endif()
  set_target_properties("${target}" PROPERTIES INSTALL_RPATH "${sdk_runpath}")
  install(TARGETS "${target}" LIBRARY DESTINATION "${PLUGIN_INSTALL_DESTINATION}")
endfunction()
