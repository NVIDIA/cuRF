# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# The curf-api-docs target: HTML reference of the installed public headers, built with
# Doxygen into <build>/api-docs/html. Not part of the default build. Any Doxygen warning fails
# the target.
find_package(Doxygen REQUIRED)

set(_curf_api_include_dirs "${PROJECT_SOURCE_DIR}/include")
# The landing page is also read directly as repository Markdown. Doxygen treats
# relative Markdown links as references to its input pages. Use the source browser
# when configured and keep the labels otherwise.
set(_curf_api_mainpage_source "${PROJECT_SOURCE_DIR}/docs/reference/api/index.md")
set(_curf_api_mainpage "${CMAKE_CURRENT_BINARY_DIR}/api-reference.md")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${_curf_api_mainpage_source}")
file(READ "${_curf_api_mainpage_source}" _curf_api_mainpage_text)
set(_remaining "${_curf_api_mainpage_text}")
set(_curf_api_mainpage_text "")
while(NOT _remaining STREQUAL "")
  string(REGEX MATCH "\\[([^][\n]+)\\]\\(([a-zA-Z0-9_./-]+\\.md)(#[^ )\n]+)?\\)"
    _link "${_remaining}")
  if(_link STREQUAL "")
    string(APPEND _curf_api_mainpage_text "${_remaining}")
    break()
  endif()
  set(_label "${CMAKE_MATCH_1}")
  set(_path "docs/reference/api/${CMAKE_MATCH_2}")
  set(_fragment "${CMAKE_MATCH_3}")
  cmake_path(NORMAL_PATH _path)
  string(FIND "${_remaining}" "${_link}" _at)
  string(SUBSTRING "${_remaining}" 0 ${_at} _before)
  string(LENGTH "${_link}" _length)
  math(EXPR _end "${_at} + ${_length}")
  string(SUBSTRING "${_remaining}" ${_end} -1 _remaining)
  string(APPEND _curf_api_mainpage_text "${_before}")
  if(NOT _path MATCHES "${CURF_RELEASE_DOCS}")
    string(APPEND _curf_api_mainpage_text "${_label}")
  elseif(NOT CURF_SOURCE_URL STREQUAL "")
    string(APPEND _curf_api_mainpage_text
      "[${_label}](${CURF_SOURCE_URL}/${CURF_DOCUMENTATION_REVISION}/${_path}${_fragment})")
  else()
    string(APPEND _curf_api_mainpage_text "${_label}")
  endif()
endwhile()
file(GENERATE OUTPUT "${_curf_api_mainpage}" CONTENT "${_curf_api_mainpage_text}")

set(DOXYGEN_PROJECT_NAME "cuRF SDK")
set(DOXYGEN_PROJECT_NUMBER "${CURF_SDK_VERSION}")
set(DOXYGEN_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/api-docs")
set(DOXYGEN_GENERATE_HTML YES)
set(DOXYGEN_GENERATE_LATEX NO)
set(DOXYGEN_FILE_PATTERNS "*.hpp" "*.h" "*.cuh")
set(DOXYGEN_RECURSIVE YES)
set(DOXYGEN_USE_MDFILE_AS_MAINPAGE "${_curf_api_mainpage}")
# Struct fields are described by their struct's comment, so every declaration is listed even
# without a comment of its own.
set(DOXYGEN_EXTRACT_ALL YES)
set(DOXYGEN_EXTRACT_PRIVATE NO)
set(DOXYGEN_EXTRACT_STATIC YES)
set(DOXYGEN_EXCLUDE_SYMBOLS "*detail*" "CURF_*_EXPORT")
set(DOXYGEN_STRIP_FROM_PATH ${_curf_api_include_dirs} "${PROJECT_SOURCE_DIR}/docs")
set(DOXYGEN_STRIP_FROM_INC_PATH ${_curf_api_include_dirs})
set(DOXYGEN_FULL_PATH_NAMES YES)
# One comment before a /// @{ ... /// @} group documents every member in it.
set(DOXYGEN_DISTRIBUTE_GROUP_DOC YES)
set(DOXYGEN_MACRO_EXPANSION YES)
# The headers are read as C++ (plugin.hpp also has a C branch). Attributes and CUDA qualifiers
# carry no API meaning; left in, the GCC visibility attribute of the export macros stops Doxygen
# from recognizing the declarations that follow it.
set(DOXYGEN_PREDEFINED "__cplusplus=202002L" "__host__=" "__device__=" "__forceinline__="
                       "__attribute__(x)=" "__declspec(x)=")
set(DOXYGEN_USE_MATHJAX YES)
set(DOXYGEN_WARN_IF_UNDOCUMENTED NO)
# Functions describe their parameters in prose; a trailing ///< note gives units or a layout
# for some parameters only, which is not an incomplete parameter list.
set(DOXYGEN_WARN_IF_INCOMPLETE_DOC NO)
set(DOXYGEN_WARN_AS_ERROR FAIL_ON_WARNINGS)
set(DOXYGEN_QUIET YES)

doxygen_add_docs(curf-api-docs ${_curf_api_mainpage} ${_curf_api_include_dirs}
                 COMMENT "Building the API reference of the public headers")
