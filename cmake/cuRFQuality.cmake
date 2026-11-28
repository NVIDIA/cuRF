# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Use the repository's existing Google/100-column clang-format and clang-tidy rules.
set(_curf_quality_sources
  "${PROJECT_SOURCE_DIR}/cmake/cccl_probe/cccl_headers.cpp"
  "${PROJECT_SOURCE_DIR}/include/curf/sdk/version.hpp"
  "${PROJECT_SOURCE_DIR}/include/curf/sdk/build_config.hpp.in"
  "${PROJECT_SOURCE_DIR}/cmake/cuRFPluginBuild.hpp.in"
  "${PROJECT_SOURCE_DIR}/src/common/src/version.cpp"
  "${PROJECT_SOURCE_DIR}/tests/sdk_smoke/loader.cpp"
  "${PROJECT_SOURCE_DIR}/tests/sdk_smoke/plugin.cu")
foreach(_curf_dir IN ITEMS include src tools tests)
  foreach(_curf_ext IN ITEMS cpp hpp cu cuh c h)
    file(GLOB_RECURSE _curf_dir_sources CONFIGURE_DEPENDS
      "${PROJECT_SOURCE_DIR}/${_curf_dir}/*.${_curf_ext}")
    list(APPEND _curf_quality_sources ${_curf_dir_sources})
  endforeach()
endforeach()
list(REMOVE_DUPLICATES _curf_quality_sources)
# clang-tidy covers every production .cpp file and the C++ test support. CUDA (.cu) files are
# not analyzed: clang-tidy cannot parse them with the nvcc compile commands.
file(GLOB_RECURSE _curf_core_tidy_sources CONFIGURE_DEPENDS
  "${PROJECT_SOURCE_DIR}/src/*.cpp" "${PROJECT_SOURCE_DIR}/tools/*.cpp"
  "${PROJECT_SOURCE_DIR}/tests/support/conformance/src/*.cpp"
  "${PROJECT_SOURCE_DIR}/tests/support/conformance/tool/*.cpp")
# Sources compiled only under an option have no compile commands without it, and clang-tidy
# cannot resolve their includes: the CPHD sources (CURF_BUILD_CPHD), and the receiver hardware
# plug-in with its effect sources (CURF_BUILD_RECEIVER_HW).
set(_curf_unbuilt_directories "")
if(NOT CURF_BUILD_CPHD)
  list(APPEND _curf_unbuilt_directories "${PROJECT_SOURCE_DIR}/src/io/cphd/")
endif()
if(NOT CURF_BUILD_SICD)
  list(APPEND _curf_unbuilt_directories "${PROJECT_SOURCE_DIR}/src/io/sicd/")
endif()
if(NOT CURF_BUILD_RECEIVER_HW)
  list(APPEND _curf_unbuilt_directories
    "${PROJECT_SOURCE_DIR}/src/simulator/plugins/receiver_hw/"
    "${PROJECT_SOURCE_DIR}/src/simulation/receiver_hw/")
endif()
foreach(_curf_directory IN LISTS _curf_unbuilt_directories)
  foreach(_curf_source IN LISTS _curf_core_tidy_sources)
    string(FIND "${_curf_source}" "${_curf_directory}" _curf_at)
    if(_curf_at EQUAL 0)
      list(REMOVE_ITEM _curf_core_tidy_sources "${_curf_source}")
    endif()
  endforeach()
endforeach()
find_program(CURF_CLANG_FORMAT NAMES clang-format clang-format-18)
if(CURF_CLANG_FORMAT)
  add_custom_target(curf-format-check
    COMMAND "${CURF_CLANG_FORMAT}" --dry-run --Werror ${_curf_quality_sources}
    VERBATIM)
endif()
find_program(CURF_CLANG_TIDY NAMES clang-tidy clang-tidy-18)
find_program(CURF_RUN_CLANG_TIDY NAMES run-clang-tidy run-clang-tidy-18)
if(CURF_CLANG_TIDY AND CURF_RUN_CLANG_TIDY)
  # The auto rules (C++ Core Guidelines ES.11) alone, in parallel, over the clang-tidy source set
  # and the first-party headers it includes. Needs CMAKE_EXPORT_COMPILE_COMMANDS=ON.
  add_custom_target(curf-auto-check
    COMMAND "${CURF_RUN_CLANG_TIDY}" -quiet -p "${CMAKE_BINARY_DIR}"
            -clang-tidy-binary "${CURF_CLANG_TIDY}"
            "-checks=-*,modernize-use-auto,readability-qualified-auto"
            "-warnings-as-errors=*"
            "-header-filter=^${PROJECT_SOURCE_DIR}/(include|src|tools|tests/support)/"
            "^${PROJECT_SOURCE_DIR}/(src|tools)/.*\\.cpp$"
            "^${PROJECT_SOURCE_DIR}/tests/support/conformance/(src|tool)/.*\\.cpp$"
            "^${PROJECT_SOURCE_DIR}/tests/sdk_smoke/loader\\.cpp$"
    VERBATIM)
  # Two tracer sources include OptiX IR headers that are generated at build time.
  if(TARGET curf_complex_scene_optix_ir)
    add_dependencies(curf-auto-check curf_complex_scene_optix_ir)
  endif()
endif()
if(CURF_CLANG_TIDY)
  set(_curf_tidy_sources ${_curf_core_tidy_sources}
    "${PROJECT_SOURCE_DIR}/tests/sdk_smoke/loader.cpp")
  if(CURF_RUN_CLANG_TIDY)
    # One clang-tidy process per source, on every core. run-clang-tidy takes regular expressions
    # that it matches against the compile commands, so each path is escaped and anchored.
    set(_curf_tidy_patterns "")
    foreach(_curf_source IN LISTS _curf_tidy_sources)
      string(REGEX REPLACE "([][+.*()^$?|\\\\])" "\\\\\\1" _curf_pattern "${_curf_source}")
      list(APPEND _curf_tidy_patterns "^${_curf_pattern}$")
    endforeach()
    add_custom_target(curf-tidy-check
      COMMAND "${CURF_RUN_CLANG_TIDY}" -quiet -p "${CMAKE_BINARY_DIR}"
              -clang-tidy-binary "${CURF_CLANG_TIDY}"
              ${_curf_tidy_patterns}
      VERBATIM)
  else()
    # Without run-clang-tidy: one process, one source at a time.
    add_custom_target(curf-tidy-check
      COMMAND "${CURF_CLANG_TIDY}" -p "${CMAKE_BINARY_DIR}" ${_curf_tidy_sources}
      VERBATIM)
  endif()
endif()
