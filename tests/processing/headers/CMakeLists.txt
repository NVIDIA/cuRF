# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

cmake_minimum_required(VERSION 3.30.4)
project(cuRFPureHeaders LANGUAGES C CXX)
find_package(CUDAToolkit 13 REQUIRED)

# Constants compile with only their two SDK headers, including from strict C11 consumers.
set(_constants_include "${CMAKE_CURRENT_BINARY_DIR}/constants-include")
foreach(_extension IN ITEMS h hpp)
    configure_file("${CURF_INCLUDE_ROOT}/curf/constants.${_extension}"
        "${_constants_include}/curf/constants.${_extension}" COPYONLY)
endforeach()

# Epoch headers and their SDK-only closure must compile without CUDA, DLPack or MatX.
set(_epoch_include "${CMAKE_CURRENT_BINARY_DIR}/epoch-include")
file(MAKE_DIRECTORY "${_epoch_include}/curf/coordinates")
foreach(_header IN ITEMS epoch.h frame_epoch.hpp)
    configure_file("${CURF_INCLUDE_ROOT}/curf/coordinates/${_header}"
        "${_epoch_include}/curf/coordinates/${_header}" COPYONLY)
endforeach()
foreach(_dependency IN ITEMS abi.h abi.hpp contract.h error.h error.hpp export.h precision.h)
    configure_file("${CURF_INCLUDE_ROOT}/curf/${_dependency}"
        "${_epoch_include}/curf/${_dependency}" COPYONLY)
endforeach()

# Anchor headers and their SDK-only closure must compile without CUDA, DLPack or MatX.
set(_anchor_include "${CMAKE_CURRENT_BINARY_DIR}/anchor-include")
file(MAKE_DIRECTORY "${_anchor_include}/curf/coordinates")
foreach(_extension IN ITEMS h hpp)
    configure_file("${CURF_INCLUDE_ROOT}/curf/coordinates/anchor.${_extension}"
        "${_anchor_include}/curf/coordinates/anchor.${_extension}" COPYONLY)
endforeach()
foreach(_dependency IN ITEMS abi.h abi.hpp contract.h error.h error.hpp export.h precision.h)
    configure_file("${CURF_INCLUDE_ROOT}/curf/${_dependency}"
        "${_anchor_include}/curf/${_dependency}" COPYONLY)
endforeach()

# Frame values compile with only their SDK header closure.
set(_frame_include "${CMAKE_CURRENT_BINARY_DIR}/frame-include")
file(MAKE_DIRECTORY "${_frame_include}/curf/coordinates")
foreach(_header IN ITEMS grid.h image_grid.hpp frame.h frame.hpp
        array_geometry.h array_geometry.hpp virtual_array.h virtual_array.hpp)
    configure_file("${CURF_INCLUDE_ROOT}/curf/coordinates/${_header}"
        "${_frame_include}/curf/coordinates/${_header}" COPYONLY)
endforeach()

foreach(_extension IN ITEMS h hpp)
    configure_file("${CURF_INCLUDE_ROOT}/curf/coordinates/transform.${_extension}"
        "${_frame_include}/curf/coordinates/transform.${_extension}" COPYONLY)
    configure_file("${CURF_INCLUDE_ROOT}/curf/coordinates/surface.${_extension}"
        "${_frame_include}/curf/coordinates/surface.${_extension}" COPYONLY)
    configure_file("${CURF_INCLUDE_ROOT}/curf/coordinates/polar.${_extension}"
        "${_frame_include}/curf/coordinates/polar.${_extension}" COPYONLY)
    configure_file("${CURF_INCLUDE_ROOT}/curf/coordinates/placement.${_extension}"
        "${_frame_include}/curf/coordinates/placement.${_extension}" COPYONLY)
endforeach()

foreach(_dependency IN ITEMS abi.h abi.hpp contract.h error.h error.hpp export.h precision.h
        coordinates/anchor.h coordinates/anchor.hpp coordinates/epoch.h coordinates/frame_epoch.hpp)
    configure_file("${CURF_INCLUDE_ROOT}/curf/${_dependency}"
        "${_frame_include}/curf/${_dependency}" COPYONLY)
endforeach()

# Stage the host I/O include closure without any CUDA headers.
set(_io_include "${CMAKE_CURRENT_BINARY_DIR}/io-host-only")
set(_io_dependencies abi.h abi.hpp contract.h error.h error.hpp export.h precision.h
    tensor_argument.hpp)
set(_has_host_io OFF)
foreach(_format IN ITEMS cphd sicd)
    if(EXISTS "${CURF_INCLUDE_ROOT}/curf/io/${_format}.h")
        set(_has_host_io ON)
        foreach(_header IN ITEMS ${_format} ${_format}_writer ${_format}_metadata)
            list(APPEND _io_dependencies io/${_header}.h io/${_header}.hpp)
        endforeach()
    endif()
endforeach()
if(EXISTS "${CURF_INCLUDE_ROOT}/curf/io/sicd_metadata.h")
    list(APPEND _io_dependencies coordinates/grid.h coordinates/image_grid.hpp
        coordinates/frame.h coordinates/frame.hpp coordinates/anchor.h coordinates/anchor.hpp
        coordinates/epoch.h coordinates/frame_epoch.hpp)
endif()
if(_has_host_io)
    foreach(_dependency IN LISTS _io_dependencies)
        configure_file("${CURF_INCLUDE_ROOT}/curf/${_dependency}"
            "${_io_include}/curf/${_dependency}" COPYONLY)
    endforeach()
    configure_file("${CURF_INCLUDE_ROOT}/dlpack/dlpack.h"
        "${_io_include}/dlpack/dlpack.h" COPYONLY)
endif()

# This project checks the narrow C/DLPack processing contract and its C++ wrappers.
# Legacy native headers belong to the installed-domain consumers and have their
# own CUDA/MatX dependencies. Optional MatX adapters are checked separately.
file(GLOB_RECURSE _c_headers RELATIVE "${CURF_INCLUDE_ROOT}"
    "${CURF_INCLUDE_ROOT}/*.h")
set(_headers ${_c_headers})
foreach(_header IN LISTS _c_headers)
    string(REGEX REPLACE "[.]h$" ".hpp" _wrapper "${_header}")
    if(_header STREQUAL "curf/coordinates/epoch.h")
        set(_wrapper "curf/coordinates/frame_epoch.hpp")
    elseif(_header STREQUAL "curf/coordinates/grid.h")
        set(_wrapper "curf/coordinates/image_grid.hpp")
    elseif(_header STREQUAL "curf/signal/sar.h")
        set(_wrapper "curf/signal/sar_processing.hpp")
    endif()
    if(EXISTS "${CURF_INCLUDE_ROOT}/${_wrapper}")
        list(APPEND _headers "${_wrapper}")
    endif()
endforeach()
file(GLOB _detail_headers RELATIVE "${CURF_INCLUDE_ROOT}"
    "${CURF_INCLUDE_ROOT}/curf/detail/*.hpp")
list(APPEND _headers curf/tensor_argument.hpp ${_detail_headers})
list(REMOVE_DUPLICATES _headers)
list(SORT _headers)
foreach(_header IN LISTS _headers)
    string(MAKE_C_IDENTIFIER "${_header}" _name)
    set(_languages CXX)
    if(_header MATCHES "\\.h$")
        list(APPEND _languages C)
    endif()
    foreach(_language IN LISTS _languages)
        set(_extension cpp)
        if(_language STREQUAL C)
            set(_extension c)
        endif()
        set(_source "${CMAKE_CURRENT_BINARY_DIR}/${_name}_${_language}.${_extension}")
        file(WRITE "${_source}" "#include <${_header}>\ntypedef int curf_header_check;\n")
        add_library(${_name}_${_language} OBJECT "${_source}")
        set(_include_root "${CURF_INCLUDE_ROOT}")
        if(_header MATCHES "^curf/constants\\.(h|hpp)$")
            set(_include_root "${_constants_include}")
            if(_language STREQUAL C)
                file(APPEND "${_source}"
                    "_Static_assert(_Generic(CURF_SPEED_OF_LIGHT_M_PER_S, double: 1, default: 0), \"double\");\n"
                    "_Static_assert((long)CURF_SPEED_OF_LIGHT_M_PER_S == 299792458L, \"exact SI value\");\n")
            else()
                file(APPEND "${_source}"
                    "static_assert(CURF_SPEED_OF_LIGHT_M_PER_S == 299792458.0L);\n")
                if(_header MATCHES "hpp$")
                    file(APPEND "${_source}"
                        "static_assert(curf::constants::speed_of_light_m_per_s == 299792458.0L);\n")
                endif()
            endif()
        endif()
        if(_header MATCHES "^curf/coordinates/(epoch[.]h|frame_epoch[.]hpp)$")
            set(_include_root "${_epoch_include}")
        endif()
        if(_header MATCHES "^curf/coordinates/anchor\\.(h|hpp)$")
            set(_include_root "${_anchor_include}")
        endif()
        if(_header MATCHES "^curf/coordinates/((frame|polar|placement|surface|transform|array_geometry|virtual_array)[.](h|hpp)|grid[.]h|image_grid[.]hpp)$")
            set(_include_root "${_frame_include}")
        endif()
        if(_header MATCHES "^curf/io/(cphd|sicd)(_writer|_metadata)?\\.(h|hpp)$")
            set(_include_root "${_io_include}")
        endif()
        target_include_directories(${_name}_${_language} PRIVATE "${_include_root}")
        if(_header MATCHES "^curf/(curf\\.(h|hpp)|signal/.*|coordinates/(lattice|transform_device|fmcw_axes|pulsed_axes|angles_device)\\.(h|hpp)|io/((cphd|sicd)_device|packed_iq)\\.(h|hpp))$")
            target_link_libraries(${_name}_${_language} PRIVATE CUDA::cudart)
        endif()
        target_compile_options(${_name}_${_language} PRIVATE -Wall -Wextra -Werror -pedantic-errors)
        set_target_properties(${_name}_${_language} PROPERTIES
            C_STANDARD 11 C_STANDARD_REQUIRED ON C_EXTENSIONS OFF
            CXX_STANDARD 20 CXX_STANDARD_REQUIRED ON CXX_EXTENSIONS OFF)
    endforeach()
endforeach()
