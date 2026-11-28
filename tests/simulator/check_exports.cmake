# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Fails unless every dynamic symbol LIBRARY defines that names cuRF (demangled, in any case)
# is a member function of curf::Simulator: a code symbol (nm type T or W) named
# curf::Simulator:: followed by the constructor, the destructor, an operator or a member
# name, and then its parameter list. Anything else that mentions cuRF fails the check and is
# printed: data, typeinfo and vtable symbols, members of nested or other types, free functions.
# Usage: cmake -DLIBRARY=<path> -P check_exports.cmake
find_program(NM nm REQUIRED)
find_program(CXXFILT c++filt REQUIRED)
execute_process(COMMAND "${NM}" -D --defined-only "${LIBRARY}"
  OUTPUT_VARIABLE symbols RESULT_VARIABLE result ERROR_VARIABLE errors)
if(NOT result EQUAL 0)
  message(FATAL_ERROR "nm failed on ${LIBRARY}: ${errors}")
endif()
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/simulator_exports.txt" "${symbols}")
execute_process(COMMAND "${CXXFILT}"
  INPUT_FILE "${CMAKE_CURRENT_BINARY_DIR}/simulator_exports.txt"
  OUTPUT_VARIABLE demangled RESULT_VARIABLE result)
if(NOT result EQUAL 0)
  message(FATAL_ERROR "c++filt failed")
endif()
string(REPLACE "\n" ";" lines "${demangled}")
set(members 0)
set(foreign "")
foreach(line IN LISTS lines)
  string(TOLOWER "${line}" lower)
  if(NOT lower MATCHES "curf")
    continue()
  endif()
  if(line MATCHES "^[0-9a-f]+ [TW] curf::Simulator::(~?Simulator|operator[^A-Za-z0-9_(][^(]*|[A-Za-z_][A-Za-z0-9_]*)\\(")
    math(EXPR members "${members} + 1")
  else()
    string(APPEND foreign "  ${line}\n")
  endif()
endforeach()
if(NOT foreign STREQUAL "")
  message(FATAL_ERROR "${LIBRARY} exports cuRF symbols other than curf::Simulator's member "
                      "functions:\n${foreign}")
endif()
if(members EQUAL 0)
  message(FATAL_ERROR "${LIBRARY} exports no curf::Simulator member")
endif()
message(STATUS "${LIBRARY}: ${members} exported symbols, all curf::Simulator member functions")
