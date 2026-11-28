# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# wake.shared_physics.source_rules: one place for the shared sea-surface physics, no duplicate macro and no
# private copy of the Kudryavtsev constants.
#   cmake -DCURF_SOURCE_ROOT=<repo> -P shared_physics_source_rules.cmake
# Fails (FATAL_ERROR) with every violation listed.

if(NOT CURF_SOURCE_ROOT OR NOT IS_DIRECTORY "${CURF_SOURCE_ROOT}")
  message(FATAL_ERROR "shared-physics source rules: set CURF_SOURCE_ROOT to the source root")
endif()

set(_violations "")
set(_core "${CURF_SOURCE_ROOT}/include/curf")
set(_spectrum_header "${_core}/simulation/environment/sea_surface/short_wave_spectrum.hpp")

file(GLOB_RECURSE _sources LIST_DIRECTORIES false
  "${CURF_SOURCE_ROOT}/include/*.hpp" "${CURF_SOURCE_ROOT}/src/*.hpp"
  "${CURF_SOURCE_ROOT}/src/*.cpp" "${CURF_SOURCE_ROOT}/src/*.cu"
  "${CURF_SOURCE_ROOT}/src/*.cuh")

# Every shared header exists.
foreach(header IN ITEMS core/host_device.hpp simulation/environment/sea_surface/film_equation_of_state.hpp
    simulation/environment/sea_surface/marangoni_damping.hpp simulation/environment/sea_surface/sea_water_permittivity.hpp
    simulation/environment/sea_surface/effective_permittivity.hpp simulation/environment/sea_surface/sea_reflectivity.hpp
    simulation/environment/sea_surface/short_wave_spectrum.hpp)
  if(NOT EXISTS "${_core}/${header}")
    list(APPEND _violations "missing shared header curf/${header}")
  endif()
endforeach()

foreach(path IN LISTS _sources)
  file(READ "${path}" _text)
  file(RELATIVE_PATH _relative "${CURF_SOURCE_ROOT}" "${path}")
  # CURF_HOST_DEVICE is the only host/device macro; no source names a sea-clutter one.
  string(FIND "${_text}" "CURF_SEA_CLUTTER_HOST_DEVICE" _macro)
  if(NOT _macro EQUAL -1)
    list(APPEND _violations "${_relative} still names CURF_SEA_CLUTTER_HOST_DEVICE")
  endif()
  # The Kudryavtsev wind and spectrum constants are defined in the core header only.
  if(NOT path STREQUAL _spectrum_header)
    string(REGEX MATCH
      "k(Charnock|SmoothFlowRoughness|MeanGrowthParameter|SaturationLevel|GravityRangeExponent|GrowthCoefficient)[A-Za-z0-9_]*[ \t]*="
      _constant "${_text}")
    if(_constant)
      list(APPEND _violations "${_relative} defines the KHCC constant '${_constant}' outside ${_spectrum_header}")
    endif()
  endif()
  # Meissner-Wentz is defined once, in core.
  string(REGEX MATCH "sea_water_permittivity[ \t\n]*\\([^;{]*\\)[ \t\n]*\\{" _definition "${_text}")
  if(_definition AND NOT path STREQUAL "${_core}/simulation/environment/sea_surface/sea_water_permittivity.hpp")
    list(APPEND _violations "${_relative} defines sea_water_permittivity outside core")
  endif()
endforeach()

# The wake's fade horizon evaluates the core spectrum.
set(_fade "${CURF_SOURCE_ROOT}/src/simulation/wake/film/fade_horizon.cpp")
if(EXISTS "${_fade}")
  file(READ "${_fade}" _fade_text)
  string(FIND "${_fade_text}" "curf/simulation/environment/sea_surface/short_wave_spectrum.hpp" _includes)
  if(_includes EQUAL -1)
    list(APPEND _violations "src/simulation/wake/film/fade_horizon.cpp does not include the core short-wave spectrum")
  endif()
else()
  list(APPEND _violations "src/simulation/wake/film/fade_horizon.cpp is missing")
endif()

# Sea clutter's physics includes the core spectrum and the core macro.
foreach(file IN ITEMS physics/sigma0_tables.hpp)
  set(_path "${CURF_SOURCE_ROOT}/src/simulation/sea_clutter/${file}")
  if(EXISTS "${_path}")
    file(READ "${_path}" _sc_text)
    string(FIND "${_sc_text}" "curf/core/host_device.hpp" _sc_macro)
    if(_sc_macro EQUAL -1)
      list(APPEND _violations "src/simulator/plugins/sea_clutter/${file} does not include curf/core/host_device.hpp")
    endif()
  endif()
endforeach()

if(_violations)
  list(JOIN _violations "\n  " _report)
  message(FATAL_ERROR "wake.shared_physics.source_rules: violations:\n  ${_report}")
endif()
message(STATUS "wake.shared_physics.source_rules: passed")
