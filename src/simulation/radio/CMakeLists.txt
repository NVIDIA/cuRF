# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Installed common radio definitions, setup-only geometry reader, host
# named-phase-code/stepped-FM generators, FMCW ramp laws and schedules, the
# processing helpers that read any timeline, waveform or array through the
# public interfaces, the amplitude windows (tapers), and the checks and prepare
# lifecycle shared by receiver effects; the header-only taper schema needs the
# configuration headers its users already have. Simulation, processing and
# receiver-effect plug-ins use this library; it depends on the contracts, and the
# receiver-effect lifecycle on the runtime's setup accessors. It has no CUDA
# kernels or plug-in registration of its own.
set_source_files_properties(../environment/sea_surface_headers.cpp PROPERTIES COMPILE_OPTIONS -ffp-contract=off)
add_library(curf_radio SHARED ../environment/sea_surface_headers.cpp ${PROJECT_SOURCE_DIR}/src/simulation/radio/src/definitions.cpp ${PROJECT_SOURCE_DIR}/src/simulation/radio/src/phase_codes.cpp ${PROJECT_SOURCE_DIR}/src/simulation/radio/src/stepped_fm.cpp
  ${PROJECT_SOURCE_DIR}/src/simulation/radio/src/fmcw_timeline.cpp ${PROJECT_SOURCE_DIR}/src/simulation/radio/src/processing.cpp ${PROJECT_SOURCE_DIR}/src/simulation/radio/src/receiver_effect.cpp)
add_library(cuRF::radio ALIAS curf_radio)
set_target_properties(curf_radio PROPERTIES
  EXPORT_NAME radio OUTPUT_NAME curf_radio
  VERSION "${CURF_SDK_VERSION}" SOVERSION "${CURF_SDK_ABI_MAJOR}"
  CXX_STANDARD 20 CXX_STANDARD_REQUIRED YES CXX_EXTENSIONS NO
  CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN YES
  POSITION_INDEPENDENT_CODE YES INSTALL_RPATH "$ORIGIN")
target_compile_definitions(curf_radio PRIVATE CURF_RADIO_BUILD)
target_include_directories(curf_radio PRIVATE "${PROJECT_SOURCE_DIR}/src/signal/detail" PUBLIC
  "$<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/include>"
  "$<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>")
# Export the authoritative array contract to installed consumers of the public
# radio header. Scene and waveform implementations remain downstream users.
target_link_libraries(curf_radio PUBLIC cuRF::contracts cuRF::taper)
# The phase laws round each binary64 product separately, in source order, and
# keep signed zeros. Disable fast math and contraction for this target so
# compilation does not replace those products with a reassociated or fused
# expression.
target_compile_options(curf_radio PRIVATE
  -Wall -Wextra -Wpedantic -fno-fast-math -ffp-contract=off)
# Stepped FM and sampled FMCW triangles require/check FE_TONEAREST. Keep the
# compiler aware of runtime rounding modes rather than assuming them silently.
set_property(SOURCE ${PROJECT_SOURCE_DIR}/src/simulation/radio/src/stepped_fm.cpp APPEND PROPERTY COMPILE_OPTIONS -frounding-math)
set_property(SOURCE ${PROJECT_SOURCE_DIR}/src/simulation/radio/src/fmcw_timeline.cpp APPEND PROPERTY COMPILE_OPTIONS -frounding-math)
install(TARGETS curf_radio EXPORT cuRFTargets
  LIBRARY DESTINATION "${CMAKE_INSTALL_LIBDIR}")
