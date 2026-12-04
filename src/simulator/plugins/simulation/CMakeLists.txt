# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Shared physical scene, radio, synthesis, receiver, SAR imaging and writer
# models with their pipeline stages, grouped by component directory.
set(_scene_sources
  ${PROJECT_SOURCE_DIR}/src/simulator/plugins/simulation/scene/array_geometry.cpp ${PROJECT_SOURCE_DIR}/src/simulator/plugins/simulation/scene/point_scene.cpp ${PROJECT_SOURCE_DIR}/src/simulator/plugins/simulation/scene/swerling_rcs.cpp
  ${PROJECT_SOURCE_DIR}/src/simulator/plugins/simulation/scene/forward_scatter_rcs.cpp)
# Kernels built without FMA contraction (flags below). ${PROJECT_SOURCE_DIR}/src/simulation/builtin/synthesis/rcs_geometry.cu is
# listed here for those flags: its RCS query looks must equal the host's.
set(_scene_kernel_sources ${PROJECT_SOURCE_DIR}/src/simulation/builtin/scene/point_kernels.cu ${PROJECT_SOURCE_DIR}/src/simulation/builtin/synthesis/rcs_geometry.cu)
set(_radio_sources
  ${PROJECT_SOURCE_DIR}/src/simulator/plugins/simulation/radio/timeline.cpp ${PROJECT_SOURCE_DIR}/src/simulator/plugins/simulation/radio/timeline_params.cpp ${PROJECT_SOURCE_DIR}/src/simulator/plugins/simulation/radio/platform.cpp ${PROJECT_SOURCE_DIR}/src/simulator/plugins/simulation/radio/parametric_motion.cpp ${PROJECT_SOURCE_DIR}/src/simulator/plugins/simulation/radio/waveform.cpp ${PROJECT_SOURCE_DIR}/src/simulator/plugins/simulation/radio/waveform_params.cpp ${PROJECT_SOURCE_DIR}/src/simulator/plugins/simulation/radio/fmcw_waveform.cpp
  ${PROJECT_SOURCE_DIR}/src/simulator/plugins/simulation/radio/antenna.cpp ${PROJECT_SOURCE_DIR}/src/simulation/builtin/radio/antenna_field.cu ${PROJECT_SOURCE_DIR}/src/simulator/plugins/simulation/radio/propagation.cu ${PROJECT_SOURCE_DIR}/src/simulator/plugins/simulation/radio/waveform_kernels.cu
  ${PROJECT_SOURCE_DIR}/src/simulator/plugins/simulation/radio/signal_reference.cpp ${PROJECT_SOURCE_DIR}/src/simulator/plugins/simulation/radio/seakeeping.cpp ${PROJECT_SOURCE_DIR}/src/simulation/builtin/radio/seakeeping_waves.cu)
set(_synthesis_sources
  ${PROJECT_SOURCE_DIR}/src/simulator/plugins/simulation/synthesis/point_scattering.cpp ${PROJECT_SOURCE_DIR}/src/simulator/plugins/simulation/synthesis/synthesizer.cpp
  ${PROJECT_SOURCE_DIR}/src/simulator/plugins/simulation/synthesis/scattering_kernels.cu ${PROJECT_SOURCE_DIR}/src/simulator/plugins/simulation/synthesis/carrier_link.cu ${PROJECT_SOURCE_DIR}/src/simulator/plugins/simulation/synthesis/synthesis_kernels.cu
  ${PROJECT_SOURCE_DIR}/src/simulator/plugins/simulation/synthesis/schedule_stage.cu ${PROJECT_SOURCE_DIR}/src/simulator/plugins/simulation/synthesis/scatter_stage.cu ${PROJECT_SOURCE_DIR}/src/simulator/plugins/simulation/synthesis/synthesize_stage.cpp
  ${PROJECT_SOURCE_DIR}/src/simulator/plugins/simulation/synthesis/transmit_antennas.cpp)
set(_receiver_sources
  ${PROJECT_SOURCE_DIR}/src/simulator/plugins/simulation/receiver/effects.cpp ${PROJECT_SOURCE_DIR}/src/simulator/plugins/simulation/receiver/effect_kernels.cu ${PROJECT_SOURCE_DIR}/src/simulator/plugins/simulation/receiver/receive_stage.cpp)
set(_sar_sources ${PROJECT_SOURCE_DIR}/src/simulator/plugins/simulation/sar/image_stage.cu ${PROJECT_SOURCE_DIR}/src/simulator/plugins/simulation/sar/matched_reference.cpp ${PROJECT_SOURCE_DIR}/src/simulator/plugins/simulation/sar/td_transform.cu)
set(_io_sources ${PROJECT_SOURCE_DIR}/src/simulator/plugins/simulation/io/raw_writer.cpp ${PROJECT_SOURCE_DIR}/src/simulator/plugins/simulation/io/block_writer_stage.cpp)
set(_common_sources ${PROJECT_SOURCE_DIR}/src/simulator/plugins/simulation/common/model_schemas.cpp ${PROJECT_SOURCE_DIR}/src/simulator/plugins/simulation/common/registration.cpp)

add_library(curf_simulation SHARED
  ${_scene_sources} ${_scene_kernel_sources} ${_radio_sources} ${_synthesis_sources} ${_receiver_sources}
  ${_sar_sources} ${_io_sources} ${_common_sources})
add_library(cuRF::simulator_models ALIAS curf_simulation)
set_target_properties(curf_simulation PROPERTIES
  EXPORT_NAME simulator_models OUTPUT_NAME curf_simulation
  VERSION "${CURF_SDK_VERSION}" SOVERSION "${CURF_SDK_ABI_MAJOR}"
  CXX_STANDARD 20 CXX_STANDARD_REQUIRED YES CXX_EXTENSIONS NO
  CUDA_STANDARD 20 CUDA_STANDARD_REQUIRED YES CUDA_EXTENSIONS NO
  CUDA_ARCHITECTURES "${CURF_CUDA_ARCHITECTURES}" CUDA_RUNTIME_LIBRARY Shared
  CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN YES
  POSITION_INDEPENDENT_CODE YES INSTALL_RPATH "$ORIGIN")
target_compile_definitions(curf_simulation PRIVATE CURF_SIMULATION_BUILD)
target_include_directories(curf_simulation PUBLIC
  "$<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/include>"
  "$<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>"
  PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
# Public profiles expose common radio value types.
target_link_libraries(curf_simulation
  PUBLIC cuRF::runtime cuRF::contracts cuRF::radio
  PRIVATE cuRF::strict_math "$<BUILD_INTERFACE:$<TARGET_FILE:curf_sar>>" cuRF::core cuRF::io cuRF::internal CUDA::cudart CUDA::cufft)
# Link the private SAR runtime DSO by file so installed targets do not publish private SDK components.
add_dependencies(curf_simulation curf_sar)
target_compile_options(curf_simulation PRIVATE
  "$<$<COMPILE_LANGUAGE:CXX>:-Wall;-Wextra;-Wpedantic>"
  "$<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-fvisibility=hidden;--expt-relaxed-constexpr>")
# ${PROJECT_SOURCE_DIR}/src/simulator/plugins/simulation/synthesis/point_scattering.cpp forms the host RCS query looks (unit_look) that the
# device repeats bit for bit, so it gets the same no-contraction flags.
set_property(SOURCE ${_scene_sources} ${PROJECT_SOURCE_DIR}/src/simulator/plugins/simulation/synthesis/point_scattering.cpp APPEND PROPERTY
  COMPILE_OPTIONS -fno-fast-math -ffp-contract=off)
set(_simulation_host_strict_flags "-fno-fast-math,-ffp-contract=off,-frounding-math,-fstack-usage")
# SSE controls x86 host arithmetic; these compiler switches do not exist on ARM.
if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64)$")
  string(APPEND _simulation_host_strict_flags ",-mfpmath=sse,-msse2")
endif()
set_property(SOURCE ${PROJECT_SOURCE_DIR}/src/simulator/plugins/simulation/synthesis/schedule_stage.cu ${PROJECT_SOURCE_DIR}/src/simulator/plugins/simulation/synthesis/scattering_kernels.cu APPEND PROPERTY
  COMPILE_OPTIONS "$<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=${_simulation_host_strict_flags}>")
# The point-scene states, the RCS query looks and the RCS laws repeat the host's f64
# arithmetic: no FMA contraction on either side.
set_property(SOURCE ${_scene_kernel_sources} APPEND PROPERTY
  COMPILE_OPTIONS
  "$<$<COMPILE_LANGUAGE:CUDA>:--fmad=false;-Xcompiler=-fno-fast-math,-ffp-contract=off>")
# The receiver effect kernels serve PD, FD and dechirped FMCW; no FMA contraction
# keeps their per-sample arithmetic identical.
set_property(SOURCE ${PROJECT_SOURCE_DIR}/src/simulator/plugins/simulation/receiver/effect_kernels.cu APPEND PROPERTY
  COMPILE_OPTIONS "$<$<COMPILE_LANGUAGE:CUDA>:--fmad=false>")

install(TARGETS curf_simulation EXPORT cuRFTargets
  LIBRARY DESTINATION "${CMAKE_INSTALL_LIBDIR}")
curf_add_plugin(curf_simulation_plugin VERSION "${CURF_SDK_VERSION}"
  PLUGIN_NAME curf.simulation SOURCES plugin_entry.cpp
  LINK_LIBRARIES cuRF::simulator_models)

# Callable implementation headers used by this adapter or its tests.
target_include_directories(curf_simulation PRIVATE
  "${PROJECT_SOURCE_DIR}/src/simulation/builtin"
  "${PROJECT_SOURCE_DIR}/src/signal")
