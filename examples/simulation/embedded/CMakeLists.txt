# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Programs that embed curf::Simulator, built against an installed SDK:
#   cmake -S examples/simulation/embedded -B BUILD -DCMAKE_PREFIX_PATH="SDK_PREFIX;DEPS_PREFIX"
#   cmake --build BUILD                       # every program
#   cmake --build BUILD --target sar          # one of them
# Each links cuRF::simulator. The pulse-Doppler example also links cuRF::core.
# The CUDA runtime the closed loop calls for its own caller
# storage is part of that target's link interface. common/example.hpp holds what the programs
# share (status reporting, timing, reading a dwell back, a host matched filter), no
# configuration.
cmake_minimum_required(VERSION 3.30)
project(embedded_simulator_examples LANGUAGES CXX)
find_package(cuRF REQUIRED COMPONENTS simulator core)

# program name -> directory
set(_programs
  embedded_simulator closed-loop
  sar sar
  fmcw_mimo fmcw-mimo
  bistatic bistatic
  land_clutter land-clutter
  motion_models motion-models
  terrain_sar terrain-sar
  sea_clutter sea-clutter
  meshes meshes
  vessel_wake vessel-wake
  ship_motion ship-motion
  pulse_doppler ../../simulation-to-processing/pulse-doppler)
while(_programs)
  list(POP_FRONT _programs _name _directory)
  add_executable(${_name} ${_directory}/main.cpp)
  target_include_directories(${_name} PRIVATE common)
  target_link_libraries(${_name} PRIVATE cuRF::simulator)
  set_target_properties(${_name} PROPERTIES CXX_STANDARD 20 CXX_STANDARD_REQUIRED YES)
  # The programs name only the fields they set (designated initializers).
  target_compile_options(${_name} PRIVATE
    -Wall -Wextra -Wpedantic -Wno-missing-field-initializers)
endwhile()

target_link_libraries(pulse_doppler PRIVATE cuRF::core)
