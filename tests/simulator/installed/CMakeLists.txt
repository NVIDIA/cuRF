# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# A program that embeds curf::Simulator, built against an installed SDK with the simulator
# component and linking cuRF::simulator only.
cmake_minimum_required(VERSION 3.30)
project(cuRFSimulatorConsumer LANGUAGES CXX)
find_package(cuRF REQUIRED COMPONENTS simulator)
add_executable(simulator_consumer consumer.cpp)
target_link_libraries(simulator_consumer PRIVATE cuRF::simulator)
set_target_properties(simulator_consumer PROPERTIES CXX_STANDARD 20 CXX_STANDARD_REQUIRED YES)
target_compile_options(simulator_consumer PRIVATE -Wall -Wextra -Wpedantic)
# Whether the SDK was built with the complex scene (OptiX): ON requires a mesh dwell and a vessel
# wake, OFF the not_supported refusal of the mesh. Left unset (a copy of this project), either
# outcome of the mesh is accepted and the vessel wake is not run.
if(NOT DEFINED CURF_CONSUMER_COMPLEX_SCENE)
  target_compile_definitions(simulator_consumer PRIVATE CURF_CONSUMER_COMPLEX_SCENE=-1)
elseif(CURF_CONSUMER_COMPLEX_SCENE)
  target_compile_definitions(simulator_consumer PRIVATE CURF_CONSUMER_COMPLEX_SCENE=1)
else()
  target_compile_definitions(simulator_consumer PRIVATE CURF_CONSUMER_COMPLEX_SCENE=0)
endif()
