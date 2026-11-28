# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# The schedule stage's transmit position per ramp for an array with several transmit antennas,
# through the built simulation plug-in composed from pipeline YAML (argv: <check> <plug-in>).
# - offsets (GPU): each transmission's TxPos is the platform position at its time plus the
#   attitude-rotated offset of its own antenna (tx_config_id), history rows included.
# - refusals (GPU): an antenna index the array lacks and an antenna that never transmits.
add_executable(curf_schedule_antennas_test tx_offsets_test.cpp)
# The sealed plug-in loader wants the plug-in's own dependencies loaded already, so the test
# links the simulation library although it calls only the runtime.
target_link_options(curf_schedule_antennas_test PRIVATE -Wl,--no-as-needed)
target_link_libraries(curf_schedule_antennas_test PRIVATE
  cuRF::contracts cuRF::runtime cuRF::simulator_models)
target_compile_options(curf_schedule_antennas_test PRIVATE -Wall -Wextra -Wpedantic)
set_target_properties(curf_schedule_antennas_test PROPERTIES
  CXX_STANDARD 20 CXX_STANDARD_REQUIRED YES)
add_dependencies(curf_schedule_antennas_test curf_simulation_plugin)

add_test(NAME schedule_antennas.offsets
  COMMAND curf_schedule_antennas_test offsets "$<TARGET_FILE:curf_simulation_plugin>")
set_tests_properties(schedule_antennas.offsets PROPERTIES
  TIMEOUT 120 RESOURCE_LOCK curf_gpu)
add_test(NAME schedule_antennas.refusals
  COMMAND curf_schedule_antennas_test refusals "$<TARGET_FILE:curf_simulation_plugin>")
set_tests_properties(schedule_antennas.refusals PROPERTIES
  TIMEOUT 120 RESOURCE_LOCK curf_gpu)
