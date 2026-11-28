# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Transmission IDs as rules.
# - equivalence (GPU): generated and listed IDs give identical timelines, before and after
#   one re-arm, through the registered curf.simulation.timeline prepared by an executor.
# - refusals, phase_error (host): exclusivity, range, explicit-time and duplicate refusals of
#   the timeline and of the receiver phase-error model.
# - nominal_jones (host): every timeline domain takes, normalizes and reports nominal_rx_jones.
# - id_offset (GPU): a timeline with transmission_id_offset answers as one configured with the
#   offset IDs and, for a multiple of the largest ID, as a re-armed one, and re-arms from it.
add_executable(curf_timeline_ids_test timeline_ids.cpp)
target_link_libraries(curf_timeline_ids_test PRIVATE
  cuRF::simulator_models cuRF::runtime cuRF::config)
target_compile_options(curf_timeline_ids_test PRIVATE -Wall -Wextra -Wpedantic)
set_target_properties(curf_timeline_ids_test PROPERTIES
  CXX_STANDARD 20 CXX_STANDARD_REQUIRED YES)

foreach(check IN ITEMS equivalence id_offset)
  add_test(NAME timeline_ids.${check} COMMAND curf_timeline_ids_test ${check})
  set_tests_properties(timeline_ids.${check} PROPERTIES
    TIMEOUT 300 LABELS "cpi;timeline" RESOURCE_LOCK curf_gpu)
endforeach()
foreach(check IN ITEMS refusals phase_error nominal_jones dechirped_adc)
  add_test(NAME timeline_ids.${check} COMMAND curf_timeline_ids_test ${check})
  set_tests_properties(timeline_ids.${check} PROPERTIES TIMEOUT 120 LABELS "cpi;timeline")
endforeach()
