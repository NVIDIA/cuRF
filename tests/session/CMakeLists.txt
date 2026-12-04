# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
add_executable(curf_session_test session.cpp)
target_link_libraries(curf_session_test PRIVATE cuRF::runtime)
add_test(NAME session.public COMMAND curf_session_test)
set_tests_properties(session.public PROPERTIES TIMEOUT 30 RESOURCE_LOCK curf_gpu)
add_executable(curf_session_stop_test stop.cpp)
target_link_libraries(curf_session_stop_test PRIVATE cuRF::runtime)
add_test(NAME session.stop COMMAND curf_session_stop_test)
set_tests_properties(session.stop PROPERTIES TIMEOUT 30 RESOURCE_LOCK curf_gpu)
# Session::configure from a pipeline tree: equivalence with the YAML text, no YAML work on the
# tree path, and the one-configuration lifecycle.
add_executable(curf_session_tree_test tree.cpp)
target_link_libraries(curf_session_tree_test PRIVATE cuRF::runtime)
target_compile_options(curf_session_tree_test PRIVATE -Wall -Wextra -Wpedantic)
add_test(NAME session.tree COMMAND curf_session_tree_test)
set_tests_properties(session.tree PROPERTIES TIMEOUT 30 RESOURCE_LOCK curf_gpu)
# A point-target pulse-Doppler pipeline and its run context from trees, against the YAML text,
# with the simulation types registered as built-ins; RunContextOwner::from_params.
add_executable(curf_session_tree_pd_test tree_pd.cpp)
target_link_libraries(curf_session_tree_pd_test PRIVATE cuRF::runtime cuRF::simulator_models)
target_compile_options(curf_session_tree_pd_test PRIVATE -Wall -Wextra -Wpedantic)
add_test(NAME session.tree_pd COMMAND curf_session_tree_pd_test)
set_tests_properties(session.tree_pd PROPERTIES TIMEOUT 300 RESOURCE_LOCK curf_gpu)
# Positional aggregate initializers of the re-arm types that omit an optional member compile
# without -Wmissing-field-initializers (an error here); the program checks the omitted members.
add_executable(curf_session_aggregates_test aggregates.cpp)
target_link_libraries(curf_session_aggregates_test PRIVATE cuRF::runtime)
target_compile_options(curf_session_aggregates_test PRIVATE
  -Wall -Wextra -Wpedantic -Werror=missing-field-initializers)
set_target_properties(curf_session_aggregates_test PROPERTIES
  CXX_STANDARD 20 CXX_STANDARD_REQUIRED YES)
add_test(NAME session.aggregates COMMAND curf_session_aggregates_test)
set_tests_properties(session.aggregates PROPERTIES TIMEOUT 30)
# The Session tests below read tests/simulator/support.hpp, whose registry holds every
# built-in the Simulator registers, so they link what the Simulator tests link.
function(curf_session_simulator_test target source)
  add_executable(${target} ${source} $<TARGET_OBJECTS:curf_simulator_test_objects>
    $<TARGET_OBJECTS:curf_simulator_objects> $<TARGET_OBJECTS:curf_simulator_sea_objects>
    $<TARGET_OBJECTS:curf_simulator_mesh_objects>
    $<TARGET_OBJECTS:curf_simulator_wake_objects> $<TARGET_OBJECTS:curf_scenario_builders>)
  target_link_libraries(${target} PRIVATE
    cuRF::runtime cuRF::simulator_models cuRF::land_clutter_core cuRF::terrain_core
    curf_terrain_mechanism curf_terrain_placement cuRF::ocean_surface_model
    cuRF::sea_clutter_mechanism cuRF::wake_model cuRF::scenario cuRF::config
    cuRF::common CUDA::cudart)
  if(TARGET cuRF::complex_scene_models)
    target_link_libraries(${target} PRIVATE cuRF::complex_scene_models)
  endif()
  # The Simulator objects register the receiver hardware effects when they are built.
  if(CURF_BUILD_RECEIVER_HW)
    target_link_libraries(${target} PRIVATE cuRF::receiver_hw_core)
    target_compile_definitions(${target} PRIVATE CURF_SIMULATOR_RECEIVER_HW)
  endif()
  target_include_directories(${target} PRIVATE "${PROJECT_SOURCE_DIR}/tests/simulator"
    "${PROJECT_SOURCE_DIR}/src/simulator/embedded/src" "${PROJECT_SOURCE_DIR}/src/simulator/plugins")
  target_compile_definitions(${target} PRIVATE
    "CURF_SIMULATOR_TEST_DIR=\"${PROJECT_SOURCE_DIR}/tests/simulator\"" CURF_SIMULATOR_TEST_HOOKS)
  target_compile_options(${target} PRIVATE -Wall -Wextra -Wpedantic -Wno-missing-field-initializers)
  set_target_properties(${target} PROPERTIES CXX_STANDARD 20 CXX_STANDARD_REQUIRED YES)
endfunction()
# Session::restage on tests/simulator/reference_pd.yaml (the simulation types as built-ins): a
# fresh Session restaged at another start with new targets, knots and chips against a pipeline
# configured for them, byte for byte, and the refusals, which change nothing.
curf_session_simulator_test(curf_session_restage_test restage.cpp)
foreach(check IN ITEMS equivalence refusals)
  add_test(NAME session.restage.${check} COMMAND curf_session_restage_test ${check})
  set_tests_properties(session.restage.${check} PROPERTIES TIMEOUT 300 RESOURCE_LOCK curf_gpu)
endforeach()
# Session::rearm and Session::restage with parameter entries (IParamUpdate) on
# tests/simulator/reference_pd.yaml with analytic antennas and a receiver gain: the steered
# mounting, the gain and the timeline's carrier, peak power and transmit loss applied in place
# equal a pipeline configured with them, byte for byte, and the refusals change nothing (late
# refusals restore the last accepted parameters); a receiver phase error re-armed and
# restaged; an effect that refuses a second describe() re-arms without parameters; a model
# without IParamUpdateModel refuses parameter entries only. With the
# receiver hardware effects built, an ADC refusal of a gain is covered too.
curf_session_simulator_test(curf_session_params_test params.cpp)
foreach(check IN ITEMS applied refusals timeline timeline_refusals restores phase_error
    described_once unmarked_model)
  add_test(NAME session.params.${check} COMMAND curf_session_params_test ${check})
  set_tests_properties(session.params.${check} PROPERTIES TIMEOUT 300 RESOURCE_LOCK curf_gpu)
endforeach()
# Session::rearm and Session::restage with timeline entries that change the pulse timing (PRF,
# staggered PRI, jitter), the pulse count, the transmission IDs and the range gate start on
# tests/simulator/reference_pd.yaml: each dwell equals a pipeline configured for it, byte for
# byte, as blocks of the prepared shape; the transmission-ID offsets are the running sum of
# max(T); the refusals (and late refusals) change nothing.
curf_session_simulator_test(curf_session_timing_test timing.cpp)
foreach(check IN ITEMS timing count shift refusals restores)
  add_test(NAME session.timing.${check} COMMAND curf_session_timing_test ${check})
  set_tests_properties(session.timing.${check} PROPERTIES TIMEOUT 300 RESOURCE_LOCK curf_gpu)
endforeach()
# Session::rearm and Session::restage with waveform entries (curf.simulation.waveform.pulsed)
# on tests/simulator/reference_pd.yaml: every family's parameters and phase codes of other
# lengths within chip_capacity equal pipelines configured for each dwell, byte for byte;
# DwellChips equal the same chips as an entry; the refusals (and late refusals) change nothing.
curf_session_simulator_test(curf_session_waveform_test waveform.cpp)
foreach(check IN ITEMS families codes refusals restores combined history)
  add_test(NAME session.waveform.${check} COMMAND curf_session_waveform_test ${check})
  set_tests_properties(session.waveform.${check} PROPERTIES TIMEOUT 300 RESOURCE_LOCK curf_gpu)
endforeach()
