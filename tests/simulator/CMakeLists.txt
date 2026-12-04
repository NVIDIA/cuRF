# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# curf::Simulator (src/simulator/embedded): dwells byte for byte against the YAML path of
# reference_pd.yaml and of the scenario file scenario_pd.yaml, in-place updates against
# rebuilds, outputs, accessors, refusals and failures, the generated pipeline against the
# scenario expansion, repository examples through the example-comparison harness, and the SAR
# mode with image formation by the processing library. The reference runs register the same
# built-in types.
#
# The tests do not link the shipped libcurf_simulator: they compile the Simulator's sources
# again with CURF_SIMULATOR_TEST_HOOKS, which adds the test access of
# src/simulator/embedded/src/internal.hpp (forced rebuilds, refused re-arms, injected failures,
# the record of each dwell's route and IDs). The shipped library has none of it, and exports
# only curf::Simulator's members (simulator.exports).
set(_simulator_receiver_hw "$<$<BOOL:${CURF_BUILD_RECEIVER_HW}>:CURF_SIMULATOR_RECEIVER_HW>")

add_executable(curf_simulator_ddm_code_test ddm_code.cpp)
target_include_directories(curf_simulator_ddm_code_test PRIVATE
  "${PROJECT_SOURCE_DIR}" "${PROJECT_SOURCE_DIR}/include")
target_link_libraries(curf_simulator_ddm_code_test PRIVATE cuRF::common)
target_compile_features(curf_simulator_ddm_code_test PRIVATE cxx_std_20)
target_compile_options(curf_simulator_ddm_code_test PRIVATE -Wall -Wextra -Wpedantic)
add_test(NAME simulator.fmcw.ddm_code COMMAND curf_simulator_ddm_code_test)
set_tests_properties(simulator.fmcw.ddm_code PROPERTIES LABELS "simulator")

add_library(curf_simulator_test_objects OBJECT
  "${PROJECT_SOURCE_DIR}/src/simulator/embedded/src/simulator.cpp")
set_target_properties(curf_simulator_test_objects PROPERTIES
  CXX_STANDARD 20 CXX_STANDARD_REQUIRED YES CXX_EXTENSIONS NO POSITION_INDEPENDENT_CODE YES)
target_compile_definitions(curf_simulator_test_objects PRIVATE
  CURF_SIMULATOR_BUILD CURF_SIMULATOR_TEST_HOOKS "${_simulator_receiver_hw}")
target_compile_options(curf_simulator_test_objects PRIVATE -Wall -Wextra -Wpedantic)
target_include_directories(curf_simulator_test_objects PRIVATE
  "${PROJECT_SOURCE_DIR}/include" "${PROJECT_SOURCE_DIR}/src/simulator/embedded/src"
  "${PROJECT_SOURCE_DIR}/src/simulator/plugins")
target_link_libraries(curf_simulator_test_objects PRIVATE
  cuRF::runtime cuRF::simulator_models cuRF::land_clutter_core cuRF::terrain_core
  curf_terrain_mechanism curf_terrain_placement cuRF::ocean_surface_model
  cuRF::sea_clutter_mechanism cuRF::wake_model cuRF::config cuRF::common
  cuRF::strict_math CUDA::cudart)
if(CURF_BUILD_RECEIVER_HW)
  target_link_libraries(curf_simulator_test_objects PRIVATE cuRF::receiver_hw_core)
endif()

function(curf_simulator_test target source)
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
  if(CURF_BUILD_RECEIVER_HW)
    target_link_libraries(${target} PRIVATE cuRF::receiver_hw_core)
  endif()
  target_compile_definitions(${target} PRIVATE
    "CURF_SIMULATOR_TEST_DIR=\"${CMAKE_CURRENT_SOURCE_DIR}\"" "${_simulator_receiver_hw}"
    CURF_SIMULATOR_TEST_HOOKS)
  # The cases name only the fields they set (designated initializers).
  target_compile_options(${target} PRIVATE -Wall -Wextra -Wpedantic -Wno-missing-field-initializers)
  target_include_directories(${target} PRIVATE "${PROJECT_SOURCE_DIR}/src/simulator/embedded/src"
    "${PROJECT_SOURCE_DIR}/src/simulator/plugins")
  set_target_properties(${target} PROPERTIES CXX_STANDARD 20 CXX_STANDARD_REQUIRED YES)
endfunction()

curf_simulator_test(curf_simulator_dwell_test dwell.cpp)
foreach(check IN ITEMS first blocks channels second rearm slow zero_targets jitter equivalence
    noise identity updates gather phase_error paths rebuild_route initial first_updates
    rebuilt_targets routes unread transmit phase_changes route_bistatic route_sar route_clutter)
  add_test(NAME simulator.dwell.${check} COMMAND curf_simulator_dwell_test dwell.${check})
  set_tests_properties(simulator.dwell.${check} PROPERTIES TIMEOUT 600 RESOURCE_LOCK curf_gpu)
endforeach()

# Timing updates in place (PRF, staggered PRI, jitter, range gate start, pulse count within
# capacity.max_pulses, listed IDs), against rebuilt dwells and references; the timing rebuild
# reasons; closed-form checks of a PRF and a range gate change.
curf_simulator_test(curf_simulator_timing_test timing.cpp)
foreach(check IN ITEMS alone combined capacity routes large physics reserve blocks)
  add_test(NAME simulator.timing.${check} COMMAND curf_simulator_timing_test timing.${check})
  set_tests_properties(simulator.timing.${check} PROPERTIES TIMEOUT 600 RESOURCE_LOCK curf_gpu)
endforeach()

# Waveform updates in place (every family's parameters, codes of other lengths within
# capacity.max_chips, named codes), against rebuilt dwells and references; the waveform
# rebuild reasons; closed-form checks of the chirp rate, the echo energy and the code.
curf_simulator_test(curf_simulator_waveform_test waveform.cpp)
foreach(check IN ITEMS alone codes combined physics)
  add_test(NAME simulator.waveform.${check}
    COMMAND curf_simulator_waveform_test waveform.${check})
  set_tests_properties(simulator.waveform.${check} PROPERTIES TIMEOUT 600 RESOURCE_LOCK curf_gpu)
endforeach()

# Antenna updates (update_antenna: patterns, tables, the receive array, nominal_rx_jones), each
# a rebuild, against Simulators set up with the new antenna and against references; equal
# values, refusals, interactions with the other updates and the table storage.
curf_simulator_test(curf_simulator_antenna_test antenna.cpp)
foreach(check IN ITEMS patterns array unchanged refusals interaction memory)
  add_test(NAME simulator.antenna.${check}
    COMMAND curf_simulator_antenna_test antenna.${check})
  set_tests_properties(simulator.antenna.${check} PROPERTIES TIMEOUT 600 RESOURCE_LOCK curf_gpu)
endforeach()

curf_simulator_test(curf_simulator_state_test state.cpp)
foreach(check IN ITEMS capacity.growth refusal.coverage refusal.unsupported output.storage
    state.broken state.midway state.prepare state.setup state.reentrancy state.concurrent
    state.device state.move yaml.none state.pending_error state.late_writes state.move_broken
    refusal.identity refusal.updates refusal.mode refusal.plausibility refusal.capacity)
  add_test(NAME simulator.${check} COMMAND curf_simulator_state_test ${check})
  set_tests_properties(simulator.${check} PROPERTIES TIMEOUT 600 RESOURCE_LOCK curf_gpu)
endforeach()

# The generated pipeline against the scenario expansion: the library's internal build (the
# typed checks and the scenario builders, compiled into the test) is called directly.
curf_simulator_test(curf_simulator_mapping_test mapping.cpp)
add_test(NAME simulator.mapping.trees COMMAND curf_simulator_mapping_test mapping.trees)
set_tests_properties(simulator.mapping.trees PROPERTIES TIMEOUT 120)
add_test(NAME simulator.mapping.fmcw_trees
  COMMAND curf_simulator_mapping_test mapping.fmcw_trees)
set_tests_properties(simulator.mapping.fmcw_trees PROPERTIES TIMEOUT 120)
add_test(NAME simulator.mapping.sar_fd_trees
  COMMAND curf_simulator_mapping_test mapping.sar_fd_trees)
set_tests_properties(simulator.mapping.sar_fd_trees PROPERTIES TIMEOUT 120)
add_test(NAME simulator.mapping.bistatic_trees
  COMMAND curf_simulator_mapping_test mapping.bistatic_trees)
set_tests_properties(simulator.mapping.bistatic_trees PROPERTIES TIMEOUT 120)
add_test(NAME simulator.mapping.clutter_trees
  COMMAND curf_simulator_mapping_test mapping.clutter_trees)
set_tests_properties(simulator.mapping.clutter_trees PROPERTIES TIMEOUT 120)
add_test(NAME simulator.mapping.terrain_trees
  COMMAND curf_simulator_mapping_test mapping.terrain_trees)
set_tests_properties(simulator.mapping.terrain_trees PROPERTIES TIMEOUT 120)
add_test(NAME simulator.mapping.sea_trees COMMAND curf_simulator_mapping_test mapping.sea_trees)
set_tests_properties(simulator.mapping.sea_trees PROPERTIES TIMEOUT 120)
if(TARGET cuRF::complex_scene_core)
  add_test(NAME simulator.mapping.mesh_trees
    COMMAND curf_simulator_mapping_test mapping.mesh_trees)
  set_tests_properties(simulator.mapping.mesh_trees PROPERTIES TIMEOUT 120)
endif()
add_test(NAME simulator.mapping.wake_trees COMMAND curf_simulator_mapping_test mapping.wake_trees)
set_tests_properties(simulator.mapping.wake_trees PROPERTIES TIMEOUT 120)
add_test(NAME simulator.mapping.seakeeping_trees
  COMMAND curf_simulator_mapping_test mapping.seakeeping_trees)
set_tests_properties(simulator.mapping.seakeeping_trees PROPERTIES TIMEOUT 120)
foreach(check IN ITEMS receive_chain analytic beam antenna_table scenario steering gain)
  add_test(NAME simulator.mapping.${check} COMMAND curf_simulator_mapping_test mapping.${check})
  set_tests_properties(simulator.mapping.${check} PROPERTIES TIMEOUT 600 RESOURCE_LOCK curf_gpu)
endforeach()

# The same source with CURF_TEST_TOLERANCE_COMPARISON, so the tolerance comparison of the
# typed dwell with the scenario file's (IQ within 1e-6 of the peak, used off x86-64) also runs
# here (mapping.scenario_tolerance), with negative controls that it must report.
curf_simulator_test(curf_simulator_mapping_tolerance_test mapping.cpp)
target_compile_definitions(curf_simulator_mapping_tolerance_test PRIVATE
  CURF_TEST_TOLERANCE_COMPARISON)
add_test(NAME simulator.mapping.scenario_tolerance
  COMMAND curf_simulator_mapping_tolerance_test mapping.scenario_tolerance)
set_tests_properties(simulator.mapping.scenario_tolerance PROPERTIES
  TIMEOUT 600 RESOURCE_LOCK curf_gpu)

# Repository examples against the Simulator through the example-comparison harness
# (example.hpp): an example scenario or pipeline reduced to its simulation stages and run
# through a Session, against the Simulator configured for the same case.
curf_simulator_test(curf_simulator_example_test example.cpp)
foreach(check IN ITEMS pd_ideal pipeline_file)
  add_test(NAME simulator.example.${check} COMMAND curf_simulator_example_test example.${check})
  set_tests_properties(simulator.example.${check} PROPERTIES TIMEOUT 600 RESOURCE_LOCK curf_gpu)
endforeach()

# SAR in the time domain: the spotlight example against the Simulator through the harness, an
# image formed from the Simulator's output and collection description with the processing
# library's C API (cuRF::core, built in every configuration), the SAR refusals and
# several dwells.
curf_simulator_test(curf_simulator_sar_test sar.cpp)
target_link_libraries(curf_simulator_sar_test PRIVATE cuRF::core)
foreach(check IN ITEMS example image refusals dwells initial)
  add_test(NAME simulator.sar.${check} COMMAND curf_simulator_sar_test sar.${check})
  set_tests_properties(simulator.sar.${check} PROPERTIES TIMEOUT 600 RESOURCE_LOCK curf_gpu)
endforeach()

# SAR in the frequency domain: the stepped-frequency spotlight example and its pipeline file
# through the harness, an image formed from the Simulator's output and description with the
# processing library's C API, rebuilt dwells against the scenario configured for each, a curved
# platform path, the ideal_fd waveform, the delay support and geometry pre-checks, explicit
# pulse times and the refusals.
curf_simulator_test(curf_simulator_sar_fd_test sar_fd.cpp)
target_link_libraries(curf_simulator_sar_fd_test PRIVATE cuRF::core)
foreach(check IN ITEMS example image dwells curved hermite ideal support explicit refusals
    initial)
  add_test(NAME simulator.sar_fd.${check} COMMAND curf_simulator_sar_fd_test sar_fd.${check})
  set_tests_properties(simulator.sar_fd.${check} PROPERTIES TIMEOUT 600 RESOURCE_LOCK curf_gpu)
endforeach()

# FMCW (sawtooth and triangle ramps, TDM-MIMO): the FMCW examples through the harness, sweep
# variants, several dwells against the scenario configured for each, the dwell timing and knot
# coverage, every update call, the refusals, pulse_info() in pulse-Doppler and the measured cost
# of a dwell.
curf_simulator_test(curf_simulator_fmcw_test fmcw.cpp)
target_link_libraries(curf_simulator_fmcw_test PRIVATE cuRF::core)
foreach(check IN ITEMS example sweeps dwells swerling timing updates refusals pulse_doppler cost
    initial channel_processing ddm ddm_lookback ddm_point_truth)
  add_test(NAME simulator.fmcw.${check} COMMAND curf_simulator_fmcw_test fmcw.${check})
  set_tests_properties(simulator.fmcw.${check} PROPERTIES TIMEOUT 600 RESOURCE_LOCK curf_gpu)
endforeach()

# Bistatic pulse-Doppler (a transmitter and a receiver platform): the bistatic examples through
# the harness, several dwells re-armed and rebuilt, the per-platform and per-side update calls,
# the knot coverage of both platforms and the refusals.
curf_simulator_test(curf_simulator_bistatic_test bistatic.cpp)
foreach(check IN ITEMS example variants dwells updates coverage refusals initial)
  add_test(NAME simulator.bistatic.${check} COMMAND curf_simulator_bistatic_test bistatic.${check})
  set_tests_properties(simulator.bistatic.${check} PROPERTIES TIMEOUT 600 RESOURCE_LOCK curf_gpu)
endforeach()

# Land clutter (SimulatorConfig::clutter) in pulse-Doppler and FMCW: the ground-clutter examples
# through the harness, several dwells against the scenario configured for each, the clutter's
# repeating draws, the refusals and the measured cost of a dwell.
curf_simulator_test(curf_simulator_clutter_test clutter.cpp)
foreach(check IN ITEMS example_surveillance example_airborne example_fmcw dwells_pd dwells_fmcw
    draws refusals sequences cost)
  add_test(NAME simulator.clutter.${check} COMMAND curf_simulator_clutter_test clutter.${check})
  set_tests_properties(simulator.clutter.${check} PROPERTIES TIMEOUT 600 RESOURCE_LOCK curf_gpu)
endforeach()

# Terrain (SimulatorConfig::terrain) in the SAR mode: the rural-scene example at test size
# (terrain_rural_64m.yaml) through the harness, variants against their scenarios, the time
# domain, several rebuilt dwells against the scenario configured for each with the vegetation
# motion reference at the first dwell's start, and the refusals.
curf_simulator_test(curf_simulator_terrain_test terrain.cpp)
foreach(check IN ITEMS example variants time_domain dwells refusals sequence)
  add_test(NAME simulator.terrain.${check} COMMAND curf_simulator_terrain_test terrain.${check})
  set_tests_properties(simulator.terrain.${check} PROPERTIES TIMEOUT 600 RESOURCE_LOCK curf_gpu)
endforeach()

# The sea (SimulatorConfig::sea) in pulse-Doppler and SAR: the sea-clutter SAR example at test
# size (sea_x_ss3_32m.yaml) through the harness, variants against their scenarios in both SAR
# domains and pulse-Doppler, several rebuilt dwells against the scenario configured for each
# with the sea's time origin at the first dwell's start, and the refusals. example_script and
# full_size compare the example's own pipeline (written by the fixture sea_example_cases,
# tests/scenario) at test size and at its documented size (about 25 s).
curf_simulator_test(curf_simulator_sea_test sea.cpp)
foreach(check IN ITEMS example variants time_domain pd dwells updates refusals initial)
  add_test(NAME simulator.sea.${check} COMMAND curf_simulator_sea_test sea.${check})
  set_tests_properties(simulator.sea.${check} PROPERTIES TIMEOUT 600 RESOURCE_LOCK curf_gpu)
endforeach()
foreach(check IN ITEMS example_script full_size)
  add_test(NAME simulator.sea.${check} COMMAND curf_simulator_sea_test sea.${check})
  set_tests_properties(simulator.sea.${check} PROPERTIES TIMEOUT 1200 RESOURCE_LOCK curf_gpu
    FIXTURES_REQUIRED sea_example_cases
    ENVIRONMENT "CURF_SEA_EXAMPLE_CASES=${PROJECT_BINARY_DIR}/tests/scenario/sea_example")
endforeach()

# Meshes (SimulatorConfig::meshes, mesh_scene, Terrain::objects, Sea::hulls): the complex-scene
# examples (the diffuse yard at test size from mesh_yard_16.yaml and at full size, the point
# parity pipelines and the boat pipelines with the tug), variants against their scenarios in every mode, terrain objects with meshes on
# them and a sea hull, several rebuilt dwells against the scenario configured for each, and the
# refusals, and scattering-center tables (method table) in pulse-Doppler: their dwells re-armed in
# place against the same dwells rebuilt with one upload per Simulator (table_routes), a look
# outside the table refused in place as rebuilt (table_coverage), and a table beside a PO mesh
# rebuilt (table_mixed, with OptiX). In a build without the
# OptiX headers (no cuRF::complex_scene_core) only the refusals and the tables run: every other
# mesh use is refused with not_supported, and tables need no ray tracing.
curf_simulator_test(curf_simulator_meshes_test meshes.cpp)
# meshes.tables writes its scattering-center tables with the table library.
target_link_libraries(curf_simulator_meshes_test PRIVATE cuRF::scatterer_table)
if(TARGET cuRF::complex_scene_core)
  set(_simulator_mesh_checks reference example_yard_off example_yard example_points example_boat
    variants terrain sea dwells refusals combinations tables table_routes table_coverage
    table_mixed checks)
else()
  # Without the OptiX headers: the refusals, and scattering-center tables, which run.
  set(_simulator_mesh_checks refusals tables table_routes table_coverage)
endif()
foreach(check IN LISTS _simulator_mesh_checks)
  add_test(NAME simulator.meshes.${check} COMMAND curf_simulator_meshes_test meshes.${check})
  set_tests_properties(simulator.meshes.${check} PROPERTIES TIMEOUT 1200 RESOURCE_LOCK curf_gpu
    SKIP_RETURN_CODE 77)
endforeach()

# Vessel wakes (SimulatorConfig::wakes) over the sea: a wake without vessels against the plain
# sea (every build), the procedural-box references wake_box_32m.yaml (Kelvin off) and
# wake_kelvin_32m.yaml (Kelvin on) through the harness, variants against their scenarios,
# several rebuilt dwells against the scenario configured for each, and the refusals. In a build
# without the complex scene only none and refusals run (a vessel is refused with
# not_supported).
curf_simulator_test(curf_simulator_wakes_test wakes.cpp)
if(TARGET cuRF::complex_scene_core)
  set(_simulator_wake_checks none box kelvin variants dwells refusals)
else()
  set(_simulator_wake_checks none refusals)
endif()
foreach(check IN LISTS _simulator_wake_checks)
  add_test(NAME simulator.wakes.${check} COMMAND curf_simulator_wakes_test wakes.${check})
  set_tests_properties(simulator.wakes.${check} PROPERTIES TIMEOUT 1200 RESOURCE_LOCK curf_gpu
    SKIP_RETURN_CODE 77)
endforeach()
# The wake-sar example's own pipeline of case fdr7-u7-xvv30 with a 96 m patch region (written by
# the fixture wake_example_cases, tests/scenario) against the Simulator, with the feeder.
if(TARGET cuRF::complex_scene_core)
  add_test(NAME simulator.wakes.example COMMAND curf_simulator_wakes_test wakes.example)
  set_tests_properties(simulator.wakes.example PROPERTIES TIMEOUT 1800 RESOURCE_LOCK curf_gpu
    SKIP_RETURN_CODE 77 FIXTURES_REQUIRED wake_example_cases
    ENVIRONMENT "CURF_WAKE_EXAMPLE_CASES=${PROJECT_BINARY_DIR}/tests/scenario/wake_example")
endif()

# Ship motion (MotionKind::seakeeping): seakeeping_pd.yaml (the ship-sea example's tug and
# its four body targets on a sea without clutter) against the Simulator, a shipborne radar, the
# RAO method, several rebuilt dwells against the scenario configured for each, the refusals, a
# hull on the ship (complex scene only), and the ship-sea example's own pipelines (written by the
# fixture ship_sea_cases, tests/scenario): the pose run with a 20 s record, at its documented
# size (18,432 pulses over 1800 s; about 15 s) and the SAR run c-ss3-30-up-rest with the tug's
# mesh as a sea hull.
curf_simulator_test(curf_simulator_seakeeping_test seakeeping.cpp)
foreach(check IN ITEMS targets platform rao dwells refusals meshes explicit)
  add_test(NAME simulator.seakeeping.${check}
    COMMAND curf_simulator_seakeeping_test seakeeping.${check})
  set_tests_properties(simulator.seakeeping.${check} PROPERTIES TIMEOUT 1200
    RESOURCE_LOCK curf_gpu SKIP_RETURN_CODE 77)
endforeach()
foreach(check IN ITEMS pose pose_full example)
  add_test(NAME simulator.seakeeping.${check}
    COMMAND curf_simulator_seakeeping_test seakeeping.${check})
  set_tests_properties(simulator.seakeeping.${check} PROPERTIES TIMEOUT 1800
    RESOURCE_LOCK curf_gpu SKIP_RETURN_CODE 77 FIXTURES_REQUIRED ship_sea_cases
    ENVIRONMENT "CURF_SHIP_SEA_CASES=${PROJECT_BINARY_DIR}/tests/scenario/ship_sea")
endforeach()

# Motion models (SimulatorConfig::motions, Platform::motion, TargetUpdate::plain) and explicit
# pulse times: typed linear platforms against the SAR and bistatic examples, every model as a
# body and as a platform against its scenario, the two scene forms' trees, several dwells with
# the motion reference at the first dwell's start (pulse-Doppler and FMCW), the update calls,
# the explicit-time examples pd.yaml and pd-array.yaml, and the refusals.
curf_simulator_test(curf_simulator_motion_test motion.cpp)
add_test(NAME simulator.motion.trees COMMAND curf_simulator_motion_test motion.trees)
set_tests_properties(simulator.motion.trees PROPERTIES TIMEOUT 120)
foreach(check IN ITEMS platform bodies plain dwells updates explicit refusals bounds initial
    initial_refusals)
  add_test(NAME simulator.motion.${check} COMMAND curf_simulator_motion_test motion.${check})
  set_tests_properties(simulator.motion.${check} PROPERTIES TIMEOUT 600 RESOURCE_LOCK curf_gpu)
endforeach()

# Where a dwell spends its wall time (curf_simulator_profile N): the steps of rebuilt,
# in-place and unchanged dwells from the test build's dwell profile, and the steps of the
# pipeline build and of Session::configure. A measurement, not registered as a test.
curf_simulator_test(curf_simulator_profile profile.cpp)
target_include_directories(curf_simulator_profile PRIVATE
  "${PROJECT_SOURCE_DIR}/src/simulator/scenario/src")

# A program built out of tree against this build's installed SDK
# (find_package(cuRF COMPONENTS simulator), linking cuRF::simulator only) that checks the
# shipped library's output: host and device outputs equal, signal energy without noise, two
# Simulators byte-identical before and after an in-place update, no YAML call.
# build_installed.cmake builds it against a copy of the SDK without lib/curf/plugins and runs
# it with LD_LIBRARY_PATH unset. physics.pipeline.install (tests/physics_pipeline) installs the
# SDK as the physics_sdk fixture.
string(REPLACE ";" ":" _simulator_dependency_path "${CMAKE_PREFIX_PATH}")
add_test(NAME simulator.installed.consumer
  COMMAND "${CMAKE_COMMAND}" "-DSDK=${CMAKE_INSTALL_PREFIX}"
    "-DSOURCE=${CMAKE_CURRENT_SOURCE_DIR}/installed" "-DWORK=${CMAKE_CURRENT_BINARY_DIR}/installed"
    "-DCOMPLEX_SCENE=$<IF:$<TARGET_EXISTS:cuRF::complex_scene_core>,ON,OFF>"
    "-DPREFIX_PATH=${_simulator_dependency_path}" "-DCXX=${CMAKE_CXX_COMPILER}"
    -P "${CMAKE_CURRENT_SOURCE_DIR}/build_installed.cmake")
set_tests_properties(simulator.installed.consumer PROPERTIES
  FIXTURES_REQUIRED physics_sdk RESOURCE_LOCK curf_gpu TIMEOUT 600)

# examples/simulation/embedded built and run the same way (one project, each program linking
# cuRF::simulator alone; each test builds and runs one program): the closed loop
# (simulator.installed.example: eight dwells, each checked by the program for its shape, power
# above the noise and matched-filter ranges) and one program per kind of scenario
# (simulator.installed.example.<name>), each checking its own dwells with a physical check; a
# test fails if the program exits nonzero. The mesh and vessel-wake programs skip themselves
# (exit 0, a "skipped: built without the complex scene" line) in a build without OptiX: the test
# requires that line in such a build and rejects it in a build with OptiX.
set(_simulator_complex_scene "$<TARGET_EXISTS:cuRF::complex_scene_core>")
set(_simulator_skip_line "skipped: built without the complex scene")
add_test(NAME simulator.installed.example
  COMMAND "${CMAKE_COMMAND}" "-DSDK=${CMAKE_INSTALL_PREFIX}"
    "-DSOURCE=${PROJECT_SOURCE_DIR}/examples/simulation/embedded"
    "-DWORK=${CMAKE_CURRENT_BINARY_DIR}/installed_example" "-DPROGRAM=embedded_simulator"
    "-DPREFIX_PATH=${_simulator_dependency_path}" "-DCXX=${CMAKE_CXX_COMPILER}"
    -P "${CMAKE_CURRENT_SOURCE_DIR}/build_installed.cmake")
set_tests_properties(simulator.installed.example PROPERTIES
  FIXTURES_REQUIRED physics_sdk RESOURCE_LOCK curf_gpu TIMEOUT 600)
foreach(_example IN ITEMS sar fmcw_mimo bistatic land_clutter motion_models terrain_sar sea_clutter
                          meshes vessel_wake ship_motion pulse_doppler)
  set(_run_checks "")
  if(_example STREQUAL "meshes" OR _example STREQUAL "vessel_wake")
    set(_run_checks
      "-DRUN_REQUIRES=$<$<NOT:${_simulator_complex_scene}>:${_simulator_skip_line}>"
      "-DRUN_REJECTS=$<${_simulator_complex_scene}:${_simulator_skip_line}>")
  endif()
  add_test(NAME simulator.installed.example.${_example}
    COMMAND "${CMAKE_COMMAND}" "-DSDK=${CMAKE_INSTALL_PREFIX}"
      "-DSOURCE=${PROJECT_SOURCE_DIR}/examples/simulation/embedded"
      "-DWORK=${CMAKE_CURRENT_BINARY_DIR}/installed_example_${_example}" "-DPROGRAM=${_example}"
      "-DPREFIX_PATH=${_simulator_dependency_path}" "-DCXX=${CMAKE_CXX_COMPILER}" ${_run_checks}
      -P "${CMAKE_CURRENT_SOURCE_DIR}/build_installed.cmake")
  set_tests_properties(simulator.installed.example.${_example} PROPERTIES
    FIXTURES_REQUIRED physics_sdk RESOURCE_LOCK curf_gpu TIMEOUT 600)
endforeach()

foreach(_waveform IN ITEMS lfm phase-code)
  set(_test simulator.installed.example.pulse_doppler_weighted_${_waveform})
  add_test(NAME ${_test}
    COMMAND "${CMAKE_COMMAND}" "-DSDK=${CMAKE_INSTALL_PREFIX}"
      "-DSOURCE=${PROJECT_SOURCE_DIR}/examples/simulation/embedded"
      "-DWORK=${CMAKE_CURRENT_BINARY_DIR}/installed_weighted_${_waveform}"
      "-DPROGRAM=pulse_doppler" "-DPROGRAM_ARGUMENTS=--weighted-${_waveform}"
      "-DPREFIX_PATH=${_simulator_dependency_path}" "-DCXX=${CMAKE_CXX_COMPILER}"
      "-DRUN_REQUIRES=Weighted: peak sidelobe"
      -P "${CMAKE_CURRENT_SOURCE_DIR}/build_installed.cmake")
  set_tests_properties(${_test} PROPERTIES
    FIXTURES_REQUIRED physics_sdk RESOURCE_LOCK curf_gpu TIMEOUT 600)
endforeach()

# The shipped library exports curf::Simulator's member functions and no other symbol that
# mentions cuRF (no test access, internal function, typeinfo, vtable or nested type):
# nm -D --defined-only on the built library.
add_test(NAME simulator.exports
  COMMAND "${CMAKE_COMMAND}" "-DLIBRARY=$<TARGET_FILE:curf_simulator>"
    -P "${CMAKE_CURRENT_SOURCE_DIR}/check_exports.cmake")
set_tests_properties(simulator.exports PROPERTIES TIMEOUT 60 LABELS host)

# The shared libraries the shipped library needs are exactly a fixed set of the SDK's, CUDA's
# runtime and FFT, and the toolchain's: the content linked into it adds none, libcuda included
# (readelf -d on the built library).
add_test(NAME simulator.needed_libraries
  COMMAND "${CMAKE_COMMAND}" "-DLIBRARY=$<TARGET_FILE:curf_simulator>"
    -P "${CMAKE_CURRENT_SOURCE_DIR}/check_needed.cmake")
set_tests_properties(simulator.needed_libraries PROPERTIES TIMEOUT 60 LABELS host)
