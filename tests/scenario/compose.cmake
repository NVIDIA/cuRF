# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Composes every example scenario with the installed curf-run (--validate),
# writes each expansion with --expand and validates that file as a pipeline,
# and checks that a bad --set fails at its scenario or stage path with exit
# code 2.
# Inputs: SDK (install prefix), ROOT (repository root), WORK (scratch directory).
set(runner "${SDK}/bin/curf-run")
file(GLOB plugin_files "${SDK}/lib/curf/plugins/*.so")
set(plugins)
foreach(plugin IN LISTS plugin_files)
  list(APPEND plugins --plugin "${plugin}")
endforeach()
file(REMOVE_RECURSE "${WORK}")
file(MAKE_DIRECTORY "${WORK}")

set(cases
  "pd|examples/simulation/scenarios/pulse-doppler/point-target/config/pd-scenario.yaml"
  "pd-array|examples/simulation/scenarios/pulse-doppler/point-target/config/pd-array-scenario.yaml"
  "fmcw|examples/simulation/scenarios/fmcw/point-target/fmcw-scenario.yaml"
  "fmcw-tdm|examples/simulation/scenarios/fmcw/tdm-mimo/tdm-mimo-scenario.yaml"
  "sar-td|examples/simulation/scenarios/sar/spotlight/config/sar-td-scenario.yaml"
  "sar-fd|examples/simulation/scenarios/sar/spotlight/config/sar-fd-scenario.yaml"
  "clutter-surveillance|examples/simulation/scenarios/land-clutter/pulse-doppler/surveillance-pd.yaml"
  "clutter-airborne|examples/simulation/scenarios/land-clutter/pulse-doppler/airborne-pd.yaml"
  "clutter-fmcw|examples/simulation/scenarios/land-clutter/fmcw/fmcw-ground-clutter.yaml"
  "bistatic-static|examples/simulation/scenarios/pulse-doppler/bistatic/static-receiver.yaml"
  "bistatic-moving|examples/simulation/scenarios/pulse-doppler/bistatic/moving-receiver.yaml"
  "bistatic-direct|examples/simulation/scenarios/pulse-doppler/bistatic/moving-direct-path.yaml"
  "bistatic-forward-scatter|examples/simulation/scenarios/pulse-doppler/bistatic/forward-scatter.yaml"
  "sea-sar|tests/simulator/sea_x_ss3_32m.yaml"
  "seakeeping-pd|tests/simulator/seakeeping_pd.yaml")

function(run_checked name expected_code)
  execute_process(COMMAND ${ARGN} WORKING_DIRECTORY "${ROOT}"
    RESULT_VARIABLE code OUTPUT_VARIABLE out ERROR_VARIABLE err)
  if(NOT code EQUAL expected_code)
    message(FATAL_ERROR "${name}: exit ${code}, expected ${expected_code}\n${out}\n${err}")
  endif()
  set(last_stdout "${out}" PARENT_SCOPE)
  set(last_stderr "${err}" PARENT_SCOPE)
endfunction()

foreach(case IN LISTS cases)
  string(REPLACE "|" ";" fields "${case}")
  list(GET fields 0 name)
  list(GET fields 1 scenario)

  run_checked("${name} validate" 0 "${runner}" "${scenario}" --validate ${plugins})
  if(NOT last_stdout MATCHES "\"valid\":true")
    message(FATAL_ERROR "${name}: --validate did not report valid: ${last_stdout}")
  endif()
  # No example is implausible (plausibility.cmake checks each warning).
  if(last_stderr MATCHES "is below 1 MHz|dechirped beat|no synthetic aperture|outside the receive window|beyond the unambiguous range|past the next pulse")
    message(FATAL_ERROR "${name}: unexpected plausibility warning: ${last_stderr}")
  endif()

  # The written expansion is an ordinary pipeline config.
  set(expanded "${WORK}/${name}-pipeline.yaml")
  run_checked("${name} expand" 0 "${runner}" "${scenario}" --expand "${expanded}")
  run_checked("${name} validate expansion" 0 "${runner}" "${expanded}" --validate ${plugins})
endforeach()

run_checked("unknown key" 2 "${runner}"
  "examples/simulation/scenarios/pulse-doppler/point-target/config/pd-scenario.yaml" --validate
  --set radar.carier_hz=1 ${plugins})
if(NOT last_stderr MATCHES "\\$\\.radar\\.carier_hz: unknown scenario key")
  message(FATAL_ERROR "unknown key: unexpected diagnostic: ${last_stderr}")
endif()

# The Doppler stage's schema, not the expansion, checks chirp_stride; the error names the
# scenario key and the pipeline path it expanded to.
run_checked("chirp stride" 2 "${runner}"
  "examples/simulation/scenarios/fmcw/point-target/fmcw-scenario.yaml" --validate
  --set "processing.doppler={chirp_stride: 0}" ${plugins})
if(NOT last_stderr MATCHES "\\$\\.processing\\.doppler\\.chirp_stride: value below minimum \\(pipeline path \\$\\.stages\\.doppler\\.params\\.chirp_stride\\)")
  message(FATAL_ERROR "chirp stride: unexpected diagnostic: ${last_stderr}")
endif()
# Antennas the scatter stage treats as polarized compose with the nominal receive
# reference the expansion writes: H for a pitched analytic antenna, none for a yaw-only
# one, and radar.nominal_rx_jones for a table antenna or over a polarized one.
set(pd_scenario "examples/simulation/scenarios/pulse-doppler/point-target/config/pd-scenario.yaml")
set(beam "type: analytic, family: gaussian, az_beamwidth_rad: 0.1, el_beamwidth_rad: 0.1")
set(table "{type: table, reference_frequency_hz: 77.0e9, coordinate_system: az_el, field_unit: sqrt_gain, phase_center_body_m: [0, 0, 0], azimuth_rad: [-0.5, 0.5], elevation_rad: [-0.5, 0.5], field_h: [[[1, 0], [1, 0]], [[1, 0], [1, 0]]], field_v: [[[0, 0], [0, 0]], [[0, 0], [0, 0]]], outside: {kind: constant, h: [0, 0], v: [0, 0]}}")
set(reference_cases
  "pitched antenna|radar.antenna={${beam}, pattern_to_body: [0.9998476951563913, 0, 0.01745240643728351, 0]}"
  "yawed antenna|radar.antenna={${beam}, pattern_to_body: [0.9998476951563913, 0, 0, 0.01745240643728351]}"
  "table antenna|radar.rx_antenna=${table}|radar.nominal_rx_jones=[[1, 0], [0, 0]]"
  "authored reference|radar.rx_antenna={type: polarized, family: isotropic, polarization: {kind: V}}|radar.nominal_rx_jones=[[1, 0], [0, 1]]")
foreach(case IN LISTS reference_cases)
  string(REPLACE "|" ";" fields "${case}")
  list(POP_FRONT fields name)
  set(sets)
  foreach(field IN LISTS fields)
    list(APPEND sets --set "${field}")
  endforeach()
  run_checked("${name}" 0 "${runner}" "${pd_scenario}" --validate ${sets} ${plugins})
  if(NOT last_stdout MATCHES "\"valid\":true")
    message(FATAL_ERROR "${name}: --validate did not report valid: ${last_stdout}")
  endif()
endforeach()

set(airborne "examples/simulation/scenarios/land-clutter/pulse-doppler/airborne-pd.yaml")
set(table_overrides --set "radar.rx_antenna=${table}"
  --set "radar.nominal_rx_jones=[[1, 0], [0, 0]]")
run_checked("receive table without pulse history" 0 "${runner}" "${airborne}" --validate
  ${table_overrides} --set radar.history_pulses=0 ${plugins})
# The memory plan reserves the table and the earlier pulses' transmit rows together.
run_checked("receive table with pulse history" 0 "${runner}" "${airborne}" --validate
  ${table_overrides} ${plugins})

set(fm_scenario "examples/simulation/scenarios/fmcw/point-target/fmcw-scenario.yaml")
run_checked("FMCW history in one block" 0 "${runner}" "${fm_scenario}" --validate
  --set radar.ramp.history_ramps=1 ${plugins})
run_checked("FMCW split without history" 0 "${runner}" "${fm_scenario}" --validate
  --set "execution={pulses_per_block: 4}" ${plugins})
# A later block hears the last ramp of the block before it, so it has one more transmit row
# than windows; the timeline supplies the count.
run_checked("FMCW history across blocks" 0 "${runner}" "${fm_scenario}" --validate
  --set radar.ramp.history_ramps=1 --set "execution={pulses_per_block: 4}" ${plugins})

# A scenario's execution section carries the Session options --overlap needs: the host queue
# budget, with block slots and a memory-plan latency budget, composes as a Session.
run_checked("overlap" 0 "${runner}" "${pd_scenario}" --validate --overlap
  --set "execution={host_memory_budget: 1000000000, blocks_in_flight: 2, memory_plan: {latency_budget_ns: 50000000}}"
  ${plugins})
if(NOT last_stdout MATCHES "\"valid\":true")
  message(FATAL_ERROR "overlap: --validate did not report valid: ${last_stdout}")
endif()
# Errors that validating the expansion finds name the scenario key the user wrote, then the
# pipeline path in parentheses (P044): name|scenario|scenario path|pipeline path|--set...
set(clutter_scenario "examples/simulation/scenarios/land-clutter/pulse-doppler/surveillance-pd.yaml")
set(origin_cases
  "peak power|${pd_scenario}|$.radar.peak_power_w|$.models.timeline.params.peak_power_w|radar.peak_power_w=-5"
  "waveform family|${pd_scenario}|$.radar.waveform.family|$.models.waveform.params.family|radar.waveform={family: chirp, duration: 1e-6, bandwidth: 1e6}"
  "lfm bandwidth|${pd_scenario}|$.radar.waveform.bandwidth|$.models.waveform.params.bandwidth|radar.waveform={family: lfm, duration: 1e-6}"
  "pulse over PRI|${pd_scenario}|$.radar|$.stages.compress.capacity|radar.waveform={family: lfm, duration: 1.0, bandwidth: 1e6}"
  "pulse over window|${pd_scenario}|$.radar|$.stages.compress.capacity|radar.waveform={family: lfm, duration: 5.0e-5, bandwidth: 1e6}"
  "barker count|${pd_scenario}|$.radar.waveform.chip_count|$.models.waveform.params.chip_count|radar.waveform={family: barker, chip_count: 6, chip_duration: 1e-8}"
  "frank count|${pd_scenario}|$.radar.waveform|$.models.waveform|radar.waveform={family: polyphase, code: frank, chip_count: 10, chip_duration: 1e-8}"
  "zadoff-chu root|${pd_scenario}|$.radar.waveform|$.models.waveform|radar.waveform={family: polyphase, code: zadoff_chu, chip_count: 16, sequence_index: 4, chip_duration: 1e-8}"
  "antenna type|${pd_scenario}|$.radar.antenna.type|$.models.tx_antenna.type|radar.antenna={type: parabolic, power_gain: 100}"
  "gaussian beamwidth|${pd_scenario}|$.radar.antenna.az_beamwidth_rad|$.models.tx_antenna.params.az_beamwidth_rad|radar.antenna={type: analytic, family: gaussian, power_gain: 100}"
  "antenna gain|${pd_scenario}|$.radar.antenna.power_gain|$.models.tx_antenna.params.power_gain|radar.antenna={type: isotropic, power_gain: -1}"
  "noise factor|${pd_scenario}|$.radar.receiver.noise.noise_factor|$.models.receiver_noise.params.noise.noise_factor|radar.receiver={noise: {temperature_k: 290, noise_factor: 0.5}}"
  "noise temperature|${pd_scenario}|$.radar.receiver.noise.temperature_k|$.models.receiver_noise.params.noise.temperature_k|radar.receiver={noise: {temperature_k: -10, noise_factor: 2}}"
  "target rcs|${pd_scenario}|$.scene.targets[0].rcs_sqm|$.models.scene.params.targets[0].rcs_sqm|scene.targets=[{id: 1, position_m: [100, 0, 0], rcs_sqm: -1}]"
  "platform attitude|${pd_scenario}|$.platform|$.models.platform|platform={position_m: [0, 0, 0], attitude: [2, 0, 0, 0]}"
  "cfar fa_prob|${pd_scenario}|$.processing.cfar.fa_prob|$.stages.cfar.params.fa_prob|processing={cfar: {fa_prob: 2}}"
  "fmcw slope|${fm_scenario}|$.radar.ramp|$.models.waveform|radar.ramp.slope_hz_per_s=0"
  "fmcw ramp over PRI|${fm_scenario}|$.radar|$.models.timeline.models|radar.ramp.duration_s=1.0")

# --set cannot index a list, so the clutter region cases edit a copy of the scenario:
# name|text|replacement|scenario path|pipeline path.
file(READ "${ROOT}/${clutter_scenario}" clutter_text)
set(region "regions[0]")
foreach(edit IN ITEMS
    "range|range_m: [300, 6000]|range_m: [6000, 300]|$.clutter.${region}.shape.annulus.range_m|$.models.clutter.params.${region}.shape.annulus.range_m"
    "terrain|terrain: {gamma_db: -20}|terrain: lava|$.clutter.${region}.terrain|$.models.clutter.params.${region}.terrain.preset"
    "shape|shape: {annulus:|shape: {anulus:|$.clutter.${region}.shape.anulus|$.models.clutter.params.${region}.shape.anulus")
  string(REPLACE "|" ";" fields "${edit}")
  list(GET fields 0 name)
  list(GET fields 1 from)
  list(GET fields 2 to)
  list(GET fields 3 scenario_path)
  list(GET fields 4 pipeline_path)
  string(REPLACE "${from}" "${to}" edited "${clutter_text}")
  if(edited STREQUAL clutter_text)
    message(FATAL_ERROR "clutter ${name}: the example no longer has '${from}'")
  endif()
  file(WRITE "${WORK}/clutter-${name}.yaml" "${edited}")
  list(APPEND origin_cases
    "clutter ${name}|${WORK}/clutter-${name}.yaml|${scenario_path}|${pipeline_path}")
endforeach()

foreach(case IN LISTS origin_cases)
  string(REPLACE "|" ";" fields "${case}")
  list(GET fields 0 name)
  list(GET fields 1 scenario)
  list(GET fields 2 scenario_path)
  list(GET fields 3 pipeline_path)
  set(edits)
  list(LENGTH fields count)
  if(count GREATER 4)
    list(SUBLIST fields 4 -1 edits)
  endif()
  set(sets)
  foreach(edit IN LISTS edits)
    list(APPEND sets --set "${edit}")
  endforeach()
  execute_process(COMMAND "${runner}" "${scenario}" --validate ${sets} ${plugins}
    WORKING_DIRECTORY "${ROOT}" RESULT_VARIABLE code OUTPUT_VARIABLE out ERROR_VARIABLE err)
  if(code EQUAL 0)
    message(FATAL_ERROR "${name}: --validate accepted the mistake\n${out}")
  endif()
  string(FIND "${err}" "${scenario_path}: " at)
  if(NOT at EQUAL 0)
    message(FATAL_ERROR "${name}: error is not at ${scenario_path}: ${err}")
  endif()
  string(FIND "${err}" " (pipeline path ${pipeline_path}" note)
  if(note EQUAL -1)
    message(FATAL_ERROR "${name}: error does not name pipeline path ${pipeline_path}: ${err}")
  endif()
endforeach()

# Targets that share an ID compose: they share their RCS fluctuation draws, which may be meant,
# and the point scene warns once, naming the first repeat. The scenario and its expansion,
# validated as a pipeline config, each warn once; distinct IDs do not warn.
function(shared_id_warnings name expected_count)
  string(REGEX MATCHALL "share their RCS fluctuation draws" found "${last_stderr}")
  list(LENGTH found count)
  if(NOT count EQUAL expected_count)
    message(FATAL_ERROR "${name}: ${count} shared-ID warnings, expected ${expected_count}: ${last_stderr}")
  endif()
  if(expected_count GREATER 0 AND NOT last_stderr MATCHES
     "curf\\.simulation\\.scene\\.points: targets\\[2\\] has the id 3 of targets\\[0\\]")
    message(FATAL_ERROR "${name}: the warning does not name targets[2] and targets[0]: ${last_stderr}")
  endif()
endfunction()
set(shared_targets "scene.targets=[{id: 3, position_m: [30, 0, 0], fluctuation: swerling_1}, {id: 4, position_m: [55, 0, 0]}, {id: 3, position_m: [80, 0, 0], fluctuation: swerling_1}]")
run_checked("shared ids" 0 "${runner}" "${pd_scenario}" --validate
  --set "${shared_targets}" ${plugins})
if(NOT last_stdout MATCHES "\"valid\":true")
  message(FATAL_ERROR "shared ids: --validate did not report valid: ${last_stdout}")
endif()
shared_id_warnings("shared ids" 1)
set(shared_expanded "${WORK}/shared-ids-pipeline.yaml")
run_checked("shared ids expand" 0 "${runner}" "${pd_scenario}" --expand "${shared_expanded}"
  --set "${shared_targets}")
run_checked("shared ids pipeline" 0 "${runner}" "${shared_expanded}" --validate ${plugins})
shared_id_warnings("shared ids pipeline" 1)
run_checked("distinct ids" 0 "${runner}" "${pd_scenario}" --validate ${plugins})
shared_id_warnings("distinct ids" 0)
message(STATUS "scenario composition checks passed")
