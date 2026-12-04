# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Runs one curf-run case and checks its exit code, diagnostics or files.
# Inputs: SDK (install prefix), ROOT (repository root), WORK (scratch directory), CASE.
foreach(variable IN ITEMS SDK ROOT WORK CASE)
  if(NOT DEFINED ${variable})
    message(FATAL_ERROR "check.cmake: -D${variable}= is required")
  endif()
endforeach()
set(runner "${SDK}/bin/curf-run")
set(plugin_root "${SDK}/lib/curf/plugins")
file(GLOB plugin_files "${plugin_root}/*.so")
set(plugins)
foreach(plugin IN LISTS plugin_files)
  list(APPEND plugins --plugin "${plugin}")
endforeach()
file(REMOVE_RECURSE "${WORK}")
file(MAKE_DIRECTORY "${WORK}")

set(sar_td "examples/simulation/scenarios/sar/spotlight/config/sar-td-scenario.yaml")
set(pd "examples/simulation/scenarios/pulse-doppler/point-target/config/pd.yaml")
set(pd_array "examples/simulation/scenarios/pulse-doppler/point-target/config/pd-array.yaml")
set(pd_scenario "examples/simulation/scenarios/pulse-doppler/point-target/config/pd-scenario.yaml")

# Runs the command from ROOT and requires `expected_code`.
function(run_checked expected_code)
  execute_process(COMMAND ${ARGN} WORKING_DIRECTORY "${ROOT}"
    RESULT_VARIABLE code OUTPUT_VARIABLE out ERROR_VARIABLE err)
  if(NOT code EQUAL expected_code)
    message(FATAL_ERROR "${CASE}: exit ${code}, expected ${expected_code}\n${out}\n${err}")
  endif()
  set(last_stdout "${out}" PARENT_SCOPE)
  set(last_stderr "${err}" PARENT_SCOPE)
endfunction()

# Requires the remaining arguments, joined, literally in `output` (no semicolons).
function(require_text output)
  string(JOIN "" text ${ARGN})
  string(FIND "${output}" "${text}" position)
  if(position EQUAL -1)
    message(FATAL_ERROR "${CASE}: output lacks '${text}':\n${output}")
  endif()
endfunction()

if(CASE STREQUAL "block_writer_parents")
  # The block writer creates missing parent directories of its output directory.
  set(output "${WORK}/missing/parents")
  run_checked(0 "${runner}" "${sar_td}"
    --set "output.dir=${output}" ${plugins})
  if(NOT IS_DIRECTORY "${output}/raw")
    message(FATAL_ERROR "${CASE}: ${output}/raw was not written")
  endif()
elseif(CASE STREQUAL "planning_contract")
  # A stage without a memory planning contract is refused at composition, by name: pd.yaml
  # with an MTI canceller between pulse compression and range-Doppler.
  run_checked(2 "${runner}" "${pd}" --validate
    --set "execution.memory_plan={pulses_per_block: 32}"
    --set "stages.mti={type: curf.dsp_mti.mti, params: {}}"
    --set "flows=[[pd_schedule.pulse, pd_scatter.pulse], [pd_schedule.pulse, \
pd_synthesize.pulse], [pd_scatter.carrier, pd_synthesize.carrier], [pd_schedule.pulse, \
pd_receive.pulse], [pd_synthesize.signal, pd_receive.signal], [pd_receive.signal, \
pd_output.signal], [pd_receive.signal, compress.signal], [compress.array_out, mti.array_in], \
[mti.array_out, doppler.array_in], [doppler.frame_out, cfar.array_in], [cfar.frame_out, \
detections.frame]]"
    ${plugins})
  require_text("${last_stderr}" "$.stages.mti: stage mti (curf.dsp_mti.mti) has no memory "
    "planning contract and cannot be used with execution.memory_plan")
elseif(CASE STREQUAL "memory_plan_unknown_key")
  # execution.memory_plan has no transmission halo key; authoring one is an unknown key.
  run_checked(2 "${runner}" "${pd}" --validate
    --set "execution.memory_plan={halo_transmissions: 0}" ${plugins})
  require_text("${last_stderr}" "$.execution.memory_plan.halo_transmissions")
elseif(CASE STREQUAL "unplanned_persistent")
  # A model that needs planned persistent memory names itself and the missing key.
  file(READ "${ROOT}/examples/simulation/scenarios/fmcw/point-target/pipeline-rdm.yaml" config)
  string(REGEX REPLACE "\n  memory_plan:\n(    [^\n]*\n)*" "\n" config "${config}")
  string(REPLACE "/REPLACE_WITH_FRESH_OUTPUT_PATH" "${WORK}/out" config "${config}")
  file(WRITE "${WORK}/unplanned.yaml" "${config}")
  run_checked(1 "${runner}" "${WORK}/unplanned.yaml" ${plugins})
  # The refusal is the last line ("." stands for its semicolon, a list separator here).
  if(NOT last_stderr MATCHES "\\$\\.execution: model curf\\.simulation\\.receiver\\.blank needs runtime-planned persistent memory. it requires execution\\.memory_plan\n$")
    message(FATAL_ERROR "${CASE}: the last line is not the model's refusal:\n${last_stderr}")
  endif()
elseif(CASE STREQUAL "missing_plugin")
  # Use the trusted SDK directory so the loader reaches the missing-file check
  # even when the build and test work directories are under /tmp.
  set(missing "${plugin_root}/curf-test-absent-plugin.so")
  run_checked(1 "${runner}" --plugin "${missing}" --list)
  require_text("${last_stderr}" "$.plugins: plug-in path does not exist: ${missing}")
elseif(CASE STREQUAL "memory_plan_flag")
  # --memory-plan on a pipeline without execution.memory_plan names the key.
  file(READ "${ROOT}/${pd}" config)
  string(REPLACE "/REPLACE_WITH_FRESH_PD_OUTPUT_PATH" "${WORK}/out" config "${config}")
  file(WRITE "${WORK}/pd.yaml" "${config}")
  run_checked(1 "${runner}" "${WORK}/pd.yaml" --memory-plan
    ${plugins})
  require_text("${last_stderr}" "$.execution.memory_plan: --memory-plan needs "
    "execution.memory_plan in the pipeline config")
elseif(CASE STREQUAL "plugin_refusal")
  # A plug-in's refusal is the last line, at the path it was found: a second run of pd.yaml
  # into the first run's output directory reaches prepare, where its writers refuse. The
  # text is not also logged.
  file(READ "${ROOT}/${pd}" config)
  string(REPLACE "/REPLACE_WITH_FRESH_PD_OUTPUT_PATH" "${WORK}/out" config "${config}")
  file(WRITE "${WORK}/pd.yaml" "${config}")
  run_checked(0 "${runner}" "${WORK}/pd.yaml" ${plugins})
  run_checked(1 "${runner}" "${WORK}/pd.yaml" ${plugins})
  set(refusal "writer output directory already exists")
  string(STRIP "${last_stderr}" stderr)
  string(FIND "${stderr}" "\n" last_newline REVERSE)
  math(EXPR last_line_begin "${last_newline} + 1")
  string(SUBSTRING "${stderr}" ${last_line_begin} -1 last_line)
  if(NOT last_line STREQUAL "$.execution: ${refusal}")
    message(FATAL_ERROR "${CASE}: last line is '${last_line}', expected "
      "'$.execution: ${refusal}':\n${last_stderr}")
  endif()
  string(REGEX MATCHALL "${refusal}" mentions "${last_stderr}")
  list(LENGTH mentions count)
  if(NOT count EQUAL 1)
    message(FATAL_ERROR "${CASE}: the refusal appears ${count} times, expected once:\n${last_stderr}")
  endif()
elseif(CASE STREQUAL "memory_plan_latency")
  # pd.yaml's 32-pulse CPI under a latency bound: 800 us at 50 us per window allows 16
  # windows, which the plan selects as maximum_windows 16 would. A 600 us bound (12
  # windows) fits no block size of the stages that cannot be repartitioned and says so.
  file(READ "${ROOT}/${pd}" config)
  string(REPLACE "/REPLACE_WITH_FRESH_PD_OUTPUT_PATH" "${WORK}/out" config "${config}")
  file(WRITE "${WORK}/pd.yaml" "${config}")
  run_checked(0 "${runner}" "${WORK}/pd.yaml" --memory-plan
    --set "execution.memory_plan={latency_budget_ns: 800000, maximum_window_interval_ns: 50000}"
    ${plugins})
  require_text("${last_stderr}" "{\"memory_plan\":{\"windows\":16,\"transmissions\":16,")
  run_checked(1 "${runner}" "${WORK}/pd.yaml" --memory-plan
    --set "execution.memory_plan={latency_budget_ns: 600000, maximum_window_interval_ns: 50000}"
    ${plugins})
  require_text("${last_stderr}" "no block size satisfies the 12-window bound: stage ")
  require_text("${last_stderr}" "cannot be repartitioned, so every block must hold exactly 12 "
    "windows")
elseif(CASE STREQUAL "memory_plan_sort_storage")
  # A carrier capacity above the sort threshold of the synthesize stage (64 carriers for
  # pd.yaml's Barker-13, kTdRecurrenceCarriers) and below the size above which the sort
  # needs working storage for a single window: a planned block
  # of several windows needs that storage, and the plan must declare it.
  file(READ "${ROOT}/${pd}" config)
  foreach(windows IN ITEMS 3 8 32)
    string(REPLACE "/REPLACE_WITH_FRESH_PD_OUTPUT_PATH" "${WORK}/out-${windows}" planned
      "${config}")
    file(WRITE "${WORK}/pd-${windows}.yaml" "${planned}")
    run_checked(0 "${runner}" "${WORK}/pd-${windows}.yaml"
      --memory-plan --set "models.scene.params.target_capacity=2048"
      --set "execution.memory_plan={pulses_per_block: ${windows}}" ${plugins})
    require_text("${last_stderr}" "{\"memory_plan\":{\"windows\":${windows},")
  endforeach()
elseif(CASE STREQUAL "derived_run_context")
  # curf-run builds the run context from the config it runs: a scenario and a
  # pipeline config with simulation stages validate without one, the removed
  # --run-context option is named, and blocks with two identities are refused.
  run_checked(0 "${runner}" "${pd_scenario}" --validate ${plugins})
  require_text("${last_stdout}" "{\"valid\":true}")
  run_checked(0 "${runner}" "${pd}" --validate ${plugins})
  require_text("${last_stdout}" "{\"valid\":true}")
  foreach(option IN ITEMS --run-context --run-context-schema)
    run_checked(2 "${runner}" "${pd}" ${option} context.yaml ${plugins})
    require_text("${last_stderr}"
      "$: ${option} was removed: curf-run builds the run context from FILE")
  endforeach()
  set(block "window_count: 16, epoch_gps_ns: 1400000000000000000, receiver_id: 7, "
    "presence: 0, provenance_hash: 4660")
  string(JOIN "" blocks "execution.blocks=[{block_index: 0, window_begin: 0, scenario_id: 202, "
    "scene_version: 3, " ${block} "}, {block_index: 1, window_begin: 16, scenario_id: 202, "
    "scene_version: 4, " ${block} "}]")
  run_checked(2 "${runner}" "${pd}" --validate --set "${blocks}" ${plugins})
  require_text("${last_stderr}" "$.execution.blocks[1]: block scenario_id 202, scene_version 4 "
    "differ from the first block's 202, 3: every block of a run has one identity")
elseif(CASE STREQUAL "validate_configure")
  # --validate runs every stage's configure and names the stage that refuses.
  # A writer output_dir must be absolute, with and without --overlap.
  foreach(mode IN ITEMS plain overlap)
    set(overlap)
    if(mode STREQUAL "overlap")
      set(overlap --overlap --set execution.host_memory_budget=268435456)
    endif()
    run_checked(2 "${runner}" "${pd}" --validate ${overlap}
      --set stages.pd_output.params.output_dir=relative/raw ${plugins})
    require_text("${last_stderr}" "$.stages.pd_output: stage pd_output (curf.signal_io.signal_writer) "
      "refused its configuration: writer output path must be absolute and normalized")
  endforeach()
  # The scatter stage needs a mechanism (refused when it derives its
  # capacities): drop the point scene and its model so nothing else is unbound.
  file(READ "${ROOT}/${pd}" config)
  string(REGEX REPLACE "\n  scene:\n.*\n  rcs:\n" "\n  rcs:\n" config "${config}")
  string(REGEX REPLACE "\n  rcs:\n.*\n  pd_timing:\n" "\n  pd_timing:\n" config "${config}")
  string(REGEX REPLACE "\n  pd_points:\n.*\n  pd_tx_pattern:\n" "\n  pd_tx_pattern:\n" config
    "${config}")
  file(WRITE "${WORK}/no-mechanism.yaml" "${config}")
  run_checked(2 "${runner}" "${WORK}/no-mechanism.yaml" --validate
    --set "stages.pd_scatter.models.mechanism=[]" ${plugins})
  require_text("${last_stderr}" "$.stages.pd_scatter.capacity: scatter needs at least one "
    "mechanism")
  # Validation creates no output directory.
  if(EXISTS "${ROOT}/relative")
    message(FATAL_ERROR "${CASE}: --validate created ${ROOT}/relative")
  endif()
elseif(CASE STREQUAL "meshes_without_solvers")
  # A build without the OptiX headers keeps the complex-scene plug-in for scatterer tables; a
  # mesh for the SBR solver is refused when its mechanism is created, naming the OptiX build.
  # The factory refuses it (exit 1): the configuration is valid, the SDK lacks the solver.
  file(WRITE "${WORK}/sbr-mesh.yaml" "curf: {scenario: 1}
mode: pd
epoch_gps_ns: 1400000000000000000
platform: {position_m: [0.0, 0.0, 500.0]}
radar:
  carrier_hz: 1.0e10
  pulses: 16
  prf_hz: 2000.0
  samples: 256
  sample_rate_hz: 1.0e8
  sample_delay_s: 6.0e-6
  waveform: {family: lfm, duration: 8.0e-7, bandwidth: 2.0e7}
meshes:
  plate:
    mesh: {procedural: {shape: plate, width_m: 2.0, height_m: 2.0, subdivisions: 2}, id: 1}
    position_m: [0.0, 1000.0, 0.0]
    scattering: {method: sbr, max_tile_m: 0.5, max_bounces: 2, max_paths_per_row: 4096}
output: {dir: ${WORK}/out}
")
  run_checked(1 "${runner}" "${WORK}/sbr-mesh.yaml" --validate ${plugins})
  require_text("${last_stderr}" "curf.complex_scene.sbr needs an SDK built with the OptiX headers")
elseif(CASE STREQUAL "validate_custom_cfar")
  # The example CFAR stage refuses a false-alarm probability outside (0, 1).
  set(example "examples/simulation/plugins/custom-cfar/config")
  cmake_path(NORMAL_PATH EXAMPLE_PLUGINS)
  run_checked(2 "${runner}" "${example}/swap.yaml" --validate ${plugins}
    --plugin "${EXAMPLE_PLUGINS}/libcustom_cfar_plugin.so" --set stages.cfar.params.fa_prob=1.5)
  require_text("${last_stderr}" "$.stages.cfar: stage cfar (example.cfar.cell_averaging) "
    "refused its configuration: fa_prob must be in (0, 1)")
elseif(CASE STREQUAL "validate_no_cuda")
  # --validate stays on the host: with no CUDA device visible it still
  # configures a large-batch fast-time synthesis (2048 targets, recurrence
  # sums, carrier sort) under a memory plan, and a writer whose output
  # directory it must not create.
  run_checked(0 "${CMAKE_COMMAND}" -E env CUDA_VISIBLE_DEVICES= "${runner}" "${pd}" --validate
    --set models.scene.params.target_capacity=2048
    --set "execution.memory_plan={pulses_per_block: 1}"
    --set "execution.work_limits={max_carriers: 4194304, max_paths: 4194304, max_bytes: 268435456}"
    --set "stages.pd_output.params.output_dir=${WORK}/out/raw"
    --set "stages.detections.params.output_dir=${WORK}/out/detections" ${plugins})
  require_text("${last_stdout}" "{\"valid\":true}")
  if(EXISTS "${WORK}/out")
    message(FATAL_ERROR "${CASE}: --validate created ${WORK}/out")
  endif()
elseif(CASE STREQUAL "describe_slots")
  # --describe lists the model slots of models as well as stages, with their
  # optional and repeated flags (string(JSON) reads true and false as ON and OFF).
  foreach(entry IN ITEMS
      "curf.simulation.scattering.points|scene|OFF|OFF"
      "curf.simulation.scattering.points|rcs|OFF|OFF"
      "curf.simulation.rcs.forward_scatter|base|OFF|OFF"
      "curf.simulation.stage.receive|effects|OFF|ON"
      "curf.simulation.stage.synthesize|tx_pattern|ON|OFF")
    string(REPLACE "|" ";" fields "${entry}")
    list(GET fields 0 type)
    list(GET fields 1 slot)
    list(GET fields 2 optional)
    list(GET fields 3 repeated)
    run_checked(0 "${runner}" --describe "${type}" ${plugins})
    string(JSON count LENGTH "${last_stdout}" models)
    set(found FALSE)
    math(EXPR last "${count} - 1")
    foreach(index RANGE ${last})
      string(JSON name GET "${last_stdout}" models ${index} name)
      if(name STREQUAL slot)
        set(found TRUE)
        string(JSON actual_optional GET "${last_stdout}" models ${index} optional)
        string(JSON actual_repeated GET "${last_stdout}" models ${index} repeated)
        if(NOT actual_optional STREQUAL optional OR NOT actual_repeated STREQUAL repeated)
          message(FATAL_ERROR "${type}.${slot}: optional ${actual_optional}, repeated "
            "${actual_repeated}; expected ${optional}, ${repeated}")
        endif()
      endif()
    endforeach()
    if(NOT found)
      message(FATAL_ERROR "${type}: --describe lists no model slot ${slot}:\n${last_stdout}")
    endif()
  endforeach()
elseif(CASE STREQUAL "range_doppler_channels")
  # --validate refuses range-Doppler fed the 4-channel array (pd-array.yaml with the
  # beamformer's output left unused) at composition, naming the channel count and the
  # beamformer.
  run_checked(2 "${runner}" "${pd_array}" --validate
    --set "flows=[[pd_schedule.pulse, pd_scatter.pulse], [pd_schedule.pulse, \
pd_synthesize.pulse], [pd_scatter.carrier, pd_synthesize.carrier], [pd_schedule.pulse, \
pd_receive.pulse], [pd_synthesize.signal, pd_receive.signal], [pd_receive.signal, \
pd_output.signal], [pd_receive.signal, compress.signal], [compress.array_out, doppler.array_in], \
[compress.array_out, beamform.array_in], [doppler.frame_out, cfar.array_in], \
[cfar.frame_out, detections.frame]]"
    ${plugins})
  require_text("${last_stderr}" "$.stages.doppler.capacity: PD range-Doppler forms one beam, but "
    "its input array_in has 4 channels: combine them first (curf.dsp_beamforming.beamforming")
elseif(CASE STREQUAL "detection_writer_bare_map")
  # --validate refuses a detection writer wired to range-Doppler's bare map (pd.yaml
  # with CFAR's output left unused) at composition and points to CFAR.
  run_checked(2 "${runner}" "${pd}" --validate
    --set "flows=[[pd_schedule.pulse, pd_scatter.pulse], [pd_schedule.pulse, \
pd_synthesize.pulse], [pd_scatter.carrier, pd_synthesize.carrier], [pd_schedule.pulse, \
pd_receive.pulse], [pd_synthesize.signal, pd_receive.signal], [pd_receive.signal, \
pd_output.signal], [pd_receive.signal, compress.signal], [compress.array_out, doppler.array_in], \
[doppler.frame_out, cfar.array_in], [doppler.frame_out, detections.frame]]"
    ${plugins})
  require_text("${last_stderr}" "$.stages.detections.capacity: detection writer input carries "
    "only the range-Doppler map")
  require_text("${last_stderr}" "which CFAR publishes: connect frame to a curf.dsp_cfar.cfar "
    "output")
elseif(CASE STREQUAL "describe_defaults")
  # --describe gives scene_sbr's surface_patch.max_extent_m default (2000 m).
  run_checked(0 "${runner}" --describe curf.complex_scene.scene_sbr ${plugins})
  string(JSON extent GET "${last_stdout}" params properties surface_patch properties
    max_extent_m default)
  if(NOT extent EQUAL 2000)
    message(FATAL_ERROR "surface_patch.max_extent_m default is '${extent}', expected 2000")
  endif()
else()
  message(FATAL_ERROR "check.cmake: unknown CASE '${CASE}'")
endif()
file(REMOVE_RECURSE "${WORK}")
message(STATUS "${CASE} passed")
