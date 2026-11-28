# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Runs the sea-clutter SAR example's 32 m case (tests/simulator/sea_x_ss3_32m.yaml, an FD SAR
# scenario with no authored work limits) through the installed curf-run, and checks that its raw
# directory holds four blocks of 16 x 281 complex64 samples with no carrier records
# (the scenario has no point targets) and a scene_contents that names the sea clutter behind the
# IQ and no carriers. Its matched FD reference
# needs about 1.3e8 setup paths, so the expander's default reference limit must allow it; below that
# need the refusal's last line gives the need, the limit and the key to raise.
# Inputs: SDK (install prefix), ROOT (repository root), WORK (scratch directory).
set(runner "${SDK}/bin/curf-run")
file(GLOB plugin_files "${SDK}/lib/curf/plugins/*.so")
set(plugins)
foreach(plugin IN LISTS plugin_files)
  list(APPEND plugins --plugin "${plugin}")
endforeach()
file(REMOVE_RECURSE "${WORK}")
file(MAKE_DIRECTORY "${WORK}")

execute_process(
  COMMAND "${runner}" tests/simulator/sea_x_ss3_32m.yaml
    --set "output={dir: ${WORK}/output}" ${plugins}
  WORKING_DIRECTORY "${ROOT}"
  RESULT_VARIABLE code OUTPUT_VARIABLE out ERROR_VARIABLE err)
if(NOT code EQUAL 0)
  message(FATAL_ERROR "sea_x_ss3_32m.yaml: exit ${code}, expected 0\n${err}")
endif()

file(GLOB signal_files "${WORK}/output/raw/block-*-signal-data.c64le")
list(LENGTH signal_files signal_count)
if(NOT signal_count EQUAL 4)
  message(FATAL_ERROR "sea_x_ss3_32m.yaml: expected 4 raw signal blocks, found ${signal_count}")
endif()
math(EXPR expected_bytes "16 * 281 * 8")
foreach(file IN LISTS signal_files)
  file(SIZE "${file}" size)
  if(NOT size EQUAL expected_bytes)
    message(FATAL_ERROR "${file} holds ${size} bytes, expected ${expected_bytes}")
  endif()
endforeach()
file(GLOB carrier_files "${WORK}/output/raw/block-*-carrier-*")
if(carrier_files)
  message(FATAL_ERROR "sea_x_ss3_32m.yaml: carrier records written without point targets: ${carrier_files}")
endif()
file(READ "${WORK}/output/raw/block-0-signal-metadata.json" signal_metadata)
set(contents [=["scene_contents":{"signal_mechanisms":["curf.sea_clutter.ocean"],"signal_mechanisms_complete":true,"carriers_recorded":false,"carrier_mechanisms":[],"carrier_mechanisms_complete":true}]=])
string(FIND "${signal_metadata}" "${contents}" found)
if(found EQUAL -1)
  message(FATAL_ERROR "sea_x_ss3_32m.yaml: block 0's signal metadata lacks ${contents}")
endif()
file(REMOVE_RECURSE "${WORK}")

# With a point target at the SRP the writer records the point carriers, and only those: the IQ
# holds the points and the sea, the carrier records the points.
execute_process(
  COMMAND "${runner}" tests/simulator/sea_x_ss3_32m.yaml
    --set "output={dir: ${WORK}/points}"
    --set "scene={targets: [{id: 1, position_m: [0.0, 2800.830152838839, 0.0]}]}" ${plugins}
  WORKING_DIRECTORY "${ROOT}"
  RESULT_VARIABLE code OUTPUT_VARIABLE out ERROR_VARIABLE err)
if(NOT code EQUAL 0)
  message(FATAL_ERROR "sea_x_ss3_32m.yaml with a point target: exit ${code}, expected 0\n${err}")
endif()
if(NOT EXISTS "${WORK}/points/raw/block-0-carrier-metadata.json")
  message(FATAL_ERROR "sea_x_ss3_32m.yaml with a point target: no carrier records")
endif()
file(READ "${WORK}/points/raw/block-0-carrier-metadata.json" carrier_metadata)
set(contents [=["scene_contents":{"signal_mechanisms":["curf.simulation.scattering.points","curf.sea_clutter.ocean"],"signal_mechanisms_complete":true,"carriers_recorded":true,"carrier_mechanisms":["curf.simulation.scattering.points"],"carrier_mechanisms_complete":true}]=])
string(FIND "${carrier_metadata}" "${contents}" found)
if(found EQUAL -1)
  message(FATAL_ERROR "sea_x_ss3_32m.yaml with a point target: block 0's carrier metadata lacks ${contents}")
endif()
file(REMOVE_RECURSE "${WORK}")

# Below its need the reference refuses, and the last line gives the user the numbers and the key:
# the need and the limit, and only the exceeded limit to raise (an authored key also replaces that
# executor default).
execute_process(
  COMMAND "${runner}" tests/simulator/sea_x_ss3_32m.yaml
    --set "output={dir: ${WORK}/refused}" --set "execution.work_limits={max_paths: 100000000}"
    ${plugins}
  WORKING_DIRECTORY "${ROOT}"
  RESULT_VARIABLE code OUTPUT_VARIABLE out ERROR_VARIABLE err)
if(code EQUAL 0)
  message(FATAL_ERROR "sea_x_ss3_32m.yaml with max_paths 1e8: exit 0, expected a refusal")
endif()
set(expected "^\\$\\.execution: SAR reference setup needs 1[0-9][0-9][0-9][0-9][0-9][0-9][0-9][0-9] paths \\(limit 100000000\\) and [0-9]+ bytes \\(limit [0-9]+\\); raise max_paths to at least the need: execution.work_limits in a scenario")
string(STRIP "${err}" stderr)
string(FIND "${stderr}" "\n" last_newline REVERSE)
math(EXPR last_line_begin "${last_newline} + 1")
string(SUBSTRING "${stderr}" ${last_line_begin} -1 last_line)
if(NOT last_line MATCHES "${expected}")
  message(FATAL_ERROR "sea_x_ss3_32m.yaml with max_paths 1e8: the last line does not give the need, the limit and the key\n${err}")
endif()
file(REMOVE_RECURSE "${WORK}")
message(STATUS "sea_x_ss3_32m.yaml runs; four complex64 IQ blocks, no carrier records, the sea named in scene_contents; with a point target only its carriers recorded; refused below its need with the numbers")
