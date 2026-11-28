# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# The scenario front end accepts the terrain clutter mechanism in SAR scenarios, keeps refusing
# curf.land_clutter.clutter there, and a run with scalar antennas is refused because the terrain
# carriers are diagonal. Uses the installed curf-run and plug-ins.
# Inputs: SDK (install prefix), ROOT (repository root), WORK (scratch directory).

foreach(variable IN ITEMS SDK ROOT WORK)
  if(NOT DEFINED ${variable})
    message(FATAL_ERROR "check_sar_scenario.cmake: -D${variable}= is required")
  endif()
endforeach()

set(runner "${SDK}/bin/curf-run")
file(GLOB plugin_files "${SDK}/lib/curf/plugins/*.so")
set(plugins)
set(terrain_plugin "")
foreach(plugin IN LISTS plugin_files)
  list(APPEND plugins --plugin "${plugin}")
  if(plugin MATCHES "terrain")
    set(terrain_plugin "${plugin}")
  endif()
endforeach()
if(terrain_plugin STREQUAL "")
  message(FATAL_ERROR "the terrain plug-in is not installed under ${SDK}/lib/curf/plugins")
endif()
file(REMOVE_RECURSE "${WORK}")
file(MAKE_DIRECTORY "${WORK}")

set(sar_td "examples/synthetic-aperture-radar/spotlight-sar/config/sar-td-scenario.yaml")
set(sar_fd "examples/synthetic-aperture-radar/spotlight-sar/config/sar-fd-scenario.yaml")
# A small flat farmland scene around the scenario's point target (0, 1000, 0) and a clutter
# region covering it; the scenario binds timeline, waveform and platform, so the automatic patch
# spacing and visibility interval apply.
set(terrain_set
  "terrain={surface: {seed: 1, origin_m: [-32.0, 968.0], extent_m: [64.0, 64.0], spacing_m: 0.5, preset: flat_farmland}, clutter: {seed: 3, region: {origin_m: [-32.0, 968.0], extent_m: [64.0, 64.0]}}}")
set(antenna_set "radar.antenna={type: polarized, family: isotropic, power_gain: 1, polarization: {kind: H}}")
set(land_set "clutter={regions: [{origin_m: [-20.0, 980.0], extent_m: [40.0, 40.0], terrain: farmland}]}")

function(run_scenario name)
  execute_process(COMMAND ${ARGN} WORKING_DIRECTORY "${ROOT}"
    RESULT_VARIABLE code OUTPUT_VARIABLE out ERROR_VARIABLE err)
  message(STATUS "${name}: exit ${code}\n${out}\n${err}")
  set(last_code "${code}" PARENT_SCOPE)
  set(last_text "${out}\n${err}" PARENT_SCOPE)
endfunction()

set(failures "")

# 1. SAR (TD and FD) with terrain and polarized antennas: valid, and the expansion names both models.
foreach(case IN ITEMS td fd)
  set(scenario "${sar_${case}}")
  run_scenario("sar-${case} terrain validate" "${runner}" "${scenario}" --validate
    --set "${terrain_set}" --set "${antenna_set}" ${plugins})
  if(NOT last_code EQUAL 0 OR NOT last_text MATCHES "\"valid\":true")
    list(APPEND failures "sar-${case} with terrain: not valid (exit ${last_code})")
  endif()
  set(expanded "${WORK}/sar-${case}-terrain.yaml")
  run_scenario("sar-${case} terrain expand" "${runner}" "${scenario}" --expand "${expanded}"
    --set "${terrain_set}" --set "${antenna_set}")
  if(NOT last_code EQUAL 0)
    list(APPEND failures "sar-${case} with terrain: expand exited ${last_code}")
  elseif(EXISTS "${expanded}")
    file(READ "${expanded}" pipeline)
    foreach(model IN ITEMS curf.terrain.surface curf.terrain.clutter)
      string(FIND "${pipeline}" "${model}" position)
      if(position EQUAL -1)
        list(APPEND failures "sar-${case} expansion lacks ${model}")
      endif()
    endforeach()
    run_scenario("sar-${case} terrain validate expansion" "${runner}" "${expanded}" --validate ${plugins})
    if(NOT last_code EQUAL 0)
      list(APPEND failures "sar-${case} expansion: not valid (exit ${last_code})")
    endif()
  endif()
endforeach()

# 2. Scalar (isotropic) antennas with the diagonal terrain carriers: refused, naming polarization.
run_scenario("sar-td terrain scalar antennas" "${runner}" "${sar_td}" --validate
  --set "${terrain_set}" ${plugins})
if(last_code EQUAL 0 OR NOT last_text MATCHES "[Pp]olariz")
  list(APPEND failures "sar-td with terrain and scalar antennas: expected a refusal naming polarization (exit ${last_code})")
endif()

# 3. curf.land_clutter.clutter stays refused in SAR scenarios.
run_scenario("sar-td land clutter" "${runner}" "${sar_td}" --validate
  --set "${land_set}" ${plugins})
if(NOT last_code EQUAL 2 OR NOT last_text MATCHES "\\$\\.clutter: clutter applies to modes pd and fmcw")
  list(APPEND failures "sar-td with land clutter: expected exit 2 at $.clutter (exit ${last_code})")
endif()

if(failures)
  string(REPLACE ";" "\n  " text "${failures}")
  message(FATAL_ERROR "terrain SAR scenario checks failed:\n  ${text}")
endif()
message(STATUS "terrain SAR scenario checks passed")
