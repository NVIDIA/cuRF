# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Composes the FMCW RDM example with the installed curf-run (--validate).
# With the range FFT's timeline and waveform unbound no stage publishes the
# range axis; with the Doppler FFT's unbound the map keeps only the range
# axis. Either way the detection writer is refused at its $.path, exit 2.
# Inputs: SDK (install prefix), ROOT (repository root).
set(runner "${SDK}/bin/curf-run")
file(GLOB plugin_files "${SDK}/lib/curf/plugins/*.so")
set(plugins)
foreach(plugin IN LISTS plugin_files)
  list(APPEND plugins --plugin "${plugin}")
endforeach()
set(config "examples/simulation/scenarios/fmcw/point-target/pipeline-rdm.yaml")

# Run --validate with optional --set overrides; return exit code and stderr.
function(validate code_variable stderr_variable)
  set(overrides)
  foreach(override IN LISTS ARGN)
    list(APPEND overrides --set "${override}")
  endforeach()
  execute_process(
    COMMAND "${runner}" "${config}" --validate ${plugins} ${overrides}
    WORKING_DIRECTORY "${ROOT}" RESULT_VARIABLE code OUTPUT_VARIABLE out ERROR_VARIABLE err)
  set(${code_variable} "${code}" PARENT_SCOPE)
  set(${stderr_variable} "${err}" PARENT_SCOPE)
endfunction()

validate(code err)
if(NOT code EQUAL 0)
  message(FATAL_ERROR "bound example: exit ${code}, expected 0\n${err}")
endif()

validate(code err "stages.range.models={}")
if(NOT code EQUAL 2 OR NOT err MATCHES "\\$\\.stages\\.detections\\.capacity: detection writer input has no range axis")
  message(FATAL_ERROR "no axes: exit ${code}, expected 2 and the writer's range-axis error\n${err}")
endif()

validate(code err "stages.doppler.models={}")
if(NOT code EQUAL 2 OR NOT err MATCHES "\\$\\.stages\\.detections\\.capacity: detection writer input has no Doppler axis")
  message(FATAL_ERROR "range only: exit ${code}, expected 2 and the writer's Doppler-axis error\n${err}")
endif()
message(STATUS "map axes composition checks passed")
