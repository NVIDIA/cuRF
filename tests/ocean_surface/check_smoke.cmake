# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Runs curf-run on the smoke pipeline with one plug-in and requires a zero exit plus fixed text.
# ACTION=validate: RUNNER --plugin PLUGIN CONFIG --validate must print {"valid":true}.
# ACTION=run: RUNNER --plugin PLUGIN CONFIG must log the probe stage's line for each block, each
# counting all 4096 (64 x 64) values finite, and a line naming wind_speed_mps on stderr.

foreach(variable IN ITEMS ACTION RUNNER PLUGIN CONFIG)
  if(NOT DEFINED ${variable})
    message(FATAL_ERROR "check_smoke.cmake: -D${variable}= is required")
  endif()
endforeach()

if(ACTION STREQUAL "validate")
  set(runner_arguments --validate)
  set(required_stdout "{\"valid\":true}")
  set(required_stderr "")
  set(probe_blocks "")
elseif(ACTION STREQUAL "run")
  set(runner_arguments "")
  set(required_stdout "")
  set(required_stderr "wind_speed_mps")
  set(probe_blocks 0 1)
else()
  message(FATAL_ERROR "check_smoke.cmake: ACTION must be validate or run, not '${ACTION}'")
endif()

execute_process(
  COMMAND "${RUNNER}" --plugin "${PLUGIN}" "${CONFIG}" ${runner_arguments}
  OUTPUT_VARIABLE runner_output
  ERROR_VARIABLE runner_error
  RESULT_VARIABLE runner_result)
message(STATUS "curf-run ${ACTION} stdout: ${runner_output}")
message(STATUS "curf-run ${ACTION} stderr: ${runner_error}")
if(NOT runner_result EQUAL 0)
  message(FATAL_ERROR "curf-run ${ACTION} exited with ${runner_result}")
endif()

set(missing "")
foreach(required IN LISTS required_stdout)
  string(FIND "${runner_output}" "${required}" position)
  if(position EQUAL -1)
    list(APPEND missing "stdout: ${required}")
  endif()
endforeach()
foreach(required IN LISTS required_stderr)
  string(FIND "${runner_error}" "${required}" position)
  if(position EQUAL -1)
    list(APPEND missing "stderr: ${required}")
  endif()
endforeach()
# Each probe line must report every one of the 64 x 64 elevations finite.
foreach(block IN LISTS probe_blocks)
  string(REGEX MATCH "ocean_surface_probe: block ${block} [^\n]*" probe_line "${runner_error}")
  if(probe_line STREQUAL "")
    list(APPEND missing "stderr: ocean_surface_probe: block ${block}")
  elseif(NOT probe_line MATCHES " finite 4096( |$)")
    list(APPEND missing "stderr: finite 4096 in '${probe_line}'")
  endif()
endforeach()
if(missing)
  message(FATAL_ERROR "curf-run ${ACTION} output lacks: ${missing}")
endif()
