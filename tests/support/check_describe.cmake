# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Runs curf-run introspection on one plug-in and requires a zero exit plus fixed text.
# ACTION=list: RUNNER --plugin PLUGIN --list must name MODEL as a model.
# ACTION=describe: RUNNER --plugin PLUGIN --describe MODEL must give the model's name and
# kind, the IEnvironmentModel 1.0 interface, and every comma-separated name in KEYS as a
# quoted key of the parameter schema.

foreach(variable IN ITEMS ACTION RUNNER PLUGIN MODEL)
  if(NOT DEFINED ${variable})
    message(FATAL_ERROR "check_describe.cmake: -D${variable}= is required")
  endif()
endforeach()

if(ACTION STREQUAL "list")
  set(runner_arguments --list)
  set(required_text "\"name\":\"${MODEL}\",\"kind\":\"model\"")
  set(required_keys "")
elseif(ACTION STREQUAL "describe")
  if(NOT DEFINED KEYS)
    message(FATAL_ERROR "check_describe.cmake: -DKEYS= is required for ACTION=describe")
  endif()
  set(runner_arguments --describe "${MODEL}")
  set(required_text
    "\"name\":\"${MODEL}\""
    "\"kind\":\"model\""
    "\"interface\":{\"id\":\"IEnvironmentModel\",\"major\":1,\"minor\":0,")
  string(REPLACE "," ";" required_keys "${KEYS}")
else()
  message(FATAL_ERROR "check_describe.cmake: ACTION must be list or describe, not '${ACTION}'")
endif()

execute_process(
  COMMAND "${RUNNER}" --plugin "${PLUGIN}" ${runner_arguments}
  OUTPUT_VARIABLE runner_output
  ERROR_VARIABLE runner_error
  RESULT_VARIABLE runner_result)
message(STATUS "curf-run ${runner_arguments}: ${runner_output}")
if(NOT runner_result EQUAL 0)
  message(FATAL_ERROR "curf-run ${runner_arguments} exited with ${runner_result}: ${runner_error}")
endif()

set(missing "")
foreach(required IN LISTS required_text)
  string(FIND "${runner_output}" "${required}" position)
  if(position EQUAL -1)
    list(APPEND missing "${required}")
  endif()
endforeach()
foreach(key IN LISTS required_keys)
  string(FIND "${runner_output}" "\"${key}\"" position)
  if(position EQUAL -1)
    list(APPEND missing "${key}")
  endif()
endforeach()
if(missing)
  message(FATAL_ERROR "the curf-run ${ACTION} output for ${MODEL} lacks: ${missing}")
endif()
