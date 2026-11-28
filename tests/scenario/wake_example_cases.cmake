# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Writes the wake SAR example's case fdr7-u7-xvv30 with wake_example_case.py, which runs the
# example's own scripts/w5.py steps: with a 96 m patch region (WORK/fdr7-u7-xvv30-96m) and at its
# documented size (WORK/fdr7-u7-xvv30). Each directory holds the example's pipeline.yaml and
# case.json and the same collection as wake-scenario.yaml. Only the expansion runs here: the
# feeder's OBJ file is named but not read.
# Inputs: PYTHON, RUNNER (curf-run), ROOT (repository root), WORK (output directory).
file(REMOVE_RECURSE "${WORK}")
file(MAKE_DIRECTORY "${WORK}")
foreach(name IN ITEMS fdr7-u7-xvv30-96m fdr7-u7-xvv30)
  set(options)
  if(name STREQUAL "fdr7-u7-xvv30-96m")
    set(options --region-m 96)
  endif()
  execute_process(
    COMMAND "${PYTHON}" "${ROOT}/tests/scenario/wake_example_case.py" fdr7-u7-xvv30
      "${WORK}/${name}" --runner "${RUNNER}" ${options}
    WORKING_DIRECTORY "${ROOT}" RESULT_VARIABLE code OUTPUT_VARIABLE out ERROR_VARIABLE err)
  if(NOT code EQUAL 0)
    message(FATAL_ERROR "${name}: exit ${code}\n${out}\n${err}")
  endif()
  message(STATUS "${name}: written to ${WORK}/${name}")
endforeach()
