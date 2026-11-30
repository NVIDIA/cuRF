# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Writes two cases of the sea-clutter SAR example with sea_example_case.py, which runs the
# example's own scripts/sar_case.py steps: case x-ss3-upwind-vv with a 32 m patch region
# (WORK/x-ss3-upwind-vv-32m) and at its documented size (WORK/x-ss3-upwind-vv). Each directory
# holds the example's pipeline.yaml and case.json and the same collection as sea-scenario.yaml.
# The scenarios' output.dir is the relative simulator-sea-output, which the expansion resolves
# against the working directory, the repository root (nothing writes there: the tests only
# expand the scenarios and drop the writers).
# Inputs: PYTHON, RUNNER (curf-run), ROOT (repository root), WORK (output directory).
set(example "${ROOT}/examples/simulation/scenarios/maritime/sea-clutter-sar")
file(REMOVE_RECURSE "${WORK}")
file(MAKE_DIRECTORY "${WORK}")
foreach(name IN ITEMS x-ss3-upwind-vv-32m x-ss3-upwind-vv)
  set(options)
  if(name STREQUAL "x-ss3-upwind-vv-32m")
    set(options --region-m 32 --image-margin-m 8)
  endif()
  execute_process(
    COMMAND "${PYTHON}" "${ROOT}/tests/scenario/sea_example_case.py"
      "${example}/config/x-ss3-upwind-vv.yaml" "${WORK}/${name}" --runner "${RUNNER}"
      --output-dir simulator-sea-output ${options}
    WORKING_DIRECTORY "${ROOT}" RESULT_VARIABLE code OUTPUT_VARIABLE out ERROR_VARIABLE err)
  if(NOT code EQUAL 0)
    message(FATAL_ERROR "${name}: exit ${code}\n${out}\n${err}")
  endif()
  message(STATUS "${name}: written to ${WORK}/${name}")
endforeach()
