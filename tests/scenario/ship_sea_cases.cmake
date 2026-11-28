# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Writes runs of the ship-sea SAR example with ship_sea_case.py, which runs the example's own
# scripts/ss5.py steps: the pose run p-ss3-30-up with a 20 s record and its epoch 10 s before the
# SAR epoch (WORK/p-ss3-30-up-20s) and at
# its documented 1800 s record (WORK/p-ss3-30-up), and the SAR run c-ss3-30-up-rest with a 128 m
# patch region (WORK/c-ss3-30-up-rest-128m, with its scenario). Each directory holds the
# example's pipeline.yaml and case.json. Only the expansion runs here: the feeder's OBJ file is
# named but not read.
# Inputs: PYTHON, RUNNER (curf-run), ROOT (repository root), WORK (output directory).
file(REMOVE_RECURSE "${WORK}")
file(MAKE_DIRECTORY "${WORK}")
set(cases
  "pose|p-ss3-30-up|p-ss3-30-up-20s|--record-s,20,--epoch-lead-s,10"
  "pose|p-ss3-30-up|p-ss3-30-up|--record-s,1800"
  "sar|c-ss3-30-up-rest|c-ss3-30-up-rest-128m|--runner,${RUNNER},--region-m,128")
foreach(case IN LISTS cases)
  string(REPLACE "|" ";" fields "${case}")
  list(GET fields 0 kind)
  list(GET fields 1 run)
  list(GET fields 2 name)
  list(GET fields 3 options)
  string(REPLACE "," ";" options "${options}")
  execute_process(
    COMMAND "${PYTHON}" "${ROOT}/tests/scenario/ship_sea_case.py" ${kind} ${run} "${WORK}/${name}"
      ${options}
    WORKING_DIRECTORY "${ROOT}" RESULT_VARIABLE code OUTPUT_VARIABLE out ERROR_VARIABLE err)
  if(NOT code EQUAL 0)
    message(FATAL_ERROR "${name}: exit ${code}\n${out}\n${err}")
  endif()
  message(STATUS "${name}: written to ${WORK}/${name}")
endforeach()
