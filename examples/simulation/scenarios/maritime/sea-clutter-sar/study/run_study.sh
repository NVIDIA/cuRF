#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Run the sea-clutter design study (numpy only, no GPU work) inside the development container:
#
#   examples/simulation/scenarios/maritime/sea-clutter-sar/study/run_study.sh RUN_NAME [--config CONFIG.json]
#   examples/simulation/scenarios/maritime/sea-clutter-sar/study/run_study.sh --smoke
#
# RUN_NAME writes markdown tables and JSON for every script, plus a log per script, to
# examples/simulation/scenarios/maritime/sea-clutter-sar/data/output/RUN_NAME/ and refuses a directory that
# exists and is not empty. CONFIG.json overrides the Doppler study definitions.
# --smoke runs every script's internal-consistency checks and writes nothing.
set -Eeuo pipefail
export PYTHONDONTWRITEBYTECODE=1

cd "$(cd "$(dirname "$0")/../../../../../.." && pwd)"
study_dir="examples/simulation/scenarios/maritime/sea-clutter-sar/study"
scripts=(sea_spectrum kudryavtsev bands budget doppler)

if [[ "${1:-}" == "--smoke" ]]; then
  failures=0
  for script in "${scripts[@]}"; do
    python "${study_dir}/${script}.py" --smoke || failures=$((failures + 1))
  done
  echo "smoke: ${failures} script(s) with failures"
  exit $((failures > 0))
fi

run_name="${1:?usage: run_study.sh RUN_NAME [--config CONFIG.json] | --smoke}"
shift
config=()
if [[ "${1:-}" == "--config" ]]; then
  config=(--config "${2:?--config needs a file}")
fi
output_dir="examples/simulation/scenarios/maritime/sea-clutter-sar/data/output/${run_name}"
# Steps send their output to logs, so name the step that failed and where its log is (on the
# script's stderr: a function's own redirection would put the message in the log).
exec {stderr_fd}>&2
trap 'rc=$?; ((BASH_SUBSHELL)) || echo "$0: line ${LINENO}${FUNCNAME:+ (in ${FUNCNAME[0]}, called from line ${BASH_LINENO[0]})}" \
  "failed (exit ${rc}): ${BASH_COMMAND}; see the logs in ${output_dir}" >&${stderr_fd}' ERR

if [[ -e "${output_dir}" && ! -d "${output_dir}" ]]; then
  echo "${output_dir} exists and is not a directory" >&2
  exit 1
fi
if [[ -d "${output_dir}" && -n "$(ls -A "${output_dir}")" ]]; then
  echo "run directory ${output_dir} is not empty; choose a new RUN_NAME" >&2
  exit 1
fi
mkdir -p "${output_dir}"
{ git rev-parse HEAD 2>/dev/null || echo unknown; } > "${output_dir}/commit.txt"
{ git status --short -- "${study_dir}" 2>/dev/null || echo "(not a git checkout)"; } > "${output_dir}/study_status.txt"

for script in "${scripts[@]}"; do
  arguments=(--output-dir "${output_dir}")
  if [[ "${script}" == doppler ]]; then
    arguments+=("${config[@]}")
  fi
  echo "${study_dir}/${script}.py ${arguments[*]}"
  python "${study_dir}/${script}.py" "${arguments[@]}" > "${output_dir}/${script}.log" 2>&1
done
echo "done: ${output_dir}"
