#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Run the ship-sea study inside the development container (CUDA mask on the docker exec):
#
#   examples/simulation/scenarios/maritime/ship-sea-sar/study/run_study.sh RUN_NAME
#   examples/simulation/scenarios/maritime/ship-sea-sar/study/run_study.sh --smoke
#
# RUN_NAME writes <script>.md, <script>.json and <script>.log for every script to
# examples/simulation/scenarios/maritime/ship-sea-sar/data/output/RUN_NAME/ and refuses a directory that is not
# empty. Order: the numpy scripts (permittivity, roughness, hull closure), the probe build, the
# spacing study (GPU), the budgets at the chosen spacing with the hull-held-still dropout
# control (GPU), the slope-aware extent against a large reference patch (extent_residual.py,
# GPU), the extent table with the chosen spacing, the measured bytes per sea triangle and the
# slope-aware rule, then the budgets under the adopted configuration (adopted.py, GPU). The probe's scratch files are deleted as they are read; at the end
# the probe binary and library copy are deleted and provenance.txt is kept, with the commit,
# the study's git status and a sha256 manifest of the study directory.
set -Eeuo pipefail
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1

root="$(cd "$(dirname "$0")/../../../../../.." && pwd)"
study_dir="${root}/examples/simulation/scenarios/maritime/ship-sea-sar/study"
cd "${study_dir}"

if [[ "${1:-}" == "--smoke" ]]; then
  failures=0
  for script in permittivity roughness extent hull_closure; do
    python "${script}.py" --smoke || failures=$((failures + 1))
  done
  echo "smoke: ${failures} script(s) with failures"
  exit $((failures > 0))
fi

run_name="${1:?usage: run_study.sh RUN_NAME | --smoke}"
output_dir="${root}/examples/simulation/scenarios/maritime/ship-sea-sar/data/output/${run_name}"
# Steps send their output to logs, so name the step that failed and where its log is (on the
# script's stderr: a function's own redirection would put the message in the log).
exec {stderr_fd}>&2
trap 'rc=$?; ((BASH_SUBSHELL)) || echo "$0: line ${LINENO}${FUNCNAME:+ (in ${FUNCNAME[0]}, called from line ${BASH_LINENO[0]})}" \
  "failed (exit ${rc}): ${BASH_COMMAND}; see the logs in ${output_dir}" >&${stderr_fd}' ERR
if [[ -d "${output_dir}" && -n "$(ls -A "${output_dir}")" ]]; then
  echo "run directory ${output_dir} is not empty; choose a new RUN_NAME" >&2
  exit 1
fi
mkdir -p "${output_dir}"
{ git -C "${root}" rev-parse HEAD 2>/dev/null || echo unknown; } > "${output_dir}/commit.txt"
{ git -C "${root}" log -1 --format='%H %cs (last commit touching the study)' -- "${study_dir}" 2>/dev/null || echo "(not a git checkout)"; } >> "${output_dir}/commit.txt"
{ git -C "${root}" status --short -- "${study_dir}" 2>/dev/null || echo "(not a git checkout)"; } > "${output_dir}/study_status.txt"
(cd "${study_dir}" && find . -type f -not -path '*/__pycache__/*' -print0 | sort -z | xargs -0 sha256sum) \
  > "${output_dir}/study_manifest.sha256"
sha256sum "${output_dir}/study_manifest.sha256" | cut -d' ' -f1 > "${output_dir}/study_hash.txt"

for script in permittivity roughness hull_closure; do
  echo "${script}"
  python "${script}.py" --output-dir "${output_dir}" > "${output_dir}/${script}.log" 2>&1
done

if ! probe/build_probe.sh "${output_dir}/probe" > "${output_dir}/probe_build.log" 2>&1; then
  tail -n 20 "${output_dir}/probe_build.log" >&2
  echo "probe build failed (log above); it needs build/ship-sea and build/ship-sea-sdk, see README" >&2
  exit 1
fi
probe="${output_dir}/probe/ss0_probe"

echo spacing
python spacing.py --output-dir "${output_dir}" --probe "${probe}" > "${output_dir}/spacing.log" 2>&1
spacing_m="$(python -c 'import json, sys; print(json.load(open(sys.argv[1]))["study"]["spacing_m_default"])' \
  "${output_dir}/spacing.json")"

echo "budgets at ${spacing_m} m"
python budgets.py --output-dir "${output_dir}" --probe "${probe}" --spacing-m "${spacing_m}" --dropout-control \
  > "${output_dir}/budgets.log" 2>&1

echo extent_residual
python extent_residual.py --output-dir "${output_dir}" --probe "${probe}" --seeds 1 2 \
  > "${output_dir}/extent_residual.log" 2>&1

echo extent
python extent.py --output-dir "${output_dir}" --spacing-m "${spacing_m}" --budgets "${output_dir}/budgets.json" \
  --slope "${output_dir}/extent_residual.json" > "${output_dir}/extent.log" 2>&1
echo adopted
python adopted.py --output-dir "${output_dir}" --probe "${probe}" --extent "${output_dir}/extent_residual.json" \
  > "${output_dir}/adopted.log" 2>&1

rmdir "${output_dir}/work" 2>/dev/null || true
cp "${output_dir}/probe/provenance.txt" "${output_dir}/probe_provenance.txt"
rm -r "${output_dir}/probe"
echo "done: ${output_dir}"
