#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Run the wake SAR review and build its page.
#
#   examples/simulation/scenarios/maritime/wake-sar/run_review.sh RUN_NAME [CASE... | @BATCH...]
#
# BATCH is 1-core, 2-specials, 3-variations or 4-closeup (or 1..4, or core, ...), in that
# order. Without arguments the four batches run in order. Every case goes to
# examples/simulation/scenarios/maritime/wake-sar/data/output/RUN_NAME/CASE/ (case.json, scenario.yaml, pipeline.yaml,
# build.log, stdout.log, stderr.log, image/); status.txt gets one "CASE EXIT SECONDS [NOTE]" line
# per attempt and run.txt the run's identity. A case that meets its expected outcome is skipped
# on a retry. Validation stores its results separately from full runs.
#
# Run it inside the development container, from anywhere in the checkout, with the review GPU's
# CUDA mask: CUDA_DEVICE_ORDER=PCI_BUS_ID and CUDA_VISIBLE_DEVICES equal to CURF_REVIEW_GPU.
# Environment:
#   CURF_REVIEW_GPU  the review GPU's index as the mask names it (required, no default)
#   CURF_SDK      installed SDK (required): bin/curf-run and lib/curf/plugins/*.so
#   CASE_TIMEOUT_S   per-case limit of curf-run (default 900; exit 124 when reached)
#   STOP_AFTER_S     stop the batch after a case that took longer (default 660)
#   REVIEW=0         skip make_review.py
#   REVIEW_KEEP_RAW=1  keep the raw per-pulse records and phase histories
#   VALIDATE_ONLY=1  build each case and run curf-run --validate, no run
# Raw per-pulse and per-carrier records and phase histories are deleted after each run; the final
# image (data, axes, metadata) stays. A run whose block does not fit the device budget is rebuilt
# with half the TX rows per block (the pulses stay; CASE.rows-N keeps the refused attempt).
set -Eeuo pipefail

cd "$(cd "$(dirname "$0")/../../../../.." && pwd)"
run_name="${1:?usage: run_review.sh RUN_NAME [CASE... | @BATCH...]}"
shift
example_dir="examples/simulation/scenarios/maritime/wake-sar"
scripts="${example_dir}/scripts"
output_dir="${example_dir}/data/output/${run_name}"
# Steps send their output to logs, so name the step that failed and where its log is (on the
# script's stderr: a function's own redirection would put the message in the log).
exec {stderr_fd}>&2
trap 'rc=$?; ((BASH_SUBSHELL)) || echo "$0: line ${LINENO}${FUNCNAME:+ (in ${FUNCNAME[0]}, called from line ${BASH_LINENO[0]})}" \
  "failed (exit ${rc}): ${BASH_COMMAND}; see the logs in ${output_dir}" >&${stderr_fd}' ERR
py=(python3 -I)

gpu="${CURF_REVIEW_GPU:?set CURF_REVIEW_GPU to the review GPU (the CUDA_VISIBLE_DEVICES value)}"
if [[ "${CUDA_VISIBLE_DEVICES:-}" != "${gpu}" || "${CUDA_DEVICE_ORDER:-}" != PCI_BUS_ID ]]; then
  echo "run_review.sh needs CUDA_DEVICE_ORDER=PCI_BUS_ID and CUDA_VISIBLE_DEVICES=${gpu}" \
       "(have '${CUDA_DEVICE_ORDER:-}', '${CUDA_VISIBLE_DEVICES:-}')" >&2
  exit 1
fi
sdk="$(realpath "${CURF_SDK:?set CURF_SDK to the installed SDK}")"
runner="${sdk}/bin/curf-run"
[[ -x "${runner}" ]] || { echo "no curf-run in ${sdk}/bin" >&2; exit 1; }
case_timeout="${CASE_TIMEOUT_S:-900}"
stop_after="${STOP_AFTER_S:-660}"

"${py[@]}" "${scripts}/make_configs.py" --check

(($# > 0)) || set -- @1-core @2-specials @3-variations @4-closeup
names=()
for item in "$@"; do
  if [[ "${item}" == @* ]]; then
    names+=($("${py[@]}" -c "import sys; sys.path.insert(0, '${scripts}'); import w5; print(' '.join(w5.batch_names('${item#@}')))"))
  else
    [[ -f "${example_dir}/config/cases/${item}.yaml" ]] || { echo "unknown case ${item}" >&2; exit 1; }
    names+=("${item}")
  fi
done
refusals=" $("${py[@]}" -c "
import sys; sys.path.insert(0, '${scripts}'); import w5
print(' '.join(c['name'] for c in w5.case_list() if (c.get('expect') or {}).get('refused')))") "

validate_only="${VALIDATE_ONLY:-0}"
case_root="${output_dir}"
status_file="${output_dir}/status.txt"
if [[ "${validate_only}" == 1 ]]; then
  case_root="${output_dir}/validation"
  status_file="${output_dir}/validation-status.txt"
fi
mkdir -p "${case_root}"
touch "${status_file}"
plugins=()
for plugin in "${sdk}"/lib/curf/plugins/*.so; do plugins+=(--plugin "${plugin}"); done
{
  echo "start: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "commit: $(git rev-parse HEAD 2>/dev/null || echo unknown)"
  echo "sdk: $(realpath --relative-to=. "${sdk}")"
  echo "cases: ${names[*]}"
  echo "validate_only: ${validate_only}"
  echo "example status:"
  { git status --short -- "${example_dir}" ':!*/data/output' 2>/dev/null || echo "(not a git checkout)"; } | sed 's/^/  /'
} >> "${output_dir}/run.txt"

case_passed() {
  local name="$1" code="$2"
  if [[ "${refusals}" != *" ${name} "* ]]; then
    [[ "${code}" == 0 ]]
    return
  fi
  "${py[@]}" -c '
import sys
from pathlib import Path

scripts, name, code, stderr = sys.argv[1:]
sys.path.insert(0, scripts)
import w5

expect = w5.cases_by_name()[name]["expect"]
sys.exit(not w5.case_passed(expect, int(code), Path(stderr)))
' "${scripts}" "${name}" "${code}" "${case_root}/${name}/stderr.log"
}

done_already() {
  local last
  last="$(awk -v n="$1" '$1 == n {code = $2} END {print code}' "${status_file}")"
  [[ -n "${last}" ]] && case_passed "$1" "${last}"
}

# Keep the final image (data, axes, metadata); drop per-pulse and per-carrier records, the phase
# history and the earlier blocks' products.
trim_image() {
  local raw="$1/image/raw"
  [[ "${REVIEW_KEEP_RAW:-0}" == 1 || ! -d "${raw}" ]] && return 0
  local last
  last="$(ls "${raw}" | sed -n 's/^block-\([0-9]*\)-product-data.c64le$/\1/p' | sort -n | tail -1)"
  if [[ -n "${last}" ]]; then
    find "${raw}" -type f ! -name "block-${last}-product-*" -delete
  else
    find "${raw}" -type f \( -name "block-*-pulse-*" -o -name "block-*-carrier-*" -o -name "block-*-signal-*" \) -delete
  fi
}

# Build and run one case. Return 1 for an unexpected outcome or 2 when the batch must stop.
run_one() {
  local name="$1"
  local directory="${case_root}/${name}"
  if done_already "${name}"; then
    echo "$(date +%H:%M:%S) ${name}: done, skipped"
    return 0
  fi
  local rows="" code seconds
  while true; do
    rm -rf "${directory}"
    mkdir -p "${directory}"
    local build=("${py[@]}" "${scripts}/build_run.py" "${name}" "${directory}" --runner "${runner}")
    [[ -n "${rows}" ]] && build+=(--rows "${rows}")
    if ! "${build[@]}" > "${directory}/build.log" 2>&1; then
      echo "${name} 255 0 build-failed" >> "${status_file}"
      echo "$(date +%H:%M:%S) ${name}: build failed (${directory}/build.log); stopping" >&2
      return 2
    fi
    code=0
    local start
    start="$(date +%s)"
    if [[ "${validate_only}" == 1 ]]; then
      "${runner}" "${directory}/pipeline.yaml" --validate "${plugins[@]}" \
        > "${directory}/stdout.log" 2> "${directory}/stderr.log" || code=$?
    else
      timeout --kill-after=30 "${case_timeout}" \
        "${runner}" "${directory}/pipeline.yaml" "${plugins[@]}" \
        > "${directory}/stdout.log" 2> "${directory}/stderr.log" || code=$?
    fi
    seconds=$(( $(date +%s) - start ))
    if [[ "${validate_only}" != 1 && ${code} != 0 && "${rows:-16}" -gt 4 ]] \
        && grep -q "minimum working set does not fit" "${directory}/stderr.log"; then
      rows=$(( ${rows:-16} / 2 ))
      echo "${name} ${code} ${seconds} memory_plan" >> "${status_file}"
      echo "$(date +%H:%M:%S) ${name}: the block does not fit the device budget; ${rows} rows per block"
      rm -rf "${directory}.rows-$((rows * 2))"
      mv "${directory}" "${directory}.rows-$((rows * 2))"
      trim_image "${directory}.rows-$((rows * 2))"
      continue
    fi
    break
  done
  local note="" result=0
  if case_passed "${name}" "${code}"; then
    [[ ${code} == 0 ]] || note="expected-refusal"
  else
    result=1
    [[ ${code} != 124 && ${code} != 137 ]] || note="timeout"
    echo "${name}: unexpected outcome (exit ${code}), see ${directory}/stderr.log" >&2
  fi
  echo "${name} ${code} ${seconds} ${note}" >> "${status_file}"
  echo "$(date +%H:%M:%S) ${name}: exit ${code} in ${seconds} s ${note}; $(df -h --output=avail "${output_dir}" | tail -1 | tr -d ' ') free"
  if [[ "${validate_only}" != 1 ]]; then
    trim_image "${directory}"
    if (( seconds > stop_after )); then
      echo "$(date +%H:%M:%S) ${name} took ${seconds} s (> ${stop_after} s): stopping the batch" >&2
      return 2
    fi
  fi
  return "${result}"
}

stopped=0 failed=0
for name in "${names[@]}"; do
  result=0
  run_one "${name}" || result=$?
  if (( result == 2 )); then
    stopped=1
    break
  fi
  if (( result != 0 )); then failed=1; fi
done
echo "end: $(date -u +%Y-%m-%dT%H:%M:%SZ) stopped=${stopped} failed=${failed}" >> "${output_dir}/run.txt"

if [[ "${REVIEW:-1}" != 0 && "${validate_only}" != 1 ]]; then
  "${py[@]}" "${scripts}/make_review.py" "${output_dir}" > "${output_dir}/review.log" 2>&1 \
    || echo "make_review.py failed: ${output_dir}/review.log" >&2
  echo "review: ${output_dir}/review/index.html"
fi
exit "$(( stopped || failed ))"
