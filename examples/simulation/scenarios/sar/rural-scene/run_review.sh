#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Run the rural-scene SAR terrain review cases and build the review page.
#
#   examples/simulation/scenarios/sar/rural-scene/run_review.sh RUN_NAME [CASE...]
#
# Run inside the development container, from anywhere in the checkout, on the GPU the CUDA
# mask selects.
#
# CASE names config/CASE.yaml (or config/smoke/CASE.yaml); CASE-rerun runs CASE's config again
# under that name (check D1). Without any CASE, the review order runs:
# case 1, cases 2-9, case 10 and the rerun of case 1. Every (band, resolution, incidence, region)
# gets a point-target calibration run cal-... first. Everything goes to
# examples/simulation/scenarios/sar/rural-scene/data/output/RUN_NAME/. The script refuses a
# non-empty run directory unless REVIEW_APPEND=1 (to add cases to a run), and always refuses an
# existing case directory. CURF_SDK names the installed SDK
# (required). The writer's per-pulse and carrier records are deleted
# once a case's image is written (REVIEW_KEEP_RAW=1 keeps them); each surface keeps one layer
# export (scripts/layer_store.py). REVIEW_PAGE=0 skips the page.
set -Eeuo pipefail

cd "$(cd "$(dirname "$0")/../../../../.." && pwd)"
run_name="${1:?usage: run_review.sh RUN_NAME [CASE...]}"
shift
example_dir="examples/simulation/scenarios/sar/rural-scene"
output_dir="${example_dir}/data/output/${run_name}"
# Steps send their output to logs, so name the step that failed and where its log is (on the
# script's stderr: a function's own redirection would put the message in the log).
exec {stderr_fd}>&2
trap 'rc=$?; ((BASH_SUBSHELL)) || echo "$0: line ${LINENO}${FUNCNAME:+ (in ${FUNCNAME[0]}, called from line ${BASH_LINENO[0]})}" \
  "failed (exit ${rc}): ${BASH_COMMAND}; see the logs in ${output_dir}" >&${stderr_fd}' ERR
sdk="$(realpath "${CURF_SDK:?set CURF_SDK to the installed SDK}")"
runner="${sdk}/bin/curf-run"
scripts="${example_dir}/scripts"

if [[ -e "${output_dir}" && -n "$(ls -A "${output_dir}")" && "${REVIEW_APPEND:-0}" != 1 ]]; then
  echo "run directory ${output_dir} is not empty; choose a new RUN_NAME (or REVIEW_APPEND=1 to add cases)" >&2
  exit 1
fi
mkdir -p "${output_dir}"

if (($# > 0)); then
  cases=("$@")
else
  cases=(flat-x-vv-45 rolling-x-vv-45 hilly-x-vv-45 rolling-x-hh-45 rolling-x-vv-25 hilly-c-vv-45
         rolling-x-vv-45-no-shadow hilly-x-vv-45-no-canopy hilly-c-vv-45-no-trunk
         hilly-x-vv-25 flat-x-vv-45-rerun)
fi

# The config of a case name (NAME-rerun uses NAME's).
config_of() {
  local name="${1%-rerun}"
  for file in "${example_dir}/config/${name}.yaml" "${example_dir}/config/smoke/${name}.yaml"; do
    [[ -f "${file}" ]] && { echo "${file}"; return 0; }
  done
  echo "no config for case ${1}" >&2
  return 1
}

for name in "${cases[@]}"; do
  config_of "${name}" > /dev/null
  if [[ -e "${output_dir}/${name}" ]]; then
    echo "case directory ${output_dir}/${name} exists; use a new RUN_NAME" >&2
    exit 1
  fi
done

plugins=()
for plugin in "${sdk}"/lib/curf/plugins/*.so; do plugins+=(--plugin "${plugin}"); done

{
  echo "run: ${run_name}"
  echo "date: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "commit: $(git rev-parse HEAD 2>/dev/null || echo unknown)"
  echo "sdk: ${sdk}"
  echo "cases: ${cases[*]}"
  echo "status:"
  { git status --short -- "${example_dir}" src/simulator/plugins/terrain 2>/dev/null || echo "(not a git checkout)"; } | sed 's/^/  /'
} >> "${output_dir}/run.txt"

# Run one prepared case directory; append "name exit seconds run_seconds" to status.txt: the
# wall time of the case and the time of its curf-run.
failed=0
run_case() {
  local name="$1"
  local directory="${output_dir}/${name}"
  local start=${SECONDS}
  local code=0
  # --memory-plan writes the executor's plan (budgets, requirement, shortfall) to stderr.log.
  local started
  started="$(date +%s)"
  "${runner}" "${directory}/pipeline.yaml" --memory-plan "${plugins[@]}" \
    > "${directory}/stdout.log" 2> "${directory}/stderr.log" || code=$?
  local run_seconds=$(($(date +%s) - started))
  if (( code != 0 )); then failed=1; fi
  echo "${name} ${code} $((SECONDS - start)) ${run_seconds}" >> "${output_dir}/status.txt"
  echo "$(date +%H:%M:%S) ${name}: exit ${code} in $((SECONDS - start)) s (${run_seconds} s in curf-run)"
  if [[ "${REVIEW_KEEP_RAW:-0}" != 1 ]]; then
    find "${directory}/image" \( -name "block-*-pulse-*" -o -name "block-*-carrier-*" \) -delete
  fi
}

# The point-target calibration of a case's collection, unless the run has it.
calibrate() {
  local file="$1"
  shift
  local key
  key="$(python3 "${scripts}/sar_case.py" --key "${file}" "$@")"
  if [[ ! -e "${output_dir}/${key}" ]]; then
    python3 "${scripts}/sar_case.py" "${file}" "${output_dir}/${key}" --runner "${runner}" \
      --calibration "$@" > "${output_dir}/${key}.prepare.log" 2>&1
    run_case "${key}"
  fi
}

# Calibrations first.
for name in "${cases[@]}"; do
  calibrate "$(config_of "${name}")"
done

for name in "${cases[@]}"; do
  file="$(config_of "${name}")"
  python3 "${scripts}/sar_case.py" "${file}" "${output_dir}/${name}" --runner "${runner}" \
    >> "${output_dir}/${name}.prepare.log" 2>&1
  run_case "${name}"
  python3 "${scripts}/layer_store.py" "${output_dir}" "${name}" >> "${output_dir}/${name}.prepare.log" 2>&1 || true
done

if [[ "${REVIEW_PAGE:-1}" == 1 ]]; then
  python3 "${scripts}/make_review.py" "${output_dir}" > "${output_dir}/review.log" 2>&1
  python3 examples/simulation/scenarios/maritime/sea-clutter-sar/scripts/inline_page.py "${output_dir}/review/index.html" >> "${output_dir}/review.log" 2>&1
  echo "review written to ${output_dir}/review/index.html (self-contained copy: index-standalone.html)"
fi

exit "$failed"
