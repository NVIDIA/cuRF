#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Run the sea-clutter SAR review cases and build the review page.
#
#   examples/simulation/scenarios/maritime/sea-clutter-sar/run_review.sh RUN_NAME [CASE...]
#
# Run inside the development container, from anywhere in the checkout, on the GPU the CUDA
# mask selects.
#
# CASE names files config/CASE.yaml; without any, every case in config/ runs. Each distinct
# (band, incidence) also gets a point-target calibration run (cal-<band>-<incidence>), which the
# review needs to turn image intensity into sigma0. Everything goes to
# examples/simulation/scenarios/maritime/sea-clutter-sar/data/output/RUN_NAME/, and the script refuses an existing,
# non-empty run directory. CURF_SDK names the installed SDK (required).
# The writer's per-pulse and carrier records are deleted once a case's image is written; the
# image, its axes and metadata stay (REVIEW_KEEP_RAW=1 keeps everything).
set -Eeuo pipefail

cd "$(cd "$(dirname "$0")/../../../../.." && pwd)"
run_name="${1:?usage: run_review.sh RUN_NAME [CASE...]}"
shift
example_dir="examples/simulation/scenarios/maritime/sea-clutter-sar"
output_dir="${example_dir}/data/output/${run_name}"
# Steps send their output to logs, so name the step that failed and where its log is (on the
# script's stderr: a function's own redirection would put the message in the log).
exec {stderr_fd}>&2
trap 'rc=$?; ((BASH_SUBSHELL)) || echo "$0: line ${LINENO}${FUNCNAME:+ (in ${FUNCNAME[0]}, called from line ${BASH_LINENO[0]})}" \
  "failed (exit ${rc}): ${BASH_COMMAND}; see the logs in ${output_dir}" >&${stderr_fd}' ERR
sdk="$(realpath "${CURF_SDK:?set CURF_SDK to the installed SDK}")"
runner="${sdk}/bin/curf-run"

if [[ -e "${output_dir}" && -n "$(ls -A "${output_dir}")" ]]; then
  echo "run directory ${output_dir} is not empty; choose a new RUN_NAME" >&2
  exit 1
fi
mkdir -p "${output_dir}"

if (($# > 0)); then
  cases=("$@")
else
  cases=()
  for file in "${example_dir}"/config/*.yaml; do
    name="$(basename "${file}" .yaml)"
    [[ "${name}" == common ]] || cases+=("${name}")
  done
fi

plugins=()
for plugin in "${sdk}"/lib/curf/plugins/*.so; do plugins+=(--plugin "${plugin}"); done

{
  echo "run: ${run_name}"
  echo "date: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "commit: $(git rev-parse HEAD 2>/dev/null || echo unknown)"
  echo "sdk: ${sdk}"
  echo "cases: ${cases[*]}"
  echo "status:"
  { git status --short -- "${example_dir}" 2>/dev/null || echo "(not a git checkout)"; } | sed 's/^/  /'
} > "${output_dir}/run.txt"

# Run one prepared case directory; append "name exit seconds" to status.txt.
failed=0
run_case() {
  local name="$1"
  local directory="${output_dir}/${name}"
  local start=${SECONDS}
  local code=0
  "${runner}" "${directory}/pipeline.yaml" "${plugins[@]}" \
    > "${directory}/stdout.log" 2> "${directory}/stderr.log" || code=$?
  if (( code != 0 )); then failed=1; fi
  echo "${name} ${code} $((SECONDS - start))" >> "${output_dir}/status.txt"
  echo "$(date +%H:%M:%S) ${name}: exit ${code} in $((SECONDS - start)) s"
  if [[ "${REVIEW_KEEP_RAW:-0}" != 1 ]]; then
    find "${directory}/image" \( -name "block-*-pulse-*" -o -name "block-*-carrier-*" \) -delete
  fi
}

# Calibration first: one per distinct (band, incidence) of the selected cases.
declare -A calibrations=()
for name in "${cases[@]}"; do
  file="${example_dir}/config/${name}.yaml"
  key="$(python3 - "${file}" <<'EOF'
import sys, yaml
case = yaml.safe_load(open(sys.argv[1]))
print(f"cal-{case['band']}-{int(round(float(case['incidence_deg'])))}")
EOF
)"
  [[ -n "${calibrations[${key}]:-}" ]] || calibrations["${key}"]="${file}"
done
for key in $(printf '%s\n' "${!calibrations[@]}" | sort); do
  python3 "${example_dir}/scripts/sar_case.py" "${calibrations[${key}]}" "${output_dir}/${key}" \
    --runner "${runner}" --calibration > "${output_dir}/${key}.prepare.log" 2>&1
  run_case "${key}"
done

for name in "${cases[@]}"; do
  python3 "${example_dir}/scripts/sar_case.py" "${example_dir}/config/${name}.yaml" "${output_dir}/${name}" \
    --runner "${runner}" > "${output_dir}/${name}.prepare.log" 2>&1
  run_case "${name}"
done

python3 "${example_dir}/scripts/make_review.py" "${output_dir}" > "${output_dir}/review.log" 2>&1
python3 "${example_dir}/scripts/inline_page.py" "${output_dir}/review/index.html" >> "${output_dir}/review.log" 2>&1
echo "review written to ${output_dir}/review/index.html (self-contained copy: index-standalone.html)"

exit "$failed"
