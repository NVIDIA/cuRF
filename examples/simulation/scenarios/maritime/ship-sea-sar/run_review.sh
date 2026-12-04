#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Run the ship-sea SAR review and build the review page.
#
#   examples/simulation/scenarios/maritime/ship-sea-sar/run_review.sh RUN_NAME [RUN...]
#
# Run inside the development container, from anywhere in the checkout, with the CUDA mask of the
# review GPU.
#
# Without RUN names every run of the matrix runs, in this order: the calibrations, the pose runs,
# the wide-collection choice (scripts/size_collections.py) and its helper runs, the first
# 10-degree "both" run, then the rest. Everything goes to
# examples/simulation/scenarios/maritime/ship-sea-sar/data/output/RUN_NAME/. Environment:
#   CURF_SDK   installed SDK (required)
#   RESUME=1      continue a run directory: runs whose status line says exit 0 are skipped
#   REDUCE=0..3   the reduction level: runs dropped from the matrix (ss5.reduction)
#   REVIEW=0      skip make_review.py
#   BASE_RUN=NAME rerun only the named runs into the new RUN_NAME: every other run directory of
#                 data/output/NAME is linked (read-only use) with its status line, so the review
#                 covers the whole matrix. RUN may be @SET, a rerun set of ss5.RERUN_SETS, e.g.
#                   BASE_RUN=20261121-feeder-review run_review.sh 20261122-feeder-g10 @g10
# With a sea, scene_sbr's own max_paths_per_row and discovery defaults apply. A run
# without a sea (max_paths_per_row required) refused with work_limit is moved to
# NAME.paths-<N> and rerun with twice the slots, up to 2^24; the accepted value is kept in
# paths.json and starts the later no-sea runs. A run whose block does not fit the device budget
# is rerun with half the rows per block (the pulses stay; NAME.rows-<N> keeps the refused
# attempt). Raw per-pulse and per-carrier records are deleted once a run is done; the final
# image, its axes and metadata and the phase history stay (REVIEW_KEEP_RAW=1 keeps everything).
# Pose runs keep poses.npz only.
set -Eeuo pipefail

cd "$(cd "$(dirname "$0")/../../../../.." && pwd)"
run_name="${1:?usage: run_review.sh RUN_NAME [RUN...]}"
shift
example_dir="examples/simulation/scenarios/maritime/ship-sea-sar"
scripts="${example_dir}/scripts"
output_dir="${example_dir}/data/output/${run_name}"
# Steps send their output to logs, so name the step that failed and where its log is (on the
# script's stderr: a function's own redirection would put the message in the log).
exec {stderr_fd}>&2
trap 'rc=$?; ((BASH_SUBSHELL)) || echo "$0: line ${LINENO}${FUNCNAME:+ (in ${FUNCNAME[0]}, called from line ${BASH_LINENO[0]})}" \
  "failed (exit ${rc}): ${BASH_COMMAND}; see the logs in ${output_dir}" >&${stderr_fd}' ERR
sdk="$(realpath "${CURF_SDK:?set CURF_SDK to the installed SDK}")"
runner="${sdk}/bin/curf-run"
max_paths=16777216

if [[ "${RESUME:-0}" != 1 && -e "${output_dir}" && -n "$(ls -A "${output_dir}")" ]]; then
  echo "run directory ${output_dir} is not empty; choose a new RUN_NAME or set RESUME=1" >&2
  exit 1
fi
mkdir -p "${output_dir}"

# @SET names expand to ss5.RERUN_SETS[SET].
names=()
for item in "$@"; do
  if [[ "${item}" == @* ]]; then
    names+=($(python3 -c "import sys; sys.path.insert(0, '${scripts}'); import ss5; print(' '.join(ss5.RERUN_SETS['${item#@}']))"))
  else
    names+=("${item}")
  fi
done
set -- "${names[@]+"${names[@]}"}"

if [[ -n "${BASE_RUN:-}" ]]; then
  base="${example_dir}/data/output/${BASE_RUN}"
  (($# > 0)) || { echo "BASE_RUN needs the runs to rerun" >&2; exit 1; }
  for item in collections.json mesh_stats.json paths.json; do
    [[ -e "${base}/${item}" && ! -e "${output_dir}/${item}" ]] && cp "${base}/${item}" "${output_dir}/${item}"
  done
  for record in "${base}"/*/case.json; do
    name="$(basename "$(dirname "${record}")")"
    [[ "${name}" == *.paths-* || "${name}" == *.rows-* ]] && continue
    printf '%s\n' "$@" | grep -qx "${name}" && continue
    [[ -e "${output_dir}/${name}" ]] || ln -s "../${BASE_RUN}/${name}" "${output_dir}/${name}"
    grep "^${name} " "${base}/status.txt" | awk 'NF == 4' | tail -1 >> "${output_dir}/status.txt" || true
  done
  echo "base: ${BASE_RUN} (linked: every run but $*)" >> "${output_dir}/run.txt"
fi
touch "${output_dir}/status.txt"
[[ -e "${output_dir}/paths.json" ]] || echo '{}' > "${output_dir}/paths.json"

plugins=()
for plugin in "${sdk}"/lib/curf/plugins/*.so; do plugins+=(--plugin "${plugin}"); done

{
  echo "run: ${run_name}"
  echo "date: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "commit: $(git rev-parse HEAD 2>/dev/null || echo unknown)"
  echo "sdk: ${sdk}"
  echo "reduce: ${REDUCE:-0}"
  echo "status:"
  { git status --short -- "${example_dir}" 2>/dev/null || echo "(not a git checkout)"; } | sed 's/^/  /'
} >> "${output_dir}/run.txt"

done_already() { grep -q "^$1 0 " "${output_dir}/status.txt"; }

matrix_names() {  # the matrix in run order (kind filter optional)
  python3 - "$@" <<'EOF'
import sys
sys.path.insert(0, "examples/simulation/scenarios/maritime/ship-sea-sar/scripts")
import os, ss5
dropped = ss5.reduction(int(os.environ.get("REDUCE", "0")))
kinds = set(sys.argv[1:])
for run in ss5.matrix():
    if run.name not in dropped and (not kinds or run.kind in kinds):
        print(run.name)
EOF
}

paths_get() {  # the original's slots (repeat, combined), the class's accepted value, or nothing
  python3 - "${output_dir}/paths.json" "$1" <<'EOF'
import json, sys
from pathlib import Path
sys.path.insert(0, "examples/simulation/scenarios/maritime/ship-sea-sar/scripts")
import ss5
runs = ss5.runs_by_name()
name = sys.argv[2]
if name in runs and runs[name].kind in ("ship", "combined"):
    run = runs[name]
    original = run.repeat_of or (run.parts[0] if run.parts else None)
    if original:
        print(json.load(open(Path(sys.argv[1]).parent / original / "case.json"))["paths_per_row"] or "")
    elif ss5.paths_class(run) is not None:
        print(json.load(open(sys.argv[1])).get(ss5.paths_class(run), ""))
EOF
}

paths_set() {
  python3 - "${output_dir}/paths.json" "$1" "$2" <<'EOF'
import json, sys
sys.path.insert(0, "examples/simulation/scenarios/maritime/ship-sea-sar/scripts")
import ss5
table = json.load(open(sys.argv[1]))
key = ss5.paths_class(ss5.runs_by_name()[sys.argv[2]])
table[key] = max(int(sys.argv[3]), int(table.get(key, 0)))
json.dump(table, open(sys.argv[1], "w"), indent=1)
EOF
}

# Keep the final image (its axes and metadata) and the phase history; drop the rest.
trim_sar() {
  local raw="$1/image/raw"
  [[ "${REVIEW_KEEP_RAW:-0}" == 1 || ! -d "${raw}" ]] && return 0
  find "${raw}" \( -name "block-*-pulse-*" -o -name "block-*-carrier-*" \) -delete
  local last
  last="$(ls "${raw}" | sed -n 's/^block-\([0-9]*\)-product-data.c64le$/\1/p' | sort -n | tail -1)"
  if [[ -n "${last}" ]]; then
    find "${raw}" -name "block-*-product-*" ! -name "block-${last}-product-*" ! -name "*sar_waveform_reference*" -delete
  fi
}

# Build and run one run; append "name exit seconds paths" to status.txt.
failed=0
run_one() {
  local name="$1"
  local directory="${output_dir}/${name}"
  done_already "${name}" && return 0
  local paths rows=""
  paths="$(paths_get "${name}")"
  while true; do
    rm -rf "${directory}"
    local build=(python3 "${scripts}/build_run.py" "${name}" "${directory}" --runner "${runner}" --run-dir "${output_dir}")
    [[ -n "${paths}" ]] && build+=(--paths "${paths}")
    [[ -n "${rows}" ]] && build+=(--rows "${rows}")
    "${build[@]}" > "${output_dir}/${name}.prepare.log" 2>&1
    paths="$(python3 -c "import json; print(json.load(open('${directory}/case.json'))['paths_per_row'] or '')")"
    local start=${SECONDS}
    local code=0
    "${runner}" "${directory}/pipeline.yaml" "${plugins[@]}" \
      > "${directory}/stdout.log" 2> "${directory}/stderr.log" || code=$?
    local seconds=$((SECONDS - start))
    if [[ ${code} != 0 && -n "${paths}" && ${paths} -lt ${max_paths} ]] \
        && grep -qE "more candidates than max_candidates|more candidate face sequences than max_paths_per_row" "${directory}/stderr.log"; then
      echo "$(date +%H:%M:%S) ${name}: work_limit at ${paths} slots after ${seconds} s; doubling"
      echo "${name} ${code} ${seconds} ${paths} work_limit" >> "${output_dir}/status.txt"
      rm -rf "${directory}.paths-${paths}"
      mv "${directory}" "${directory}.paths-${paths}"
      trim_sar "${directory}.paths-${paths}"
      paths=$((paths * 2))
      continue
    fi
    if [[ ${code} != 0 && "${rows:-16}" -gt 4 ]] \
        && grep -q "minimum working set does not fit" "${directory}/stderr.log"; then
      rows=$(( ${rows:-16} / 2 ))
      echo "$(date +%H:%M:%S) ${name}: the block does not fit the device budget; ${rows} rows per block"
      echo "${name} ${code} ${seconds} ${paths:--} memory_plan" >> "${output_dir}/status.txt"
      rm -rf "${directory}.rows-$((rows * 2))"
      mv "${directory}" "${directory}.rows-$((rows * 2))"
      trim_sar "${directory}.rows-$((rows * 2))"
      continue
    fi
    if (( code != 0 )); then failed=1; fi
    echo "${name} ${code} ${seconds} ${paths:--}" >> "${output_dir}/status.txt"
    echo "$(date +%H:%M:%S) ${name}: exit ${code} in ${seconds} s (slots ${paths:--}); $(df -h --output=avail "${output_dir}" | tail -1 | tr -d ' ') free"
    if [[ ${code} == 0 && -n "${paths}" ]]; then paths_set "${name}" "${paths}"; fi
    break
  done
  if [[ -f "${directory}/raw/block-0-carrier-metadata.json" ]]; then  # a pose run
    python3 -c "import sys; sys.path.insert(0, '${scripts}'); import poses; from pathlib import Path; poses.extract_pose_run(Path('${directory}'))" \
      && [[ "${REVIEW_KEEP_RAW:-0}" != 1 ]] && rm -rf "${directory}/raw"
  fi
  trim_sar "${directory}"
}

if (($# > 0)); then
  for name in "$@"; do run_one "${name}"; done
else
  for name in $(matrix_names cal5 cal1); do run_one "${name}"; done
  for name in $(matrix_names pose); do run_one "${name}"; done
  if ! helpers="$(python3 "${scripts}/size_collections.py" "${output_dir}" 2>> "${output_dir}/collections.log")"; then
    cat "${output_dir}/collections.log" >&2
    echo "size_collections.py failed (log above)" >&2
    exit 1
  fi
  cat "${output_dir}/collections.log"
  for name in ${helpers}; do run_one "${name}"; done
  first="t-ss3-10-up-both"
  run_one "${first}"
  for name in $(matrix_names ship clutter combined); do run_one "${name}"; done
fi

if [[ "${REVIEW:-1}" != 0 ]]; then
  python3 "${scripts}/make_review.py" "${output_dir}" > "${output_dir}/review.log" 2>&1
  python3 examples/simulation/scenarios/maritime/sea-clutter-sar/scripts/inline_page.py "${output_dir}/review/index.html" \
    >> "${output_dir}/review.log" 2>&1
  echo "review written to ${output_dir}/review/index.html"
fi

exit "$failed"
