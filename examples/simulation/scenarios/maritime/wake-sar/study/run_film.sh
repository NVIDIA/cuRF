#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Wake film, damping, bubble and parameter study (film half).
# Run inside the development container from the repository root (numpy only, no GPU work):
#
#   examples/simulation/scenarios/maritime/wake-sar/study/run_film.sh RUN_NAME [WORKERS]
#
# Writes every output to examples/simulation/scenarios/maritime/wake-sar/data/output/w0-film/RUN_NAME/ and refuses
# a directory that is not empty. About 10 minutes with 24 workers.
set -euo pipefail

run_name="${1:?usage: run_film.sh RUN_NAME [WORKERS]}"
workers="${2:-24}"
study_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
run_dir="${study_dir}/../data/output/w0-film/${run_name}"
if [[ -d "${run_dir}" && -n "$(ls -A "${run_dir}")" ]]; then
  echo "run directory ${run_dir} is not empty; choose a new RUN_NAME" >&2
  exit 1
fi
mkdir -p "${run_dir}"
run_dir="$(cd "${run_dir}" && pwd)"
{ git -C "${study_dir}" rev-parse HEAD 2>/dev/null || echo unknown; } > "${run_dir}/commit.txt"
{ git -C "${study_dir}" status --short -- . 2>/dev/null || echo "(not a git checkout)"; } > "${run_dir}/git_status.txt"

cd "${study_dir}"
status=0
run() {
  local stem="$1"
  shift
  echo "== ${stem}"
  if ! python "$@" --run-dir "${run_dir}" > "${run_dir}/${stem}.log" 2>&1; then
    status=1
  fi
  grep -E '^(PASS|FAIL|INFO)' "${run_dir}/${stem}.log" || true
}
# Order: damping_a12 (damping variant choice and tests; the wind-input reduction stays at
# c_tau = 0) sets the film model for every later script; the contrast grid needs the E axis; tau_f
# needs the composite; the film and frozen studies need the parameters. damping_c4.py (the c_tau
# fit) is evidence only.
run damping_a12 damping_a12.py --workers "${workers}"
run eaxis eaxis_study.py --workers "${workers}"
run damping damping_study.py --workers "${workers}"
run params params_study.py
run film film_study.py
run frozen film_frozen.py --workers "${workers}"
# bubbles_study.py is unaffected by the wind-input reduction (clean shares); run it alone if needed.
echo "outputs in ${run_dir}"
exit "${status}"
