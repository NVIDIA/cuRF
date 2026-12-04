#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Run the panel-method study inside the development container (numpy FP64; CUDA only with
# W7_CUTS=gpu):
#
#   run_panel.sh RUN WORKERS STAGE...
#
# Stages (panel_study.py items): ingest:bench ingest:variants ingest:review p4 p1 protocol:wigley
# protocol:kcs protocol:dtmb5415 p2 kcs dtmb wigley kvlcc2 levels review rule cost report. A stage that
# reaches its budget stops cleanly and resumes when run again.
# W7_CUTS=gpu evaluates the cut Kochin sums with CuPy (FP64; run with the GPU mask).
# Limits: WORKERS <= 8 (the dense LU runs with 8 BLAS threads while the workers are idle; workers
# run single-threaded), every stage ends within 20 minutes (timeout 1200). Outputs:
# examples/simulation/scenarios/maritime/wake-sar/data/output/w7-panel/RUN/, with commit.txt and study_status.txt stamped by
# each stage (HEAD, the git status of the study directory and the SHA-256 of every script used) and one log
# per stage.
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8

root="$(cd "$(dirname "$0")/../../../../../.." && pwd)"
study_dir="${root}/examples/simulation/scenarios/maritime/wake-sar/study"
usage="usage: run_panel.sh RUN WORKERS STAGE..."
run="${1:?${usage}}"
workers="${2:?${usage}}"
shift 2
(( $# > 0 )) || { echo "${usage}" >&2; exit 1; }
(( workers <= 8 )) || { echo "at most 8 workers" >&2; exit 1; }
out="${root}/examples/simulation/scenarios/maritime/wake-sar/data/output/w7-panel/${run}"
mkdir -p "${out}"
cd "${study_dir}"

for stage in "$@"; do
  echo "${stage} $(git -C "${root}" rev-parse HEAD 2>/dev/null || echo unknown) $(date -u +%FT%TZ)" >> "${out}/commit.txt"
  { echo "## ${stage} $(date -u +%FT%TZ)"
    { git --no-optional-locks -C "${root}" status --short -- "${study_dir}" 2>/dev/null || echo "(not a git checkout)"; }
    sha256sum w0_common.py kelvin_green.py kelvin_spectral.py kelvin_steady.py benchmark_common.py \
      panel_influence.py panel_geometry.py panel_hulls.py panel_dawson.py panel_kochin.py panel_case.py \
      panel_stern.py panel_cuts_gpu.py panel_study.py panel_report.py run_panel.sh
  } >> "${out}/study_status.txt"
  start=$(date +%s)
  if timeout 1200 python panel_study.py --run "${run}" --items "${stage}" --workers "${workers}" \
      > "${out}/${stage//:/_}.log" 2>&1; then
    echo "stage ${stage} done in $(( $(date +%s) - start )) s" | tee -a "${out}/stages.txt" >&2
  else
    echo "stage ${stage} FAILED or not finished in $(( $(date +%s) - start )) s (see ${stage//:/_}.log)" \
      | tee -a "${out}/stages.txt" >&2
  fi
done
