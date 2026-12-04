#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Run the thin-ship baseline inside the development container (numpy FP64; no CUDA is started):
#
#   run_w9.sh RUN WORKERS STAGE...
#
# Stages (w9_baseline.py items), in order: mesh:H for every hull; farfield:H; protocol:H for the cut hulls
# (kcs dtmb5415 series60 jbc; resumable: run it again if it stops at the limit); resistance:H; cuts:H;
# profiles:series60; report. Hulls: kcs dtmb5415 series60 jbc wigley kvlcc2.
# Limits: WORKERS <= 4; every stage ends within 20 minutes (timeout 1200; a stage that does not finish is
# reported as such and is not retried). Outputs: examples/simulation/scenarios/maritime/wake-sar/data/output/w9-study/baseline/RUN/,
# with commit.txt and study_status.txt stamped by each stage (HEAD, the git status of the study directory and
# the SHA-256 of every script used) and one log per stage.
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

root="$(cd "$(dirname "$0")/../../../../../.." && pwd)"
study_dir="${root}/examples/simulation/scenarios/maritime/wake-sar/study"
usage="usage: run_w9.sh RUN WORKERS STAGE..."
run="${1:?${usage}}"
workers="${2:?${usage}}"
shift 2
(( $# > 0 )) || { echo "${usage}" >&2; exit 1; }
(( workers <= 4 )) || { echo "at most 4 workers" >&2; exit 1; }
out="${root}/examples/simulation/scenarios/maritime/wake-sar/data/output/w9-study/baseline/${run}"
mkdir -p "${out}"
cd "${study_dir}"

for stage in "$@"; do
  echo "${stage} $(git -C "${root}" rev-parse HEAD 2>/dev/null || echo unknown) $(date -u +%FT%TZ)" >> "${out}/commit.txt"
  { echo "## ${stage} $(date -u +%FT%TZ)"
    { git -C "${root}" status --short -- "${study_dir}" 2>/dev/null || echo "(not a git checkout)"; }
    sha256sum w0_common.py kelvin_green.py kelvin_spectral.py kelvin_a8.py panel_geometry.py panel_hulls.py \
      benchmark_common.py benchmark_kelvin.py w9_hulls.py w9_baseline.py run_w9.sh
  } >> "${out}/study_status.txt"
  start=$(date +%s)
  if timeout 1200 python w9_baseline.py --run "${run}" --items "${stage}" --workers "${workers}" \
      >> "${out}/${stage//:/_}.log" 2>&1; then
    echo "stage ${stage} done in $(( $(date +%s) - start )) s" | tee -a "${out}/stages.txt" >&2
  else
    echo "stage ${stage} FAILED or not finished in $(( $(date +%s) - start )) s (see ${stage//:/_}.log)" \
      | tee -a "${out}/stages.txt" >&2
  fi
done
