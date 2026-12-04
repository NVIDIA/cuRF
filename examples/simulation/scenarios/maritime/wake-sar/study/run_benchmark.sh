#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Run the Kelvin benchmark inside the development container (numpy FP64; no CUDA is started):
#
#   run_benchmark.sh RUN WORKERS STAGE...
#
# Stages (benchmark_kelvin.py items), in order: mesh farfield protocol:kcs protocol:kvlcc2 resistance validate
# cuts:main cuts:diag kvlcc2 report (run protocol:kvlcc2 again if it stops at the limit: it resumes).
# Limits: WORKERS <= 8, every stage ends within 10 minutes (timeout 600; a stage that does not finish is
# reported as such). Outputs: examples/simulation/scenarios/maritime/wake-sar/data/output/w5-kelvin-benchmark/RUN/, with
# commit.txt and study_status.txt stamped by each stage (HEAD, the git status of the study directory and the
# SHA-256 of every script used) and one log per stage.
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

root="$(cd "$(dirname "$0")/../../../../../.." && pwd)"
study_dir="${root}/examples/simulation/scenarios/maritime/wake-sar/study"
usage="usage: run_benchmark.sh RUN WORKERS STAGE..."
run="${1:?${usage}}"
workers="${2:?${usage}}"
shift 2
(( $# > 0 )) || { echo "${usage}" >&2; exit 1; }
(( workers <= 8 )) || { echo "at most 8 workers" >&2; exit 1; }
out="${root}/examples/simulation/scenarios/maritime/wake-sar/data/output/w5-kelvin-benchmark/${run}"
mkdir -p "${out}"
cd "${study_dir}"

for stage in "$@"; do
  echo "${stage} $(git -C "${root}" rev-parse HEAD 2>/dev/null || echo unknown) $(date -u +%FT%TZ)" >> "${out}/commit.txt"
  { echo "## ${stage} $(date -u +%FT%TZ)"
    { git -C "${root}" status --short -- "${study_dir}" 2>/dev/null || echo "(not a git checkout)"; }
    sha256sum w0_common.py kelvin_green.py kelvin_spectral.py kelvin_steady.py kelvin_a8.py \
      benchmark_common.py benchmark_kelvin.py run_benchmark.sh
  } >> "${out}/study_status.txt"
  start=$(date +%s)
  if timeout 600 python benchmark_kelvin.py --run "${run}" --items "${stage}" --workers "${workers}" \
      > "${out}/${stage//:/_}.log" 2>&1; then
    echo "stage ${stage} done in $(( $(date +%s) - start )) s" | tee -a "${out}/stages.txt" >&2
  else
    echo "stage ${stage} FAILED or not finished in $(( $(date +%s) - start )) s (see ${stage//:/_}.log)" \
      | tee -a "${out}/stages.txt" >&2
  fi
done
