#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Bound-wave coverage study, stage 3 follow-up: the low-rank skewness at
# t = 100 s with a (1, 0.5) m/s current (a wrong time phase or Doppler would unlock the
# correction from eta1 and lose the skewness), and warm timings over four frames.
# Statistics only. Run inside the development container:
#
#   examples/simulation/tools/ocean-surface/study/lowrank_followup.sh RUN_NAME
set -euo pipefail

cd "$(git -C "$(dirname "$0")" rev-parse --show-toplevel)"
run_name="${1:?usage: lowrank_followup.sh RUN_NAME}"
output_dir="examples/simulation/tools/ocean-surface/data/output/${run_name}"
ocean_dump="${OCEAN_DUMP:-build/ocean-surface/tools/ocean_surface/ocean_dump}"
if [[ -e "${output_dir}" ]]; then
  echo "run directory ${output_dir} exists; choose a new RUN_NAME" >&2
  exit 1
fi
mkdir -p "${output_dir}"
sea=(--sea-state 5 --direction-deg 30 --extent-m 10000,10000 --spacing-m 0.5
     --origin-m -5000,-5000 --raster-spacing-m 4 --nx 2500 --ny 2500 --window 2500
     --fields elevation,slope_x,slope_y --statistics-only)
run() {
  local name="$1"
  shift
  "${ocean_dump}" "${sea[@]}" "$@" --output-dir "${output_dir}/${name}" \
    > "${output_dir}/${name}.stdout.log" 2> "${output_dir}/${name}.stderr.log"
}
for seed in 1 2 3 4 5 6 7 8; do
  run "current-t100-rank8-seed${seed}" --seed "${seed}" --current-mps 1,0.5 --t0-s 100 \
    --count 1 --second-order-method low_rank --rank 8
  run "current-t100-pairset-seed${seed}" --seed "${seed}" --current-mps 1,0.5 --t0-s 100 --count 1
done
run "warm-off-seed1" --seed 1 --count 4 --second-order off
run "warm-pairset-seed1" --seed 1 --count 4
for rank in 4 8 16; do
  run "warm-rank${rank}-seed1" --seed 1 --count 4 --second-order-method low_rank --rank "${rank}"
done
echo "follow-up written to ${output_dir}"
