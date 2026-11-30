#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Bound-wave coverage study, stage 3: the low-rank correction (checks P3 to P6). Realized
# elevation and slopes for eight seeds per configuration, at t = 0, over the whole region in
# one window (raster spacing coarser than the sea, which leaves point statistics unchanged),
# with second order off on the same seeds for P5, and one seed at ranks 4 and 16 for the cost.
# Run inside the development container:
#
#   examples/simulation/tools/ocean-surface/study/lowrank_realizations.sh RUN_NAME
set -euo pipefail

cd "$(git -C "$(dirname "$0")" rev-parse --show-toplevel)"
run_name="${1:?usage: lowrank_realizations.sh RUN_NAME}"
output_dir="examples/simulation/tools/ocean-surface/data/output/${run_name}"
ocean_dump="${OCEAN_DUMP:-build/ocean-surface/tools/ocean_surface/ocean_dump}"
if [[ -e "${output_dir}" ]]; then
  echo "run directory ${output_dir} exists; choose a new RUN_NAME" >&2
  exit 1
fi
mkdir -p "${output_dir}"

# name | sea state | extent (m) | spacing (m) | raster spacing (m) | raster points per edge | options
lr="--second-order-method low_rank --rank"
configurations=(
  "10km-sea5-rank8|5|10000|0.5|4|2500|${lr} 8|1 2 3 4 5 6 7 8"
  "10km-sea5-off|5|10000|0.5|4|2500|--second-order off|1 2 3 4 5 6 7 8"
  "2km-sea5-rank8|5|2000|0.25|1|2000|${lr} 8|1 2 3 4 5 6 7 8"
  "2km-sea5-off|5|2000|0.25|1|2000|--second-order off|1 2 3 4 5 6 7 8"
  "20km-sea3-rank8|3|20000|1|8|2500|${lr} 8|1 2 3 4 5 6 7 8"
  "20km-sea3-off|3|20000|1|8|2500|--second-order off|1 2 3 4 5 6 7 8"
  "10km-sea1-rank8|1|10000|0.5|4|2500|${lr} 8|1 2 3 4 5 6 7 8"
  "10km-sea1-off|1|10000|0.5|4|2500|--second-order off|1 2 3 4 5 6 7 8"
  "10km-sea5-pairset|5|10000|0.5|4|2500||1"
  "10km-sea5-rank4|5|10000|0.5|4|2500|${lr} 4|1"
  "10km-sea5-rank16|5|10000|0.5|4|2500|${lr} 16|1"
)
for configuration in "${configurations[@]}"; do
  IFS='|' read -r name sea_state extent spacing raster points options seeds <<< "${configuration}"
  origin=$(python -c "print(-${extent} / 2)")
  for seed in ${seeds}; do
    case_name="${name}-seed${seed}"
    # shellcheck disable=SC2086
    "${ocean_dump}" --sea-state "${sea_state}" --seed "${seed}" --direction-deg 30 \
      --extent-m "${extent},${extent}" --spacing-m "${spacing}" \
      --origin-m "${origin},${origin}" --raster-spacing-m "${raster}" \
      --nx "${points}" --ny "${points}" --window "${points}" --count 1 --statistics-only \
      --fields elevation,slope_x,slope_y ${options} \
      --output-dir "${output_dir}/${case_name}" \
      > "${output_dir}/${case_name}.stdout.log" 2> "${output_dir}/${case_name}.stderr.log"
  done
done
echo "realizations written to ${output_dir}"
