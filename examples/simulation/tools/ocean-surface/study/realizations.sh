#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Bound-wave coverage study, stage 2a: realized elevation skewness of the composed surface for
# eight seeds per configuration, to set against the stage 1 budget. Writes elevation only, at
# t = 0, over the whole region (raster spacing coarser than the sea, which leaves point
# statistics unchanged). Run inside the development container:
#
#   examples/simulation/tools/ocean-surface/study/realizations.sh RUN_NAME
set -euo pipefail

cd "$(git -C "$(dirname "$0")" rev-parse --show-toplevel)"
run_name="${1:?usage: realizations.sh RUN_NAME}"
output_dir="examples/simulation/tools/ocean-surface/data/output/${run_name}"
ocean_dump="${OCEAN_DUMP:-build/ocean-surface/tools/ocean_surface/ocean_dump}"
if [[ -e "${output_dir}" ]]; then
  echo "run directory ${output_dir} exists; choose a new RUN_NAME" >&2
  exit 1
fi
mkdir -p "${output_dir}"

# name | sea state | extent (m) | spacing (m) | raster spacing (m) | raster points per edge | options
configurations=(
  "10km-sea5-default|5|10000|0.5|4|2500|"
  "10km-sea5-modes65536|5|10000|0.5|4|2500|--max-modes 65536"
  "10km-sea5-second-order-off|5|10000|0.5|4|2500|--second-order off"
  "2km-sea5-default|5|2000|0.25|1|2000|"
  "20km-sea3-default|3|20000|1|8|2500|"
)
for configuration in "${configurations[@]}"; do
  IFS='|' read -r name sea_state extent spacing raster points options <<< "${configuration}"
  origin=$(python -c "print(-${extent} / 2)")
  for seed in 1 2 3 4 5 6 7 8; do
    case_name="${name}-seed${seed}"
    # shellcheck disable=SC2086
    "${ocean_dump}" --sea-state "${sea_state}" --seed "${seed}" --direction-deg 30 \
      --extent-m "${extent},${extent}" --spacing-m "${spacing}" \
      --origin-m "${origin},${origin}" --raster-spacing-m "${raster}" \
      --nx "${points}" --ny "${points}" --count 1 --fields elevation ${options} \
      --output-dir "${output_dir}/${case_name}" \
      > "${output_dir}/${case_name}.stdout.log" 2> "${output_dir}/${case_name}.stderr.log"
  done
done
echo "realizations written to ${output_dir}"
