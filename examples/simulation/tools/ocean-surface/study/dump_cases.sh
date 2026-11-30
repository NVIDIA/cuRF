#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Bound-wave coverage study: dump the cascade plan and the pair-set report of each case with
# an 8 x 8 raster. Run inside the development container:
#
#   examples/simulation/tools/ocean-surface/study/dump_cases.sh RUN_NAME
set -euo pipefail

cd "$(git -C "$(dirname "$0")" rev-parse --show-toplevel)"
run_name="${1:?usage: dump_cases.sh RUN_NAME}"
output_dir="examples/simulation/tools/ocean-surface/data/output/${run_name}"
ocean_dump="${OCEAN_DUMP:-build/ocean-surface/tools/ocean_surface/ocean_dump}"
if [[ -e "${output_dir}" ]]; then
  echo "run directory ${output_dir} exists; choose a new RUN_NAME" >&2
  exit 1
fi
mkdir -p "${output_dir}"

# The scenes of the captured-fraction table: extent (m) and spacing (m).
scenes=("2km:2000:0.25" "10km:10000:0.5" "20km:20000:1")
for scene in "${scenes[@]}"; do
  IFS=: read -r label extent spacing <<< "${scene}"
  for sea_state in 1 3 5 7; do
    case_name="${label}-sea${sea_state}"
    "${ocean_dump}" --sea-state "${sea_state}" --seed 7 --direction-deg 30 \
      --extent-m "${extent},${extent}" --spacing-m "${spacing}" --nx 8 --ny 8 \
      --count 1 --fields elevation --output-dir "${output_dir}/${case_name}" \
      > "${output_dir}/${case_name}.stdout.log" 2> "${output_dir}/${case_name}.stderr.log"
  done
done
echo "cases written to ${output_dir}"
