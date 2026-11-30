#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Dump every review case with ocean_dump and render the visual review.
# Run inside the development container, on the GPU the CUDA mask selects:
#
#   examples/simulation/tools/ocean-surface/study/run_review.sh RUN_NAME
#
# Writes examples/simulation/tools/ocean-surface/data/output/RUN_NAME/ (about 6 GB) and
# refuses to overwrite an existing run. OCEAN_DUMP may name the ocean_dump binary.
set -Eeuo pipefail

cd "$(git -C "$(dirname "$0")" rev-parse --show-toplevel)"
run_name="${1:?usage: run_review.sh RUN_NAME}"
example_dir="examples/simulation/tools/ocean-surface"
output_dir="${example_dir}/data/output/${run_name}"
# Steps send their output to logs, so name the step that failed and where its log is (on the
# script's stderr: a function's own redirection would put the message in the log).
exec {stderr_fd}>&2
trap 'rc=$?; ((BASH_SUBSHELL)) || echo "$0: line ${LINENO}${FUNCNAME:+ (in ${FUNCNAME[0]}, called from line ${BASH_LINENO[0]})}" \
  "failed (exit ${rc}): ${BASH_COMMAND}; see the logs in ${output_dir}" >&${stderr_fd}' ERR
ocean_dump="${OCEAN_DUMP:-build/ocean-surface/tools/ocean_surface/ocean_dump}"

if [[ -e "${output_dir}" ]]; then
  echo "run directory ${output_dir} exists; choose a new RUN_NAME" >&2
  exit 1
fi
mkdir -p "${output_dir}"

# Every raster samples the sea at the sea's own finest spacing, so no wave is shorter
# than two raster cells (no aliasing in the stills).
#
# Animation: a 256 m x 256 m window at 0.5 m, 200 frames 0.1 s apart (20 s at 10 fps).
animation=(--extent-m 2000,2000 --spacing-m 0.5 --origin-m -128,-128 --nx 512 --ny 512
           --raster-spacing-m 0.5 --t0-s 0 --dt-s 0.1 --count 200
           --fields elevation,slope_x,slope_y)
# Overview: the whole 2 km region at 1 m, one frame, for spectra and statistics.
overview=(--extent-m 2000,2000 --spacing-m 1 --origin-m -1000,-1000 --nx 2000 --ny 2000
          --raster-spacing-m 1 --t0-s 0 --count 1 --fields elevation,slope_x,slope_y)
# Repetition: 1.5 km at the native 0.25 m (finest tile 614.4 m, about 2.4 periods), one
# frame, to compare the slope texture at choppiness 0 and 1.
repetition=(--extent-m 2000,2000 --spacing-m 0.25 --origin-m -750,-750 --nx 6000 --ny 6000
            --raster-spacing-m 0.25 --t0-s 0 --count 1 --fields elevation,slope_x,slope_y)
# Second order is on in every case but one: the low-rank correction at its default rank 8.
common=(--seed 7 --direction-deg 30)

dump() {
  local case_name="$1"
  shift
  local arguments=("$@" --output-dir "${output_dir}/${case_name}")
  echo "${ocean_dump} ${arguments[*]}" > "${output_dir}/${case_name}.command"
  "${ocean_dump}" "${arguments[@]}" \
    > "${output_dir}/${case_name}.stdout.log" 2> "${output_dir}/${case_name}.stderr.log"
}

for sea_state in 1 3 5 7; do
  dump "sea${sea_state}" --sea-state "${sea_state}" "${common[@]}" "${animation[@]}"
  dump "sea${sea_state}-overview" --sea-state "${sea_state}" "${common[@]}" "${overview[@]}"
done
dump sea5-choppiness0 --sea-state 5 --choppiness 0 "${common[@]}" "${animation[@]}"
dump sea5-second-order-off --sea-state 5 --second-order off "${common[@]}" "${animation[@]}"
dump sea3-current --sea-state 3 --current-mps 1,0.5 "${common[@]}" "${animation[@]}"
dump sea5-repetition-c0 --sea-state 5 --choppiness 0 "${common[@]}" "${repetition[@]}"
dump sea5-repetition-c1 --sea-state 5 --choppiness 1 "${common[@]}" "${repetition[@]}"
# A 10 km scene: the whole region at 5 m, one frame.
dump sea5-10km --sea-state 5 "${common[@]}" --extent-m 10000,10000 --spacing-m 5 \
  --origin-m -5000,-5000 --nx 2000 --ny 2000 --raster-spacing-m 5 --t0-s 0 --count 1 \
  --fields elevation,slope_x,slope_y

scripts="${example_dir}/scripts"
python3 "${scripts}/make_review.py" "${output_dir}/review" \
  "${output_dir}"/sea1 "${output_dir}"/sea3 "${output_dir}"/sea5 "${output_dir}"/sea7 \
  "${output_dir}"/sea5-choppiness0 "${output_dir}"/sea5-second-order-off \
  "${output_dir}"/sea3-current > "${output_dir}/review.log" 2>&1
python3 "${scripts}/make_review.py" "${output_dir}/review-overview" --no-animation \
  "${output_dir}"/sea1-overview "${output_dir}"/sea3-overview "${output_dir}"/sea5-overview \
  "${output_dir}"/sea7-overview "${output_dir}"/sea5-10km > "${output_dir}/review-overview.log" 2>&1
python3 "${scripts}/make_review.py" "${output_dir}/review-repetition" --no-animation \
  "${output_dir}"/sea5-repetition-c0 "${output_dir}"/sea5-repetition-c1 \
  > "${output_dir}/review-repetition.log" 2>&1
echo "review written to ${output_dir}"
