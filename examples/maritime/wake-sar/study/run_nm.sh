#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Neumann-Michell sources: implementation checks and cost (nm_study.py).
# Run inside the development container from this directory; the GPU items use CuPy FP64 on the
# process's default CUDA device, so the caller sets the device mask.
#
#   ./run_nm.sh r1 v4,v0,v1          # one run name, a comma list of items
#   ./run_nm.sh r1 v2 --levels 0,1 --da-level 1
#   ./run_nm.sh r1 v5,sym,cost
#
# Outputs: ../data/output/w9-study/nm/<run>/<item>.json and <item>.log; items are resumable.
set -euo pipefail
cd "$(dirname "$0")"
run="${1:?run name}"
items="${2:?items}"
shift 2
out="../data/output/w9-study/nm/${run}"
mkdir -p "${out}"
for item in ${items//,/ }; do
  timeout 1200 python nm_study.py --run "${run}" --items "${item}" "$@" 2>&1 | tee "${out}/${item}.log"
done
