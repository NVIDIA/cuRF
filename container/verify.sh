#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0
# Checks the image from inside a container: tool versions, installed packages, and smoke builds
# of every SDK dependency on the one GPU that CUDA_VISIBLE_DEVICES selects.
set -euo pipefail
if (( $# != 1 )) || [[ "$1" != /* ]]; then
    printf 'Usage: verify.sh ABSOLUTE_OUTPUT_DIRECTORY\n' >&2
    exit 2
fi
output="$1"
jobs="${CURF_BUILD_JOBS:-2}"
if [[ ! "$jobs" =~ ^[1-4]$ ]]; then
    printf 'CURF_BUILD_JOBS must be between 1 and 4.\n' >&2
    exit 2
fi
if [[ ! "${CUDA_VISIBLE_DEVICES:-}" =~ ^[0-9]+$ || "${CUDA_DEVICE_ORDER:-}" != PCI_BUS_ID ]]; then
    printf 'Select one GPU: CUDA_DEVICE_ORDER=PCI_BUS_ID and CUDA_VISIBLE_DEVICES=<index>.\n' >&2
    exit 2
fi
mkdir -p "$output"
cmake --version
g++-13 --version
nvcc --version
clang-format --version
clang-tidy --version
doxygen --version
python -m pip list --format=json > "$output/python-packages.json"
dpkg-query -W -f='${Package}\t${Version}\n' > "$output/dpkg-manifest.tsv"
cmake -S /opt/curf/image/smoke -B "$output/smoke" -G Ninja \
    -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=native \
    -DCMAKE_CXX_COMPILER=g++-13 -DCMAKE_CUDA_HOST_COMPILER=g++-13
cmake --build "$output/smoke" --parallel "$jobs"
ctest --test-dir "$output/smoke" --output-on-failure --verbose \
    --output-junit "$output/smoke-results.xml"
