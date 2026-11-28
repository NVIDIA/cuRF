#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail

usage() {
    printf 'Usage: %s GPU_UUID ARCH {processing|cphd|simulator} [CMake arguments ...]\n' "$0" >&2
    exit 2
}

(( $# >= 3 )) || usage
gpu=$1
arch=$2
profile=$3
shift 3
[[ $gpu == GPU-* && $arch =~ ^[0-9]+$ ]] || usage
simulator=OFF
cphd=OFF
case $profile in
    processing) ;;
    cphd) cphd=ON ;;
    simulator) cphd=ON; simulator=ON ;;
    *) usage ;;
esac
if [[ $cphd == ON && ! -x ${CURF_CPHD_INTEROP_PYTHON:-} ]]; then
    printf 'Set CURF_CPHD_INTEROP_PYTHON to a Python with SARkit 1.12.1.\n' >&2
    exit 2
fi
capability=$(nvidia-smi -i "$gpu" --query-gpu=compute_cap --format=csv,noheader)
[[ ${capability/./} == "$arch" ]] || usage
root=$(git -C "$(dirname "$0")" rev-parse --show-toplevel)
revision=$(git -C "$root" rev-parse HEAD)
if [[ -n $(git -C "$root" status --porcelain --untracked-files=no) ]]; then
    printf 'Commit tracked changes before collecting candidate evidence.\n' >&2
    exit 2
fi
work=$(mktemp -d "${TMPDIR:-/tmp}/curf-source-$profile.XXXXXXXX")
work=$(realpath "$work")
case "$work/" in
    "$root/"*) printf 'TMPDIR must be outside the checkout.\n' >&2; exit 2 ;;
esac
printf 'Qualification artifacts: %s\n' "$work"
trap 'printf "exit_status=%s\n" "$?" > "$work/result.txt"' EXIT
mkdir "$work/source" "$work/consumers" "$work/cuda-cache"
git -C "$root" archive --format=tar "$revision" > "$work/source.tar"
sha256sum "$work/source.tar" > "$work/source.sha256"
tar -xf "$work/source.tar" -C "$work/source"
export CUDA_VISIBLE_DEVICES="$gpu" CUDA_CACHE_PATH="$work/cuda-cache"
export CURF_SDK_TEST_ROOT="$work/consumers"
{
    printf 'source_revision=%s\nprofile=%s\n' "$revision" "$profile"
    uname -m
    nvidia-smi -i "$gpu" --query-gpu=uuid,name,driver_version,compute_cap --format=csv
    cmake --version
    nvcc --version
    if [[ $cphd == ON ]]; then
        "$CURF_CPHD_INTEROP_PYTHON" -c \
            'import sarkit; assert sarkit.__version__ == "1.12.1"; print("SARkit", sarkit.__version__)'
        "$CURF_CPHD_INTEROP_PYTHON" -m pip freeze
    fi
} > "$work/environment.txt"

cmake -S "$work/source" -B "$work/build" "$@" \
    -DCMAKE_BUILD_TYPE=Release -DCMAKE_EXPORT_COMPILE_COMMANDS=ON \
    -DCMAKE_INSTALL_PREFIX="$work/install" -DCURF_BUILD_REVISION="$revision" \
    -DCURF_CUDA_ARCHITECTURES="$arch" -DCURF_BUILD_SIMULATOR="$simulator" \
    -DCURF_BUILD_TESTS=OFF -DCURF_BUILD_PROCESSING_TESTS=ON \
    -DCURF_BUILD_CPHD="$cphd" -DCURF_BUILD_IMAGE_FORMATION="$cphd" \
    -DCURF_BUILD_SICD=OFF -DCURF_BUILD_EXPERIMENTAL_BACKPROJECTION=OFF \
    -DCURF_BUILD_STRESS_TESTING=OFF -DCURF_BUILD_API_DOCS=ON \
    "-DCURF_CPHD_INTEROP_PYTHON=${CURF_CPHD_INTEROP_PYTHON:-}" \
    2>&1 | tee "$work/configure.log"
cmake --build "$work/build" --parallel "${CURF_M12A_BUILD_JOBS:-2}" \
    2>&1 | tee "$work/build.log"
cmake --build "$work/build" --target curf-api-docs curf-auto-check \
    2>&1 | tee "$work/quality.log"
python3 "$work/source/tools/check_processing_docs.py" 2>&1 | tee "$work/docs.log"
if [[ -n ${CURF_GPU_LOCK:-} ]]; then
    exec 9>>"$CURF_GPU_LOCK"
    flock 9
fi
ctest --test-dir "$work/build" --parallel 1 --no-tests=error \
    --output-on-failure --output-junit "$work/tests.xml" -LE sanitizer \
    2>&1 | tee "$work/tests.log"
ctest --test-dir "$work/build" --parallel 1 --no-tests=error \
    --output-on-failure --output-junit "$work/sanitizers.xml" -L sanitizer \
    -R '^(curf\.(surface|capture|phase_mapping|lattice|autofocus|conditioning|accumulator|sanitizer|window_sanitizer|backprojection|matx_arguments|transform|cphd|image_formation).*|dsp_unification\.sar.*)$' \
    2>&1 | tee "$work/sanitizers.log"
cmake --install "$work/build" 2>&1 | tee "$work/install.log"
datadir=$(sed -n 's/^CMAKE_INSTALL_DATADIR:PATH=//p' "$work/build/CMakeCache.txt")
if [[ -z $datadir ]]; then
    datadir=$(sed -n 's/^CMAKE_INSTALL_DATAROOTDIR:PATH=//p' "$work/build/CMakeCache.txt")
fi
datadir=${datadir:-share}
[[ $datadir == /* ]] || datadir="$work/install/$datadir"
python3 "$work/source/tools/check_processing_docs.py" --links-only \
    --root "$datadir/curf" 2>&1 | tee "$work/installed-docs.log"
