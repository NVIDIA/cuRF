#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0
# This script runs at image-build time, never as a host initializer.
set -euo pipefail
curf_source=/tmp/curf-image-source
curf_prefix=/opt/curf/deps
curf_jobs="${BUILD_JOBS:-4}"
if [[ ! "$curf_jobs" =~ ^[1-4]$ ]]; then
    printf 'BUILD_JOBS must be between 1 and 4.\n' >&2
    exit 2
fi
mkdir -p "$curf_source" "$curf_prefix" /opt/curf/image/licenses

while IFS=$'\t' read -r name version commit checksum url; do
    [[ -z "$name" || "$name" == \#* ]] && continue
    [[ "$checksum" =~ ^[a-f0-9]{64}$ ]] || { printf 'Invalid source checksum: %s\n' "$name" >&2; exit 2; }
    curf_archive="$curf_source/$name.download"
    curl --fail --location --retry 3 --output "$curf_archive" "$url"
    printf '%s  %s\n' "$checksum" "$curf_archive" | sha256sum --check --strict -
    if [[ "$name" == cpm ]]; then
        mkdir -p "$curf_source/cpm/cpm"
        cp "$curf_archive" "$curf_source/cpm/cpm/CPM_0.42.0.cmake"
    else
        mkdir -p "$curf_source/$name"
        tar --extract --gzip --file "$curf_archive" --strip-components=1 --directory "$curf_source/$name"
        for curf_license in LICENSE LICENSE.txt LICENSE.md COPYING; do
            if [[ -f "$curf_source/$name/$curf_license" ]]; then
                cp "$curf_source/$name/$curf_license" "/opt/curf/image/licenses/$name-$curf_license"
            fi
        done
    fi
done < /opt/curf/image/sources.lock.tsv

mv "$curf_source/cmake" /opt/cmake-3.30.4
export PATH="/opt/cmake-3.30.4/bin:$PATH"
export CC=gcc-13 CXX=g++-13 CUDAHOSTCXX=g++-13
curf_cmake_common=(
    -G Ninja -DCMAKE_BUILD_TYPE=Release
    "-DCMAKE_INSTALL_PREFIX=$curf_prefix" -DCMAKE_INSTALL_LIBDIR=lib
    -DCMAKE_CXX_COMPILER=g++-13 -DCMAKE_C_COMPILER=gcc-13
    -DCMAKE_CUDA_HOST_COMPILER=g++-13
    "-DCMAKE_CUDA_ARCHITECTURES=${CUDA_ARCHITECTURES}"
    "-DCMAKE_PREFIX_PATH=$curf_prefix"
)

# CCCL first, so MatX and the SDK find the same installation.
cmake -S "$curf_source/cccl" -B "$curf_source/build-cccl" \
    "${curf_cmake_common[@]}" -DCCCL_SKIP_BUILD_CHECKS=ON \
    -DCCCL_ENABLE_INSTALL_RULES=ON -DCCCL_ENABLE_TESTING=OFF
cmake --install "$curf_source/build-cccl"

# MatX carries its own RAPIDS helpers. Its supported override selects the real
# pinned CCCL 3.3.4 instead of the upstream default 3.3.0 EXACT dependency.
cmake -S "$curf_source/matx" -B "$curf_source/build-matx" \
    "${curf_cmake_common[@]}" \
    -DMATX_BUILD_EXAMPLES=OFF -DMATX_BUILD_TESTS=OFF -DMATX_BUILD_BENCHMARKS=OFF \
    -DMATX_BUILD_DOCS=OFF -DMATX_NVTX_FLAGS=ON -DMATX_BUILD_32_BIT=OFF \
    -DMATX_DISABLE_CUB_CACHE=ON \
    -DFETCHCONTENT_FULLY_DISCONNECTED=ON \
    "-DFETCHCONTENT_SOURCE_DIR_CCCL=$curf_source/cccl" \
    "-DCPM_DOWNLOAD_LOCATION=$curf_source/cpm/cpm/CPM_0.42.0.cmake" \
    -DRAPIDS_CMAKE_CPM_OVERRIDE_VERSION_FILE=/opt/curf/image/rapids-override.json
cmake --install "$curf_source/build-matx"

# The bounded native CPHD component keeps XML parsing private to the installed library.
cmake -S "$curf_source/tinyxml2" -B "$curf_source/build-tinyxml2" \
    "${curf_cmake_common[@]}" -DBUILD_SHARED_LIBS=OFF \
    -DCMAKE_POSITION_INDEPENDENT_CODE=ON -Dtinyxml2_BUILD_TESTING=OFF
cmake --build "$curf_source/build-tinyxml2" --parallel "$curf_jobs"
cmake --install "$curf_source/build-tinyxml2"

mkdir -p /opt/nvidia
mv "$curf_source/optix" /opt/nvidia/OptiX-9.0.0
printf '%s\n' "$curf_prefix/lib" > /etc/ld.so.conf.d/curf-sdk.conf
ldconfig

python3 -m venv /opt/curf/venv
/opt/curf/venv/bin/python -m pip install --disable-pip-version-check \
    --require-hashes --only-binary=:all: --no-deps --no-cache-dir \
    -r /opt/curf/image/test-requirements.lock
/opt/curf/venv/bin/python -m pip check
# The environment is image-owned and read-only to development users.
chmod -R a-w /opt/curf/venv
rm -rf "$curf_source"
