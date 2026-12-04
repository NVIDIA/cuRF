#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Build the ship-sea study probe inside the development container:
#
#   examples/simulation/scenarios/maritime/ship-sea-sar/study/probe/build_probe.sh OUTPUT_DIR [CORE_LIBRARY]
#
# The probe links copies of the complex_scene solver libraries (libcurf_complex_scene_core.a,
# with libcurf_complex_scene_trace.a and libcurf_internal.a from the same build tree)
# of the build that produced build/ship-sea-sdk, and the SDK's core and contracts libraries.
# Its headers come from the checkout's src/simulation/complex_scene and from the SDK's installed
# include directory, so the libraries must be built from the same checkout. The library copies,
# their sha256 and the checkout's commit go to OUTPUT_DIR, so a later rebuild of build/ship-sea
# cannot change the probe. Compile flags follow the complex_scene unit tests.
set -euo pipefail

root="$(cd "$(dirname "$0")/../../../../../../.." && pwd)"
output_dir="${1:?usage: build_probe.sh OUTPUT_DIR [CORE_LIBRARY]}"
core_library="${2:-${root}/build/ship-sea/src/simulation/complex_scene/libcurf_complex_scene_core.a}"
sdk="${root}/build/ship-sea-sdk"
# The build tree that holds the Common library also holds the trace and internal libraries it uses.
build_tree="$(cd "$(dirname "${core_library}")/../../.." && pwd)"
trace_library="$(dirname "${core_library}")/libcurf_complex_scene_trace.a"
internal_library="${build_tree}/src/common/internal/libcurf_internal.a"
mkdir -p "${output_dir}"
for library in "${core_library}" "${trace_library}" "${internal_library}"; do
  cp "${library}" "${output_dir}/"
done
{
  sha256sum "${output_dir}"/libcurf_*.a
  stat -c '%y %n' "${core_library}" "${trace_library}" "${internal_library}"
  echo "headers: ${root}/src/simulation/complex_scene at $(git -C "${root}" rev-parse HEAD 2>/dev/null || echo unknown); SDK ${sdk}/include"
  { git -C "${root}" status --short -- src/simulation/complex_scene 2>/dev/null || echo "(not a git checkout)"; }
} > "${output_dir}/provenance.txt"

cuda=/usr/local/cuda/targets/x86_64-linux
/usr/bin/g++-13 -O3 -DNDEBUG -std=gnu++20 -fno-fast-math -ffp-contract=off -Wall -Wextra \
  -D_GLIBCXX_USE_CXX11_ABI=1 \
  -I"${root}/src/simulation/complex_scene" -I"${sdk}/include" \
  -isystem "${cuda}/include" -isystem /opt/curf/deps/include \
  -c "${root}/examples/simulation/scenarios/maritime/ship-sea-sar/study/probe/ss0_probe.cpp" -o "${output_dir}/ss0_probe.o"
/usr/bin/g++-13 -O3 "${output_dir}/ss0_probe.o" -o "${output_dir}/ss0_probe" \
  "${output_dir}/libcurf_complex_scene_core.a" "${output_dir}/libcurf_complex_scene_trace.a" \
  "${output_dir}/libcurf_internal.a" \
  -Wl,-rpath,"${sdk}/lib":"${cuda}/lib" -L"${sdk}/lib" -lcurf_contracts -lcurf_common \
  -L"${cuda}/lib" -lcudart -L/usr/local/cuda/targets/x86_64-linux/lib/stubs -lcuda \
  -ldl -lpthread -lrt
rm "${output_dir}/ss0_probe.o"
echo "built ${output_dir}/ss0_probe"
