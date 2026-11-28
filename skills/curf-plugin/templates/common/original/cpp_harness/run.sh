#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Build and run the C++ harness (original/cpp_harness/harness.cpp). Leave this
# file as it is. Put this line in check/harness.txt to use it:
#   bash original/cpp_harness/run.sh
#
# The program is built into build/original/ when it is missing or older than
# anything in original/, so the checks still run after build/ is deleted.
# Arguments are passed to the harness. Extra compiler options (for example
# -I/path/to/headers or a library) go in HARNESS_CXXFLAGS.
set -euo pipefail
project=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
cd "$project"
source=original/cpp_harness/harness.cpp
program=build/original/harness
compiler=${CXX:-$(command -v g++-13 || command -v g++)}
mkdir -p build/original
if [[ ! -x "$program" || -n "$(find original -type f -newer "$program" -print -quit)" ]]; then
  # shellcheck disable=SC2086  # HARNESS_CXXFLAGS holds several options
  "$compiler" -std=c++20 -O2 -Wall -Wextra -I original -I original/cpp_harness \
    ${HARNESS_CXXFLAGS:-} "$source" -o "$program"
fi
exec "$program" "$@"
