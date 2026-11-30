<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Rearm a Session between dwells

This example uses `curf::Session` to reuse a prepared pipeline across successive
pulse-Doppler dwells. Read `bench/dwell_bench.cpp` for the `rearm`, `push`,
`step`, and `pull` sequence and the `wait_ready` / `record_use` device handoff.

From the checkout root, set `SDK` and `DEPS` to the installed SDK and native
dependency prefixes. In the development container, set `DEPS=/opt/curf/deps`.
Use a Simulation SDK, CUDA GPU, GCC 13, Ninja, and Python 3.

```bash
E=examples/simulation/pipelines/dwell-timing
cmake -S "$E/bench" -B build/dwell-bench -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER=g++-13 -DCMAKE_PREFIX_PATH="$SDK;$DEPS"
cmake --build build/dwell-bench
python3 "$E/sweep.py" --sdk "$SDK" --bench build/dwell-bench/dwell_bench \
  --run quick-dwells --plan closed-loop-probe
```

Expect one result in `data/output/quick-dwells/results.jsonl` under the
example, with dwell and rearm timing and one detection map per dwell. The
probe uses a generated scenario. Use a fresh run name for another execution.

See the [timing study](study/README.md) for the full sweeps, the comparison
against fresh sessions, and the performance report.
