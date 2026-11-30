<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Dwell timing: PD, time-domain synthesis, phase codes, targets and land clutter

See [pipeline execution settings](../../../../../docs/reference/simulation/scenario.md#execution) for block size and scheduling controls.

How much pulse-Doppler simulation fits in one second once the pipeline is running?
Startup (plug-in load, configure, prepare) and file writing are excluded. Each dwell's
uncompressed IQ goes to another object in the same process.

The [performance report](../study/performance-report.md) records prior runs and their settings.

## Run

From the checkout root, inside the development container with the GPU mask set:

```bash
cmake -S examples/simulation/pipelines/dwell-timing/bench -B build/dt-bench -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER=/usr/bin/g++-13 \
  -DCMAKE_PREFIX_PATH="SDK_PREFIX;/opt/curf/deps"
cmake --build build/dt-bench
python examples/simulation/pipelines/dwell-timing/sweep.py --sdk SDK_PREFIX \
  --bench build/dt-bench/dwell_bench --run RUN --plan axes
```

One CPI per process through the processing chain (`--plan cpi`, or `cpi-probe` for one small
point):

```bash
python examples/simulation/pipelines/dwell-timing/sweep.py --sdk SDK_PREFIX \
  --bench build/dt-bench/dwell_bench --run CPI_RUN --plan cpi
```

Closed-loop dwells through one re-armed Session: first the same points one CPI per process
(`--plan cpi-open`), then the closed loop compared with them, and the bit-identity check
(`--plan verify`; `closed-loop-probe` is one small closed-loop point):

```bash
python examples/simulation/pipelines/dwell-timing/sweep.py --sdk SDK_PREFIX \
  --bench build/dt-bench/dwell_bench --run OPEN_RUN --plan cpi-open
python examples/simulation/pipelines/dwell-timing/sweep.py --sdk SDK_PREFIX \
  --bench build/dt-bench/dwell_bench --run LOOP_RUN --plan closed-loop --open-loop OPEN_RUN
python examples/simulation/pipelines/dwell-timing/sweep.py --sdk SDK_PREFIX \
  --bench build/dt-bench/dwell_bench --run VERIFY_RUN --plan verify
```

Generate the additional timing sweeps used by the report:

```bash
for plan in grid retry targets; do
  python examples/simulation/pipelines/dwell-timing/sweep.py --sdk SDK_PREFIX \
    --bench build/dt-bench/dwell_bench --run "RUN-$plan" --plan "$plan"
done
```

Generate range–Doppler maps and assemble the PDF using the runs from this guide.
The report script needs NumPy, Matplotlib, and ReportLab.

```bash
python examples/simulation/pipelines/dwell-timing/study/rdm_gallery.py --sdk SDK_PREFIX \
  --run RDM_RUN
python examples/simulation/pipelines/dwell-timing/study/make_report.py \
  --timing RUN --timing RUN-grid --timing RUN-retry --timing RUN-targets \
  --cpi CPI_RUN --closed-loop LOOP_RUN --rdm RDM_RUN \
  --out examples/simulation/pipelines/dwell-timing/data/output/REPORT.pdf
```
