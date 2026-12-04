<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Image a ship on a moving sea

Bind an ocean surface to `curf.complex_scene.scene_sbr` and use
`curf.simulation.platform.seakeeping` to move the hull. The selected case
enables ship–sea scattering and wave-driven motion.

## Run the example

Use an OptiX-enabled Simulation SDK and a CUDA GPU. The feeder mesh is included.
Use Python 3.10 or newer with NumPy, SciPy, and PyYAML. From the repository
root, set `SDK` to the installed prefix and run:

```bash
E=examples/simulation/scenarios/maritime/ship-sea-sar
export CURF_SDK="$SDK"
REVIEW=0 "$E/run_review.sh" quick-ship t-ss3-10-up-both
```

Expect a complex image, phase history, and a zero exit code in the run's
`status.txt`. Read the generated pipeline to see which surface and hull
models are bound to the scatter stage. Outputs are under the example's
`data/output/` directory. The coupled case takes about eight minutes on one
H100 and writes intermediate raw records before trimming them. Use a fresh
run name for another execution.

This case needs a large GPU. Its smallest plan needs about 19 GB of device
memory beyond the ocean surface and hull, so it does not fit on GPUs with 24 GB
or less; the run stops with "minimum working set does not fit the checked plan
budgets". The example was sized for an H100 NVL (94 GB):
`execution.device_budget_bytes` in `config/common.yaml` is set for that card.
The smallest card that works has not been measured.

See the [study instructions](study/full-review.md) for the case matrix,
additional comparisons, and how to interpret the review results.
