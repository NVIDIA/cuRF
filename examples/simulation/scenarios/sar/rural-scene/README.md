<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Image procedural terrain with SAR

Bind `curf.terrain.surface` and `curf.terrain.clutter` to a stepped-frequency
SAR collection, then compare canopy and terrain with shadows enabled and disabled.

## Run the example

Use a terrain-enabled Simulation SDK and a CUDA GPU. The terrain is generated.
Use Python 3.10 or newer with NumPy, SciPy, and PyYAML. From the repository
root, set `SDK` to the installed prefix and run:

```bash
E=examples/simulation/scenarios/sar/rural-scene
export CURF_SDK="$SDK"
REVIEW_PAGE=0 "$E/run_review.sh" quick-terrain smoke smoke-no-shadow smoke-rerun
```

Expect complex images and layer metadata. Compare the shadow and no-shadow
products, and use the rerun to check repeatability. Outputs are under the example's
`data/output/` directory. Use a fresh run name for another execution.

See the [study instructions](study/full-review.md) for the case matrix,
additional comparisons, and how to interpret the review results.
