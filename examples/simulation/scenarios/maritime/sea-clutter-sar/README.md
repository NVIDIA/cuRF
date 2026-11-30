<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Form a calibrated sea-clutter SAR image

Bind `curf.sea_clutter.ocean` to `curf.ocean_surface.sea` and use a point-target
calibration run to estimate sea backscatter from a complex SAR image.

## Run the example

Use a Simulation SDK with ocean-surface and sea-clutter plug-ins and a CUDA GPU.
The sea-only case generates its input.
Use Python 3.10 or newer with NumPy, SciPy, and PyYAML. From the repository
root, set `SDK` to the installed prefix and run:

```bash
E=examples/simulation/scenarios/maritime/sea-clutter-sar
export CURF_SDK="$SDK"
"$E/run_review.sh" quick-sea x-ss3-upwind-vv
```

Expect a calibration image, a sea-clutter image, and a backscatter summary
in `review/` under the run directory. Outputs are under the example's
`data/output/` directory. Use a fresh run name for another execution.

See the [study instructions](study/full-review.md) for the case matrix,
additional comparisons, and how to interpret the review results.
