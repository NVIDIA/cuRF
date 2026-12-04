<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Compare SAR sea clutter with and without a wake

Use `curf.wake.vessels` as the sea input to `curf.sea_clutter.ocean` and
compare the resulting image with the matching plain-sea case.

## Run the example

Use an OptiX-enabled Simulation SDK and a CUDA GPU. The feeder mesh is included.
Use Python 3.10 or newer with NumPy, SciPy, and PyYAML. From the repository
root, set `SDK` to the installed prefix and run:

```bash
E=examples/simulation/scenarios/maritime/wake-sar
export CURF_SDK="$SDK"
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"  # Use one GPU index.
export CURF_REVIEW_GPU="$CUDA_VISIBLE_DEVICES"
REVIEW=0 "$E/run_review.sh" quick-wake sea-fdr-u3-xvv30 fdr7-u3-xvv30
```

Expect two complex images and two successful case entries in `status.txt`.
The case records identify the plain-sea reference and the enabled wake terms. Outputs are under the example's
`data/output/` directory. Use a fresh run name for another execution.

The run time depends on the GPU. The catalog time is for one H100. On a
smaller or slower GPU, a case can exceed the review script's 900 s per-case
limit and exit with status 124. Set `CASE_TIMEOUT_S` to a larger value to allow
more time.

See the [study instructions](study/full-review.md) for the case matrix,
additional comparisons, and how to interpret the review results.
