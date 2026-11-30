<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Sample an ocean surface

Use the build-tree `ocean_dump` tool to sample the cuRF ocean-surface model.
Configure a [Simulation build](../../../../docs/how-to/install/build-and-install.md)
and use a CUDA GPU. Run `ocean_dump` directly from the build tree. The model
generates the sea from a sea-state preset and seed.

```bash
cmake --build build/ocean-surface --target curf_ocean_dump
build/ocean-surface/tools/ocean_surface/ocean_dump --sea-state 3 --seed 7 \
  --extent-m 2000,2000 --spacing-m 1 --origin-m -128,-128 --nx 256 --ny 256 \
  --raster-spacing-m 1 --count 1 --fields elevation \
  --output-dir "$PWD/build/ocean-raster"
```

Replace `build/ocean-surface` with your configured build directory. Expect a
256 × 256 little-endian float32 raster in `elevation_0000.f32` and its sampling
metadata in `meta.json`. Change `--seed` for another realization or
`--sea-state` to change the spectrum.

See the [ocean-surface reference](../../../../docs/reference/simulation/plugins/ocean_surface.md)
for model settings and the [study](study/README.md) for raster animations,
spectra, and convergence checks.
