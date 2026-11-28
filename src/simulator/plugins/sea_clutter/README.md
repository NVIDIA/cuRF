<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# sea_clutter

This directory contains the sea-clutter scattering mechanism `curf.sea_clutter.ocean`. It
samples a bound sea on a grid of patches and returns Bragg, specular and breaking-wave carriers
for each transmission. It builds the plug-in `curf_sea_clutter_plugin`
(`<install-prefix>/lib/curf/plugins/libcurf_sea_clutter_plugin.so`, plug-in name
`curf.sea_clutter`) and the static libraries `curf_sea_clutter_physics` and
`curf_sea_clutter_mechanism`.

## Layout

- `plugin_entry.cpp`: plug-in registration.
- `mechanism/`: the mechanism, its schema and the patch kernels.
- `physics/`: sigma0 tables and the empirical and Bragg models.
- `hulls/`: ship-hull masks and kernels.

## Documentation

- [Plug-in page](../../../../docs/plugins/sea_clutter.md)
- [Sea clutter](../../../../docs/physics/sea-clutter.md)
- [Ocean surface](../../../../docs/physics/ocean-surface.md)
- [Wake](../../../../docs/physics/wake.md)
