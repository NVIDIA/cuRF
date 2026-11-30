<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# sea_clutter

This directory builds `curf_sea_clutter_plugin` and its runtime mechanism. Callable sea-clutter physics builds under `src/simulation/sea_clutter/`.

## Layout

Local `plugin_entry.cpp` and `mechanism/` contain the runtime adapters. Numerical kernels, empirical and Bragg tables, and hull masks live in [callable sea-clutter physics](../../../simulation/sea_clutter).

## Documentation

- [Plug-in page](../../../../docs/reference/simulation/plugins/sea_clutter.md)
- [Sea clutter](../../../../docs/explanation/simulation/physics/sea-clutter.md)
- [Ocean surface](../../../../docs/explanation/simulation/physics/ocean-surface.md)
- [Wake](../../../../docs/explanation/simulation/physics/wake.md)
