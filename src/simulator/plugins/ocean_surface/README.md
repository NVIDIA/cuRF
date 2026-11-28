<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# ocean_surface

This directory contains the sea-surface environment models: `curf.ocean_surface.sea` (JONSWAP
spectrum, choppy and second-order waves, current), `curf.ocean_surface.components` (an explicit list of
waves) and the diagnostic stage `curf.ocean_surface.probe`. It builds the plug-in
`curf_ocean_surface_plugin`
(`<install-prefix>/lib/curf/plugins/libcurf_ocean_surface_plugin.so`, plug-in name
`curf.ocean_surface`), the static library `curf_ocean_surface_core` and the executables
`ocean_dump` and `ocean_bench`.

## Layout

- `plugin_entry.cpp`: plug-in registration.
- `model/`: the sea models, their schemas, queries and the probe stage.
- `spectrum/`: the spectrum and its moments.
- `cascade/`: the initial spectrum and cascade plan.
- `evolution/`: time evolution of the tiles.
- `choppy/`, `second_order/`, `components/`: choppy geometry, bound waves and the wave sum.
- `sampling/`: evaluation of the surface at sample points.
- `tools/`: sources of `ocean_dump` and `ocean_bench`.

## Documentation

- [Plug-in page](../../../../docs/plugins/ocean_surface.md)
- [Ocean surface](../../../../docs/physics/ocean-surface.md)
- [Sea clutter](../../../../docs/physics/sea-clutter.md)
