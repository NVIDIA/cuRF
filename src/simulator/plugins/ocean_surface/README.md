<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# ocean_surface

This directory builds `curf_ocean_surface_plugin`, which registers the runtime sea models and probe. The core library and ocean tools build in their respective source directories linked below.

## Layout

Local `plugin_entry.cpp` and `model/` register the sea models, schema, and probe. Spectrum, cascade, evolution, wave components, and sampling live in [callable ocean physics](../../../simulation/ocean_surface). The example utilities live in [tools/ocean_surface](../../../../tools/ocean_surface).

## Documentation

- [Plug-in page](../../../../docs/reference/simulation/plugins/ocean_surface.md)
- [Ocean surface](../../../../docs/explanation/simulation/physics/ocean-surface.md)
- [Sea clutter](../../../../docs/explanation/simulation/physics/sea-clutter.md)
