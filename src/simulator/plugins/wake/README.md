<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# wake

This directory contains the ship-wake model `curf.wake.vessels`. It wraps a base sea and adds
Kelvin waves, a surfactant film, near-surface bubbles and stern foam, each switchable. It builds
the plug-in `curf_wake_plugin`
(`<install-prefix>/lib/curf/plugins/libcurf_wake_plugin.so`, plug-in name `curf.wake`). It
builds no other library.

## Layout

- `plugin_entry.cpp`: plug-in registration.
- `model/`: the wake model, its parameters, run spans and column composition.
- `kelvin/`: Kelvin wave field, hull source and spectral evaluation.
- `film/`: surfactant film field, history and kernels.
- `sampling/`: pass-through sampling of the base sea.

## Documentation

- [Plug-in page](../../../../docs/plugins/wake.md)
- [Wake](../../../../docs/physics/wake.md)
- [Ocean surface](../../../../docs/physics/ocean-surface.md)
- [Sea clutter](../../../../docs/physics/sea-clutter.md)
- [Ship motion and ship-sea interaction](../../../../docs/physics/ship-motion-and-ship-sea.md)
