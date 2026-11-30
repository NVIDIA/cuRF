<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# wake

This directory builds the `curf_wake_plugin` plug-in and the `curf_wake_model` runtime adapter library (`cuRF::wake_model`). The model combines a base sea with the enabled wake contributions.

## Layout

Local `plugin_entry.cpp`, `model/`, and `film/` provide runtime registration and adaptation. Kelvin waves, film kernels, and underlying sampling live in [callable wake physics](../../../simulation/wake).

## Documentation

- [Plug-in page](../../../../docs/reference/simulation/plugins/wake.md)
- [Wake](../../../../docs/explanation/simulation/physics/wake.md)
- [Ocean surface](../../../../docs/explanation/simulation/physics/ocean-surface.md)
- [Sea clutter](../../../../docs/explanation/simulation/physics/sea-clutter.md)
- [Ship motion and ship-sea interaction](../../../../docs/explanation/simulation/physics/ship-motion-and-ship-sea.md)
