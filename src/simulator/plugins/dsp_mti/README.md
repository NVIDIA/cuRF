<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# dsp_mti

This directory contains the moving-target-indication stage `curf.dsp_mti.mti`. It applies a
three-pulse canceller along the pulse axis of a pulse-by-range array using checked clutter
suppression with `CURF_CLUTTER_DOUBLE_DELAY_PRESERVE_LENGTH`. It builds the plug-in `curf_dsp_mti_plugin` (`<install-prefix>/lib/curf/plugins/libcurf_dsp_mti_plugin.so`,
plug-in name `curf.dsp_mti`).

## Layout

- `src/`: the stage (`stage_mti.cpp`) and its private registration header. The stage builds
  into the static library `curf_dsp_mti_stage` (not installed), which the plug-in and the
  tests that register the stage directly link.
- `plugin_entry.cpp`: the plug-in entry point.

## Documentation

- [Plug-in page](../../../../docs/reference/simulation/plugins/dsp_mti.md)
- [Waveforms and processing](../../../../docs/explanation/simulation/physics/waveforms-and-processing.md)
- [Contracts](../../../../docs/reference/simulation/contracts.md)
