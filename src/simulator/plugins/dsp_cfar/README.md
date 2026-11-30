<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# dsp_cfar

This directory contains the constant-false-alarm-rate detection stage `curf.dsp_cfar.cfar`. It
estimates the noise around every cell of a range-Doppler map and marks the cells that exceed the
threshold with the CA-CFAR kernels of the [dsp library](../../../signal/README.md). It builds the plug-in
`curf_dsp_cfar_plugin` (`<install-prefix>/lib/curf/plugins/libcurf_dsp_cfar_plugin.so`,
plug-in name `curf.dsp_cfar`).

## Layout

- `src/`: the stage (`stage_cfar.cpp`) and its private registration header. The stage builds
  into the static library `curf_dsp_cfar_stage` (not installed), which the plug-in and the
  tests that register the stage directly link.
- `plugin_entry.cpp`: the plug-in entry point.

## Documentation

- [Plug-in page](../../../../docs/reference/simulation/plugins/dsp_cfar.md)
- [Waveforms and processing](../../../../docs/explanation/simulation/physics/waveforms-and-processing.md)
- [Contracts](../../../../docs/reference/simulation/contracts.md)
