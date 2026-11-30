<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# dsp_pc_rd

This directory contains the pulse-Doppler processing stages `curf.dsp_pc_rd.pulse_compression` and
`curf.dsp_pc_rd.range_doppler`. They filter each pulse with the matched filter of the transmitted
waveform and transform the pulses of a CPI into a range-Doppler map with `PulseCompression` and
`RangeDoppler` from the [dsp library](../../../signal/README.md). It builds the plug-in
`curf_dsp_pc_rd_plugin`
(`<install-prefix>/lib/curf/plugins/libcurf_dsp_pc_rd_plugin.so`, plug-in name
`curf.dsp_pc_rd`).

## Layout

- `src/`: the stages (`stage_pc_rd.cu`) and their private registration header.
- `plugin_entry.cpp`: the plug-in entry point.

## Documentation

- [Plug-in page](../../../../docs/reference/simulation/plugins/dsp_pc_rd.md)
- [Waveforms and processing](../../../../docs/explanation/simulation/physics/waveforms-and-processing.md)
- [Contracts](../../../../docs/reference/simulation/contracts.md)
