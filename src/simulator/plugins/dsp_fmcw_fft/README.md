<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# dsp_fmcw_fft

This directory contains the FMCW processing stages `curf.dsp_fmcw_fft.range_fft`,
`curf.dsp_fmcw_fft.doppler_fft` and `curf.dsp_fmcw_fft.rx_combine`. They turn dechirped samples into range
bins, a range-Doppler map and a single combined-power map for detection, with `FmcwFft` from the
[dsp library](../../../signal/README.md). It builds the plug-in `curf_dsp_fmcw_fft_plugin`
(`<install-prefix>/lib/curf/plugins/libcurf_dsp_fmcw_fft_plugin.so`, plug-in name
`curf.dsp_fmcw_fft`).

## Layout

Local `plugin_entry.cpp` and `src/stage_fmcw.cpp` register and run the stages. Shared numerical kernels live in [src/signal/fmcw](../../../signal/fmcw).

## Documentation

- [Plug-in page](../../../../docs/reference/simulation/plugins/dsp_fmcw_fft.md)
- [Waveforms and processing](../../../../docs/explanation/simulation/physics/waveforms-and-processing.md)
- [Contracts](../../../../docs/reference/simulation/contracts.md)
