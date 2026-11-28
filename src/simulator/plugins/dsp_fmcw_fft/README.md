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

- `src/`: the stages (`stage_fmcw.cpp`) and their kernels (`stage_kernels.cu`).
- `plugin_entry.cpp`: the plug-in entry point.

## Documentation

- [Plug-in page](../../../../docs/plugins/dsp_fmcw_fft.md)
- [Waveforms and processing](../../../../docs/physics/waveforms-and-processing.md)
- [Contracts](../../../../docs/contracts.md)
