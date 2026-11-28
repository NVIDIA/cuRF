<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Signal capabilities

Source ownership follows capabilities: `window/`, `fft/`, `conditioning/`, `fmcw/`,
`pulse_doppler/`, `beamforming/`, `detection/` and `sar/`. SAR separates checked
range compression, backprojection, autofocus and setup from preliminary `two_leg/`
formation and `acquisition/` preparation. `c_api/` implements checked entry points;
shared private helpers stay under `detail/curf_internal/`.

The [callable API map](../../docs/api/callable-domains.md) describes the
public processing and native signal interfaces.

`curf_processing` supplies checked public profiles. `curf_dsp` and `curf_sar`
retain private in-tree interfaces and shared runtime symbols for shipped plug-ins;
their algorithm headers/SDK targets are not installed/exported. Taper and raw-I/O
reference records have their own public interfaces. CPU FFT and the
shared compact planner remain private support, with distinct resource owners.

`fmcw/privatekernels.cuh` retains its third-party attribution and accompanying
[Apache 2.0 license](../../LICENSE); both ship under `share/licenses/cuRF/dsp/`.

See the [DSP implementation guide](../../docs/plugins/dsp.md) and
[official processing guides](../../docs/processing/README.md).
