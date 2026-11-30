<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# radio

This directory contains the radio-side code that several plug-ins and extensions share: array
geometry, phase codes, stepped-FM and FMCW ramp laws and schedules, tapers, receiver-effect
checks, receive gates and the device-callable antenna, propagation and ramp-phase math. It
registers no stage or model. It builds the shared library `curf_radio` (target
`cuRF::radio`), installed as `<install-prefix>/lib/libcurf_radio.so`, with its headers under
`<install-prefix>/include/curf/simulation/radio/`.

## Layout

- [`include/curf/simulation/radio/`](../../../include/curf/simulation/radio) at repository root: public headers and device math (`.cuh`).
- `src/`: the library sources (`definitions.cpp`, `phase_codes.cpp`, `stepped_fm.cpp`,
  `fmcw_timeline.cpp`, `processing.cpp`, `receiver_effect.cpp`).

## Documentation

- [Library page](../../../docs/reference/simulation/radio-library.md)
- [Antenna and propagation](../../../docs/explanation/simulation/physics/antenna-and-propagation.md)
- [Receiver hardware](../../../docs/explanation/simulation/physics/receiver-hardware.md)
- [Model author guide](../../../docs/how-to/simulation/plugins/write-a-model.md)
