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
`<install-prefix>/include/curf/radio/`.

## Layout

- `include/curf/radio/`: public headers and device math (`.cuh`).
- `src/`: the library sources (`definitions.cpp`, `phase_codes.cpp`, `stepped_fm.cpp`,
  `fmcw_timeline.cpp`, `taper.cpp`, `processing.cpp`, `receiver_effect.cpp`).

## Documentation

- [Library page](../../../docs/plugins/radio.md)
- [Antenna and propagation](../../../docs/physics/antenna-and-propagation.md)
- [Receiver hardware](../../../docs/physics/receiver-hardware.md)
- [Model author guide](../../../docs/extending/model-author-guide.md)
