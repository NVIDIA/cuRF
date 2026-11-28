<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# simulation

This directory contains the common signal chain of the SDK: the stages that turn a scene into
received samples and images, and the models they bind (scene and target models, platform motion,
timelines and waveforms, antennas and propagation, receiver effects and the SAR reference).
Pulse-Doppler, FMCW and SAR scenarios all run through it. It builds the shared library
`curf_simulation` (target `cuRF::simulation`, installed as
`<install-prefix>/lib/libcurf_simulation.so`) and the plug-in `curf_simulation_plugin`
(`<install-prefix>/lib/curf/plugins/libcurf_simulation_plugin.so`, plug-in name
`curf.simulation`).

## Layout

- `include/curf/scene/`: public headers of the simulation library (scene models, Swerling and
  forward-scatter RCS).
- `common/`: model registration, model schemas and shared model helpers.
- `scene/`: point scenes, Swerling and forward-scatter RCS, array geometry.
- `radio/`: antennas, propagation, waveforms, timelines, the signal reference, platform and
  seakeeping motion.
- `synthesis/`: the schedule, scatter and synthesize stages and the signal synthesizer.
- `receiver/`: the receive stage and the receiver effects.
- `sar/`: SAR image formation, the SAR reference profile and the matched reference.
- `io/`: the raw writer and the block writer stage.
- `plugin_entry.cpp`: plug-in entry point.

## Documentation

- [Plug-in page](../../../../docs/plugins/simulation.md)
- [Signal synthesis](../../../../docs/physics/signal-synthesis.md)
- [Waveforms and processing](../../../../docs/physics/waveforms-and-processing.md)
- [SAR imaging](../../../../docs/physics/sar-imaging.md)
- [Bistatic geometry](../../../../docs/physics/bistatic.md)
- [Antenna and propagation](../../../../docs/physics/antenna-and-propagation.md)
- [Receiver hardware](../../../../docs/physics/receiver-hardware.md)
- [Ship motion and ship-sea interaction](../../../../docs/physics/ship-motion-and-ship-sea.md)
