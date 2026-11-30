<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# simulation

This directory builds the runtime plug-in `curf_simulation_plugin` and its adapter library `curf_simulation` (exported as `cuRF::simulator_models`). Use `cuRF::simulation` for the separate callable physics library.

## Layout

Local `plugin_entry.cpp` registers the model and stage adapters. `common/`, `scene/`, `radio/`, `synthesis/`, `receiver/`, `sar/`, and `io/` hold those adapters. Shared scene, radio, receiver, and synthesis implementations live in [callable Simulation](../../../simulation). See the [callable scene headers](../../../../include/curf/simulation/scene) and [runtime model interfaces](../../../../include/curf/simulator/scene/models.hpp).

## Documentation

- [Plug-in page](../../../../docs/reference/simulation/plugins/simulation.md)
- [Signal synthesis](../../../../docs/explanation/simulation/physics/signal-synthesis.md)
- [Waveforms and processing](../../../../docs/explanation/simulation/physics/waveforms-and-processing.md)
- [SAR imaging](../../../../docs/explanation/simulation/physics/sar-imaging.md)
- [Bistatic geometry](../../../../docs/explanation/simulation/physics/bistatic.md)
- [Antenna and propagation](../../../../docs/explanation/simulation/physics/antenna-and-propagation.md)
- [Receiver hardware](../../../../docs/explanation/simulation/physics/receiver-hardware.md)
- [Ship motion and ship-sea interaction](../../../../docs/explanation/simulation/physics/ship-motion-and-ship-sea.md)
