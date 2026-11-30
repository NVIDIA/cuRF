<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# cuRF

cuRF provides GPU-accelerated radar signal processing and simulation with C and C++
interfaces. See the [component architecture](explanation/components.md) to choose an interface.

## Core SDK

Process application-owned radar data with the checked C11/DLPack API or its C++20
wrappers. Operations cover pulse compression, range–Doppler processing, beamforming,
angle estimation, detection, and SAR imaging. Optional components support CPHD and SICD.
An installed application that links only `cuRF::core` needs only the CUDA Toolkit
for CMake dependency discovery.

Start with [your first GPU buffer](how-to/core/pass-your-own-data.md).
Use the [Core reference](reference/core/index.md) to look up an API or contract.

## Simulation

Generate radar IQ from scenes and waveforms. C++ applications can call the physics
libraries directly. The optional simulator runtime adds scenario execution, plug-ins,
and the embedded Simulator.

Start by [running a scenario](tutorials/simulation/first-scenario.md).
See [Embed the simulator](how-to/simulation/embed-the-simulator.md) when
you are ready to drive the simulator from C++.

## Browse the documentation

- [Tutorials](tutorials/index.md) take you from setup to a working result.
- [How-to guides](how-to/index.md) cover installation and common tasks.
- [Reference](reference/index.md) covers API contracts, conventions, and configuration.
- [API reference](reference/api/index.md) leads to public C and C++ declarations.
- [Explanation](explanation/index.md) covers architecture, physics, and qualification.

## License and notices

cuRF is distributed under the [Apache 2.0 license](../LICENSE). See the
[NOTICE file](../NOTICE), [third-party notices](../third_party/notices), and
[DLPack license](../third_party/dlpack/LICENSE). The
[SARkit fixture license](../tests/processing/fixtures/cphd/LICENSE.txt) and
[ship-wake imagery attribution](../examples/simulation/scenarios/maritime/wake-sar/study/reference_imagery/sources.json)
apply to those materials.
