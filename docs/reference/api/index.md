<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# cuRF SDK API reference

Use the Markdown reference for contracts, numerical limits, YAML schemas, and conventions.
Use the generated Doxygen reference for exact public C and C++ declarations and headers.
Build `curf-api-docs` as described in the
[build options](../build-options.md), or browse the public headers from the
[callable API map](callable-domains.md).

For Simulation, see the
[Common API](../simulation/common-api.md), the [contracts](../simulation/contracts.md) for the data
blocks field by field, [writing a stage](../../how-to/simulation/plugins/write-a-stage.md) and
[writing a model](../../how-to/simulation/plugins/write-a-model.md) for plug-ins, and the
[conventions](../simulation/conventions.md) for frames, units and array layouts.

## Libraries

The [callable API map](callable-domains.md) lists the domain targets and headers.
`cuRF::common` and `cuRF::contracts` retain shared infrastructure and interface anchors;
`cuRF::coordinates`, `cuRF::signal`, `cuRF::io` and `cuRF::simulation` select callable
domains. The default optional simulator also provides `config`, `scenario`, `runtime`, plug-in
registration and the runner, and `cuRF::simulator`, whose one header
`curf/simulator/simulator.hpp` declares `curf::Simulator` and its value types in
`curf::sim` ([embedding the simulator](../../how-to/simulation/embed-the-simulator.md)).

## Reading the declarations

- Native functions use their documented `curf::Status`/diagnostic boundary. Checked C entry
  points return `curf_status` with optional diagnostics; their header-only C++ conveniences
  translate observed failure to exceptions and commonly return void. See the
  [processing foundation](../core/foundation.md).
- Names ending in a unit suffix (`_m`, `_s`, `_hz`, `_rad`, ...) carry that unit. A `TensorView`
  field note such as `f64 [W, 3]; m` gives its element type, shape and unit.
- Views and pointers in data blocks are borrowed from the message that carries them.
- Symbols in `detail` namespaces are implementation details and are not listed.

## Current contracts versus planned APIs

This generated reference describes actual public headers. The maintained Markdown
[Core SDK reference](../core/index.md) explains behavior and limits. Planned processing
families are not installed symbols until their headers ship.
