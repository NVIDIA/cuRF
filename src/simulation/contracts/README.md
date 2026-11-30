<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Contracts

This directory contains the data blocks that stages exchange, the stage and model interfaces, and
the structural validation of both. It builds the shared library `curf_contracts` (target
`cuRF::contracts`), installed as `<install-prefix>/lib/libcurf_contracts.so`. Scalar types,
tensors and allocation come from `src/common/`. The runtime owns the tensors and leases that the blocks
borrow.

## Layout

- Public contracts live in the [Simulation headers](../../../include/curf/simulation), [stage interfaces](../../../include/curf/simulator/stage.hpp), and [signal data blocks](../../../include/curf/signal/data.hpp).
- This directory holds the validation and convention helpers (`validation.cpp`, `conventions.cpp`, `interfaces.cpp`).

## Documentation

- [Contracts](../../../docs/reference/simulation/contracts.md): every data block, field by field.
- [Conventions](../../../docs/reference/simulation/conventions.md): frames, units, phase, polarization and array layouts.
- [Architecture](../../../docs/explanation/simulation/architecture.md): stages, models and how blocks flow between them.
- [Stage author guide](../../../docs/how-to/simulation/plugins/write-a-stage.md)
- [Model author guide](../../../docs/how-to/simulation/plugins/write-a-model.md)
