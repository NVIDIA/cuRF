<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Contracts

This directory contains the data blocks that stages exchange, the stage and model interfaces, and
the structural validation of both. It builds the shared library `curf_contracts` (target
`cuRF::contracts`), installed as `<install-prefix>/lib/libcurf_contracts.so`. Scalar types,
tensors and allocation come from `core/`. The runtime owns the tensors and leases that the blocks
borrow.

## Layout

- `include/curf/contracts/`: public headers (`data.hpp` blocks, `interfaces.hpp` and `stage.hpp` interfaces, `validation.hpp`, `conventions.hpp`, `timeline_span.hpp`).
- `src/`: validation and convention helpers (`validation.cpp`, `conventions.cpp`, `interfaces.cpp`).

## Documentation

- [Contracts](../../../docs/contracts.md): every data block, field by field.
- [Conventions](../../../docs/conventions.md): frames, units, phase, polarization and array layouts.
- [Architecture](../../../docs/architecture.md): stages, models and how blocks flow between them.
- [Stage author guide](../../../docs/extending/stage-author-guide.md)
- [Model author guide](../../../docs/extending/model-author-guide.md)
