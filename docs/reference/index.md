<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Reference

These pages list every option, key, interface and limit. Use them to look something up; the
[how-to guides](../how-to/index.md) show how the pieces are used together.

## Shared

- [API reference](api/index.md): which library and header holds each public declaration.
- [Callable API map](api/callable-domains.md): the domain targets, headers and the boundaries
  between them.
- [Build options](build-options.md): every CMake option, what configure checks and the install
  layout.
- [Shared conventions](conventions.md) cover units, frames, and the FMCW sign boundary.
- [Glossary](glossary.md) defines terms used in both components.

## Simulation

- [Common API](simulation/common-api.md) covers leases, streams, tensors, and random numbers.
- [Simulation conventions](simulation/conventions.md) cover native timing, phase, and layouts.
- [`curf-run`](simulation/cli.md): every option, exit code and message, and how plug-ins are
  loaded.
- [Scenario and pipeline configuration](simulation/scenario.md): every key of a pipeline
  config, a scenario and the run context.
- [Simulator configuration](simulation/simulator-config.md): every `curf::Simulator` input,
  with units, defaults and typical values.
- [Embedded dwell contracts](simulation/embedded-dwells.md) cover lifecycle, ownership, and errors.
- [Contracts](simulation/contracts.md): the data blocks passed between stages, field by field.
- [`curf-bake-scatterers`](simulation/curf-bake-scatterers.md): every option, the output line
  and the exit codes of the tool that bakes a mesh into a scatterer table.
- [Scatterer table file format](simulation/scatterer-table-format.md): the file of baked
  scattering centers, byte by byte, for tools that write tables.
- [Callable radio library](simulation/radio-library.md)
- [Shipped plug-ins](simulation/plugins/index.md): what each plug-in registers, its parameters,
  costs and limits.
- [Limitations](simulation/limitations.md): every known limit and where it is explained.

## Core SDK

- [Callable processing](core/index.md): the C11/DLPack and checked C++ processing
  functions: foundation, tensors, pulse-Doppler, spectral, array processing, SAR and CPHD.
