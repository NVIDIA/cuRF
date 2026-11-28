<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# curf-run

This directory contains the source of the `curf-run` command. The CMake target is
`curf_run` and the installed executable is `<install-prefix>/bin/curf-run`. The command
loads plug-ins, validates and runs a scenario or pipeline file, lists and describes the registered
stage and model types and applies parameter overrides. It links the runtime and scenario libraries.

## Layout

- `main.cpp`: argument parsing and the run loop (the whole tool).

## Documentation

- [Command-line reference](../../docs/cli-reference.md): every option.
- [Getting started](../../docs/getting-started.md): build, install and run one scenario.
- [Scenario and pipeline reference](../../docs/scenario-reference.md)
- [Examples](../../docs/examples.md)
