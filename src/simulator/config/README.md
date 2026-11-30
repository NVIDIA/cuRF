<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Config

This directory contains the parameter system shared by the runtime and every plug-in. A plug-in
describes each stage and model parameter with a `ParamSchema`; the library validates values
against it, parses YAML with units into SI-normalized documents, applies dot-path overrides and
exports JSON Schema and Pydantic source. It builds the shared library `curf_config` (target
`cuRF::config`), installed as `<install-prefix>/lib/libcurf_config.so`.

## Layout

- [`include/curf/simulator/config/`](../../../include/curf/simulator/config) at repository root: public headers (`schema.hpp` schemas and the config API,
  `params.hpp` parameter accessors and literal builders, `tree.hpp` the owning `ParamTree`).
- `src/`: implementation (`schema.cpp`).

## Building parameters in code

A caller that does not start from YAML text builds its parameters in memory:

- `ParamTree` (`tree.hpp`) is an owning, ordered value tree: typed scalars, lists with `push`
  and objects (ordered maps) with `set`, which replaces an existing key in place. `view()`
  returns the borrowed `Params` the config API reads; it stays valid until the tree is next
  modified or destroyed. The header is inline, so its container exceptions stay in the caller.
- `config::copy_params` deep-copies a `Params` tree into a new `Document` without a schema, unit
  handling or YAML. It applies the same input checks and `Limits` as `parse_yaml_tree`, except
  `max_input_bytes`, which does not apply since there is no text; the copy of a
  `parse_yaml_tree` root equals that root.
- `config::normalize_params` validates SI values against a schema and applies defaults, as
  `normalize_authored_params` does for authored values; it refuses quantity strings and
  `{value, unit}` objects.
- `config::detail::yaml_use_count()` counts calls into the YAML-reading entry points
  (`parse_yaml`, `parse_yaml_tree`, `normalize_authored_params`, `override_yaml`), so tests can
  show that a path does no YAML work.

## Documentation

- [Scenario and pipeline reference](../../../docs/reference/simulation/scenario.md): the config format and the units accepted.
- [Command-line reference](../../../docs/reference/simulation/cli.md): `--describe`, `--validate` and overrides.
- [Conventions](../../../docs/reference/simulation/conventions.md)
- [Stage author guide](../../../docs/how-to/simulation/plugins/write-a-stage.md): declaring a schema.
- [Model author guide](../../../docs/how-to/simulation/plugins/write-a-model.md)
