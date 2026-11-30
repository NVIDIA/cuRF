<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Configuration checks

These checks cover the configuration library (`cuRF::config`): validation
and normalization of parameters, the exported JSON schema and the export of the
generated Python authoring source. They are host checks and produce no physics output.

- `config.validation` is registered with CTest when the SDK is configured with
  `CURF_BUILD_TESTS=ON` and `CURF_BUILD_SIMULATOR=ON`. Build `curf_config_test` and run
  `ctest --test-dir <build> -R '^config.validation$' --output-on-failure`.
- `config.copy_params` and `config.param_tree` are registered with CTest beside
  it (executables `curf_config_copy_test` and `curf_config_tree_test`).
- No test builds a project against the installed `cuRF::config` target or
  compiles a source that includes both the configuration definition and the
  contract forward declaration of `curf::Params`.
- No test executes the generated Python authoring source; `config.validation`
  checks only that `pydantic_source` exports it and refuses an invalid name.

`config.validation` covers typed defaults, strict quoted scalars, quantity
dimensions, power/amplitude gain distinction, unit conversion, recursive unknown
and duplicate keys, enum/range/list/union errors, schema validity, integer
boundaries, finite values, useful paths, parser depth bounds, deterministic JSON,
output limits and failure output preservation. Further cases cover tagged
quantity maps, finite high-power dBm conversion, export bounds on an existing
document, cyclic aliases and exact alias expansion bounds, numeric enums, exact
integer intervals above 2^53 and nested defaults. Its fixture
schema is a representative infrastructure case, not a pipeline preset or a
physical acceptance case. No physics golden output is produced.

`config.copy_params` covers `copy_params`: a round trip of every kind, field
order, equality with `parse_yaml_tree` for the same content, each refusal with
its status code and path, the depth, node and string limits, and an untouched
output on failure. It also checks that `normalize_params` and
`normalize_authored_params` give identical documents for plain values on the
fixture schema, that only the latter converts quantities, and that
`config::detail::yaml_use_count` moves only for the YAML entry points.
`config.param_tree` covers `ParamTree`: the kind each constructor produces,
`set`, `push` and `find`, deep copies and moves, the documented conversion of a
non-object or non-list, the borrowed view and its use with `copy_params`,
`validate_params` and `normalize_params`, and conversion from `Params`.
