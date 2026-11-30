<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Validation

This directory contains the accuracy metrics that validation cases use to compare a candidate
result with a reference: absolute and relative L2 error, maximum absolute error and signal-to-error
ratio, with an optional fixed or fitted complex scale. The functions take dense host data and
apply no acceptance threshold; the calling test decides pass or fail. It builds the shared library
`curf_validation` (target `cuRF::validation`), installed as
`<install-prefix>/lib/libcurf_validation.so`. The public header is
`<curf/validation/comparison.hpp>`.

## Layout

- `include/curf/validation/`: the public header `comparison.hpp`.
- `src/`: implementation (`comparison.cpp`).

## Documentation

- [Validation](../../../docs/explanation/simulation/validation.md): what was validated, against what and by which test.
- [Conventions](../../../docs/reference/simulation/conventions.md)
