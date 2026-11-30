<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# How processing profiles are qualified

Qualification describes a particular operation, precision, layout, and execution
route. For example, SAR backprojection offers backends that trade arithmetic and
approximation costs for throughput. When a backend needs a bound on its approximation,
the API documents the applicable geometry and error budget.

Choose the numerical profile alongside the resource profile. Workspace bounds,
supported strides, eager execution, prepared calls, and graph capture depend on the
operation. A test against an independent reference verifies the documented inputs
and outputs for its covered cases. Installed-consumer tests verify that the public
entry points and dependencies are usable in that configuration.

## What to compare when changing a profile

Start with the operation's documented requirements and its output conventions.
Then run the candidate route on the same data as a qualified reference. Compare
outputs within a tolerance appropriate to the precision and compare any
per-item status. Keep numerical behavior distinct from timing, workspace
consumption, and CUDA Graph admission. A successful eager comparison gives no
evidence about capture or the lifetime of resources retained by a prepared call.

Use the [qualification records](index.md) to find the evidence for each family,
the [Core reference](../../reference/core/index.md) for supported inputs
and resource contracts, and the [SAR source profile](source-release.md)
for the boundaries of the qualified SAR workflows.
