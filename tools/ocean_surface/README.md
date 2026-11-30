<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Ocean surface tools

Build the `curf_ocean_dump` and `curf_ocean_bench` CMake targets to get the
build-tree executables `ocean_dump` and `ocean_bench`. The dump tool samples
an ocean surface for rasters and statistics. The benchmark measures the
surface implementation. Use the
[ocean surface workflow](../../examples/simulation/tools/ocean-surface/README.md)
for build and run commands for the dump tool.

Both tools link the private [ocean surface core](../../src/simulation/ocean_surface)
and build with either value of `CURF_BUILD_SIMULATOR`. The dump tool also uses
[shared constants](../../include/curf/core/constants.hpp). The
[model reference](../../docs/reference/simulation/plugins/ocean_surface.md)
describes the configuration.

Benchmark invocation:

```text
ocean_bench SEA_STATE EXTENT_M SPACING_M on|off RANK POINTS_PER_TIME TIMES TIMES_PER_CALL
```
