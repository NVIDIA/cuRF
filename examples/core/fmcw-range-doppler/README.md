<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Form an FMCW range–Doppler map

This example generates a dechirped complex tone across 16 FMCW ramps. It uses
cuRF range and Doppler FFTs and the physical range and velocity axes. The
tone is authored with negative beat frequency for positive range on an up
ramp and negative slow-time frequency for receding motion. For external IQ,
check your capture's mixer sign before using these axes.

## Build and run

You need an installed cuRF Core SDK, CMake 3.30 or newer, a C++20
compiler, CUDA Toolkit 13.x, and a CUDA GPU. The input is generated in the
program.

From the checkout root, set `SDK` to the SDK install prefix and run:

```bash
cmake -S examples/core/fmcw-range-doppler -B build/example-fmcw-range-doppler -DCMAKE_PREFIX_PATH="$SDK"
cmake --build build/example-fmcw-range-doppler
build/example-fmcw-range-doppler/fmcw_range_doppler
```

For the installed source, use
`$SDK/share/curf/examples/core/fmcw-range-doppler` as the CMake source directory.
To experiment, copy that directory to a writable location and use the copy as
the CMake source directory.

Expect:

```text
Range 7.49 m, Doppler -3750.00 Hz, radial velocity +7.30 m/s
```

The program checks the peak bins and physical coordinates against its generated
input and exits nonzero if they disagree.

Set `beat_bin` to any value from -32 to 0 (it is -8) or `doppler_bin` to any value from -8 to
7 (it is -3), then rebuild and run. A beat bin of 0 gives zero range.

For details, see the [range–Doppler workflow](../../../docs/how-to/core/pulse-doppler.md),
the [Core API reference](../../../docs/reference/core/spectral.md),
and the [CMake integration guide](../../../docs/how-to/install/use-from-cmake.md).
