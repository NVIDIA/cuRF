<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Process a pulse-Doppler dwell

This example generates a delayed Barker-13 return across 16 pulses. It uses checked
pulse compression, centered Doppler FFT, and cuRF physical axes to recover range
and signed velocity. Read `main.cpp` to see how to pass caller-owned CUDA storage
through DLPack descriptors and check the pulse-compression reference status.

## Build and run

You need an installed cuRF Core SDK, CMake 3.30 or newer, a C++20
compiler, CUDA Toolkit 13.x, and a CUDA GPU. The input is generated in the
program.

From the checkout root, set `SDK` to the SDK install prefix and run:

```bash
cmake -S examples/core/pulse-doppler -B build/example-pulse-doppler -DCMAKE_PREFIX_PATH="$SDK"
cmake --build build/example-pulse-doppler
build/example-pulse-doppler/pulse_doppler
```

For the installed source, use
`$SDK/share/curf/examples/core/pulse-doppler` as the CMake source directory.
To experiment, copy that directory to a writable location and use the copy as
the CMake source directory.

Expect:

```text
Range 149.90 m, Doppler -187.50 Hz, radial velocity +2.81 m/s
```

The program checks the peak bins and physical coordinates against its generated
input and exits nonzero if they disagree.

Set `lag` to any value from 0 to 51 (it is 12) or `doppler_bin` to any value from -8 to 7 (it
is -3), then rebuild and run.

For details, see the [range–Doppler workflow](../../../docs/how-to/core/pulse-doppler.md),
the [Core API reference](../../../docs/reference/core/pulse-doppler.md),
and the [CMake integration guide](../../../docs/how-to/install/use-from-cmake.md).
