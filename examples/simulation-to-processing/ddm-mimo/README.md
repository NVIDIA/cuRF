<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
SPDX-License-Identifier: Apache-2.0
-->

# Replay a simulated FMCW DDM capture

See [Standalone FMCW DDM reference](../../../docs/reference/core/ddm.md) for input layouts and execution constraints.

The example simulates a moving point with two TX and two RX elements, then
replays raw IQ through the installed C++ processing API. It reports range,
radial velocity, and relative complex response across the four virtual
channels. Linear codes use explicit offsets and initial phases. Nonlinear
codes use an authored TX-major phase table.

Set `SDK` to an installed Simulation-enabled SDK. The replay executable
uses only the Core component and CUDA. The driver needs Python and NumPy. Run from the repository root:

```bash
cmake -S examples/simulation-to-processing/ddm-mimo -B build/ddm-example \
  -DCMAKE_PREFIX_PATH="$SDK"
cmake --build build/ddm-example
python3 examples/simulation-to-processing/ddm-mimo/demo.py \
  --sdk "$SDK" --replay build/ddm-example/ddm_replay \
  --output build/ddm-example/run-1 --triangle
```

Choose a fresh output path for every run. Each generated scenario and its
capture are kept together. The driver checks frame coverage and reads
authored codes and array geometry from the DDM sidecar. It reads carrier,
slope, sample rate and cadence from the scenario. With `--triangle`, the
third run selects only up ramps by collection-relative parity. Each
triangle pair contributes one code sample to a Doppler FFT.

Replay conjugates native dechirped IQ, applies range and centered Doppler
FFTs, explicitly selects band separation or full-axis correlation, then
assembles the virtual array. In the linear case the target is in the
usable, unambiguous band. An analytic two-leg echo model checks native IQ
before processing. A separate NumPy reference checks peak location and
per-channel complex values after processing. The script exits nonzero when
either comparison fails.
