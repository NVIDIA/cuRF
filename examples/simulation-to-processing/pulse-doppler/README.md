<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Pulse-Doppler processing

This example simulates a Barker-13 dwell from a monostatic radar. It borrows the dwell's
device samples and calls checked pulse compression, Doppler FFT and the physical axis helpers
from the installed Core SDK. It prints the peak range, frequency and signed radial velocity
and checks the result against a target starting at 3,000 m and receding at 12 m/s.

Follow the [installed SDK build instructions](../../simulation/embedded/README.md#build-and-run), build the
`pulse_doppler` target, and run `build/example-embedded/pulse_doppler`. The example needs a
CUDA device and no external data. See the [processing guide](../../../docs/reference/core/pulse-doppler.md)
for correlation lags, reference status and axis conventions.

## Spectral weighting

Run the installed example with `--weighted-lfm` or `--weighted-phase-code` to compare
unweighted and Hamming-weighted range profiles at the measured Doppler peak. The example
prints power at the same range bins, normalized to each profile's peak, along with
peak sidelobe level and the number of bins above half power.

The broadband LFM case uses twice the 64-sample reference length as its explicit
starting point. The Barker-13 comparison uses 26 taps. These examples use explicitly
authored bands. Spectral tapering can improve the LFM response and broaden its mainlobe.
The same weighting can increase sidelobes for a phase code. The reported profiles let
you compare both effects while retaining the peak range and signed velocity check.

For application-owned samples, follow [Process pulsed or FMCW returns](../../../docs/how-to/core/pulse-doppler.md).
