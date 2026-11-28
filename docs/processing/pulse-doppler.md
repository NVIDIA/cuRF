<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Conventional pulse compression and Doppler

Include `curf/signal/pulse_compression.h` from C or
`curf/signal/pulse_compression.hpp` from C++. Link the processing component.
The checked C++ functions accept the shared tensor adapters, including optional MatX inputs and
outputs. The simulator example [Pulse-Doppler processing](../../examples/embedded-simulator/pulse-doppler/README.md)
borrows a device dwell and composes the calls.

## Pulse compression

Pass complex samples and a sampled, unconjugated complex reference at matching float32 or float64
component precision. The first reference sample defines lag zero. For each independent input
window, the operator computes `sum_m x[k+m] * conj(reference[m])` with zero extension outside
that window.

| Mode | Lags for input length N and reference length M |
| --- | --- |
| `input_length` (default) | 0 through N-1 |
| `full` | -(M-1) through N-1 |
| `valid` | 0 through N-M, requires N >= M |

The processing axis accepts negative indexing and defaults to the last axis in the C++ convenience
call. A rank-one reference is shared across all windows. A same-rank reference puts the samples on
the selected axis and broadcasts singleton extents over the other axes. The implementation uses
one reference FFT per distinct row within a functional call. Repeat calls recompute those FFTs.
Separate pulse and channel windows stay independent. For continuous input, include M-1 samples
to the right of each requested output interval, except at the true end of the recording. The
caller selects the wanted lags and supplies any neighboring samples.

The default `none` normalization gives peak `A*E` for a fully captured matching echo
`A*reference`, where `E=sum(abs(reference)^2)`. `unit_energy` gives `A*sqrt(E)`,
and `unit_peak` gives `A`. A zero-energy reference is valid with `none`. Nonfinite reference
components and invalid normalization produce an explicit status and zero the affected output.
A successful call reports submission. Observe the status after stream completion.

Status is caller-owned uint32 storage with the reference shape after removing the fast-time axis.
A shared rank-one reference queries scalar status and accepts a scalar or one-element vector. Broadcast windows use the status of their shared reference row. Both processing
axes must be positive. Empty input batches produce empty output and still validate any nonempty
reference. The host-only
requirements query describes both allocations. Input and outputs follow the
[separated-positive-stride rule](tensors.md#checked-f1-stride-rule). Outputs must be disjoint from
each other and from the inputs. The FFT length and number of rows must fit signed 32-bit cuFFT plan
dimensions. Scratch scales with the padded samples across input rows and distinct reference rows.
The valid crop requires at least N FFT samples. The other modes require N+M-1. The execution
length rounds up to a size factored by 2, 3, 5, and 7 when one fits. Functional compression is eager and
reports capture as unsupported. The simulator prepares its own reference across blocks.

## Prepared references and graph replay

Use the optional C++ `PreparedPulseCompression<T>` class or C
`curf_prepared_pulse_compression` handle for repeated bursts. Creation binds the input shape,
strides, processing axis, precision, crop, normalization, CUDA context and stream. Input
metadata can describe a tensor without payload storage. Creation completes the reference
validation and transform before returning. The reference and its descriptors can then be
released. The functional requirements query sizes output and status for both routes.

Call `run` eagerly and complete the creation stream before capture. Capture fixes the addresses
and layouts passed to `run`. The received values at those addresses can change between launches.
Use the creation stream for replay and serialize submissions and owner calls. Release graph
executables and clones, then call `wait_for_graph_retirement()` before returning to eager use
or recording another graph. Call `close()` for synchronous teardown before resetting the
device or destroying the context. If graph references are still live, close reports an error
and preserves the handle. The handle can be
relinquished while the graph is live. The graph retains coefficients, scratch and the cuFFT
plan through retirement, and the caller retains input, output and status storage.

## Doppler and physical axes

Compose [clutter filtering and Doppler FFT](spectral.md) along the uniform pulse axis. Single and
double delay cancellation reduce the pulse count by one and two respectively. Retain the alignment
of the contributing pulses in any later phase model. For a convention using the latest
contributing pulse as the output timestamp, the first output starts one or two PRIs later.
A generated or supplied Doppler analysis window is a separate operation.

Use `curf/coordinates/pulsed_axes.h` or its C++ counterpart for Doppler frequency and pulsed
range. The frequency helper uses explicit PRI and the DFT's natural or centered signed bins,
including negative even-length Nyquist. The range helper computes
`c * (first_delay_s + k / sample_rate_hz) / 2` for a monostatic round trip. Include the receive
origin minus the reference origin and subtract `(M-1)/sample_rate_hz` for the full crop. Reuse
the existing velocity axis, whose positive direction is receding under the supported I/Q
convention. FFT padding changes bin spacing. Intrinsic resolution still follows the underlying
waveform bandwidth and coherent observation duration.

## Qualification

The local eager checks use Linux aarch64, NVIDIA GB10, CUDA 13.0.88, GCC 13, MatX 1.1.0,
and CCCL 3.3.4. Small deterministic correlation fixtures use absolute error budgets of
`2e-5` for float32 and `1e-12` for float64. The installed example requires its range and signed
velocity peaks to match target truth within one bin. Independent DFT checks exercise the retained
pulse count and phase after single and double delay cancellation. The installed C11, C++20,
CUDA-host, and mixed MatX consumers use the same functional path. Compute Sanitizer checks memory,
races, initialization, and synchronization on the independent fixtures. The simulator's existing
CPI, window, and re-arm tests cover its published crop, gain, axes, and reference replacement.

First use of a new FFT shape can incur substantial cuFFT planning latency. Repeated calls also
transform the supplied reference each time. The
[diagnostic benchmark](../../tests/processing/benchmarks/README.md#conventional-pulse-compression)
reports setup-sensitive and warm measurements for several burst sizes. Measurements on GB10 are
local diagnostics. The benchmark compares functional and prepared calls on the same workload.
Cross-platform timing remains open.

## Finite spectral weighting

Pass `PulseWeighting` to the checked C++ functional or prepared forms, or use
`curf_pulse_weighting` and the corresponding weighted C exports. Explicitly choose a
tap count at least as long as the sampled reference. Generated weighting uses a
`WindowSpec`, explicit sample rate and a nonwrapping closed baseband interval.
The design grid is the next power of two covering both eight times the tap count
and `ceil(256 / normalized_band_width)`. Even grids place Nyquist on the negative
edge. The selected bins receive the symmetric window in increasing-frequency order.
Coefficients outside the declared band are zero.

Supplied real finite weights choose the grid by their axis extent and declare natural
or centered ordering. The weight component precision matches the sample component
precision. The supplied grid samples a periodic spectrum. Its inverse DFT can wrap
time-domain tails back into the retained support even when the grid covers all taps.
For a smooth target spectrum, sample it on a finer grid and compare the retained taps
or response across grid refinements to check for wraparound error. Reference and weight
views broadcast independently over the other axes.
The status tensor describes their broadcast batch, using a scalar when both are
shared rank-one inputs. Nonfinite design values and unusable normalization are
reported per filter. A failed filter produces zero output for its affected rows.

For a reference length M and explicit tap count L, the retained coefficient support
begins at `1 - M - floor((L-M)/2)`. The weighted requirements query reports the first
output lag for the chosen mode. Set the physical range-axis delay to the acquisition
origin minus the reference origin plus that lag divided by sample rate. A continuous
recording needs L−1 overlap samples for valid block processing. The weighted energy
and peak normalizations use the realized finite filter. Peak normalization uses its
complex response to the original reference at lag zero.

Design uses a separate double-complex FFT in batches of up to 32 filter rows, targeting
at most 8 MiB for the batched spectra and admitting at least one row for any supported grid.
When a single reference is shared across varying weights, design computes its forward FFT
once and keeps one extra spectrum of G double-complex values. The batch reuses its cuFFT
workspace. Its size depends on the grid and batch shape. Temporary retained coefficients
still scale with the number of distinct reference and weight pairs times the tap count.
Execution uses the D1 plan and layout rules.
The functional path designs on each call. Prepared creation completes design on its
creation stream and owns the resulting spectrum and status. For either prepared form,
`requirements()` and `first_lag()` read immutable metadata on the host. Follow the same warm-up,
graph retirement, and synchronous close rules as unweighted preparation.

The Hamming design study establishes starting points for its tested LFM and phase-code
profiles. It does not establish a universal tap count or a sidelobe guarantee for an
arbitrary waveform or window. The installed example shows the measured trade-off for
both waveform families.
