<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Reference chirps and physical FMCW axes

The checked reference generator is in `curf/signal/reference_chirp.h` and
`.hpp`. Independent monostatic axis generators are in
`curf/coordinates/fmcw_axes.h` and `.hpp`. These operations implement the
reviewed F1 families without coupling physical interpretation to FFT execution.

## Reference generation

`generate_reference_chirp<T>(output, slope, sample_rate, stream)` generates
r[s] = exp(+i*pi*slope*(s/sample_rate)^2). The output is a positive-strided
complex float/double vector. Length determines the sample count; initial phase
and frequency are zero and amplitude is one. Slope must be finite and nonzero;
sample rate must be finite and positive. The explicit `host_execution{}` overload
writes CPU storage synchronously. A supplied external reference remains separate;
`dechirp` multiplies received samples by its conjugate without normalizing it.

## Physical labels

| Generator | Meaning |
| --- | --- |
| `generate_fmcw_range_axis<T>` with `complex_full` | N signed natural-order frequencies map to -c*f/(2*slope) |
| Same with `real_half` | floor(N/2)+1 nonnegative frequencies map to c*f/(2*abs(slope)) |
| `generate_velocity_axis<T>` | v=-c*f_d/(2*carrier), with positive velocity receding |

Range takes the explicit FFT length, sample rate, signed slope and spectrum
interpretation. Velocity takes carrier and slow-time interval; the output length
is the slow-time FFT length. Default velocity ordering is centered; an explicit
ordering selects natural bins. Natural even-length Nyquist is the negative bin.
All outputs are real float/double vectors. Carrier, interval and propagation speed
must be finite/positive; the default speed is exactly 299792458 m/s. Custom speed
is explicit. Per-channel/TX slow-time intervals come from callers; no MIMO schedule
or bistatic link geometry is inferred, and these helpers do not replace `MapAxes`.

Real-only IF composition requires the reviewed input model: isolated range-dominated
branches away from DC/Nyquist, no unknown IF offset and the stated motion approximation.
For positive chirp slope, conjugate retained real-range FFT coefficients before
Doppler/spatial processing; negative slope requires no conjugation. This retains
the raw real-FFT amplitude, with no factor of two. It is an explicit composition,
not a conversion performed by range FFT or the input reader.

## Queries, ownership and capture

All three generators have tensor-free metadata requirements queries with explicit
component precision at the C boundary. Queries validate scalar domains and return
compact allocation guidance without CUDA calls. Computed output representability
is checked during generation. Host preparation completes into temporary storage
before publication, so a computed-value failure does not publish a partial axis.

The GPU forms currently prepare on the host, upload into positive-strided CUDA or
managed storage, and wait on the supplied stream before retiring staging. They
are therefore eager-only and explicitly reject graph capture. Precompute invariant
references/axes and supply their device tensors to captured processing. This is
intentional host preparation, not a CPU fallback for FFT processing. Caller output
storage remains caller-owned. The host reference form accepts CPU output only.

Custom-speed C++ overloads require a floating-point speed argument so integer zero
and empty braces select stream forms unambiguously. The explicit host tag is deduced
for the same reason. Common, custom-speed, typed-stream, zero and brace calls have
compile-time coverage.

## Current evidence

`curf.fmcw_generation` checks float/double analytic phase, host/device agreement,
strided/offset output, singleton and odd/even lengths, both slope signs, signed
Nyquist, full/half interpretation, velocity ordering, requirements, invalid scalar
controls, representability failure and capture rejection. An independent real-IF
fixture composes range FFT, explicit slope-dependent conjugation and Doppler FFT
for approaching/receding targets and nonzero receive-channel phase. It checks
physical labels, complex phase and the unrepaired half-spectrum amplitude.

Strict C11 calls are exercised by `curf.spectral_c`. Current local environment:
GB10/aarch64, GCC 13, CUDA 13.0.88, MatX 1.1.0 and CCCL 3.3.4. The
[qualification record](f1-qualification.md) adds installed/relocated consumers,
H100/x86 CI and the resource/performance results.
