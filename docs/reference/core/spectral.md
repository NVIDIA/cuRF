<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Independent spectral stages

The checked C API in `curf/signal/spectral.h` and C++ API in
`curf/signal/spectral.hpp` implement independent spectrum, range and Doppler stages.
They share one private numerical path with simulator FFT output math.
The [spectral and conditioning qualification summary](../../explanation/core/spectral-and-conditioning-qualification.md)
describes the qualified coverage and limits. Conditioning, physical axes and notch
have their own documented profiles and qualification limits.

## Operations and defaults

| Operation | Processing axis | Default output and controls |
| --- | --- | --- |
| `windowed_spectrum<T>` | Explicit, including negative indices | Natural length, no window, backward normalization, uncentered |
| `range_fft<T>` | Last; rank-one input is supported | Same defaults; no dechirping, conditioning or physical labels |
| `doppler_fft<T>` | Second-last in short forms; explicit in full forms | Complex input, centered output, otherwise same defaults |

Float and double are component precision. Complex input produces N complex bins;
real input produces floor(N/2)+1 bins. Centered real half spectra are rejected.
FFT length zero selects the input axis extent; positive lengths must not truncate.
Forward DFT uses exp(-i*2*pi*k*n/N). Backward leaves forward output unscaled,
forward divides by N, and ortho divides by sqrt(N). Centering is fftshift,
including its odd-length ordering. Real spectra have no implicit factor of two.

Generated-window and supplied-tap overloads are distinct. Taps match the unpadded
extent, multiply before zero padding, and retain their supplied scale. Generated
windows use the shared window family/normalization controls. The C full form
rejects simultaneous supplied taps and a non-NONE generated window.

Each stage has a metadata-only requirements query. It returns compact allocation
guidance using the existing two-pass caller-shape protocol; it does not allocate
primary outputs, inspect device values or call CUDA. Query failure preserves
caller records and shape storage. Supplied dtype, shape and strides are validated.

## Layout and execution

New spectral stages accept arbitrary logical rank, separated positive strides,
offsets and independent batch dimensions. Singleton dimensions are retained in
the public shape. Runtime indexing elides them only for addressing. Negative
strides and overlapping writable views are not supported. Input/output and
coefficient/output overlap are rejected. Processing axes are nonempty; empty
independent batches produce empty output. FFT length and flattened batch each
must fit INT_MAX; logical counts and byte spans use checked 64-bit arithmetic.

Execution packs windowed/padded rows into compact storage, applies the existing
compact cuFFT plan, then scatters scaled/ordered complex output into the
caller view. Scratch includes packed input, complex output, alignment padding and
the backend-reported FFT workspace. This path currently packs even compact input;
no zero-copy or allocation-free steady-state promise is made. Caller storage and
streams remain borrowed through queued use. MatX remains a private dependency
for ordinary C/C++ consumers.

## Relationship to SAR workloads

Spectral stages reuse the shared window generation/normalization, context-scoped
resource cache and compact cuFFT planner used by SAR. The FFT plan
key includes transform type, length and batch count. C2C/Z2Z execution direction
is selected per call; real-half R2C/D2Z signatures remain distinct. Existing
completion events and graph-retained lanes govern cross-stream reuse.

The operations retain separate signal conventions. FMCW stages perform the
forward DFT with the explicit normalization and ordinary FFT ordering above.
Checked SAR range compression performs an inverse transform centered at MatX's
geometric sample coordinate `(N-1)/2`, including its even-length half-bin phase.
The simulator's private SAR preparation retains its integer-bin axis. Sharing
windows/planning does not transfer those SAR phase ramps into FMCW output.
Spectral and conditioning's arbitrary-rank layouts also leave the existing SAR rank limits intact.

Backprojection remains in the SAR architecture: standard midpoint routes use
upstream MatX, and checked/simulator explicit Tx/Rx routes share the prepared
submission boundary in `libcurf_sar`. Spectral and conditioning adds no formation route or public
backprojection resource owner. Driver lookups use the common lazy runtime
interface so processing libraries retain host-without-driver loading support.

`curf.spectral` independently checks float/double forward and SAR inverse
DFTs together, including odd/even padded lengths, matching plan signatures on
different streams, changed borrowed taps, and both eager/captured execution.

## Capture

Warm and complete the exact compact FFT signature on the same stream before
capture. Fixed metadata, scalar controls and addresses are captured; samples and
supplied taps can change through ordered writes. Generate windows before capture
and supply their device tensors. Plans use the existing graph-retained resource
lanes; captured scratch uses graph allocation/free nodes. At most sixteen live
FFT plan lanes are admitted by the existing resource profile. Generated-window
capture and unprepared FFT signatures are rejected. Graph cloning is outside this
spectral qualification because this path captures allocation nodes.

The [spectral qualification summary](../../explanation/core/spectral-and-conditioning-qualification.md)
describes the qualified coverage and limits.

See [windows and conditioning](windows-and-conditioning.md) for counted gains, power integration, and clutter suppression.
