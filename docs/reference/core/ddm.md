<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
SPDX-License-Identifier: Apache-2.0
-->

# Standalone FMCW DDM processing

The C11 API is in `curf/signal/ddm.h` and the checked C++20 API is
in `curf/signal/ddm.hpp`. Operations accept complex64 and complex128 DLPack
tensors, separated positive strides, byte offsets, caller-owned outputs,
and explicit CUDA streams. Inputs and outputs must use disjoint storage.
Sizing calls inspect metadata and never touch sample payloads.

| Operation | Input | Result |
| --- | --- | --- |
| Generate Zadoff–Chu | Distinct host roots, each coprime to the code length | Host or CUDA complex samples in `[TX, code_length]` order |
| Demultiplex bands | Centered Doppler, explicit TX offsets and optional initial codes | Usable Doppler bins and an inserted TX axis |
| Fold power | Centered Doppler, explicit TX offsets and RX and Doppler axes | Real power summed over TX and RX on the reduced grid |
| Correlate codes | Centered Doppler and complex code samples `[TX,D]` | Full Doppler extent with an inserted TX axis |
| Gather snapshots | Centered `B+[RX,D,R]`, selections `B+[N,2]` in the reduced grid, explicit folds or principal interval | Samples `B+[N,V,L]`, validity `B+[N,L]`, device status `B` |

With Doppler extent `D`, TX count `M`, and guard count `G`,
`D` must be divisible by `M` and `W = D/M - G` must be positive. Each
offset maps to one distinct band origin in FFT order. For centered output
bin `o`, the source FFT-order bin is `band_origin + (o - floor(W/2)) modulo D`.
The guards sit between adjacent centered usable bands. The sizing result
gives `W` and the full-axis slice start `floor(D/2) - floor(W/2)`.
Folded power reports `M * RX` nominal contributions. Statistical effective
looks require separate calibration. Floating-point sums can round differently
across implementations. Compare power with a numerical tolerance and check
threshold decisions separately.

Correlation computes `ifft(fft(Y) * conj(code[(-p) mod D]))` with backward FFT
normalization. The inverse contributes `1/D` and there is no additional
code-energy normalization. Sparse gathering adds the supplied ambiguity fold
to each physical TX's band index modulo `M`, applies that physical TX's
conjugated initial code, then uses the selected virtual-channel assembly.
Use the same fold for every look associated with the selection. Device
counts restrict access to the active prefix. Invalid counts, selections and
folds use the shared snapshot status. Boundary masking uses look validity.

Folded power supports CUDA Graph capture. Dense demultiplexing and sparse
execution with a prepared `VirtualChannelAssembly` also support capture
with up to 512 transmitters. Those paths pass the band map in launch
arguments. Larger band maps use an eager upload. Functional sparse gathering
builds and uploads its geometry map. Keep prepared geometry, payloads, and
outputs alive through dependent work and captured graph execution.

Correlation uses the shared per-context FFT plan cache and tiles independent
Doppler lines. The two packed sample buffers together target 32 MiB,
excluding cuFFT workspace. A single Doppler line is the minimum tile.
Correlation submits work on the supplied stream and retires scratch in
stream order. The current correlation entry point requires eager
execution. Code samples are read on each call, including when the caller
reuses the same address. CUDA code generation stages all roots in one upload, then scatters into a
strided output if needed. It waits once for host staging to retire. Empty
correlation and sparse payloads may be captured because they skip plan
creation and map upload. Sparse calls still initialize device status.

The [capture replay example](../../../examples/simulation-to-processing/ddm-mimo/README.md)
shows how to conjugate native simulator IQ before the spectral and conditioning FFTs, supply the
authored code data and assemble virtual channels.
