<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Covariance eigensystems and EFT source counting

The checked C11 and C++20 interfaces are in `curf/signal/eigensystem.h`
and `curf/signal/eigensystem.hpp`. Requirements queries inspect host
metadata and return compact output guidance, including optional eigenvectors
and collection status when requested.

## Hermitian decomposition

`covariance_eigendecompose` accepts complex `(..., C, C)` covariance in
caller channel order. It publishes real ascending eigenvalues `(..., C)`
and optional orthonormal eigenvector columns `(..., C, C)`. Supply the full
finite Hermitian matrix. The real difference and imaginary sum of every
mirrored pair must be within 64 component epsilons times the maximum
complex entry magnitude of that matrix. The solver uses the lower triangle. Negative eigenvalues are legal for the
Hermitian decomposition. Eigenvector phases and the basis for repeated
eigenvalues can vary between solvers. Verify residuals or compare subspaces.

The private eager cuSOLVER path packs column-major matrices in chunks
of up to 128 items and targets 32 MiB of packed matrices per chunk. The
batched solve also respects cuSOLVER's signed 32-bit element limit and
reduces the batch when the queried host and device scratch exceeds 64 MiB.
An oversized single matrix or a rejected batched workspace query uses
the single-matrix solver. Passing null for eigenvectors selects no-vector
mode. One cached handle per CUDA context serializes stream binding and
solve work. Each nonempty solve waits for its stream before releasing
host workspace and the handle lock. A cuSOLVER API failure is a checked call-level
backend error. Device solver outcomes are reported through the required
uint32 item status. Inactive, invalid, and failed items publish zero
eigenvalues and zero vectors when requested.

With `valid_rows`, the final batch axis is row capacity and the associated
row-count status uses the scheduled TDM snapshot status codes. Invalid counts reject
their collection, including at zero row capacity. Inactive and rejected
rows read no sample payload. Scalar roles use rank-zero DLPack tensors.
The unbatched row-count and collection-status roles also accept length-one
tensors. Execution supports separated positive strides and aligned offsets
with distinct writable outputs.

## Standalone EFT

Supply ascending, finite, strictly positive eigenvalues and explicit int64
usable look counts, either uniformly or per item. The operation queues
device work and supports CUDA Graph capture. Defaults are target false
alarm probability 0.01, maximum source count four, and minimum zero.
A successful zero is a valid no-source result. No looks, fewer looks than
channels, invalid spectra, and inactive rows write zero with a separate
non-success outcome. Bounds apply only to successful estimates. At least
two channels and at least one noise eigenvalue are required.

The recurrence starts with the smallest eigenvalue. At each step it adds the
next eigenvalue to the candidate noise set, normalizes an exponential profile
to the sum of that set, and compares the newly added value with the predicted
largest noise eigenvalue. Specifically, for candidate size `m` and `K` looks,
the prediction is the cumulative sum times
`expm1(-2*a) / expm1(-2*a*m)`, where `a` is the nonnegative decay from the
fourth-order approximation to Quinlan's noise profile. With
`u = 15 / (m² + 2)` and `v = 180 / (m*K*(m² + 2))`, this implementation
uses `a = sqrt((u - sqrt(max(0, u² - v))) / 2)`. The inner difference is
evaluated in rationalized form when the discriminant is positive.
The score is the relative excess times `sqrt(m*K)`. The first threshold
crossing fixes the noise dimension and hence the source count. The
implementation uses the exponential profile of the
[original EFT paper](https://doi.org/10.1155/2007/71953), as adapted in
Holoscan Radar, with empirical step cutoffs for unloaded white-noise covariance spectra with channel count
`C ∈ {4, 8, 16}`, look count `K ∈ {64, 128}`, and family false-alarm target
`Pfa ∈ {0.01, 0.05}`. Changing the noise model or applying loading changes
the spectrum and leaves that calibration domain.
Targets within `1e-7` of 0.01 or 0.05 select the corresponding calibration.
Other inputs use the Holoscan first-order Gaussian approximation with
`Pfa / (C - 1)` per step and have unqualified false-alarm rates.

See the [EFT statistical coverage](../../explanation/core/spatial-processing-qualification.md#eft-statistical-coverage) for the tested profiles and limits.
