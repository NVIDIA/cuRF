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
row-count status uses the existing F2/#56 codes. Invalid counts reject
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
Holoscan Radar, with empirical step cutoffs for the profiles below.
Targets within `1e-7` of 0.01 or 0.05 select the corresponding calibration.
Other inputs use the Holoscan first-order Gaussian approximation with
`Pfa / (C - 1)` per step and have unqualified false-alarm rates.

### Statistical coverage

Each early-step cutoff is the larger of the upper-tail quantiles measured
on full-dimension white noise and on white noise of the candidate dimension.
Both use a per-step budget of `Pfa / (C - 1)`. The last-step cutoff is fitted
on full-dimension trials that passed the earlier steps, using the remaining
empirical false-alarm budget. This calibrates the trial-level probability
of a positive count when the true count is zero while accounting for
dependence between steps.

The qualified grid is `C in {4, 8, 16}`, `K in {64, 128}`, and
`Pfa in {0.01, 0.05}`. Each profile uses 32,768 independent training
spectra. The held-out test uses 16,384 fresh noise-only trials per profile
and 2,048 trials each for one and two orthogonal sources at 20 dB. The
reference uses complex Wishart Bartlett factors and NumPy's Hermitian
eigensolver, independent of cuRF's covariance and solver. Both public
precisions are tested. The noise-only test checks each observed rate
within four combined training and held-out binomial standard errors of its
target, and reports Wilson 95% intervals for the held-out measurements.
The signal tests require the lower end of each held-out Wilson 95% interval
to reach 95% exact model-count recovery.

On GB10 with CUDA 13.0, both precisions produced the same counts on the
held-out fixture. The observed trial-level false-alarm rates were:

| Channels | Looks | Pfa target 1% | Pfa target 5% |
| ---: | ---: | ---: | ---: |
| 4 | 64 | 1.03% | 5.01% |
| 4 | 128 | 0.90% | 4.96% |
| 8 | 64 | 0.98% | 5.10% |
| 8 | 128 | 1.23% | 5.24% |
| 16 | 64 | 0.92% | 4.69% |
| 16 | 128 | 1.05% | 5.02% |

The minimum exact source-count recovery across tested one- and two-source
profiles was 1,983 of 2,048 trials (96.83%, Wilson 95% interval
95.98%–97.50%).

The qualified model is uncentered, unloaded sample covariance with
independent circular complex white Gaussian looks. Positive scaling
preserves the score. Additive loading changes the profile. For a known
uniform load `delta`, the caller can recover unloaded eigenvalues as
`lambda_unloaded = lambda_loaded - delta`. When the load is much larger
than a noise eigenvalue, the loaded decomposition may already have lost
the relative precision needed for this subtraction. Smoothing,
forward/backward averaging, tapering, or colored or correlated noise
can change the statistical model. Use an explicitly justified look count
and preserve both the eigensystem and EFT outcomes in a composed pipeline.

The checked-in table is reproduced by
`python tests/processing/eft_calibration.py --table src/signal/spatial/eft_thresholds.cuh`.
CTest runs `curf.eft_calibration` when NumPy is available.
