<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Subspace angle estimation

Use `curf/signal/subspace.h` from C11 or `curf/signal/subspace.hpp`
from C++20 and CUDA host code. MUSIC, Root-MUSIC, and ESPRIT accept snapshots,
supplied Hermitian covariance, or compatible ascending eigenvalues and
orthonormal eigenvector columns. The snapshot path forms an uncentered
covariance with an optional common-look mask. The covariance and snapshot
paths use the checked covariance eigensolver. Supply array geometry in the
same channel order as the data, including after subarray selection or
smoothing. Both complex float and complex double are supported.

Source counts are explicit int32 inputs, either uniform or per item. Zero
means an empty model and writes an empty result or zero MUSIC spectrum
without reading the item’s snapshots, covariance, eigenpairs, or steering.
A uniform zero also bypasses covariance and eigensolver dispatch.
MUSIC requires a nonempty noise subspace when the source count is positive.
A repeated eigenvalue at the split between signal and noise makes that
model ineligible. EFT and its status are a separate operation.

With `valid_rows`, the final leading axis is capacity `N`. Count status
uses the same scalar or length-one convention and collection status as
covariance. Inactive rows and invalid counts guard reads and initialize
outputs. Use the per-item status to distinguish an empty model from no
valid looks, invalid data, a failed model, or an incomplete estimate.

## Scan estimation

MUSIC evaluates the reciprocal of the noise-subspace projection energy for
each shared, unconjugated steering vector `(Q,C)`. A precision-scaled floor
keeps a zero numerical denominator finite. An optional validity mask
excludes steering rows. Invalid or excluded scan entries write zero.
The spectrum is independent of angle capacity. Grid scans use flattened
steering in azimuth-major order.

List selection ranks positive finite spectrum entries, breaking equal
scores by scan index, and applies spherical angular separation. The combined
list estimator accepts the same source model whether the count is scalar or
device-provided. If the scan contains fewer directions than requested, the
item reports `INCOMPLETE`, even if the short scan is empty or every
direction is masked. Combined MUSIC can supply a spectrum or allocate
temporary storage for angle-only access. Grid selection takes the original
coordinate axes and a spectrum with the two grid extents. It selects the
global maximum first and then strict local maxima among valid neighbors.
Optional bounded parabolic refinement needs increasing, uniformly spaced
axes with at least three points on each axis.

Angle outputs have shape `(P...,A,2)`, with unused slots initialized to NaN.
The written count and overflow describe each item. An output capacity of
zero still reports overflow. `top_results` retains written candidates for
an incomplete item. The default `require_complete` clears that output and
sets its written count to zero. Requirements queries size outputs without
reading GPU data. Include `curf/signal/angle_selection.h` or
`curf/signal/angle_selection.hpp` to use standalone selection. Shared C
status codes are success (0), inactive row (1), invalid count (2), no
solution (5), and incomplete (6). Subspace estimation also reports no
valid looks (3) and invalid data (4).

## Gridless estimates

Automatic modes validate a filled ULA or URA. Root-MUSIC forms a noise
projector polynomial and extracts near-unit-circle roots. A filled URA
uses covariance marginals along each axis, then pairs distinct candidate
projections with the full-aperture noise-subspace criterion. Repeated
projections may collapse a marginal’s signal rank. Each axis needs a
valid model and a nonempty noise subspace. Root-MUSIC uses the principal
phase branch. Both Root-MUSIC and ESPRIT accept a displacement `d` greater
than half the wavelength `λ`. Along that displacement, the unambiguous
direction cosine is limited to `|u| < λ/(2d)`. Outside that interval, the
estimate can wrap into the principal branch.

ESPRIT forms least-squares rotations using validated physical translations.
Automatic forms derive one or two correspondences from the aperture.
Explicit forms accept one pair or two pairs of index spans. Overlap between
the reference and shifted spans is allowed. Each span must be internally
unique, and matching entries must have a common translation. The dual form
requires independent displacements and uses the common eigenvectors of a
combined rotation to pair projected phases. A second weight is tried when
the first fails to resolve a row. The least-squares solve uses normal
equations, which square the condition number of the shift-pair basis.
Models with singular rotations
or inconsistent pairing can report no solution. Neither method changes the
requested source model to fit the output capacity.

A reference direction selects the plane for a line array and the hemisphere
for a planar array. Native Root-MUSIC ordering uses root distance or the
planar pairing criterion. Native ESPRIT orders by distance to the unit circle
of the physical rotations, summed across both axes for dual ESPRIT. Bartlett ordering evaluates conventional covariance
power from the compatible supplied or computed eigensystem. It describes
response power at the resolved directions.

## Rank-one residual and execution

The residual is one minus the fraction of snapshot energy projected onto
the supplied response. Responses can be shared or item-aligned. The
geometry overload forms the expected response from a shared or item-aligned
angle pair using the stated convention. No looks, zero energy or response,
invalid angles, and inactive rows produce NaN and an outcome. The score
describes a numerical fit.

Supplied-eigenpair MUSIC spectra, list selection and supplied-response residuals
use caller memory on the caller stream and support graph capture. Combined MUSIC
angles support capture with supplied eigenpairs and a caller-owned spectrum.
Angle-only MUSIC needs eager scratch. Grid selection and angle-derived residuals
are eager because their host records need staging. Root-MUSIC, ESPRIT and
covariance or snapshot MUSIC use checked cuSOLVER solves in eager execution
and may wait on the caller stream. Scratch is sized from tensor metadata.
Model and row counts stay on the device. Full arrays, masked snapshots and Q directions can require intermediate
storage. Positive separated strided views and aligned offsets follow the
processing tensor contract. See the [spatial processing capture and consumer matrix](../../explanation/core/spatial-processing-qualification.md#capture-and-installed-consumers).
