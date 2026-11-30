<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Physical velocity notch

`curf/signal/notch.h` and `.hpp` expose independent notch filtering of complex
float/double samples shaped `(..., Doppler, Range)`. The real velocity vector has
Doppler elements and matching component precision. The same physical gain applies
to all leading items and range cells. Outputs are caller-owned and disjoint from
input samples and the axis; in-place operation is not part of this profile.
Separated positive strides, offsets and arbitrary leading rank are supported.

The short C++ form selects center 0 m/s, zero stop/transition widths, cyclic
spacing and centered order. Full forms take explicit controls, with an ordering
form for natural FFT axes. Center must be finite; widths must be finite and
nonnegative, with representable total width. Cyclic distance uses period
D*abs(spacing). Gain is zero inside the stop region and at the nearest bin even
when stop width is zero. The transition is a raised cosine, then unit gain.
Noncyclic nearest-bin ties select the earlier centered-logical bin; cyclic ties
also select the first centered-logical minimum. Complex phase is preserved by
the real gain. A finite singleton axis is valid and its sole bin is nulled.

## Axis validation and status

All axis payload checks run on device on every call and replay. Centered-logical
order must be strictly monotonic; descending axes are valid. Natural storage is
virtually fftshifted before validation, admitting the declared fftfreq wrap.
Noncyclic monotonic axes may be nonuniform. Cyclic grids must be uniform within
8*epsilon(T)*grid_scale + 4*denorm_min(T), where grid_scale is the maximum of
axis magnitude, first-coordinate magnitude and abs(spacing)*D. This bound admits
component-precision rounding; it does not establish exact physical uniformity
below that precision. Zero/nonfinite spacing or period is invalid.

Required uint32 status has the leading input shape before Doppler/Range;
unbatched status may be scalar or length one. The shared axis gives identical
flags to those items. Bits 1/2/4/8 report nonfinite, nonmonotonic, nonuniform and
invalid-spacing axes. Flags are initialized each call, including empty range
outputs with actual leading items. Invalid axes produce whole-output zero
placeholders and nonzero status; those results are invalid. No host readback
turns an axis error into an immediate exception. CUDA completion remains separate.
Status must be disjoint from all numerical roles.

Requirements are metadata-only and describe the same primary shape plus required
status. At the C boundary, status shape is the leading validation_status.ndim
entries of the returned primary shape buffer. The C++ record owns both shape
vectors. Failure preserves output metadata. No new allocation or resource owner
is exposed publicly.

## Execution

A device admission pass validates the axis and finds the nearest actual bin.
Parallel kernels generate gains, refresh per-item status and apply gains to
samples. Current admission is one device thread doing O(D) work; this cost must
be included in performance qualification. Private scratch is three scalar values
and a D-element gain vector, allocated asynchronously and owned by captured
allocation/free nodes during replay. Graph cloning is not qualified for this path.

`curf.notch` compares gains against independent long-double physical distances,
including cyclic wrapping, ascending/descending and nonuniform noncyclic axes,
centered/natural order, singleton/odd/even lengths, rank-17 layouts and complex
phase. Replay changes axis payloads from valid to nonfinite and back at fixed
addresses. Rounded descending axes, empty range output and strict C11 execution
are tested. Local numerical, static and four-mode sanitizer checks pass on the
profile recorded in the [spectral qualification](../../explanation/core/spectral-and-conditioning-qualification.md).

Layout acceptance follows the exact [checked spectral and conditioning stride rule](tensors.md#checked-separated-stride-rule),
which is sufficient for injectivity and deliberately conservative.
