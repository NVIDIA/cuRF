<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Covariance and spatial conditioning

Use `curf/signal/covariance.h` from C11 or `curf/signal/covariance.hpp`
from C++20 and CUDA host code. The C++ wrappers take explicit `float` or
`double` precision and accept the existing DLPack and MatX adapters.

## Snapshots and counts

A snapshot tensor has shape `(..., C, K)`. Channel and look extents are
positive and the leading dimensions describe independent items. Covariance
forms the uncentered second moment `X Xᴴ / K_valid`. A common-look boolean or
uint8 mask has shape `(..., K)`. The kernel reads only valid looks and writes
their int64 count per item. No valid looks produce zero covariance and count
zero. An unmasked call may also request counts. One unbatched item has a
rank-zero look count. Execution accepts separated positive strides and aligned
offsets with distinct output storage.

For an input shaped `(B..., N, C, K)`, optional device `valid_rows` shaped
`(B...)` bounds active rows along `N`. A corresponding uint32 collection
status uses `CURF_ROW_COUNT_STATUS_SUCCESS` or
`CURF_ROW_COUNT_STATUS_INVALID_COUNT`. Invalid counts zero the whole
collection. Inactive rows and invalid collections read no associated matrix
or mask payload. Status is still written when `N=0`. These rules also apply
to the conditioning operations. The host requirements queries size the full
capacity and never read device counts.

## Conditioning

Spatial smoothing averages selected covariance blocks of a filled ULA or
URA. The per-axis `subarray_counts` entry `S` yields a reduced extent of
`M - S + 1`. The output always follows canonical reference-subarray order,
including when every entry is one. The requirements query returns positions
in that same order. Optional
forward/backward averaging combines each forward result with its conjugated,
mirror-reversed counterpart. The nominal multiplier is the product of
`subarray_counts`, doubled when backward contributions are included.
Overlapping subarrays share measurements.

Standalone forward/backward averaging preserves caller order and admits
uniform and nonuniform apertures with a unique, reciprocal reflection partner
per channel. The tolerance is `1e-6` times the maximum of the wavelength and
the coordinate spans. Absolute loading adds the supplied real scalar to the
diagonal. Relative loading adds the supplied factor times the real mean
diagonal. Both scalars must be finite and nonnegative. Supply finite Hermitian
covariance to the conditioning functions.

## Execution profiles

Small, masked, counted, strided, and captured covariance calls use the
allocation-free CUDA kernel. Compact, eager, unmasked calls enter
the cuBLASLt path at `C >= 32` and `K >= 64` when the library
provides a zero-workspace algorithm. Complex double also requires at least 64
channels and eight items. Dense dispatch uses a shared handle scoped to the current CUDA context.
Unmasked look counts can be written alongside the dense result.
Initial library setup may add host latency.

Conditioning uses arithmetic lattice indexing where possible. Permutations of
up to 256 elements are captured by value. Larger permutations use
stream-ordered staging with a host wait for the map copy and reject capture.
Device payloads must stay live through execution or graph replay.

Run `curf_covariance_tests --benchmark` on an idle GPU to compare cold
submission and warm end-to-end covariance costs. The output labels the eager
compact candidate and the general path, which uses a noncompact input view.
Both paths report usable-look counts.

### GB10 qualification

With CUDA 13.0.88 and driver 580.173.02, the sweep measured these warm
end-to-end times per call. The general path uses twice-strided complex
samples. Both routes write counts.

| Precision | Channels | Looks | Items | Eager (µs) | General CUDA (µs) |
| --- | ---: | ---: | ---: | ---: | ---: |
| complex float | 32 | 64 | 1 | 11.6 | 10.4 |
| complex float | 128 | 256 | 8 | 51.7 | 83.7 |
| complex double | 64 | 64 | 8 | 72.5 | 93.5 |
| complex double | 128 | 256 | 8 | 733.0 | 966.7 |

First eligible submission in this run took about 40 ms for complex float
and 409 ms for complex double, including cuBLASLt first-use work.
