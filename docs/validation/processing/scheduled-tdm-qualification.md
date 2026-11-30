<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Scheduled TDM and snapshot qualification

The checked signal interfaces cover uniform repeating TDM schedules, dense
principal-interval compensation and scheduled TDM snapshot access. Layout conversion
accepts real and complex float32/64 components. Compensation, assembly and
snapshot access accept complex64/128. Coverage follows the spectral and conditioning separated
positive-stride admission rule, including permuted and offset views.
Requirements use host metadata. The C geometry records carry the TX and RX
arrays, policy and, for TDM, the firing order with its explicit length. Sparse
TDM accepts a `TdmGeometry` or `TdmVirtualChannelAssembly`. A scheduled owner
retains the immutable map and firing-slot table on the originating CUDA device,
supports both complex precisions and can supply a view for ordinary assembly.

The GB10 (SM 121), CUDA 13.0 and GCC 13 local run covered the following.

| Evidence | Check |
| --- | --- |
| Hand-indexed schedule and inverse on strided, offset output | `curf.mimo` |
| Host-only virtual geometry and functional sizing from null-payload tensor metadata | `curf.requirements` |
| Geometry order, complex coherent average and dense signed-bin phase | `curf.mimo` |
| Count, invalid active indices, unread inactive rows, row identity and boundary masking | `curf.mimo` |
| Global indexing across strided batch axes and singleton-coordinate rejection | `curf.mimo` |
| Fixed-signature replay for per-item, global-indexed and prepared TDM gathers, including changes in counts, selections or folds and status reset | `curf.mimo` |
| Centered and uncentered TDM phase through the signed-bin seam with a supplied nonzero fold | `curf.mimo` |
| Prepared sparse TDM with three leading axes, a singleton axis, and separately strided and offset inputs, counts, selections, folds, samples, masks and status | `curf.mimo` |
| Device memory access, initialization, race and synchronization checks | Compute Sanitizer on `curf_mimo_tests` |
| Native simulator SISO, SIMO and scheduled TDM with independently known range, velocity and virtual-channel phase | `simulator.fmcw.channel_processing` |
| Relocated client builds | `mimo_c_consumer`, `mimo_cpp_consumer`, `mimo_cuda_consumer`, and installed MatX interop |
| Coincidence policy and warnings, zero-capacity status, shifted neighborhoods and count-aware gains | `curf.mimo` |
| Dense chain replay with changing data, copied firing slots at 512 TX and staged fallback at 513 TX | `curf.mimo` |
| First-representative geometry and coherent member samples across signed cell boundaries, ties and extreme coordinates | `curf.mimo` |
| Capture admission and launch elision for empty inline schedules, with capture rejection on staged schedules | `curf.mimo_preflight` |
| Functional preflight ordering, capture rejection, and zero-work upload elision with status initialization | `curf.mimo_preflight` |

The simulator fixture explicitly conjugates its dechirped IQ before the spectral and conditioning FFTs
to account for the opposite beat and Doppler signs in this waveform.
An independent scheduled TDM comparison in Holoscan Radar covers
coincident geometry policies and fold handling. Its fixture builds the phase
tables and virtual plan with Holoscan DSP helpers. The indexed phase and
native simulator fixtures above supply independent expected values for
cuRF's convention, including the strided batch layout.

TDM seam correction uses the center's ambiguity class and each valid look's
signed Doppler frequency. Position comparison uses an absolute tolerance of
1e-9 m per coordinate, with first-member ordering. The virtual channel
count describes the geometry and selected assembly policy. Statistical
independence requires a separate noise or calibration model.

## CI runner profile

The earlier x86-64 continuous integration profile used GCC 13.3.0 and
CUDA 13.0.88 for SM 90 on NVIDIA H100 NVL with driver 595.91.07.
The processing suite passed 111 cases including the relocated processing and
CPHD SDK consumers, and the quick suite passed four physics pipeline cases.
The capture and performance measurements for this implementation use GB10.

## Execution and resources

CUDA Graph replay is qualified for generic per-item and global-indexed gathers,
prepared sparse TDM, prepared virtual assembly, and TDM layout conversion
and compensation with up to 512 transmitters. In the dense chain fixture,
deinterleave, range FFT, Doppler FFT, compensation, prepared assembly and
generic gather run in the same graph. Keep prepared allocations alive
through eager work and captured graph use. Inline schedules are copied into
kernel arguments at capture time. Empty inline calls validate and submit no
work. Larger schedules, preparation, functional virtual assembly and
functional sparse TDM report `CURF_ERROR_NOT_SUPPORTED` during capture.

Larger schedules and temporary map paths may wait on their supplied stream
for host-to-device uploads. Each queues its computation and temporary device
storage release in stream order after the upload. Zero-work functional
assembly and sparse TDM skip the map upload. Sparse TDM still initializes
status and validates a supplied count when status elements exist. Prepared
execution reuses its uploaded maps.

The layout kernels combine schedule reshaping and element assignment over
arbitrary validated strided views in one launch. MatX `permute` reorders axes,
while `remap` accepts a scalar or rank-one index operator for one dimension.
The scheduled layout changes rank and couples transmit and slow-time
indices. Sparse gathering also needs count and fold validation before
indirect reads, one validity output per look, and grouped complex averaging.
cuRF uses custom CUDA to keep these operations fused and writes directly
to caller outputs. The mathematical references were the native simulator's
transmit timeline and the Holoscan Radar deinterleave, virtual-array and
sparse TDM stages. MatX remains available through the shared tensor adapter.

## Scaling checks

Build `curf_mimo_resources` with `CURF_BUILD_BENCHMARKS=ON`. The
`small` and `large` arguments select 4-TX/4-RX or 32-TX/6-RX arrays. Both
use complex64 samples, 64 Doppler by 128 range bins and 3 by 3 neighborhoods.
The independent test fixture checks shifted selection, absolute phase and
dense–sparse agreement on both channel counts.

Nsight Systems on GB10 recorded one kernel per layout conversion and one per
dense compensation call at both transmitter counts. Each sparse call ran a
status-initialization kernel and one gather kernel. With 32 selected rows the
gather used 288 blocks, and with 256 rows it used 2,304 blocks. Thread counts
per block were 64 and 128 for the smaller and larger arrays. A block resolves
one look and distributes channels across threads. TDM reuses one shared
phase factor per transmitter when it fits, with direct phase evaluation
otherwise.

| TX × RX | Selection rows | Warm fused mean (µs) | Warm dense mean (µs) | Dense intermediates avoided |
| --- | ---: | ---: | ---: | ---: |
| 4 × 4 | 32 | 12 | 55 | 2 MiB |
| 4 × 4 | 256 | 39 | 66 | 2 MiB |
| 32 × 6 | 32 | 17 | 557 | 24 MiB |
| 32 × 6 | 256 | 75 | 598 | 24 MiB |

These are wall-clock means through stream completion over 100 iterations
on GB10. The dense comparison includes compensation, prepared assembly
and generic gather.

### Shared-stream schedule staging

Run `curf_mimo_resources chain` on a single CUDA stream. The range and
Doppler FFTs process a complex64 tone with fixed bins (range 7, centered Doppler
35) and a phase set by a reversed firing order. The benchmark checks the
corrected tone at every channel to within 2e-5 of unit amplitude and zero phase
after dividing by the FFT length product. It reports medians of 50 warmed calls
from entry through API return and through stream completion. For the queued
case it enqueues four FFT pairs before starting the timer. The queued-work
event was pending before every timed queued call on this GB10 run.

The shipped inline path copies the inverse firing order in a by-value table
of up to 512 unsigned-16-bit slots. Larger schedules use the staged upload.
Timings use the default CUDA memory pool with its default release threshold.

| TX × RX | Schedule path | Queued FFT pairs | API return / completion (µs) |
| --- | --- | ---: | ---: |
| 4 × 4 | Inline | 0 | 2.5 / 43 |
| 4 × 4 | Inline | 4 | 2.9 / 126 |
| 32 × 6 | Inline | 0 | 2.6 / 381 |
| 32 × 6 | Inline | 4 | 3.2 / 2,609 |
| 513 × 1 | Staged | 0 | 1,200 / 2,637 |
| 513 × 1 | Staged | 4 | 7,587 / 9,022 |

Nsight Systems 2025.3 traced three kernels per FFT and one rotation kernel
per compensation. Each 513-TX call issued an H2D copy and a host staging
sync. The inline calls issued neither. With four FFT pairs queued,
median rotation GPU times were 37 µs, 375 µs and 979 µs respectively.

### Functional map staging and host grouping

Run `curf_mimo_resources maps` with the same FFT fixtures and a single
sparse selection. Nsight Systems traced one map H2D copy and one staging sync
per nonempty call. Assembly launched one kernel and sparse TDM launched two
(status initialization and gather). The table reports traced median time
spent in the host pool allocation, H2D submission and staging sync combined,
and median time spent executing the operation's kernels. These times exclude
the benchmark's completion wait.

| TX × RX | Operation | Queued FFT pairs | Host CUDA staging (µs) | Operation GPU kernels (µs) |
| --- | --- | ---: | ---: | ---: |
| 4 × 4 | Assembly | 0 / 4 | 1,107 / 1,112 | 12 / 9 |
| 4 × 4 | Sparse TDM | 0 / 4 | 1,109 / 1,120 | 17 / 19 |
| 32 × 6 | Assembly | 0 / 4 | 1,111 / 2,442 | 125 / 147 |
| 32 × 6 | Sparse TDM | 0 / 4 | 1,115 / 2,436 | 21 / 20 |

Most host staging time in this trace accumulated in the pool allocation
call. The allocation and the explicit stream sync are both contributors to
host submission time. Prepared assembly and prepared sparse TDM reuse their
uploaded map across frames.

Run `curf_mimo_resources geometry` to measure host-only counting with
Cartesian TX/RX positions that produce a unique representative per pair.
Default, dedup and average use a spatial hash and test the 27 neighboring
cells with exact coordinate comparisons. They choose the earliest matching
representative and preserve input order within each group. The expected
host work is linear for hashable coordinates. Extreme coordinates use a
linear scan over representatives to preserve exact grouping. Keep-all
emits the TX-major layout directly.

| Unique channels | Keep-all median (µs) | Default, dedup and average medians (µs) |
| ---: | ---: | ---: |
| 192 | 0.5 | 50–51 |
| 4,096 | 21 | 1,701–1,708 |
| 8,192 | 18 | 3,477–3,493 |

Each value is the median of 21 GB10 count queries. With 8,192 unique
channels, the earlier representative scan took approximately 6.4 ms with
dedup and average. The measurements are descriptive and depend on platform,
pool state, relative stream workload and geometry. Additional platform
performance and compact-layout tuning have separate performance coverage.
