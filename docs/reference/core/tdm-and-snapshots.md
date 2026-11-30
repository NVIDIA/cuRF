<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Scheduled TDM and virtual snapshots

These operations are part of `cuRF::core`. Keep the actual transmit
schedule and antenna order with the measured data. Geometry and layout queries
use host metadata. GPU execution uses the caller’s stream.

| Operation | Entry point and contract |
| --- | --- |
| Convert between firing order and dense TX/cycle axes | [tdm.hpp](../../../include/curf/signal/tdm.hpp). Use `TxSchedule` with `deinterleave_tdm` and `interleave_tdm`. The ramp count must represent whole schedule periods. |
| Correct TX-dependent slow-time phase | `compensate_tdm` in the same header uses the authored firing schedule and an explicit Doppler axis. Keep the bin order and pass `assume_principal_interval`. Per-item folds are handled by `gather_tdm_snapshots`. |
| Assemble virtual channels | [virtual_array.hpp](../../../include/curf/signal/virtual_array.hpp). `TdmGeometry` combines phase-center offsets and the schedule. `TdmVirtualChannelAssembly` retains the assembly map for repeated calls. |
| Gather list-indexed snapshots | [snapshot.hpp](../../../include/curf/signal/snapshot.hpp). Query shape with the corresponding requirements call. Check device validity and validation status before consuming the gathered samples. |
| Gather and compensate sparse TDM snapshots | `gather_tdm_snapshots` accepts scheduled geometry or a prepared assembly. At a wrapped Doppler boundary it adjusts the center's supplied fold for the neighboring bin. |

Preserve prepared ownership across stream completion and graph replay. The
[scheduled TDM qualification](../../explanation/core/scheduled-tdm-qualification.md)
records the tested layouts, schedule lengths, and capture routes.

## C entry points and ownership

| Operation | Checked C API | Layout and lifetime |
| --- | --- | --- |
| Scheduled layout and compensation | [tdm.h](../../../include/curf/signal/tdm.h) | The host firing order is a permutation. The firing axis must contain whole schedule periods. Layout conversion accepts float32/64 and complex64/128. Compensation accepts complex64/128 and requires an explicit principal-interval assumption. Input and output are disjoint. |
| Virtual channel assembly | [virtual_array.h](../../../include/curf/signal/virtual_array.h) | TX becomes Channel and RX is removed. Read the channel coordinates from the same assembly map used for execution. Prepare outside capture and destroy on the originating device after dependent work and graph use have retired. |
| Dense or indexed snapshots | [snapshot.h](../../../include/curf/signal/snapshot.h) | Dense virtual input is `B+[Channel,Doppler,Range]`. The per-item int64 indices are `B+[N,2]`, and global indices include explicit batch coordinates. The output is `B+[N,Channel,Look]` with Doppler-major looks, or has no `B` for global selection. |
| Sparse scheduled snapshots | `curf_gather_tdm_snapshots` or `curf_gather_tdm_snapshots_with_geometry` | Input is `B+[TX,RX,Doppler,Range]` in complex64/128. Supply each center's int64 Doppler fold, or explicitly select the principal interval. Use the validity mask and collection status to exclude invalid or inactive samples. |

Requirements calls size the outputs from metadata. Keep GPU input and output
storage alive until stream completion. Schedules of up to 512 TX support
capture for layout and compensation. Larger schedules use a staged upload.
For assembly and sparse scheduled gathering during capture, prepare the map
before capture and keep it alive through graph retirement.

## Virtual array geometry and boundary handling

- Use [virtual_array.h](../../../include/curf/coordinates/virtual_array.h)
  for the host `curf_virtual_array` query or
  [virtual_array.hpp](../../../include/curf/coordinates/virtual_array.hpp)
  for the checked C++ geometry and `AssemblyPolicy`. This policy determines
  how colocated virtual channels are represented. Keep the resulting channel
  order with the tensor.
- For dense assembly use `curf_assemble_virtual` or
  `curf_assemble_virtual_prepared`. The output cannot overlap its input.
  For gather use `curf_gather_snapshots` for per-item indices or
  `curf_gather_indexed_snapshots` for explicit leading batch coordinates.
  Keep the source, indices, counts, fold data, and writable outputs disjoint.
- Choose the boundary policy separately for Doppler and range. `wrap` uses
  periodic indices, `mask` marks out-of-range looks invalid, and `shift`
  moves the window to fit the axis. Check collection flags
  `CURF_SNAPSHOT_INVALID_COUNT`, `CURF_SNAPSHOT_INVALID_INDEX`, and
  `CURF_SNAPSHOT_INVALID_FOLD` before consuming active rows. Use the validity
  mask for individual looks.
