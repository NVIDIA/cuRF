<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Contracts

A contract is a plain C++ record that one stage publishes on an output port
and another stage reads on an input port. The records are declared in
`<curf/contracts/data.hpp>`, their IDs and structural checks in
`<curf/contracts/validation.hpp>`, and they are installed with
`cuRF::contracts`. Frames, units, time bases and axis order are defined in
[conventions.md](conventions.md); this page uses them without repeating them.

## Common rules

### Identity and versions

Every record starts with a `ContractId {id, major, minor}`. The shipped IDs:

| ID | Record | Version | Port contract in the shipped stages |
| --- | --- | --- | --- |
| 1 | `PulseBlock` | 1.0 | yes |
| 2 | `CarrierBatch` | 1.0 | yes |
| 3 | `SignalBlock` | 1.0 | yes |
| 4 | `TruthRecord` | 1.0 | yes |
| 5 | `SceneSnapshot` | 1.0 | no; passed in `RunContext::scene` |
| 6 | `ComplexRasterBlock` | 1.0 | yes |
| 7, 8 | unused | | |
| 9 | `PulseArrayBlock` | 1.0 | yes |
| 10 | `DetectionMapBlock` | 1.0 | yes |
| 11 | `DetectionClustersBlock` | 1.0 | yes |

- A flow connects an output to an input only when their `ContractId`s are
  equal in ID, major and minor version; otherwise the composer reports "flow
  contract identity or version differs".
- `validate(record)` accepts a record whose ID and major version equal the
  known ones and whose minor version is not newer than the known minor
  (`contract` in `src/simulation/contracts/validation.cpp`).
- A record carries no storage. Every `TensorView` in it borrows memory owned
  by the runtime (the producer's prepared output tensors) or by the
  `ContractOwner` published with it. Copying a record copies no data and takes
  no reference.
- Reserved fields and padding must be zero; validation refuses nonzero
  reserved bytes.

### Tensor fields

- A `TensorView` is a dense row-major descriptor: data pointer, `DType`,
  `Device` (`host`, `host_pinned`, `cuda`, `cuda_managed`), rank (0 to 5),
  device ID and shape. CUDA views are 256-byte aligned with device ID ≥ 0;
  host views have device ID −1.
- An **absent** optional field is exactly `TensorView{}`. A **present** field
  with zero elements still states its dtype, memory category and shape.
- Each header has a `presence` bit mask. A bit set means the matching optional
  group is present with the shapes below; a bit clear means every field of the
  group is absent.
- Arrays of C++ descriptors (`ChannelInfo`, `PolChannelInfo`,
  `ScattererCloud`) are carried as `u8 [count, sizeof(T)]` byte rows, made
  with `descriptor_view`, and read with `memcpy`.
- `validate` checks versions, shapes, dtypes, memory categories, presence and
  the host values each contract requires. It never reads CUDA memory, waits on
  a stream or calls an owner callback, and it does not check physics.
- `validate` (`<curf/contracts/validation.hpp>`) returns the first failure
  as `invalid_argument`, except for three requests it does not support, which
  return `not_supported`: a `PulseArrayBlock` payload dtype other than `f32`,
  `f64`, `c64` or `c128` ("unsupported pulse-array dtype"), a
  `DetectionMapBlock` `rdmap` dtype other than those four ("unsupported
  detection-map dtype"), and a `CarrierBatch` validated at
  `ContractLocation::host_export` whose `spectra` is set ("host export cannot
  materialize nested spectra"). The one-argument overloads validate the
  `ContractLocation::internal_device` layout.

### Block identity

`BlockHeader` (128 bytes, host) is the first member of `PulseBlock`,
`PulseArrayBlock`, `DetectionMapBlock`, `DetectionClustersBlock`,
`TruthRecord` and `ComplexRasterBlock`.

| Field | Type | Unit | Meaning |
| --- | --- | --- | --- |
| `contract` | `ContractId` | | ID and version of the enclosing record |
| `run_id` | `u64` | | Run identity (`execution.run_id`) |
| `scenario_id` | `u64` | | Scenario identity |
| `receiver_id` | `u32` | | Receiver whose windows the block covers |
| `presence` | `u32` | | Optional-group bits of the enclosing record |
| `block_index` | `i64` | | Block number, ≥ 0 |
| `window_begin` | `i64` | | First receive-window index on the receiver's timeline, ≥ 0 |
| `window_count` | `i32` | | $W$: receive windows in this block |
| `tx_count` | `i32` | | $T$: source transmissions this block needs, look-back included; can differ from $W$ |
| `reserved0` | `u64` | | Zero |
| `epoch` | `Epoch` | ns (GPS) | Block reference time; block times are seconds after it |
| `scene_version` | `u64` | | Scene version |
| `provenance_hash` | `u64` | | Caller-supplied provenance value from the block list |
| `reserved` | `u8[40]` | | Zero |

The executor accepts a published `PulseBlock`, `PulseArrayBlock`,
`DetectionMapBlock`, `DetectionClustersBlock`, `TruthRecord` or
`ComplexRasterBlock` only when `run_id`, `scenario_id`, `receiver_id`,
`block_index`, `window_begin`, `window_count`, `tx_count`, `epoch`,
`scene_version` and `provenance_hash` equal the current block's; a
`PulseBlock` must also carry the current block's `presence`. A
`SignalBlock` or `CarrierBatch` must carry the current `block_index`
(`publication_view` in `src/simulator/runtime/executor/executor.cpp`).

### Ownership

A stage publishes with `Outputs::publish(port, id, &record, sizeof record,
owner)`. With an empty owner, every payload must lie inside the stage's
prepared output tensors for that port. A record whose payload lives elsewhere
must pass a complete `ContractOwner` (`state`, `retain`, `release`,
`wait_ready`, `record_use`, all set). A consumer that keeps a payload past its
`execute` call keeps the owner (or an `OutputLease`) and registers its stream
with `record_use`.

An empty `ContractOwner` has all five fields null; a handle with some fields
set and others null is refused ("incomplete contract owner",
`validate(const ContractOwner&)` in `src/simulation/contracts/validation.cpp`).
Validation checks only the shape of the handle and never calls a callback.

### Capacities

The runtime allocates each output's tensors before the first block from the
port's capacity: authored under `stages.<name>.capacity.outputs`, or derived
by a stage that implements `IStageCapacity`. Capacity tensor names are the
record's field path with group dots written as underscores, for example
`tx_TxPos`, `windows_RcvTime`, `arrays_entry_pos`, `point_targets_range_m`;
the full list is in `src/simulator/runtime/composer/layout.cpp`. Along with the tensor
capacities, a `SignalBlock` port carries a `SignalDescription` and a
`PulseArrayBlock` or `DetectionMapBlock` port carries `MapAxes`
(`PortCapacity` in `<curf/simulator/runtime/capacity.hpp>`).

## Producers and consumers

From `curf-run --describe` on every type in the shipped plug-ins:

| Contract | Produced by (port) | Consumed by (port) |
| --- | --- | --- |
| `PulseBlock` (1) | `curf.simulation.stage.schedule` (`pulse`) | `curf.simulation.stage.scatter`, `curf.simulation.stage.synthesize`, `curf.simulation.stage.receive`, `curf.simulation.sar.image`, `curf.simulation.sar.image_td`, `curf.simulation.io.block_writer`, and `curf.signal_io.signal_writer` (all `pulse`) |
| `CarrierBatch` (2) | `curf.simulation.stage.scatter` (`carrier`) | `curf.simulation.stage.synthesize` (`carrier`; optional `carrier_1`, `carrier_2`, `carrier_3`), `curf.simulation.io.block_writer` (optional `carrier`) |
| `SignalBlock` (3) | `curf.simulation.stage.synthesize` (`signal`), `curf.simulation.stage.receive` (`signal`) | `curf.simulation.stage.receive` (`signal`), `curf.simulation.stage.synthesize` (optional `signal_0`, `signal_1`), `curf.dsp_pc_rd.pulse_compression` (`signal`), `curf.dsp_fmcw_fft.range_fft` (`signal`), `curf.simulation.sar.image` (`signal`), `curf.simulation.sar.image_td` (`signal`), `curf.signal_io.signal_writer` (`signal`), `curf.simulation.io.block_writer` (`signal`) |
| `TruthRecord` (4) | `curf.simulation.stage.scatter` (`truth`) | `curf.simulation.io.block_writer` (`truth`) |
| `SceneSnapshot` (5) | `RunContextOwner` (run-context document; `curf-run` builds it) | every stage and model through `RunContext::scene` |
| `ComplexRasterBlock` (6) | `curf.simulation.sar.image`, `curf.simulation.sar.image_td` (`product`) | `curf.simulation.io.block_writer` (optional `product`) |
| `PulseArrayBlock` (9) | `curf.dsp_pc_rd.pulse_compression` (`array_out`), `curf.dsp_fmcw_fft.range_fft` (`array`), `curf.dsp_beamforming.beamforming` (`array_out`), `curf.dsp_mti.mti` (`array_out`) | `curf.dsp_pc_rd.range_doppler` (`array_in`), `curf.dsp_fmcw_fft.doppler_fft` (`array`), `curf.dsp_beamforming.beamforming` (`array_in`), `curf.dsp_mti.mti` (`array_in`) |
| `DetectionMapBlock` (10) | `curf.dsp_pc_rd.range_doppler` (`frame_out`), `curf.dsp_fmcw_fft.doppler_fft` (`rdmap`), `curf.dsp_fmcw_fft.rx_combine` (`rdmap`), `curf.dsp_cfar.cfar` (`frame_out`) | `curf.dsp_cfar.cfar` (optional `array_in`), `curf.dsp_fmcw_fft.rx_combine` (`rdmap`), `curf.dsp_cluster.detection_cluster` (optional `frame`), `curf.signal_io.detection_writer` (optional `frame`) |
| `DetectionClustersBlock` (11) | `curf.dsp_cluster.detection_cluster` (`clusters`) | no shipped stage; read it as a reported output |

The scatter stage's `truth` port is required when `execution.truth_enabled`
is true (the default) and optional when it is false; with truth disabled the
runtime drops truth flows and allocates no truth storage. The three writers
(`curf.signal_io.signal_writer`, `curf.signal_io.detection_writer`,
`curf.simulation.io.block_writer`) run on the host worker after the runtime
copies their declared CUDA fields into pinned memory. The clustering stage
processes CUDA maps directly and publishes its sparse results to the host.

## PulseBlock (ID 1)

Scheduling and geometry of one block: the transmissions that can echo into the
block's windows, the windows themselves, the receive channels, and CUDA caches
derived from them. Produced once per block by `curf.simulation.stage.schedule` from
its bound `ITimeline`, `IKinematics` and optional `IArrayGeometry`.

| Member | Type | Meaning |
| --- | --- | --- |
| `header` | `BlockHeader` | `presence` holds `PulsePresence` bits |
| `tx` | `TransmitSlice` | $T$ transmission rows, pinned host |
| `windows` | `Windows` | $W$ window rows, pinned host |
| `windows_reported` | `WindowsReported` | Reported receive geometry; only with `kHasNavError` |
| `sar` | `WindowSar` | SAR window rows; only with `kHasSarGroup` |
| `channels` | `u8 [Ch, 40]` (`ChannelInfo`), pinned host | One row per receive channel |
| `pol_channels` | `u8 [Pol, 24]` (`PolChannelInfo`), pinned host | One row per receive polarization channel |
| `tx_antennas` | `u8 [A, 24]` (`TxAntennaInfo`), pinned host | Optional. One row per transmit antenna; `tx.tx_config_id` is a row index. Empty when the producer has no antenna table (the schedule stage without an array) |
| `device` | `PulseBlockDevice` | CUDA caches |

Presence bits (`PulsePresence`):

| Bit | Name | Group |
| --- | --- | --- |
| `1 << 0` | `kHasSarGroup` | `sar` and `device.srp` |
| `1 << 1` | `kHasNavError` | `tx.Tx*Reported` and `windows_reported` |
| `1 << 2` | `kHasBlanking` | `windows.BlankBegin`, `windows.BlankEnd`, `device.blank_begin`, `device.blank_end` |
| `1 << 3` | `kHasAmpSF` | `windows.AmpSF` |

The shipped schedule stage sets `kHasSarGroup` exactly when the timeline
domain is `fd_stepped` and no other bit; synthesis refuses `kHasBlanking` and
`kHasAmpSF`. The block list's `presence` must match.

### TransmitSlice (`tx`), pinned host, `[T]` rows

| Field | Type, shape | Unit | Meaning |
| --- | --- | --- | --- |
| `count` | `i32` | | $T$; equals `header.tx_count` |
| `transmission_id` | `i64 [T]` | | Stable global transmission ID, not a row index; IDs need not be contiguous |
| `transmitter_id` | `u32 [T]` | | Transmitter |
| `kind` | `u8 [T]` | | `TxKind`: `radar_pulse`, `external_rf_iq`, `external_rf_echo` |
| `TxTime` | `f64 [T]` | s | Emission time after `header.epoch` |
| `TxPos` | `f64 [T, 3]` | m | Transmit antenna phase center, scene frame, truth |
| `TxVel` | `f64 [T, 3]` | m/s | Transmitter velocity, truth |
| `TxAtt` | `f64 [T, 4]` | | Body-to-scene attitude quaternion `[w, x, y, z]`, truth |
| `tx_config_id` | `u32 [T]` | | Active transmit set, MIMO code or frequency-hop index. With `tx_antennas` present it is the transmission's row of that table, and validation checks the range; `curf.simulation.timeline` writes the ramp's `fmcw.tx_sequence` entry (0 outside FMCW) |
| `waveform_id` | `u32 [T]` | | Index into the bound waveform's IDs |
| `beam_cmd_id` | `u32 [T]` | | Beam command passed to the antenna |
| `tx_pattern_id` | `u32 [T]` | | Transmit antenna pattern (carries the transmit polarization) |
| `tx_phase_ref_id` | `u32 [T]` | | Run-level phase reference of the transmit oscillator |
| `carrier_hz` | `f64 [T]` | Hz | RF carrier at emission (for a dechirped ramp, its RF frequency at the middle ADC sample) |
| `peak_power_w` | `f32 [T]` | W | Peak transmit power $P_t$; synthesis applies $\sqrt{P_t/L_{tx}}$, with $L_{tx}$ the timeline's `tx_loss` |
| `code_phase_cycles` | optional `f64 [T]` | cycles | FMCW DDM emission code phase, reduced to [−0.5, 0.5]; absent for uncoded transmissions |
| `TxPosReported`, `TxVelReported`, `TxAttReported` | `f64 [T, 3]`, `[T, 3]`, `[T, 4]` | m, m/s | Navigation-reported geometry; only with `kHasNavError`; never used for propagation |

### Windows (`windows`), pinned host, `[W]` rows

| Field | Type, shape | Unit | Meaning |
| --- | --- | --- | --- |
| `NominalTx` | `i64 [W]` | | Transmission ID nominally paired with the window; −1 for receive-only |
| `RcvTime` | `f64 [W]` | s | Window reference time after `header.epoch` |
| `RcvPos` | `f64 [W, 3]` | m | Receiving platform reference point, scene frame, truth |
| `RcvVel` | `f64 [W, 3]` | m/s | Receiver velocity, truth |
| `RcvAtt` | `f64 [W, 4]` | | Receiver attitude quaternion, body to scene |
| `SC0` | `f64 [W]` | s or Hz | First sample position: seconds after the window reference (time domains) or RF Hz (`fd_stepped`) |
| `SCSS` | `f64 [W]` | s or Hz | Sample spacing on the same axis |
| `RxBeamId` | `u32 [W]` | | Receive beam |
| `RxPhaseRefId` | `u32 [W]` | | Run-level phase reference of the receive oscillator |
| `AmpSF` | `f64 [W]` | | Amplitude scale factor; only with `kHasAmpSF` |
| `BlankBegin`, `BlankEnd` | `f64 [W, B]` | s | Receiver blanking intervals; only with `kHasBlanking` |

### WindowsReported (`windows_reported`), pinned host, only with `kHasNavError`

`RcvPos f64 [W, 3]` (m), `RcvVel f64 [W, 3]` (m/s), `RcvAtt f64 [W, 4]`:
navigation-reported receive geometry. Physics never reads it.

### WindowSar (`sar`), pinned host, only with `kHasSarGroup`

| Field | Type, shape | Unit | Meaning |
| --- | --- | --- | --- |
| `SRPPos` | `f64 [W, 3]` | m | Scene reference point, scene frame; the phase reference of `fd_stepped` data |
| `aFDOP` | `f64 [W]` | | Doppler scale factor |
| `aFRR1`, `aFRR2` | `f64 [W]` | | Range-rate scale factors |
| `TOA1`, `TOA2` | `f64 [W]` | s | Time-of-arrival bounds of the scene |
| `TDTropoSRP` | `f64 [W]` | s | Tropospheric delay at the SRP |
| `SIGNAL` | `i32 [W]`, optional | | Signal indicator |

### Channel descriptors

`ChannelInfo` (40 bytes, one per receive channel):

| Field | Type | Unit | Meaning |
| --- | --- | --- | --- |
| `phase_center_body` | `f64[3]` | m | Phase center in the platform body frame, offset from the window's `RcvPos` |
| `pol_channel` | `u32` | | Row of `pol_channels`; validation checks the range |
| `window_offset_s` | `f32` | s | Receive gate offset; nonzero only when channels are gated differently |
| `gain` | `c64` | | Complex channel gain and phase error |

`PolChannelInfo` (24 bytes): `rx_pattern_id` (`u32`, receive antenna
pattern), `reserved` (`u32`, zero), `nominal_jones` (`c64[2]`, nominal receive
polarization `[H, V]` in the BSA basis). Channels that share a receive pattern
share one row.

`TxAntennaInfo` (24 bytes, one per transmit antenna): `phase_center_body`
(`f64[3]`, m), the antenna's phase center in the platform body frame, offset
from the platform position. One antenna transmits at a time. `TxPos` of a
transmission already includes the offset of its antenna, rotated by its
`TxAtt`, so consumers of `TxPos` need not read the table.
`curf.simulation.io.block_writer` writes the table as `tx_antennas`
(`[{"phase_center_body_m": [x, y, z]}, ...]`) in the pulse sidecar, next to
`channels`.

### PulseBlockDevice (`device`), CUDA

Built once per block from the host rows and never edited. Positions are
relative to `anchor`; times are seconds after `header.epoch`.

| Field | Type, shape | Unit | Meaning |
| --- | --- | --- | --- |
| `anchor` | `f64 [3]` | m | Block anchor, absolute scene frame |
| `transmission_id` | `i64 [T]` | | As `tx.transmission_id` |
| `tx_time` | `f64 [T]` | s | As `tx.TxTime` |
| `tx_pos` | `f64 [T, 3]` | m | Transmit phase center relative to `anchor` |
| `tx_vel` | `f32 [T, 3]` | m/s | |
| `tx_att` | `f32 [T, 4]` | | |
| `carrier_hz` | `f64 [T]` | Hz | |
| `waveform_id`, `beam_cmd_id`, `tx_pattern_id`, `tx_phase_ref_id` | `u32 [T]` | | |
| `peak_power_w` | `f32 [T]` | W | |
| `code_phase_cycles` | optional `f64 [T]` | cycles | As `tx.code_phase_cycles` |
| `nominal_tx` | `i32 [W]` | | Row index into this block's `[T]` rows; −1 for none |
| `rcv_time` | `f64 [W]` | s | |
| `rcv_pos` | `f64 [W, 3]` | m | Relative to `anchor` |
| `rcv_vel` | `f32 [W, 3]` | m/s | |
| `rcv_att` | `f32 [W, 4]` | | |
| `rx_phase_ref_id` | `u32 [W]` | | |
| `sc0`, `scss` | `f64 [W]` | s or Hz | |
| `srp` | `f32` or `f64 [W, 3]` | m | Relative to `anchor`; only with `kHasSarGroup` |
| `blank_begin`, `blank_end` | `f64 [W, B]` | s | Only with `kHasBlanking` |
| `rx_phase_center` | `f32 [Ch, W, 3]`, optional | m | Each channel's phase center relative to `rcv_pos`, scene frame |

## CarrierBatch (ID 2)

Scattering contributions for one block: each **carrier** is one scattering
point with its geometry and complex amplitude. Mechanisms write source-form
carriers into the scatter stage's sink; the scatter stage applies the
antennas and propagation and publishes one projected batch.

| Member | Type | Meaning |
| --- | --- | --- |
| `header` | `CarrierBatchHeader` (64 bytes, host) | Layout, amplitude form, applied factors, counts |
| `arrays` | `CarrierArrays` | CUDA arrays |
| `spectra` | `const SpectralCurveStore*` | Shared frequency-dependence descriptors; required when `freq_dep` is `table` or `component_curves`; a publication without an owner must leave it null |

### CarrierBatchHeader

| Field | Type | Meaning |
| --- | --- | --- |
| `contract` | `ContractId` | 2, 1.0 |
| `block_index` | `u64` | Block this batch belongs to |
| `mechanism_id` | `u32` | Producing mechanism |
| `presence` | `u32` | `CarrierPresence` bits |
| `applied` | `u32` | `AppliedBits`: factors already applied to the amplitudes |
| `layout` | `CarrierLayout` | Leading axes: `static_c` `[C]`, `per_tx` `[T, C]`, `per_tx_channel` `[T, Ch, C]` |
| `freq_dep` | `FreqDep` | `none`, `power_law`, `table`, `dispersive`, `component_curves` |
| `end_of_block` | `u8` | 1 on the last batch of the block |
| `amp_form` | `AmpForm` | `scalar_identity`, `diagonal`, `symmetric`, `full` (source forms) or `projected` |
| `alpha_num`, `alpha_den` | `i16` | Power-law exponent $\alpha$ = num/den; `alpha_den` nonzero for `power_law` |
| `n_tx` | `i32` | $T$ |
| `n_ch` | `i32` | $Ch$ |
| `n_carriers` | `i32` | $C$: carriers in this batch (a tile, not the whole scene) |
| `sub_batch` | `i32` | Ordinal within the block |
| `n_pol` | `u8` | Polarization channels; $K$ when `amp_form` is `projected` |
| `n_terms` | `u8` | $Q$: 1 for a common curve; 1 to 4 for `component_curves` |

`AppliedBits`: `kAppliedTxGain` (1), `kAppliedRxGain` (2),
`kAppliedSpreading` (4), `kAppliedAtmosphere` (8). A consumer never applies a
flagged factor again. A `projected` batch must have both antenna-gain bits
set.

`CarrierPresence`:

| Bit | Name | Field it makes present |
| --- | --- | --- |
| `1 << 0` | `kHasExitPos` | `exit_pos`; absent means exit equals entry (single bounce) |
| `1 << 1` | `kHasInternalPath` | `internal_path` |
| `1 << 2` | `kHasVelocity` | `velocity` |
| `1 << 3` | `kHasFreqTableId` | `freq_table_id` (required for `FreqDep::table`) |
| `1 << 4` | `kHasTec` | `tec` (required for `FreqDep::dispersive`) |
| `1 << 5` | `kHasSourceEmission` | `source_emission` |
| `1 << 6` | `kHasLabels` | `instance_id`, `class_id`, `bounce_order` |
| `1 << 7` | `kHasSpectralCurves` | `spectral_curve_id`; set exactly when `freq_dep` is `component_curves` |
| `1 << 8` | `kHasPathCorrection` | `internal_path`; signed two-way propagation correction |

### CarrierArrays, CUDA

`[L...]` is the layout's leading axes (`[C]`, `[T, C]` or `[T, Ch, C]`). All
arrays share the anchor's device.

| Field | Type, shape | Unit | Meaning |
| --- | --- | --- | --- |
| `anchor` | `f64 [3]` or `f64 [T, 3]` | m | Absolute scene-frame origin of the positions |
| `entry_pos` | `f32` or `f64 [L..., 3]` | m | Scattering point where the transmit leg ends, relative to `anchor` |
| `exit_pos` | same dtype as `entry_pos`, `[L..., 3]` | m | Where the receive leg starts; `kHasExitPos` |
| `internal_path` | `f32 [L...]` | m | Extra path inside the scatterer (`kHasInternalPath`), or signed two-way propagation correction (`kHasPathCorrection`, bit 8). Set at most one of the two flags. |
| `velocity` | `f32` or `f64 [L..., 3]` | m/s | Scatterer velocity; `kHasVelocity` |
| `amplitude` | `c64 [L..., K]` source form; `[L..., n_pol]` projected; `[L..., Q, n_pol]` projected with component curves | $\sqrt{\mathrm{m}^2}$ | Scattering amplitude in the BSA convention; $K$ = 1, 2, 3, 4 for the source forms |
| `freq_table_id` | `u16 [C]` | | Row of `spectra->tables[0]`; `kHasFreqTableId` |
| `spectral_curve_id` | `u32 [L..., Q]` | | Curve IDs in `spectra`; `kHasSpectralCurves` |
| `tec` | `f32 [C]` | TEC units | Dispersive curve parameter; `kHasTec` |
| `source_emission` | `i64 [C]` | | Transmission ID echoed by an external RF system; `kHasSourceEmission` |
| `instance_id` | `i64 [C]` | | Scene instance; `kHasLabels` |
| `class_id` | `u16 [C]` | | Object class; `kHasLabels` |
| `bounce_order` | `u8 [C]` | | Number of bounces; `kHasLabels` |

Every sub-batch a mechanism submits to the scatter stage must use the pulse
block's anchor; the stage publishes the first sub-batch's anchor for all
gathered carriers.

**What the shipped scatter stage publishes:** `layout = per_tx`,
`amp_form = projected`, `n_pol = 1`, `n_ch = 1`, `n_terms = 1`,
`freq_dep = none`, `presence = kHasVelocity | kHasLabels`,
`end_of_block = 1`, with `anchor f64 [3]`, `entry_pos f64 [T, C, 3]`,
`velocity f32 [T, C, 3]`, `amplitude c64 [T, C, 1]`, and `[C]` labels
(`point_carrier_fields` in `src/simulator/plugins/simulation/common/stage_planning.hpp`).
For stepped-frequency synthesis, if a bound mechanism declares
`kMechanismProvidesPathCorrection`, the stage adds `kHasPathCorrection` to
`presence` and publishes `internal_path f32 [T, C]`. It sets the correction
to zero for sub-batches that omit it.
Its mechanisms may submit only `per_tx`, `f64`-position, frequency-independent
(`freq_dep = none`, `n_terms = 1`) sub-batches in the `scalar_identity` or
`diagonal` form; `symmetric` and `full` are refused
(`src/simulator/plugins/simulation/synthesis/carrier_sink.hpp`,
`src/simulator/plugins/simulation/synthesis/carrier_link.cu`). Synthesis refuses a
carrier batch with `kHasExitPos`, `kHasInternalPath`, `kHasFreqTableId`,
`kHasTec`, `kHasSourceEmission` or `kHasSpectralCurves`, any spectral store,
or the `per_tx_channel` layout (`synthesis_kernels.cu` in
`src/simulator/plugins/simulation/synthesis/`). The projection rules are in
[conventions.md](conventions.md#polarization).
The projected amplitude already contains both antenna fields, the propagation
loss and phase (`kAppliedAtmosphere`) and the receive aperture
$\lambda/\sqrt{4\pi}$; spreading and transmit power are applied in synthesis.

### Spectral descriptors

`SpectralCurveStore` holds `curves` (`SpectralCurveDesc[curve_count]`) and
`tables` (`FreqTable[table_bank_count]`). A `FreqTable` has `freq_hz`
(`f64 [K]`, CUDA) and `gain` (`c64 [N_tables, K]`, CUDA, complex amplitude
multiplier per frequency). A `SpectralCurveDesc` has `kind` (`constant`,
`power_law`, `table`, `dispersive`), `alpha_num`/`alpha_den`,
`reference_frequency_hz` (`double`, > 0 except for `constant`), `tec` (≥ 0), and
`table_bank`/`table_row`. Curves are dimensionless; coefficients carry
$\sqrt{\mathrm{m}^2}$. `FreqDep::table` needs exactly one table bank. The
store is passed with a `SpectralCurveBinding` (store plus `ContractOwner`).
The shipped scatter stage publishes `freq_dep = none` and no store.

**Carrier sink.** A scattering mechanism hands carriers to the scatter stage
through `ICarrierSink` (`<curf/simulation/interfaces.hpp>`). For each
sub-batch it calls `reserve(header, spectra, &reservation, ctx)`, fills the
returned `CarrierArrays` on `ctx.stream`, then calls exactly one of
`submit(header, token, ctx)` or `cancel(token, ctx)` for that token, in any
order across tokens.

- `spectra` is a `SpectralCurveBinding`. An empty binding has a null `store`
  and an empty owner; a non-null store needs a complete owner, and a store
  without an owner, or an owner without a store, is refused ("spectral store
  and owner must be paired", `validate(const SpectralCurveBinding&)`).
- A successful `reserve` acquires an owner reference for the store and
  enqueues the waits for storage reuse and cache readiness on `ctx.stream`; no
  host wait is needed. A failed `reserve` transfers no token and no reference.
  The reserved store is the only source of `CarrierBatch::spectra` for that
  token.
- `submit` records readiness on `ctx.stream` and hands the arrays and the
  binding to the sink, which keeps them until every downstream lease and GPU
  use completes. `submit` must pass the header given to `reserve`.
- `cancel` returns an unused token; queued uses are covered by `ctx.stream`.

Store rules checked by `validate(const SpectralCurveStore&)` and
`validate(const CarrierBatch&)`: every table bank of a store is on one CUDA
device ("spectral store table banks use different devices"), and that device
is the carrier anchor's ("spectral tables differ from carrier device");
`FreqDep::table` needs the store with exactly one bank ("common tables
require exactly one bank") and `freq_table_id` present; a `table` curve's
`table_bank` and `table_row` must exist in the store. Structural validation
does not read the `freq_table_id` values, which are in CUDA memory.

The sink that the shipped scatter stage passes to its mechanisms
(`src/simulator/plugins/simulation/synthesis/carrier_sink.hpp`) refuses any non-empty
binding ("carrier sink reserve differs"): a mechanism bound to
`curf.simulation.stage.scatter` must reserve with an empty `SpectralCurveBinding`.

## SignalBlock (ID 3)

Received complex samples of one block, with their units.

| Member | Type | Meaning |
| --- | --- | --- |
| `header` | `SignalBlockHeader` (128 bytes, host) | Domain, unit, dtype, shape, sample axis, noise |
| `data` | `[Ch, W, S]`, dtype from the header, dense, 256-byte aligned | Samples |

### SignalBlockHeader

| Field | Type | Unit | Meaning |
| --- | --- | --- | --- |
| `contract` | `ContractId` | | 3, 1.0 |
| `block_index` | `u64` | | Block |
| `receiver_id` | `u32` | | Receiver |
| `domain` | `Domain` | | `fd_stepped`, `fast_time`, `dechirped`, `one_way` |
| `unit` | `SampleUnit` | | `sqrt_w`, `counts`, `volts`, `normalized` |
| `dtype` | `DType` | | `c64`, `ci16`, or `c128` (reference solvers only) |
| `window_order` | `WindowOrder` | | `physical` or `fmcw_loop_major` |
| `n_ch`, `n_win`, `n_samp` | `i32` | | $Ch$, $W$, $S$ |
| `axis0` | `f64` | s or Hz | Time domains: first sample, seconds after the window reference. FD: first frequency |
| `axis_step` | `f64` | s or Hz | Time domains: $1/f_s$. FD: $\Delta f$. Positive |
| `noise_power` | `f64` | unit² | Declared complex noise variance per sample, DC excluded |
| `nesz_m2` | `f64` | m² | Noise-equivalent sigma zero; `fd_stepped` only, NaN otherwise |
| `cal_constant` | `f64` | | Radiometric constant, ≥ 0 |
| `phase_sgn` | `i8` | | Always −1 |
| `chirps_per_loop`, `loops` | `u32` | | With `fmcw_loop_major`: `chirps_per_loop × loops = n_win`; 0 otherwise |

Validation rules (`signal_header` in `src/simulation/contracts/validation.cpp`):
inside the pipeline the unit is `sqrt_w` or `counts`, or `normalized` for
dechirped `c64`/`c128` data; `counts` if and only if the dtype is `ci16`;
`axis_step > 0`; `noise_power ≥ 0`.

Synthesis (`curf.simulation.stage.synthesize`) produces noise-free `c64` samples in
`sqrt_w`. `curf.simulation.stage.receive` applies its `IReceiverEffect` list in order
and sets `noise_power` from the stream's description. The shipped ADC effect
(`curf.receiver_hw.adc`) keeps `c64` samples in the input unit, quantized to
multiples of `SignalDescription::quantization_step`. No shipped stage
produces `ci16` `counts`.

The shipped receive filter reports the noise variance for its full impulse
response. It starts at rest in each receive window. Early samples can have
lower variance, and the mean variance in a short window can be lower than
`noise_power`.

### SignalDescription (composition time)

Each `SignalBlock` port also carries a `SignalDescription` in its capacity,
the same for every block. Synthesis describes its output; each receiver
effect transforms the description of its input (`IReceiverEffect::describe`);
downstream stages read it instead of binding the receiver models.

| Field | Type | Unit | Meaning |
| --- | --- | --- | --- |
| `domain`, `unit`, `dtype` | as in the header | | |
| `noise_power` | `f64` | unit² | Declared complex noise variance for an unblanked sample. Equals the header value. |
| `noise_bandwidth_hz` | `f64` | Hz | Bandwidth that turns a noise density $N_0$ into the declared sample variance $N_0 B$ |
| `sample_rate_hz` | `f64` | Hz | $1/$axis step in the time domains; 0 in `fd_stepped` |
| `quantization_step` | `f64` | unit | ADC LSB per quadrature; 0 for continuous samples |
| `fd_fourier_scale_s`, `fd_noise_interval_s` | `f64` | s | Physical stepped-FD scaling $T_{ref} = \sqrt{E/(N\Delta f)}$ and $1/\Delta f$; 0 otherwise |
| `proper_noise` | `bool` | | I and Q noise have equal variance and no correlation |
| `complex_linear` | `bool` | | Every map so far was a complex gain or phase; IQ imbalance clears it |
| `dc_free` | `bool` | | No deterministic DC offset added |
| `gate_enabled`, `gate_s` | `bool`, `TimeInterval` | s | Receive gate on the window's sample axis |
| `blanks_s`, `blank_count` | `const TimeInterval*`, `size_t` | s | Sorted, disjoint hard-blank intervals |
| `geometry` | `LinkGeometry` | | `monostatic` or `bistatic` |

## TruthRecord (ID 4)

Simulation truth for one block, in host or pinned host memory. Each group is
either entirely absent or fully present with consistent row counts.

| Group | Fields (type, shape) | Meaning |
| --- | --- | --- |
| `tracks` (`InstanceTrack`) | `instance_id i64 [N]`, `class_id u16 [N]`, `time f64 [N, K]` (s after `header.epoch`), `position f64 [N, K, 3]` (m, scene frame), `velocity f64 [N, K, 3]` (m/s) | Instance trajectories |
| `energy` (`EnergyTable`) | `instance_id i64 [E]`, `mechanism_id u32 [E]`, `bounce_order u8 [E]`, `external_rf_id i64 [E]` (−1 unless an external RF system), `energy_j f64 [E]` (J at the receiver input) | Received energy by source |
| `point_targets` (`PointTargetTruth`) | `instance_id i64 [M]`, `window_index i64 [M]`, and `f64 [M]`: `range_m`, `doppler_hz`, `azimuth_rad`, `elevation_rad`, `signal_power_w`, `tx_range_m`, `rx_range_m`, `bistatic_angle_rad`, `rcs_sqm` | One row per (target, window) |
| `provenance` (`Provenance`) | `plugin_names u8 [P, 64]`, `plugin_versions u8 [P, 32]`, `plugin_sha256 u8 [P, 32]`, `rng_namespaces u64 [R]` | Plug-in and RNG provenance; the three plug-in tables are present together, `rng_namespaces` is checked on its own |

Point-target truth: `tx_range_m` $R_t$ and `rx_range_m` $R_r$ (m) are the two
leg lengths at the source transmit time, `range_m` is $(R_t + R_r)/2$,
`doppler_hz` is $-f_c(\dot R_t + \dot R_r)/c$, azimuth and elevation are of
the receive leg (rad), `bistatic_angle_rad` is the angle between the
target-to-transmitter and target-to-receiver directions (0 when monostatic),
`signal_power_w` is the target's peak received signal power at the receiver
input before any receiver effect (W), and `rcs_sqm` is the realized RCS (m²)
of that echo.

The shipped scatter stage publishes only `point_targets`, in pinned host
memory, with rows `[window, carrier]` over the carriers of the mechanisms that
declare `kMechanismProvidesTruth`; the other groups are absent. With truth
enabled, configure fails unless at least one bound mechanism declares
`kMechanismProvidesTruth` (of the shipped mechanisms, only
`curf.simulation.scattering.points` does). With `execution.truth_enabled: false` no
truth is produced.

## SceneSnapshot (ID 5)

The run's scene, passed to every `prepare` in `RunContext::scene` and to
scattering mechanisms per block. `RunContextOwner` builds one with no
instances and no scatterer clouds.

| Field | Type, shape | Unit | Meaning |
| --- | --- | --- | --- |
| `contract` | `ContractId` | | 5, 1.0 |
| `scenario_id` | `u64` | | Must equal each block's `scenario_id` |
| `version` | `u64` | | Must equal each block's `scene_version` |
| `frame.crs` | `char[64]` | | Projected CRS identifier (for example `"EPSG:32633"`), NUL-terminated, may be empty |
| `frame.reference_anchor` | `f64[3]` | m | Projected origin of the reference tile |
| `frame.recenter_origin` | `f64[3]` | m | Recentering origin |
| `instances.instance_id` | `i64 [I]`, host | | Instance |
| `instances.class_id` | `u16 [I]`, host | | Class |
| `instances.kinematics_entity` | `u64 [I]`, host | | `IKinematics::entity_id` that drives the instance; 0 for static |
| `instances.pose` | `f64 [I, 4, 4]`, host | m | Static pose, scene frame |
| `clouds` | `u8 [K, sizeof(ScattererCloud)]`, host | | Scatterer cloud descriptors |
| `materials` | `u8 [M, row_bytes]`, host, optional | | Opaque material rows; the material provider defines them |

`ScattererCloud` (CUDA arrays, one device per cloud): `reflectivity_form`
(`AmpForm`, never `projected`), `anchor f64 [3]`, `position f32 [N, 3]` (m,
relative to `anchor`), `normal f32 [N, 3]`, `area_m2 f32 [N]`,
`reflectivity c64 [N, K]` ($\sqrt{\mathrm{m}^2}$, BSA), `class_id u16 [N]`,
`material_id u16 [N]`, `instance_id i64 [N]`.

## ComplexRasterBlock (ID 6)

One complex SAR image `[channel, Y, X]` with its physical axes and full
collection provenance. The producers are the SAR imagers.

| Field | Type | Unit | Meaning |
| --- | --- | --- | --- |
| `header` | `BlockHeader` | | `presence` is 0 |
| `source_signal` | `SignalBlockHeader` | | Header of the raw input signal; `receiver_id`, `block_index`, `n_ch` and `n_win` match |
| `collection_id` | `u64` | | Collection identity, nonzero |
| `collection_epoch` | `Epoch` | ns | Collection reference |
| `collection_first_window` | `i64` | | First window of the collection |
| `collection_windows` | `i32` | | Planned windows in the collection |
| `contributing_windows` | `i32` | | Windows that contributed so far |
| `n_ch`, `n_y`, `n_x` | `i32` | | Product shape, all > 0 |
| `kind` | `RasterKind` | | `sar_image` |
| `unit` | `RasterValueUnit` | | `sqrt_w`, `counts`, `volts`, `normalized`, `sqrt_m2` |
| `phase_reference` | `RasterPhaseReference` | | `pixel_refocused`: each pixel's phase is referenced to its own position |
| `dtype` | `DType` | | `c64` |
| `complete` | `u8` | | 1 when every planned window contributed |
| `frame` | `SceneFrameInfo` | | As in `SceneSnapshot` |
| `tx_phase_ref_id`, `rx_phase_ref_id` | `u32` | | Phase references |
| `grid_origin_scene` | `f64[3]` | m | Image-plane origin, scene frame |
| `grid_x_direction`, `grid_y_direction` | `f64[3]` | | Orthonormal image-plane axes |
| `axis_x`, `axis_y` | `RasterAxis` | | Physical axes |
| `processing` | `RasterProcessing` | | How the product was formed |
| `noise_power` | `f64` | value unit² | Noise variance of every pixel; finite and ≥ 0 |
| `data` | `c64 [Ch, Y, X]` | value unit | CUDA inside the pipeline, pinned host when exported |
| `source_window_index` | `i64 [collection_windows]`, pinned | | Consecutive window indices from `collection_first_window` |
| `source_transmission_id` | `i64 [collection_windows]`, pinned | | Unique, ≥ 0 |
| `source_time_s` | `f64 [collection_windows]`, pinned | s | After `collection_epoch`; nondecreasing |
| `source_srp` | `f64 [collection_windows, 3]`, pinned | m | SRP per window |
| `window_x`, `window_y` | `f64 [window_length_x]`, `f64 [window_length_y]`, pinned | | Explicit finite window weights, when `processing.window_x`/`window_y` is `explicit_weights`; absent otherwise |

`RasterAxis`: `kind` (`scene_x` for `axis_x`, `scene_y` for `axis_y`),
`unit` (`meters`), and `values` (`f64 [length]`, pinned host, finite and
strictly increasing).

`RasterProcessing` records the windows and transforms already applied;
consumers must not apply these scales again: `fft_length_x`, `fft_length_y`
(0 when no FFT was applied along that axis), `window_length_x` (equals
`source_signal.n_samp`), `window_length_y` (equals `collection_windows`),
`window_x`, `window_y` (`rectangular` or `explicit_weights`), `fft_scale_x`,
`fft_scale_y`, `sum_scale` (all > 0), and `normalization_id` (identifier of
`[A-Za-z0-9._+-]`). A time-domain SAR image uses a rectangular X window and
an unscaled X FFT of at least `n_samp` points.

## PulseArrayBlock (ID 9)

Dense processing data before the Doppler transform.

| Field | Type, shape | Meaning |
| --- | --- | --- |
| `header` | `BlockHeader` | `presence` is 0 |
| `data` | `[channel, pulse, range]`; `f32`, `f64`, `c64` or `c128`; CUDA inside the pipeline | Axis 1 equals `header.window_count` |
| `range_taper` | `TaperRecord` | The window applied along the range axis when the range bins were formed: the matched filter's taper for pulse compression (`curf.dsp_pc_rd.pulse_compression`), the range FFT's window for FMCW (`curf.dsp_fmcw_fft.range_fft`); carried unchanged by stages that keep the range bins (`curf.dsp_beamforming.beamforming`); `unreported` otherwise |

No IQ unit or physical sample axis is implied by the record. The physical
range axis travels in the port's `MapAxes`. The shipped producers write
`c64`.

## DetectionMapBlock (ID 10)

Detection maps of one complete CPI, `[batch, Doppler, range]`.

| Field | Type | Meaning |
| --- | --- | --- |
| `header` | `BlockHeader` | `presence` is 0 (input envelope: only `rdmap`) or `kDetectionMapsPresent` (all four maps) |
| `rdmap` | `f32`, `f64`, `c64` or `c128`, `[B, D, R]` | Range-Doppler map |
| `power` | real, `[B, D, R]` | Cell power; present with `kDetectionMapsPresent` |
| `noise_estimate` | real, `[B, D, R]` | CFAR noise estimate per cell |
| `rdmap_detects` | real, `[B, D, R]` | Detection result per cell |
| `tnow` | `f64` | Opaque caller clock value |
| `policy` | `DetectionMapPolicy` | Threshold arithmetic: `inclusive` (input envelopes) or `strict` |
| `doppler_window` | `TaperRecord` | Pulse-axis window the Doppler stage applied (`curf.dsp_pc_rd.range_doppler` or `curf.dsp_fmcw_fft.doppler_fft`) |
| `range_taper` | `TaperRecord` | The range-axis window from the input `PulseArrayBlock` (see above) |

- The real maps use the real precision matching `rdmap` (`f32` for `f32`/`c64`,
  `f64` for `f64`/`c128`), the same shape and the same device.
- A CPI that spans several blocks yields one map, published on the block that
  ends the CPI. Its header is that last block's; the maps hold all of the
  CPI's Doppler rows. Earlier blocks leave the port unpublished.
- `curf.dsp_pc_rd.range_doppler`, `curf.dsp_fmcw_fft.doppler_fft` and
  `curf.dsp_fmcw_fft.rx_combine` publish input envelopes (`presence` 0,
  `inclusive`). `curf.dsp_fmcw_fft.rx_combine` copies `tnow`, `doppler_window`
  and `range_taper` from its input. `curf.dsp_cfar.cfar` publishes all four
  maps with `strict`, copying `tnow`, `doppler_window` and `range_taper`.
- The Doppler stages set `tnow` to `time_origin_s` + (block epoch −
  `reference_epoch_gps_ns`), in seconds, from their params.
- Doppler frequency signs differ by domain: an opening range is negative
  Doppler on PD maps and positive Doppler on FMCW maps; see
  [conventions.md](conventions.md#sign-and-phase-conventions).
- The physical axes travel in the port's `MapAxes`.

### MapAxes

| Field | Type | Unit | Meaning |
| --- | --- | --- | --- |
| `range_origin_m` | `f64` | m | Range of bin 0 |
| `range_bin_spacing_m` | `f64` | m | Range step, > 0 |
| `doppler_bin_spacing_hz` | `f64` | Hz | Doppler step, > 0; NaN for range only |
| `velocity_bin_spacing_mps` | `f64` | m/s | Signed velocity step: negative on PD maps, positive on FMCW maps, so positive velocity is an opening range on both; NaN for range only |
| `doppler_zero_bin` | `i64` | | Bin of zero Doppler; −1 for range only |
| `geometry` | `LinkGeometry` | | `monostatic` (range $c\tau/2$) or `bistatic` (range sum $c\tau$) |

The bin formulas are in [conventions.md](conventions.md#range-bin-and-doppler-bin-sampling).

### TaperRecord (40 bytes)

| Field | Type | Meaning |
| --- | --- | --- |
| `family` | `TaperFamily` | `unreported`, `none`, `rectangular`, `hann`, `hamming`, `blackman_harris`, `taylor`, `chebyshev`, `kaiser`, `blackman`, `custom` (a window given by its coefficients) |
| `nbar` | `i32` | Taylor $\bar n$ (≥ 1); 0 for other families, `custom` included |
| `sidelobe_db` | `f64` | Taylor and Chebyshev sidelobe level, dB, > 0; 0 otherwise |
| `beta` | `f64` | Kaiser $\beta$, ≥ 0; 0 otherwise |
| `coherent_gain` | `f64` | $\sum w / N$ over the $N$ weights $w$ applied |
| `enbw_bins` | `f64` | $N \sum w^2 / (\sum w)^2$; NaN when $\sum w = 0$ |

An `unreported` record is all zero. The weights themselves are not
normalized.

## DetectionClustersBlock (ID 11)

Clustered detections in host memory, produced by
`curf.dsp_cluster.detection_cluster` from a CFAR result map. The stage publishes
none for a block whose producer published no map (every block of a
multi-block PD CPI but the last).

| Field | Type, shape | Unit | Meaning |
| --- | --- | --- | --- |
| `header` | `BlockHeader` | | `presence` is 0 |
| `samples` | `i64 [rows, 3]` | | `[batch, Doppler, range]` index of each detection |
| `labels` | `i64 [rows]` | | Cluster label; rows with equal nonnegative labels form one cluster; −1 is DBSCAN noise |
| `weights` | `f32 [rows]` | | `power / noise_estimate` of the cell |
| `noise_estimate` | `f32 [rows]` | | CFAR noise estimate at the detection |
| `phase` | `f32 [rows]` | rad | Phase of the `rdmap` cell, `atan2(Im, Re)` |
| `core_indices` | `i64 [cores]` | | Rows that are DBSCAN core points |
| `physical_coordinates` | `f64 [rows, 3]` | m, Hz, m/s | `[range_m, doppler_hz, radial_velocity_mps]` on `axes`; with bistatic axes the range sum and the range-rate sum |
| `tnow` | `f64` | | Copied from the source map |
| `source_shape` | `i64[3]` | | Shape of the source map |
| `cluster_count` | `i64` | | Number of clusters |
| `axes` | `MapAxes` | | The source map's axes; must have a Doppler axis |
| `policy` | `DetectionMapPolicy` | | The source map's policy |

All views, including empty ones, borrow the runtime's host output tensors;
retain the message (an `OutputLease`) to keep them past the consumer call.

## Messages and Session inputs

`MessageView` (`<curf/simulator/runtime/stage_io.hpp>`) is how a stage receives an
input: `contract`, a pointer to the record, its byte size, and the
`ContractOwner`. `Inputs::at(port)` returns null for an absent optional input
or a port whose producer did not publish this block. A Session can feed an
unconnected input from outside (`execution.inputs` plus
`stages.<name>.capacity.inputs`); the caller passes an `InputBinding` with a
complete owner, and the runtime checks the record against the declared
capacity before admitting the block. A pipeline with `execution.memory_plan`
refuses any `execution.inputs` entry ("planned repartition does not map
external ingress").

**Unpublished outputs.** A stage may leave an output port unpublished for a
block (`curf.dsp_pc_rd.range_doppler` publishes its map only on the block that
ends the CPI). For a consumer, `Inputs::at(port)` is then null: an optional
input sees no record, and a required input fed by that port fails the block
("required producer output was not published"). For a caller that reads
reported outputs, three calls say whether the current block published a port:

| Call | Header |
| --- | --- |
| `bool CompletedBlock::published(std::size_t node, std::size_t port) const noexcept` | `<curf/simulator/runtime/executor.hpp>` (Session and queued executor) |
| `bool OneSlotExecutor::published(std::size_t node, std::size_t port) const noexcept` | `<curf/simulator/runtime/executor.hpp>` |
| `bool Composition::published(ParamString stage, ParamString port) const noexcept` | `<curf/simulator/runtime/composer.hpp>` |

Each also returns false for an unknown node, stage or port and when no output
is available. `output(...)` on an unpublished port returns `invalid_argument`
instead of a lease ("output was not published" from `CompletedBlock` and
`OneSlotExecutor`; `Composition::output` replaces the message with
"composition failed; see configuration error"); check `published` first. `Session::output_endpoint(stage,
port, node, output)` gives the indices for `CompletedBlock`. Test:
`absent_outputs.cfar_writer_run` (a producer that publishes a map only on odd
blocks, through CFAR and the detection writer: output only for the published
blocks).

## Limits

- Structural validation does not check physical values, CUDA payloads, or
  that device caches equal their host rows.
- A contract ID outside the shipped set needs an authored `view_bytes`
  capacity and an owner on every publication; no stage can derive its
  capacity.
- `ContractId` minor versions are accepted up to the known minor by
  `validate`, but a flow requires equal versions at both ends.
