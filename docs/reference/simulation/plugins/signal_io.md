<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# signal_io

## Purpose

`signal_io` registers two sink stages that write run data to disk.
`curf.signal_io.signal_writer` writes the received IQ of each block and its metadata.
`curf.signal_io.detection_writer` writes the range-Doppler map, power, noise
estimate and detection arrays of each CPI with the physical axes of the map.
Both are host stages with no outputs. They are the shipped way to get data out
of a run for analysis outside the SDK.

The plug-in file is
`<install-prefix>/lib/curf/plugins/libcurf_signal_io_plugin.so`. The
block writer `curf.simulation.io.block_writer` is registered by the
[simulation](simulation.md) plug-in, not by this one.

## What it registers

| Type name | Kind | Interface |
| --- | --- | --- |
| `curf.signal_io.signal_writer` | stage | host stage (`IStage`, with `IStagePlanning`, `IStageCapacity`, `ICollectionStart` and `IRunFaultObserver`; flags `kHostStage`, `kStatefulAcrossBlocks`) |
| `curf.signal_io.detection_writer` | stage | host stage (same interfaces and flags) |

Both stages use reuse policy `block_retired`. The signal writer has an optional
`timeline` model slot (`ITimeline`). For DDM, bind the timeline's
`IDdmTimeline` extension and connect the schedule's `pulse` output.

## Inputs and outputs

| Stage | Port | Direction | Contract | Required |
| --- | --- | --- | --- | --- |
| `signal_writer` | `signal` | input | `SignalBlock` (id 3, version 1.0) | yes |
| `signal_writer` | `pulse` | input | `PulseBlock` (id 1, version 1.0) | only for DDM |
| `detection_writer` | `frame` | input | `DetectionMapBlock` (id 10, version 1.0) | no |

Neither stage has an output port.

`signal_writer` reads IQ samples from a runtime-supplied host copy of
`SignalBlock.data`, and the stage requires it to be `c64`. When the input port
carries a signal description (the output of the receive stage, with its
receiver effects), the writer checks each block's domain, unit and noise power
against it and records the description in every row.

`detection_writer` reads all four maps of the block on the host. It requires
`presence` 1 (all four maps present), which CFAR publishes. The output of the PD
range-Doppler stage or of an FMCW Doppler FFT carries only the range-Doppler map;
composition (and so `--validate`) refuses it at `$.stages.<name>.capacity`
(`detection writer input carries only the range-Doppler map; the writer needs all
four maps ...`). A block whose header identity or `presence` differs at run time
fails with `detection writer block identity or presence differs`. The input is optional
per block: a block for which the producer published no map writes no files and
no row, so that block index is a gap in the manifest. A CPI that spans several
blocks has one map, written on its last block.

At composition the detection writer requires the input port to carry both a
range axis and a Doppler axis, with finite positive spacings and a zero-Doppler
bin inside the map. PD pulse compression and range-Doppler publish them; the
FMCW stages publish them only with their `timeline` and `waveform` models bound.
Otherwise composition fails at `$.stages.<name>.capacity` with
`detection writer input has no range axis ...` or `... no Doppler axis ...`.

### Files written

Both writers write into one fresh directory (`output_dir`): payload files, a
`frames.jsonl` manifest with one JSON object per line, and a completion record.
Each payload file is written and closed before its manifest row is appended,
and every row is flushed, so a reader can trust the rows it sees. Files are
created exclusively; a repeated block index cannot overwrite a file.

| File | When | Content |
| --- | --- | --- |
| `manifest.partial` | Written at `prepare`, when the directory is created. | `{"format_version":1,"complete":false}` |
| `manifest.json` | Replaces `manifest.partial` (rewritten, then renamed) when the writer closes with no write error, no run fault and no stop. | `{"format_version":1,"complete":true}` |

A run that faults or is stopped (`Composition::stop`, `Session::stop`, or
SIGINT or SIGTERM in `curf-run`) tells the writer through
`IRunFaultObserver` before its finish, and the directory keeps
`manifest.partial` with `"complete":false` and has no `manifest.json`
(`OutputDirectory` in `include/curf/io/output_directory.hpp`). A reader
treats a directory without `manifest.json` as incomplete.

`signal_writer`:

| File | Content |
| --- | --- |
| `block-<block_index>.c64` | dense little-endian `c64` `[channel, window, sample]` array (`<c8`), real part first |
| `frames.jsonl` | one row per block |

Row keys: `schema` (1), `file`, `dtype` (`<c8`), `shape` (`[n_ch, n_win, n_samp]`),
`element_strides`, `payload_bytes`, `byte_order` (`little`), `block_header` (every
field of the block header, reserved bytes included), `signal_header` (every field
of the signal header: domain, units, axes, noise power and so on), and, when the
input port carries a signal description, `signal_description` (including the
sample rate, quantization step, noise power and noise bandwidth) and, when it has
a receive gate or blank intervals, `receive_controls`.

DDM frame rows also carry `ddm_metadata`, the relative path to the
collection's `ddm-collection.json`. The sidecar records the code family,
first ramp ID, number of ramps and transmitters, ramps per code sample,
body-frame antenna offsets and native IQ convention. Linear offsets and
initial phases are inline. An empty `initial_phase_rad` array means zero phase
for every transmitter. Nonlinear codes use `ddm-phase-codes.f64le`, a
dense TX-major little-endian float64 table of authored phases in radians.
The JSON gives its path and shape.

`detection_writer`:

| File | Content |
| --- | --- |
| `block-<block_index>-rdmap.c64` | `rdmap`, `c64` `[batch, Doppler, range]` (`<c8`) |
| `block-<block_index>-power.f32` | `power`, `f32` (`<f4`) |
| `block-<block_index>-noise_estimate.f32` | `noise_estimate`, `f32` |
| `block-<block_index>-rdmap_detects.f32` | `rdmap_detects`, `f32` |
| `frames.jsonl` | one row per written map |

The arrays are written unchanged, NaN values included; nothing is shifted,
reordered or conjugated. Row keys: `schema` (1), `doppler_zero_bin`, `shape`
(`[batch, Doppler, range]`), `block_header`, `tnow` (null when not finite) and
`tnow_bits` (the raw 64-bit pattern as 16 hex digits), `policy` (the map's
`DetectionMapPolicy` by name: `strict`, as CFAR publishes it, or `inclusive`), `doppler_window` and
`range_taper` (objects with `family`, the family's parameters, `coherent_gain`
and `enbw_bins`, or `null` when no stage reported one), `axes` and `files`.
`axes` has three entries, each `{start, step, count}`: `range_m`
(`range_sum_m` for a bistatic map), `doppler_hz` and `velocity_mps`
(`range_rate_sum_m_s` for a bistatic map). For bin index $i$ the axis value is
`start + i * step`. The Doppler and velocity axes start at
`-doppler_zero_bin * step`. `files.<role>` holds `file`, `dtype` and `bytes`.

After a session re-arm (a new dwell), both writers close the current
`frames.jsonl`, publish that dwell's `manifest.json`, and write the next
dwell's files, `frames.jsonl` and `manifest.partial` into a subdirectory
`collection-<collection_id>/` of `output_dir`; dwell 0 stays in `output_dir`.
Each collection directory gets its own completion record. The re-arm is
refused if that subdirectory exists. A `Session::restage` of dwell 0 is
refused (`not_supported`), so dwell 0 always stays in `output_dir`.

## Parameters

From `curf-run --describe` of each type. Defaults and checks come from
`src/simulator/plugins/signal_io/src/signal_writer.cpp`, `src/simulator/plugins/signal_io/src/detection_writer.cpp`
and `src/simulator/plugins/signal_io/src/writer_support.hpp`. No other keys are accepted.

### `curf.signal_io.signal_writer`

| Name | Type | Unit | Default | Valid range | Effect |
| --- | --- | --- | --- | --- | --- |
| `output_dir` | string | path | required | absolute and equal to its lexically normalized form (no `.` or `..` segments, no repeated separators), 1 to 4096 characters, no NUL; the directory must not exist | Directory to create at `prepare`. Missing parent directories are created. A path that is not absolute and normalized is refused in `configure`, so `--validate` reports it: `$.stages.<name>: stage <name> (curf.signal_io.signal_writer) refused its configuration: writer output path must be absolute and normalized`. An existing directory fails `prepare` with `writer output directory already exists`. |
| `max_frame_bytes` | integer | bytes | absent: the largest block the input's capacity allows (67108864, 64 MiB, if the input does not size its samples) | 1 to 9223372036854775807 | Largest accepted IQ payload per block. Absent, it follows the collection (the producer sizes its output for the largest block the composition or its memory plan runs), so a run the plan admits is never refused here. A larger block fails with a work-limit error `signal frame exceeds writer byte limit: raise the signal writer's max_frame_bytes stage parameter, or leave it out to size it from the input`, after a log line with the frame's bytes and the cap. |
| `max_metadata_bytes` | integer | bytes | 65536 | 1 to 9223372036854775807 | Size of the buffer for one manifest row. A longer row fails with `signal metadata exceeds writer budget`, before the sample file is created. |

### `curf.signal_io.detection_writer`

| Name | Type | Unit | Default | Valid range | Effect |
| --- | --- | --- | --- | --- | --- |
| `output_dir` | string | path | required | as for `signal_writer` | Directory to create. |
| `max_frame_bytes` | integer | bytes | absent: the largest map the input's capacity allows (67108864, 64 MiB, if the input does not size its maps) | 1 to 9223372036854775807 | Cap on the four raw arrays of one map together. Absent, it follows the collection, so a scenario (which never sets it) writes any map the plan admits: a 65536-pulse `pd-scenario.yaml` writes its 152 MB maps. A larger map fails with `detection frame byte limit exceeded: raise the detection writer's max_frame_bytes stage parameter, or leave it out to size it from the input`, after a log line with the map's bytes and the cap (`detection frame needs 152043520 bytes; the detection writer's max_frame_bytes is 67108864`). |

Both writers declare their other defaults in the schema, so `--describe` shows them; `max_frame_bytes` has no schema default, because it is sized from the input when absent (its description says so).
A detection row is built in a fixed
16384-byte buffer; a longer row fails with `detection record exceeds its row
bound`.

## How to enable

Add the stage, connect the flow, and give a path that does not yet exist. The
pipeline `examples/simulation/scenarios/pulse-doppler/point-target/config/pd.yaml` has both
writers:

```yaml
stages:
  pd_output:
    type: curf.signal_io.signal_writer
    params: {output_dir: /REPLACE_WITH_FRESH_PD_OUTPUT_PATH/raw, max_frame_bytes: 65536}
  detections:
    type: curf.signal_io.detection_writer
    params: {output_dir: /REPLACE_WITH_FRESH_PD_OUTPUT_PATH/detections, max_frame_bytes: 1048576}
flows:
- [pd_receive.signal, pd_output.signal]
- [cfar.frame_out, detections.frame]
```

Validate (the file keeps its placeholder paths; replace them with `--set
stages.pd_output.params.output_dir=<new-dir>/raw` and the same for
`stages.detections` to run):

```bash
<install-prefix>/bin/curf-run <repo>/examples/simulation/scenarios/pulse-doppler/point-target/config/pd.yaml --validate \
  --plugin <install-prefix>/lib/curf/plugins/libcurf_simulation_plugin.so \
  --plugin <install-prefix>/lib/curf/plugins/libcurf_dsp_pc_rd_plugin.so \
  --plugin <install-prefix>/lib/curf/plugins/libcurf_dsp_cfar_plugin.so \
  --plugin <install-prefix>/lib/curf/plugins/libcurf_signal_io_plugin.so
```

The output is `{"valid":true}`. Generated PD and FMCW scenario pipelines
contain both writers; their directories are the `raw` and `detections`
subdirectories of the scenario's `output.dir`, plus `incident` when the
scenario sets `output.incident`.

## Cost and memory

The writers allocate no device memory. The runtime allocates the host copies of
the producer's tensors: for `signal_writer`, one `c64` `[channel, window, sample]`
array, $8\,C\,W\,N$ bytes per block; for `detection_writer`, $20\,B\,D\,R$ bytes
per map (one `c64` and three `f32` maps). `signal_writer` reserves
`max_metadata_bytes` for its row buffer at `prepare`; `detection_writer` uses a
fixed 16 KiB row buffer. Each block is written with plain `fwrite` calls
on the host stage's thread; no `fsync` is issued, so durability is the operating
system's.

Both stages report no private allocations to the memory planner. Under
`execution.memory_plan`, `signal_writer` accepts any planned block with a
positive window count; `detection_writer` accepts blocks of 1 to 512 windows
with exactly one transmission per window.

## Limits

- Fresh directory only. The writers never append to, reuse or overwrite an
  existing directory; running a pipeline twice with the same `output_dir` fails
  the second time. Give each run a new path.
- The path must be absolute and already normalized. Relative paths and paths
  with `.` or `..` segments are refused.
- A little-endian host is required.
- After the first write or close error, every later call fails with that error.
  Files already written stay in place; a partial directory, with
  `manifest.partial` and no `manifest.json`, is left behind.
- `detection_writer` needs the complete CFAR-style map (`presence` 1) and a
  producer chain that publishes both map axes. It cannot write a bare
  range-Doppler map from `curf.dsp_pc_rd.range_doppler` or `curf.dsp_fmcw_fft.doppler_fft`.
- `signal_writer` accepts `c64` signals only.
- Row size is bounded (`max_metadata_bytes` for the signal writer, 16 KiB for
  the detection writer); a row that overflows fails the block and is not
  truncated.
- The output format is JSON lines plus raw binary arrays; there is no HDF5, NPZ
  or compressed format. Reading is left to the analysis script.

## Tests

| Test | What it covers for this plug-in |
| --- | --- |
| `absent_outputs.cfar_writer_run` | The detection writer through `curf-run` when the producer publishes a map only on odd blocks: files and manifest rows exist only for the published blocks, in the one-block-at-a-time mode and with `--overlap`. |
| `map_axes.compose` | A detection writer whose input lacks the range axis or the Doppler axis is refused at its `$.stages.<name>.capacity` path with the messages quoted above. |
| `session_rearm.equivalence` | Each dwell's raw IQ, map, CFAR outputs and `frames.jsonl` written through a re-armed session equal those of a fresh run; later dwells are in `collection-<id>` directories. |
| `session_rearm.refusals` | A re-arm whose `collection-<id>` directory already exists is refused with nothing changed; a writer that cannot create that directory fails in apply with `io_error`, and the fault fails the following Session calls ([collection and re-arm](../../../how-to/simulation/plugins/support-rearm.md#refusals)). |
| `physics.pipeline.receiver_hw` | The signal writer's `frames.jsonl` records the stream description: sample rate, filter noise bandwidth, ADC step and noise power. |
| `physics.pipeline.pd`, `physics.pipeline.fmcw` | The physics tests read the writers' files and manifests as their measurement of the run. `physics.pipeline.pd` (`test_writers_mark_a_clean_run_complete`) requires a clean PD run to leave exactly two `manifest.json` files, each `{"format_version":1,"complete":true}`, and no `manifest.partial`. |
| `curf_run.interrupt` | SIGINT during a paced `--overlap` run of `pd.yaml` cut into four blocks: exit 130, and both writers leave `manifest.partial` with `"complete":false` and no `manifest.json`. |
| `curf_run.validate_configure` | `--validate` of `pd.yaml` with a relative signal-writer `output_dir`, with and without `--overlap`, exits 2 with the `configure` refusal quoted above, and creates no directory. |
| `curf_run.validate_no_cuda` | `--validate` with no CUDA device visible and both writers' `output_dir` set prints `{"valid":true}` and creates neither directory. |

Not covered by a dedicated test: the manifest keys of either writer as a
format (the tests above read the keys they need), `manifest.json` after a re-arm, the `output_dir` rules other than a relative path,
the existing-directory refusal, `max_frame_bytes`, `max_metadata_bytes`,
the detection writer's 16 KiB row bound, and the refusal of a `presence` 0 map.
`physics.pipeline.writer` tests the block writer of the simulation plug-in, not
these stages.
