<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Embedded simulator: a closed loop around `curf::Simulator`

A C++ program that embeds the pulse-Doppler simulator and drives it dwell by dwell, with no
YAML, no plug-in files and no `Session` code. It links one target, `cuRF::simulator`
([interface](../../../../docs/how-to/simulation/embed-the-simulator.md)), and nothing else: the CUDA runtime it
calls for its own device buffer (the `cudaMalloc` of caller storage) is part of that target's
link interface. The program checks
each dwell (below) and exits with 1 when a check fails. It is one of the
[embedded simulator examples](../README.md), whose project builds it as `embedded_simulator`.
The test `simulator.installed.example`
builds it against a copy of the installed SDK without its plug-in directory and runs it with
`LD_LIBRARY_PATH` unset; it fails if the program exits nonzero.

## What it shows

- **The radar.** X band (9.5 GHz), 10 kW peak, a 13-chip phase code with 100 ns chips, PRF
  5 kHz, 256 pulses per dwell, 450 samples at 10 MHz from 750 m to 7.5 km. Gaussian beams of
  10° and 26 dB gain on transmit and receive, four receive channels half a wavelength apart,
  thermal noise at 290 K with noise factor 3. One `sim::SimulatorConfig`, one `setup()`.
- **The world, owned by the program.** A ship sailing along +x at 8 m/s, its radar antenna
  on a mast 20 m above the sea;
  aircraft 1 in a level coordinated turn (200 m/s, −0.15 rad/s, about 3 g) at 4 km; aircraft 2
  flying straight in at 300 m/s from 6 km.
- **The first dwell in the configuration.** The aircraft (`SimulatorConfig::targets`) and the
  ship (one monostatic platform in `SimulatorConfig::platforms`) on five knots over the first
  dwell, `[0, pulses / PRF]` after the epoch: `setup()` prepares that dwell, and the first
  `execute()` runs it as prepared.
- **The loop, eight dwells.** From the second dwell on: `next_dwell()` gives the start and the
  interval the knots must cover; the program evaluates its flight model at five knots over that
  interval (positions and velocities); `update_targets()` and `update_platform()` hand them over.
  Every dwell: `execute()` runs it; `device_output()` and `host_output()` give the IQ,
  `dwell_start()` and `noise_power()` the dwell's values.
- **Changes between dwells.** Dwell 2 points the beam at aircraft 1 (`update_beam`), dwell 3
  switches to a P4 code of the same length (`update_waveform`), dwell 4 makes the Simulator
  write into a `cudaMalloc` buffer of the program (`set_output_storage`), dwell 5 changes to
  PRF 4 kHz and 200 pulses (`update_timing`), dwell 6 points the beam again and goes back to
  Barker-13.
- **A check the reader can make.** For each dwell the program runs a matched filter on
  channel 0 of the host IQ, sums it over the pulses, and prints the ranges of the two
  strongest lags next to the true ranges of the two aircraft at mid-dwell from its own flight
  model.
- **Self-checks.** `verify_dwell` checks every dwell: its shape is `[4, pulses, 450]` with
  the pulses of the current timing (256, then 200 from dwell 5); its mean sample power is
  above 1.5 times the reported noise power (both aircraft are illuminated: the measured ratio
  is 2.2 or more); and each aircraft's true range has one of the two matched-filter peaks
  within two range bins (2 × 15 m). A failed check prints what failed, and the program exits
  with 1; otherwise it ends with "every dwell passed its checks".
- **Errors.** Every call's `Status` is checked; a refusal or failure prints the call, the
  status message and `last_error()` (path and message), and the program exits with 1.

## Build and run

From the checkout root, set `SDK` and `DEPS` as described in the
[shared build instructions](../README.md#build-and-run).

```bash
cmake -S examples/simulation/embedded -B build/example-embedded -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER=g++-13 \
  -DCMAKE_PREFIX_PATH="$SDK;$DEPS"
cmake --build build/example-embedded --target embedded_simulator
build/example-embedded/embedded_simulator
```

The program uses logical CUDA device 0; `CUDA_VISIBLE_DEVICES` picks the GPU. The executable's
run path names the SDK's `lib` directory and the CUDA runtime's. The other libraries the SDK
loads (cuFFT, cuRAND, cuBLAS, cuSOLVER and cuSPARSE of the CUDA Toolkit, spdlog, fmt, yaml-cpp
and OpenSSL's crypto library) must be found by the dynamic loader; in the development container
they are, with or without `LD_LIBRARY_PATH`. The run takes about 0.4 s of wall time on an idle GPU.

## Expected output

From a Release build. The
`[curf] [info] array: ...` lines on stderr,
one per pipeline build, are left out. Samples, powers and ranges are the same on every run
(same inputs, same random key); the times are not.

```text
setup: 78.2 ms
dwell  start_ms  shape            execute_ms  storage  mean_power_W  noise_W   peak_ranges_m    truth_ranges_m   change
    0     0.000  [4, 256, 450]       35.14  library     2.638e-13  1.20e-13   4017.2  6055.8   4007.9  6041.1   first dwell (prepared by setup)
    1    51.200  [4, 256, 450]       18.33  library     2.642e-13  1.20e-13   4002.2  6025.8   3997.3  6025.4   knots
    2   102.400  [4, 256, 450]       40.39  library     6.757e-13  1.20e-13   3987.2  6010.8   3986.7  6009.7   knots, beam
    3   153.600  [4, 256, 450]       26.27  library     6.805e-13  1.20e-13   3987.2  5995.8   3976.1  5994.0   knots, P4 code
    4   204.800  [4, 256, 450]       19.26  caller      6.860e-13  1.20e-13   3972.3  5980.9   3965.5  5978.3   knots, caller storage
    5   256.000  [4, 200, 450]       47.09  caller      6.938e-13  1.20e-13   3957.3  5965.9   3955.1  5962.8   knots, PRF 4 kHz, 200 pulses
    6   306.000  [4, 200, 450]       40.75  caller      7.008e-13  1.20e-13   3957.3  5950.9   3944.7  5947.4   knots, Barker code, beam
    7   356.000  [4, 200, 450]       19.65  caller      7.060e-13  1.20e-13   3942.3  5935.9   3934.4  5932.1   knots
every dwell passed its checks
```

How to read it:

- **Start.** Each dwell starts where the last one ended: 256 pulses at 5 kHz last 51.2 ms,
  200 pulses at 4 kHz last 50 ms.
- **Shape.** `[channels, pulses, samples]`; dwell 5 has 200 pulses after `update_timing`.
- **`execute_ms`.** The first dwell runs the pipeline `setup()` prepared with the configuration's
  aircraft and ship: nothing is built (it is the first run of that pipeline, so it takes a little
  longer than an in-place dwell). Every later dwell is applied to the prepared pipeline in place:
  the knots, the chips, the beam, the output storage and the timing (dwell 5's 200 pulses are
  within `capacity.max_pulses`, which defaults to the 256 of `setup()`); nothing here rebuilds
  ([which changes rebuild](../../../../docs/reference/simulation/embedded-dwells.md#in-place-or-rebuilt);
  `Simulator::last_dwell()` reports the route of each dwell). The times in the sample above were
  measured when the beam and timing changes still rebuilt the pipeline (dwells 2, 5 and 6, about
  40–47 ms against 18–26 ms in place); those dwells now take about as long as the others.
- **Power.** `noise_W` is k T F B = 1.38e-23 × 290 × 3 × 10 MHz = 1.20e-13 W per complex
  sample. The mean sample power rises from about 2.2× to 5.6× the noise once the beam points
  at the aircraft (dwell 2).
- **Ranges.** Both aircraft close in: about 75 m over the eight dwells for aircraft 1 and
  110 m for aircraft 2. The lags are 15 m apart and the filter's peak falls on a sample at or
  after the echo's start, so each measured range here is 0 to 15 m above the true one.

A refused call stops the program with its detail. With knots that end at half the dwell, for
example, it prints:

```text
execute: a Simulator input is outside its range [targets.times: the target knots do not cover the instants the dwell queries (Simulator::next_dwell)]
```

## What to change first

- **The flight model.** `ship`, `turning` and `straight` are the program's own; replace them
  with yours. Keep the knots covering `[start + first_query_s, start + last_query_s]` from
  `next_dwell()` (here: five knots from `first_query_s` to `duration_s`). Knots may also span
  several dwells; an update is needed only when the motion changes.
- **More targets.** Up to `scene.max_targets` (4 here) and `scene.max_knots` (8) an update
  applies in place; beyond that the next dwell rebuilds with larger capacities. Set them to
  what the program will need. An update that changes which targets have a
  `silhouette_area_m2` (none here), their IDs, areas or order also rebuilds.
- **Fluctuation.** Both aircraft are Swerling 0; set `TargetTrajectory::fluctuation` for
  fluctuating returns.
- **The timing.** Without history pulses, a new PRF or PRI pattern, jitter, range gate start
  (`sample_delay_s`) and pulse count up to `capacity.max_pulses` change in place; the samples
  per pulse and the sample rate rebuild. Set `capacity.max_pulses` to the longest dwell the
  program will run: a longer one rebuilds once and raises it. A pipeline prepared for a short
  dwell runs a longer one as more blocks of its prepared size, so prepare it (`setup()`) with
  the dwell length that dominates.
- **The waveform.** Any pulsed family of `sim::WaveformFamily` except `fmcw`. A new carrier,
  peak power or transmit loss and any field the family reads (a bandwidth, a pulse length, a
  chip duration, a code) change in place, a code of another length up to
  `capacity.max_chips` included; another family, a stepped-FM step count and a longer code
  rebuild. Set `capacity.max_chips` to the longest code the program will send.
- **The output.** `device_output()` gives the device pointer for a consumer kernel;
  `host_output()` copies once per dwell to pinned host memory. Caller storage
  (`set_output_storage`) may be device, managed, pinned or pageable host memory.
