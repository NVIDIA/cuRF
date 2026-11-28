<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Embedding the simulator: `curf::Simulator`

`curf::Simulator` (`<curf/simulator/simulator.hpp>`, target `cuRF::simulator`) runs
one radar dwell by dwell inside a C++ program, over point targets, [land clutter](#land-clutter),
[terrain](#terrain), [the sea](#sea), [meshes](#meshes), [vessel wakes](#wakes) and
[ships riding the sea](#ship-motion): pulse-Doppler (monostatic or [bistatic](#bistatic)), a SAR
collection in fast time or in stepped frequency, or FMCW (sawtooth or triangle ramps,
TDM-MIMO). `setup()` takes the whole radar as one typed struct of SI values; `update_*` calls change one part between dwells;
`execute()` runs one whole dwell and leaves its raw receive IQ in one buffer shaped
`[channels, pulses, samples]`. Targets and the radar platforms move on time-sampled
trajectories that the program supplies. No call reads or writes YAML, loads a plug-in file,
throws, or exposes a block, stream or lease.

[`examples/embedded-simulator`](../../examples/embedded-simulator/README.md) holds complete
programs, each with its expected output: a [closed loop](../../examples/embedded-simulator/closed-loop/README.md)
of eight dwells with moving targets, a moving platform, a code change, a beam change, a PRF
change and caller output storage, and one program per kind of scenario (SAR in both domains with
the collection description, FMCW TDM-MIMO, bistatic, land clutter, motion models and explicit
pulse times, terrain, sea clutter, meshes, a vessel wake, ships riding the sea), each checking its
own output against physics it computes by hand.

For a plain-language explanation of every struct and field (units, defaults, typical values, when each is needed, common mistakes), see the [configuration guide](config-guide.md).

Contents: [what it is for](#what-it-is-for), [building and linking](#building-and-linking),
[the setup struct](#the-setup-struct) (with [the first dwell's targets and beam](#targets-and-beam)),
[trajectories](#trajectories),
[motion models](#motion-models), [explicit pulse times](#explicit-pulse-times),
[the dwell cycle](#the-dwell-cycle), [in place or rebuilt](#in-place-or-rebuilt),
[dwell identity](#dwell-identity), [SAR](#sar), [FMCW](#fmcw), [bistatic](#bistatic),
[land clutter](#land-clutter), [terrain](#terrain), [sea](#sea), [meshes](#meshes),
[wakes](#wakes), [ship motion](#ship-motion), [failures](#failures),
[threads and devices](#threads-and-devices),
[limits](#limits), [tests](#tests).

## What it is for

| | `curf::Simulator` | Pipeline from code ([tree layer](pipeline-from-code.md)) | Scenario YAML ([`curf-run`](../cli-reference.md)) |
|---|---|---|---|
| Input | Typed structs (`curf::sim`), SI doubles | A `ParamTree` pipeline document and run context | A scenario or pipeline file |
| Scope | Point targets in PD (monostatic or bistatic), SAR in fast time and in stepped frequency, and FMCW; land clutter in monostatic PD and FMCW, terrain in monostatic SAR, the sea in monostatic PD and SAR, meshes in every monostatic mode (with OptiX), vessel wakes over the sea, ship motion in monostatic PD and fast-time SAR | Any pipeline of registered stages and models | Every mode and scene |
| Output | Raw receive IQ of one dwell, one buffer | Every published port, block by block | Writer files |
| Between dwells | `update_*`; applied in place or by a rebuild, chosen by the library | `Session::rearm` for what a re-arm can change; anything else needs a new `Session` | One collection per run |
| Caller manages | Nothing below the dwell | Session, run context, streams, leases, block loop | Files |

Use the Simulator when a program owns the scene (it flies the targets and the platform) and
picks each dwell's radar parameters, and needs the raw IQ of each dwell back. Use the tree
layer for other pipelines (processing stages, plug-in models, writers, several receivers) or
to see per-block outputs. For SAR the Simulator returns the phase history and
a description of the collection, which the processing library can image ([SAR](#sar)).

What it is not:

- **Raw IQ only.** The output is the receive signal after the receive chain. No pulse
  compression, Doppler processing, detection, imaging or file writing.
- **Point targets, land clutter, terrain, the sea, meshes, wakes and ship motion;
  pulse-Doppler, SAR or FMCW.** Land clutter in pulse-Doppler and FMCW
  ([land clutter](#land-clutter)), terrain in SAR ([terrain](#terrain)), the sea in
  pulse-Doppler and SAR ([sea](#sea)), meshes in every mode in a build with OptiX
  ([meshes](#meshes)), vessel wakes over the sea ([wakes](#wakes)), ships riding the sea in
  pulse-Doppler and fast-time SAR ([ship motion](#ship-motion));
  `WaveformFamily::fmcw` is refused with `not_supported` (FMCW is a mode, not a waveform
  family: [FMCW](#fmcw)); the frequency domain is SAR's only
  ([SAR in the frequency domain](#sar-in-the-frequency-domain); `SampleDomain::frequency` with
  another mode is refused with `invalid_argument`).
- **One monostatic platform, or a transmitter and one receiver.** Bistatic is pulse-Doppler
  only ([bistatic](#bistatic)); three or more platforms (several receivers) are refused with
  `not_supported`.
- **Logical CUDA device 0 only** (`advanced.device_index` other than 0 is refused with
  `not_supported`).

How it works: each part is checked against the ranges of the model it configures, then the
typed values become a scenario-shaped tree that the scenario parser and builders read with
every default and derivation a scenario file gets ([scenario reference](../scenario-reference.md#scenario)).
The library then edits the result where a scenario cannot express it (the point scene's
[trajectory targets](../plugins/simulation.md#curfsimulationscenepoints),
[sampled platforms](../plugins/simulation.md#curfsimulationplatformsampled), the timeline's
staggered PRI, jitter, transmit loss and [transmission-ID offset](../extending/collection-and-rearm.md#a-pipeline-configured-for-a-later-dwell),
a stepped-frequency SAR timeline's per-pulse SRP Doppler,
and the execution section; an FMCW dwell's identity is its scenario first window and a
stepped-frequency SAR dwell's its scenario transmission IDs, so they need no edit) and configures a `Session` from the tree
([pipeline from code](pipeline-from-code.md)) with the simulation types registered as
built-ins. Between dwells it applies changes with `Session::rearm`
([collection and re-arm](../extending/collection-and-rearm.md)) when it can and builds a new
pipeline when it cannot; the dwells are the same byte for byte either way.

## Building and linking

```cmake
find_package(cuRF REQUIRED COMPONENTS simulator)
target_link_libraries(my_program PRIVATE cuRF::simulator)
```

- **Target.** `cuRF::simulator` (`libcurf_simulator.so`). Its link interface is
  `cuRF::core` and `cuRF::config`, the libraries whose types the header uses (`Status`,
  `Epoch`, `Device`, `config::Error`). `cuRF::core` brings `CUDA::cudart`, `matx::matx` and
  `CCCL::CCCL`. The runtime, the scenario builders, the simulation models, the land clutter
  model (`cuRF::land_clutter_core`, always built), the terrain models (`cuRF::terrain_core`
  and `curf_terrain_mechanism`, always built), the sea models (`cuRF::ocean_surface_model`
  with the ocean-surface core, and `cuRF::sea_clutter_mechanism` with the sea-clutter
  physics, always built; the terrain and sea-clutter mechanisms bring the complex-scene mesh
  occlusion, the OptiX tracer in a build with the OptiX headers), the vessel wake model
  (`cuRF::wake_model`: the model, the Kelvin waves and the film, bubble and foam fields,
  always built), the complex-scene models
  (`cuRF::complex_scene_models` with the solver core and the tracer, built only with the
  OptiX headers) and (with `CURF_BUILD_RECEIVER_HW=ON`) the receiver hardware effects are
  linked privately, their symbols kept local; nothing is loaded from disk.
- **Needed libraries and size.** `libcurf_simulator.so` needs the SDK libraries
  `libcurf_simulation`, `_runtime`, `_radio`, `_contracts`, `_taper`, `_core` and `_config`
  (in its public link interface; the wake model validates its params with it), the CUDA
  runtime and cuFFT, besides the toolchain's C and C++ runtime libraries. The content linked in
  adds no other: the tracer links the CUDA driver library, but nothing in the Simulator's library
  calls the driver directly (it reaches OptiX through `dlopen`), so the linker records no
  `libcuda`. `simulator.needed_libraries` checks that `libcuda`, `libnvoptix` and every other
  cuRF shared library (a plug-in or a content library) are absent and the SDK libraries above,
  the CUDA runtime and cuFFT present; the toolchain's libraries are not checked. In this
  repository's build with the OptiX headers the library holds 31.5 MB (30.4 MB of text): the complex-scene models
  with the solver core add about 9 MB to the 21.3 MB with terrain and the sea, and the wake model
  about 1 MB. A build without the OptiX headers holds 22.4 MB (21.8 MB of text), the wake model included.
- **Configure time.** `simulator` is a native component, so `find_package` runs the package's
  full dependency path ([build reference](../build-reference.md#package-consumers)): the GCC 13,
  C++20, ABI and index-width toolchain checks, CUDA Toolkit 13, and the CCCL 3.3.4 and MatX 1.1.0
  package configurations found exactly, with the CCCL header probe. The dependency prefix must be
  on `CMAKE_PREFIX_PATH` next to the SDK prefix, although the program calls neither CCCL nor
  MatX: `cuRF::core`'s interface names their targets.
- **Run time.** `libcurf_simulator.so` and the SDK libraries it needs sit in
  `<install-prefix>/lib` and find each other through their `$ORIGIN` run path; a CMake build
  of the program records `<install-prefix>/lib` and the CUDA runtime's directory in its run
  path. The CUDA Toolkit libraries the SDK loads (cuFFT, cuRAND, cuBLAS, cuSOLVER, cuSPARSE)
  and spdlog, fmt, yaml-cpp and OpenSSL's crypto library must be found by the dynamic loader.
  No plug-in directory, run-context file or environment variable is read.
- **Header.** Includes `<curf/core/status.hpp>` and `<curf/simulator/config/schema.hpp>`
  only. Value types are in namespace `curf::sim`; the class is `curf::Simulator`.
- **Log lines.** Building a pipeline with a receive array prints
  `[curf] [info] array: <n> receive elements, ...` on stderr, and a failing dwell prints the
  pipeline's error there.

[`examples/embedded-simulator/CMakeLists.txt`](../../examples/embedded-simulator/CMakeLists.txt)
is a complete project whose programs each link `cuRF::simulator` alone (the closed loop's own
`cudaMalloc` uses the CUDA runtime in that target's link interface);
`tests/simulator/installed` is the smallest one. `simulator.installed.consumer`,
`simulator.installed.example` (the closed loop) and `simulator.installed.example.<program>` (the
other ten) build each program against a copy of the installed SDK without its plug-in directory
and run it with `LD_LIBRARY_PATH` unset.

## The setup struct

`sim::SimulatorConfig` holds eight parts that every radar has (`timing`, `waveform`,
`antenna`, `receiver`, `platforms`, `scene`, `advanced` and the `epoch`, below), the `mode`,
the `domain` and the FMCW `ramp` ([FMCW](#fmcw)), and the optional parts: the land `clutter`
([land clutter](#land-clutter)), the `motions` models ([motion models](#motion-models)), the
frequency-domain SAR part `sar` ([SAR in the frequency domain](#sar-in-the-frequency-domain)),
the `terrain` ([terrain](#terrain)), the `sea` ([sea](#sea)), the `meshes` and the `mesh_scene`
([meshes](#meshes)) and the `wakes` ([wakes](#wakes)). Every value is an SI
`double` with its unit in its name; a field's default means what the matching scenario key's
default means. Fields marked "required" have no usable default (0). `setup()` copies
everything, so spans need to live only during the call. Range violations are refused with
`invalid_argument` and the field's path (`timing.prf_hz`, `antenna.receive.az_beamwidth_rad`,
...).

### `mode` and `domain`

| Field | Values | Default | Scenario key |
|---|---|---|---|
| `mode` | `Mode::pulse_doppler`, `Mode::sar` ([SAR](#sar)) or `Mode::fmcw` ([FMCW](#fmcw)) | `pulse_doppler` | `mode` (`pd`, `fmcw`, `sar`) |
| `domain` | `SampleDomain::time`, or `frequency` with `sar` ([SAR in the frequency domain](#sar-in-the-frequency-domain)); `frequency` with `pulse_doppler` or `fmcw` is refused with `invalid_argument` (path `domain`), since the scenario allows it with SAR only | `time` | `domain` (`td`, `fd`) |

Both have defaults (`pulse_doppler`, `time`), so a program that does not set them runs
pulse-Doppler in the time domain. They are fixed by `setup()`: no `update_*` call changes
them, and a new `setup()` is the way to change either. A value that is no enumerator is refused
with `invalid_argument`. The rest of this section describes the parts that pulse-Doppler and
SAR read; SAR refuses a receive array and history pulses ([SAR](#sar)), SAR in the frequency
domain reads the frequency step instead of the sample rate and delay
([SAR in the frequency domain](#sar-in-the-frequency-domain)), and FMCW reads part of
`timing` and `waveform` and adds `ramp` ([FMCW](#fmcw)).

### `timing`

The dwell's pulses start at its epoch, at `i / prf_hz` (fixed PRF) or at the running sums of
`pri_pattern_s` (staggered); the dwell lasts `pulses` PRIs.

| Field | Unit | Range | Default | Scenario key |
|---|---|---|---|---|
| `prf_hz` | Hz | > 0; 0 with `pri_pattern_s` | required | `radar.prf_hz` |
| `pulses` | | 1 to 2^31−1 | required | `radar.pulses` |
| `samples` | | 1 to 2^31−1 | required | `radar.samples` |
| `sample_rate_hz` | Hz | > 0 | required | `radar.sample_rate_hz` |
| `sample_delay_s` | s | finite | 0 | `radar.sample_delay_s` |
| `history_pulses` | | ≥ 0; `pulses + history_pulses + 1` ≤ 2^31−1 | 0 | `radar.history_pulses` |
| `transmission_ids` | | one per pulse, each ≥ 1, distinct | empty: 1 to `pulses` | `radar.transmission_ids` |
| `first_window` | | ≥ 0 | 0 | `radar.first_window` |
| `collection_id` | | 1 to 2^63−2 (2^63−1: `work_limit`) | 1 | `radar.collection_id` |
| `pri_pattern_s` | s | 1 to 64 intervals, each > 0; `prf_hz` 0; not with `history_pulses` | empty: fixed PRF | none: the timeline's `staggered_pri` mode |
| `jitter_bound_s` | s | ≥ 0, below half of every PRI; 0 with `history_pulses` | 0 | none: the timeline's `timing.jitter_bound_s` |
| `jitter_seed` | | ≥ 0 | 0 | none: the timeline's `timing.jitter_seed` |
| `pulse_times_s` | s | one per pulse, finite, the first ≥ 0, strictly increasing; `prf_hz` 0; no `pri_pattern_s`, history pulses or jitter | empty: generated | none: the timeline's explicit `pulse_times_s` ([explicit pulse times](#explicit-pulse-times)) |

`transmission_ids` and `collection_id` are the first dwell's base values; later dwells offset
them ([dwell identity](#dwell-identity)). Every dwell needs its successor's collection ID to
fit, so `setup()` refuses `collection_id` 2^63−1 (`work_limit`, path `timing.collection_id`)
and `execute()` refuses a dwell whose own collection ID would reach 2^63−1 (`work_limit`, path
`timing.collection_id`), or whose own largest transmission ID (max(T) + O, also the next
dwell's offset) would exceed it (`work_limit`, path `timing.transmission_ids`).

History pulses cannot take staggered or jittered pulse times: the look-back of each block
reads exactly `history_pulses` earlier transmissions. `history_pulses` above 0 is refused with
`not_supported` ("the Simulator does not support this request") together with a nonempty
`pri_pattern_s` (`last_error()` path `timing.pri_pattern_s`, message
"timing.pri_pattern_s with timing.history_pulses above 0 is not supported") or a
`jitter_bound_s` above 0 (path `timing.jitter_bound_s`, message "timing.jitter_bound_s above 0
with timing.history_pulses above 0 is not supported"); with both, the staggered PRI is
reported. `setup()` refuses it, and `execute()` refuses it when updates bring it about. The
timeline is described on the [simulation page](../plugins/simulation.md#curfsimulationtimeline).

### `waveform`

The transmitter and its pulse (`radar.carrier_hz`, `radar.peak_power_w`, `radar.waveform`).
The pipeline reads only the fields `family` names. Choosing between an in-place update and a
rebuild still compares every field, so changing a field the family does not read rebuilds
the pipeline, with the same dwell ([in place or rebuilt](#in-place-or-rebuilt)).

| Field | Unit | Range | Default | Scenario key |
|---|---|---|---|---|
| `carrier_hz` | Hz | (0, 1e12] | required | `radar.carrier_hz` |
| `peak_power_w` | W | 0 to FLT_MAX | 1 | `radar.peak_power_w` |
| `tx_loss` | linear power | ≥ 1 | 1 | none: the timeline's `tx_loss` |
| `family` | | below; `fmcw` is refused | `lfm` | `radar.waveform.family` |
| `pulse_energy_s` | s | `ideal_fd`: > 0 | 0 | `radar.waveform.pulse_energy` |

| `family` | Fields read (scenario key under `radar.waveform`) |
|---|---|
| `lfm` | `duration_s` > 0 (`duration`), `bandwidth_hz` finite, negative sweeps down (`bandwidth`) |
| `gaussian` | `sigma_s` > 0 (`sigma`), `support_sigma` in (0, 8] |
| `rectangular` | `duration_s` > 0 (`duration`), `support_origin_s` finite (`support_origin`) |
| `barker13` | `chip_duration_s` > 0 (`chip_duration`), `support_origin_s` |
| `phase_code` | `chips` (1 or more `[re, im]`, each of unit magnitude within 1e-12), `chip_duration_s`, `support_origin_s` |
| `barker` | `chip_count` 2, 3, 4, 5, 7, 11 or 13, `chip_duration_s`, `support_origin_s`, `maximum_setup_bytes` |
| `polyphase` | `code` (`frank`, `p1`, `p2`, `p3`, `p4`, `zadoff_chu`), `chip_count` 1 to 2^31−1, `sequence_index` (Zadoff-Chu root), `chip_duration_s`, `support_origin_s`, `maximum_setup_bytes` |
| `stepped_fm` | `sample_rate_hz` > 0, `num_steps` ≥ 1, `step_duration_s` > 0, `frequency_step_hz`, `start_frequency_hz`, `frequency_offset_hz` (finite), `maximum_setup_bytes` |
| `ideal_fd` | `pulse_energy_s` > 0 (`pulse_energy`): the ideal pulse of the frequency domain, a unit spectrum with that energy; SAR in the frequency domain only (`not_supported` at `waveform.family` elsewhere) |

The frequency domain takes every family but `gaussian` (`not_supported`); the time domain every
family but `ideal_fd`.

`maximum_setup_bytes` defaults to the largest `int64` and is then not written. The families
are described in [waveforms and processing](../physics/waveforms-and-processing.md) and their
parameters on the [simulation page](../plugins/simulation.md#curfsimulationwaveformpulsed).

### `antenna`

`transmit` and `receive` are one `AntennaPattern` each (`radar.tx_antenna`,
`radar.rx_antenna`; [antennas](../physics/antenna-and-propagation.md)).

| `type` | Fields read |
|---|---|
| `isotropic` (default) | `power_gain` ≥ 0 (default 1). `pattern_to_body` must stay the identity. |
| `analytic` | `family` `gaussian` (`az_beamwidth_rad`, `el_beamwidth_rad` > 0: full one-way half-power width), `sinc` (`az_null_rad`, `el_null_rad` > 0: first-null half angle) or `cos_n` (`az_exponent`, `el_exponent` ≥ 0); `power_gain`; `pattern_to_body` |
| `polarized` | As `analytic`, also `family` `isotropic`; `polarization.kind` `h`, `v`, `rhc`, `lhc`, `slant` (`angle_rad`) or `explicit_jones` (`jones`, finite and nonzero) |
| `table` | `table.reference_frequency_hz` in [1, 1e12]; `table.azimuth_rad` (2 to 4096 increasing nodes in [−π, π]) and `table.elevation_rad` (2 to 4096 in [−π/2, π/2]); `table.field_h`, `table.field_v` (`[re, im]` row-major `[elevation][azimuth]`, components in [−1e6, 1e6]); `table.outside_h`, `table.outside_v`; `power_gain` ≤ 1e12; `pattern_to_body`. Coordinate system `az_el`, field unit sqrt(gain), phase center at the body origin. |

`pattern_to_body` is the `[w, x, y, z]` pattern-to-body mounting quaternion (default identity),
finite and nonzero. `power_gain` is the peak linear power gain.

| Field | Range | Default | Scenario key |
|---|---|---|---|
| `array.rx_offsets_body_m` | 1 to 64 body-frame rows, m; one output channel each | absent `array`: one channel | `radar.array.rx_offsets_body_m` |
| `array.tx_offset_body_m` | one body-frame row, m | the body origin | `radar.array.tx_offsets_body_m` (one row) |
| `array.tx_offsets_body_m` | 1 to 64 body-frame rows, m: the transmit antennas, which take turns ramp by ramp (TDM-MIMO, `Mode::fmcw` only; several rows in another mode are refused with `not_supported`); not with `tx_offset_body_m` (`invalid_argument`) | empty: `tx_offset_body_m` applies | `radar.array.tx_offsets_body_m` |
| `nominal_rx_jones` | `[[H re, H im], [V re, V im]]`, finite, nonzero | derived from the antennas | `radar.nominal_rx_jones` |

`nominal_rx_jones` is required with a `table` antenna and refused when both antennas are scalar
(isotropic, or analytic without a pitch or roll), as in a scenario.

A table's grid does not pass through the pipeline tree: the tree carries the node counts
(`azimuth_count`, `elevation_count`), and the Simulator hands the arrays to the antenna model
(`Session::load_antenna_table`) each time it builds the pipeline. The Simulator keeps its own
copy of the grid, and each table antenna of N by M nodes takes 8(N + M) + 16NM bytes of
`advanced.device_memory_budget_bytes`: two 4096 by 4096 tables need about 512 MiB, above the
256 MiB default, and `setup()` refuses them with `work_limit` until the budget is raised.

### `receiver`

The receive chain (`radar.receiver`). Each present member adds one effect, applied in this
order ([receiver hardware](../physics/receiver-hardware.md)):

| Order | Member | Type and range | Scenario key |
|---|---|---|---|
| 1 | `gate_s` | `[begin, end)`, s from the window reference, finite, begin < end | `gate_s` |
| 2 | `stc` | `range_m` > 0, `exponent` > 0 (4), `max_attenuation_db` ≥ 0 (60) | `stc` |
| 3 | `noise` | `mode` `hardware` (default; `temperature_k` ≥ 0 (290), `noise_factor` ≥ 1 (1), `bandwidth_hz` > 0, absent: the sample rate), `rms` (`rms_sqrt_w` ≥ 0) or `off`; `system_loss` ≥ 1 (1) in every mode | `system_loss`, `noise` |
| 4 | `phase_error` | `polynomial` (`quadratic_rad`, `cubic_rad`) or `table` (`phase_rad`, one per pulse; `source_id`, 1 to 63 bytes) | `phase_error` |
| 5 | `filter` | `family` `butterworth`, `chebyshev1`, `bessel`; `order` 1 to 10 (5); `cutoff_hz` (absent: 0.45 × sample rate); `ripple_db` (absent: 0.5); `compensate_delay` (true) | `filter` |
| 6 | `gain` | linear voltage, a normal single-precision value: FLT_MIN to FLT_MAX | `gain` |
| 7 | `iq` | `gain_i`, `gain_q` normal single-precision values, FLT_MIN to FLT_MAX (1); `quadrature_error_rad` finite (0) | `iq` |
| 8 | `dc_sqrt_w` | `[I, Q]`, sqrt(W), finite | `dc_sqrt_w` |
| 9 | `adc` | `bits` 2 to 24 (14); at most one of `noise_lsb`, `headroom_db`, `full_scale_sqrt_w` (> 0); none: 4 LSB of noise | `adc` |
| 10 | `correction` | `coefficient` `[re, im]` finite and nonzero; `id` 1 to 63 bytes | `correction` |
| 11 | `blanks_s` | `[begin, end)` intervals, s, sorted and disjoint | `blanks_s` |

The default `Receiver` is empty: no loss, no noise, the receiver-input signal. `stc`,
`filter` and `adc` are the receiver hardware effects ([receiver_hw](../plugins/receiver_hw.md)),
compiled into `libcurf_simulator.so` from a static library when the SDK is built with
`CURF_BUILD_RECEIVER_HW=ON` (the default). Without it, `setup()` and `update_receiver()`
refuse them with `not_supported` ("needs the receiver hardware effects, which this build
omits"). An ADC quantizes but the output stays complex float32.

### `platforms`

The roles decide the geometry, as the scenario's `platform` or `platforms` with
`radar.transmitter` and `radar.receivers` do:

| `platforms` | Geometry | Scenario keys written |
|---|---|---|
| empty | monostatic: one platform, entity 1, at rest at the scene origin with the identity attitude | `platform: {entity_id: 1}` |
| one, role `monostatic` | monostatic | `platform: {entity_id}` |
| two, roles `transmitter` and `receiver` (either order), distinct `entity_id` | [bistatic](#bistatic) (`Mode::pulse_doppler` only) | `platforms` with one entry per role, `radar.transmitter`, `radar.receivers` with one receiver |
| one `transmitter` or `receiver`; two with another pair of roles; a role that is no enumerator | refused, `invalid_argument` at `platforms[i].role` (the first platform whose role does not fit; two transmitters or two receivers: `platforms[1].role`) | |
| two with one `entity_id` | refused, `invalid_argument` at `platforms[1].entity_id` | |
| three or more | refused, `not_supported` at `platforms` (several receivers) | |

| Field | Range | Default | Scenario key |
|---|---|---|---|
| `role` | `monostatic`, `transmitter`, `receiver` (table above) | `monostatic` | `radar.transmitter`, `radar.receivers` |
| `entity_id` | ≥ 1; distinct | 1 | `platform.entity_id`, `platforms.<name>.entity_id` |
| `trajectory` | a `PlatformTrajectory` ([trajectories](#trajectories)); no knots: static at the origin | no knots | none: [`curf.simulation.platform.sampled`](../plugins/simulation.md#curfsimulationplatformsampled) (models `platform` and, bistatic, `receiver_platform`) |
| `motion` | an index into `SimulatorConfig::motions` of a linear, track, oscillation or seakeeping model ([ship motion](#ship-motion)), with no knots ([motion models](#motion-models)) | absent | a linear model: `position_m`, `velocity_m_s`, `attitude`; a track, an oscillation or a seakeeping model: `platform.kinematics` (`platforms.<name>.kinematics`) |

A platform's trajectory fields are named `platforms[i].trajectory.<field>` at `setup()`, `i`
its index in the span. Afterwards the monostatic platform's are `platform.<field>`
(`update_platform`) and a bistatic platform's stay `platforms[i].trajectory.<field>`.

### `scene`

| Field | Range | Default | Scenario key |
|---|---|---|---|
| `max_targets` | ≥ 0 | 0 | `scene.target_capacity` |
| `max_knots` | ≥ 0 | 0 | none: `knot_capacity` of the scene's trajectory and of the sampled platform (at least 1) |
| `rcs_seed` | ≥ 0 | 42 | `scene.rcs_seed` |

The first dwell's targets are `SimulatorConfig::targets` ([below](#targets-and-beam)), or, when
it is absent, the first `update_targets()` gives them, as trajectory targets on knots
([trajectories](#trajectories)) or plain targets with a constant velocity, in the scene frame or
on a motion model ([motion models](#motion-models)). A setup platform, or configuration targets,
with more knots or targets than `max_knots` or `max_targets` raise them as an update would
([capacities](#trajectories)).

### `targets` and `beam`

Two optional members carry the first dwell's world, so that `setup()` prepares the pipeline of
the dwell the program runs first and that `execute()` runs it as prepared:

| Field | Type | Default | Checks and paths |
|---|---|---|---|
| `targets` | `std::optional<sim::TargetUpdate>` | absent: no targets (today's behavior) | `update_targets()`'s, at its paths: `targets.times...`, `targets.targets[i]...`, `targets.plain[i]...` |
| `beam` | `sim::Beams` (`transmit`, `receive`: a `sim::Beam` each) | neither side steered | `update_beam(side, beam)`'s: `beam.transmit.azimuth_rad`, `beam.receive.elevation_rad`, ... |

`setup()` checks and copies both with the update calls' own checks (nothing points into the
caller's configuration afterwards), grows `max_targets` and `max_knots` to fit the targets, and
builds the first dwell's pipeline with them at `config.epoch`. Each beam steers its side's
configured pattern (`pattern_to_body`) as `update_beam(side, beam)` does; the rules that read the
steered pattern apply at `setup()`: in the bistatic geometry a beam that pitches or rolls an
analytic pattern is refused with `not_supported` at `beam.transmit.elevation_rad` or
`beam.receive.elevation_rad`, and the terrain and sea rules see the steered pattern.

**Which checks `setup()` runs.** `setup()` always runs the rules between parts, the dwell
timing, identity and size, and the turning-clutter check for the dwell at `config.epoch`. With
`targets` given (an empty list included), the first dwell is complete at `setup()`, so `setup()`
also runs these checks of `execute()` for that dwell, at the same paths and codes: the rules
between parts with the targets in them (a target standing still on a phase center of a platform
standing still: `targets.targets[i]`, `targets.plain[i]`), the knot coverage of the targets, the
platforms and the sampled motion models (`targets.times`, `platform.times`,
`platforms[i].trajectory.times`, `motions[i].trajectory.times`), the coverage of what the
pipeline reads when it is prepared (`motions[i].trajectory.times`), the motion poses over the
dwell (`motions[i]`, `targets.plain[i]`), the frequency-domain geometry (`check_fd_geometry`: a
target outside the delay support, a pulse on the scene reference point) and the meshes'
geometry. These are not all of `execute()`'s checks: a first dwell that `setup()` accepted can
still be refused by `execute()`, for example one whose end leaves the Epoch range (`start`). Without
`targets`, `setup()` behaves as it always has: platform knots that do not cover the first dwell
are taken (an update may follow; `execute()` checks them), except where the pipeline reads poses
when it is prepared ([terrain](#terrain), [meshes](#meshes), [wakes](#wakes)).

**Afterwards.** `update_targets()`, `update_beam()` and the other updates are unchanged.
`update_targets()` replaces the configuration's whole list; `update_beam()` replaces a side's
beam (the angles do not add up: each beam steers the configured mounting). Anything pending
before the first `execute()`, or a first `execute(start)` elsewhere than `config.epoch`, rebuilds
the first dwell as before, with the configuration's targets and beams as the base that the
updates replace. A first dwell from the configuration equals, byte for byte, `setup()` without
those members followed by `update_targets()` and `update_beam(side, beam)` for the same values
(`simulator.<unit>.initial`).

**Consequences.** With targets on a seakeeping model `setup()` computes the response table (the
first `execute()` did before). In SAR's frequency domain the first dwell declares the real
`sar.delay_support_s` (a `setup()` without targets declares [0, 0]). With targets given the
generated pipeline has no placeholder target. Plain targets in the configuration select the
scene's plain form from the start, so a later target update rebuilds, as after an
`update_targets()` with plain targets. The times are those of an update: trajectory knot times
relative to `TargetUpdate::times.reference`, a plain target at `position_m` at the motion
reference S₀.

### `advanced`

| Field | Range | Default | Scenario key |
|---|---|---|---|
| `rng` | two 64-bit words | `0x672fd13a5ac2114f`, `0x08bb6c7399fc3bfd` | `execution.rng` |
| `device_memory_budget_bytes` | ≥ 1 | 268435456 | `execution.device_budget_bytes`; also the memory plan's `memory_budget_bytes` |
| `pinned_budget_bytes` | ≥ 1 | 33554432 | `execution.pinned_budget_bytes` |
| `host_budget_bytes` | ≥ 1 | 33554432 | `execution.host_budget_bytes` |
| `device_index` | 0 only | 0 | none: `execution.devices` is `[0]` |
| `pulses_per_block` | 0 to 512, at most `timing.pulses` | 0: the memory planner chooses (with `history_pulses`: min(pulses, 512); FMCW: one block of min(pulses, 512) ramps) | `execution.pulses_per_block` |
| `radar_id` | 0 to 2^32−1 | 7 | `radar.id` |
| `propagation` | `type` `vacuum` or `constant_loss` (`one_way_power_loss` ≥ 1, on each leg) | `vacuum` | `radar.propagation` |
| `synthesis` | `delay_sampling` `automatic`, `analytic_fractional`, `integer_sample_hold`; `motion` `stop_and_hop`, `intra_pulse_velocity`; `direct_path` | `automatic`, `stop_and_hop`, false | `radar.synthesis` |

`direct_path` needs scalar antennas; a beam that pitches or rolls an analytic pattern makes it
polarized ([`Beam`](#the-dwell-cycle)), which refuses it. It also needs every receive element
away from every transmit antenna, since synthesis divides by the distance between them and
fails the dwell at run time when it is 0. `setup()` and `execute()` approximate that run-time
test; the rule is not a guarantee. Monostatic, they refuse the direct path with
`invalid_argument` at `advanced.synthesis.direct_path` without a receive array (the transmitter
and the receiver are both at the body origin, which includes every SAR configuration) and when
a receive offset, rounded to single precision as synthesis adds it, equals a transmit offset
(the body origin when none is given). The pipeline compares scene-frame positions, after the
attitude's rotation and the single-precision rounding at the platform's position: two
different offsets can still coincide there (far from the origin) and fail the dwell, and equal
offsets under a non-identity attitude, whose direct leg would be about a nanometer, are
refused although they would run. Bistatic, see [bistatic](#bistatic). Synthesis options are on the
[simulation page](../plugins/simulation.md#curfsimulationstagesynthesize).

### `epoch` and what the library fills in

`epoch` is the start of the first dwell, GPS nanoseconds ≥ 0 (`epoch_gps_ns`). The library
chooses everything else a pipeline needs: run, scenario and scene-version IDs (1, 1, 1), one
clock and one phase reference at the setup epoch, the blocks (from the memory plan), work limits sized from `max_targets`, the
pulses per block and the channels, a 1 GiB host queue budget, and CUDA graphs off.

## Trajectories

**Targets.** `update_targets(sim::TargetUpdate)` replaces every target. All targets share one
knot grid: `times.reference` (an `Epoch`) plus `times.times_s`, finite and strictly
increasing seconds within 2^35 s of the reference. Each `TargetTrajectory` has:

| Field | Unit | Range | Default |
|---|---|---|---|
| `id` | | ≥ 1; keys the target's RCS draws; may repeat (shared draws, one warning); distinct among targets with `silhouette_area_m2` | 0 (must be set) |
| `rcs_sqm` | m² | finite, ≥ 0 | 1 |
| `fluctuation` | | `swerling_0` to `swerling_4` | `swerling_0` |
| `coefficient` | | `[re, im]`, finite; multiplies the return | `[1, 0]` |
| `silhouette_area_m2` | m² | > 0; adds a forward-scatter lobe | absent |
| `position_m` | m | one scene-frame row per knot, finite | required |
| `velocity_m_s` | m/s | empty or one row per knot, finite | empty: derived |

An empty target list is a scene without point targets (noise, plus any land clutter, terrain,
sea or meshes the configuration has) and needs no knots. The forward-scatter model keys
its lobes by target ID, so two targets with `silhouette_area_m2` and one ID are refused
(`invalid_argument`, path `targets.targets[i].id` of the later one). Targets without a
silhouette area may share an ID on purpose: they then share their Swerling draws (several
scatterers of one body that fade together), and a forward-scatter lobe applies to every target
with its ID. The point scene logs one warning per pipeline naming the first repeat, at the
setup or rebuild that configures it or at the first in-place update that shares an ID, and no
more until a rebuild (`simulator.refusal.updates`).

**Platform.** `update_platform(sim::PlatformTrajectory)` replaces the monostatic platform's
trajectory, and `update_platform(entity_id, trajectory)` the trajectory of the platform with
that entity ID (either [bistatic](#bistatic) platform, or the monostatic one), each with its
own knot grid: `position_m` and optionally `velocity_m_s` and `attitude`
(body-to-scene `[w, x, y, z]` per knot, norm within 1e-3 of 1, scaled to unit norm; empty: the
identity). No knots make the platform static at the origin. The slerp angular velocity
between consecutive attitudes must be finite: a turn in a vanishing interval is refused
(`invalid_argument`, path `platform.attitude[k]`, k the later knot).

**Interpolation bound.** On every knot interval of h seconds, with P the largest
\|position component\| and V the largest \|velocity component\| of its two knots (velocities
given or derived), `update_targets` and `update_platform` require P, P / h, V and h V to be at
most DBL_MAX / 8, so the cubic Hermite cannot overflow (`invalid_argument`, path
`targets.targets[i].position_m[k]` or `platform.position_m[k]`, k the later knot). This is
the point scene's bound ([simulation](../plugins/simulation.md#curfsimulationscenepoints));
the Simulator applies it to the platform's knots as well. It refuses only positions or
velocities above about 2.2e307 m or m/s, or knots so close that P / h exceeds that. The
[bounds](#trajectories) below are far tighter and are checked after it.

**Bounds on positions and velocities.** The point carriers hold a target's position (relative
to the block anchor, the scene origin here) and velocity in single precision. A component above
the largest single-precision value is flagged by the carrier kernel, but the carrier is still
written and the flag is read only by a later block (and a rebuild discards it), so such a value
would give a corrupted dwell that `execute()` reports as a success. The typed layer therefore
refuses, with `invalid_argument` at the field that sets it:

| Input | Bound | When | Path |
|---|---|---|---|
| A knot position (targets, platforms, sampled models) | every component at most half the largest single-precision value, 1.7014117331926443e38 m, so the difference of two positions stays representable | `update_targets`, `update_platform`, `setup()` | `targets.targets[i].position_m[k]`, `platform.position_m[k]`, `platforms[i].trajectory.position_m[k]`, `motions[i].trajectory.position_m[k]` |
| A knot velocity, given or derived | every component at most the speed of light, 299792458 m/s | the same | `...velocity_m_s[k]` (given) or `...position_m[k]` (derived) |
| A knot interval's mean velocity (position change over the interval) | every component at most the speed of light | the same | `...position_m[k]`, k the later knot |
| A plain target's `position_m` and `velocity_m_s` | the position bound and the speed of light per component | `update_targets` | `targets.plain[i].position_m`, `targets.plain[i].velocity_m_s` |
| A linear model's `position_m` and `velocity_m_s`, a track's `position_m` and `speed_m_s`, a serpentine's peak speed `speed_m_s` √(1 + (2π `lateral_amplitude_m` / `wavelength_m`)²) | the same | `setup()` | `motions[i].position_m`, `motions[i].velocity_m_s`, `motions[i].speed_m_s`, `motions[i].lateral_amplitude_m` |
| Every model the dwell uses: its position over the dwell; an oscillation's speed | position bound (norm); speed of light | `execute()` | `motions[i]` |
| A plain target over the dwell: without a body, each component of its position; on a body, the composed position and velocity bounds (norms, which bound every component); a bound that overflows to infinity is refused too | position bound; speed of light | `execute()` | `targets.plain[i]` |

The dwell-time bounds come from the models' parameters, not from samples: a linear model or a
track moves from its reference position by at most its speed times the elapsed time, which is
largest at one end of the dwell's queried interval, so the two ends suffice; a track's and an
oscillation's speed and angular rate do not grow with time, and an oscillation's terms can peak
anywhere within the dwell, so they are bounded by their amplitudes (a term a sin(ω t + φ)
moves by at most \|a\| at a rate of at most \|a\| ω; its angular rate is at most the sum of
the three Euler rates). An oscillation's speed bound is its base's speed plus the base's rate
times the sum of its translation amplitudes plus the sum of their rates; a body-borne target's
is the body's speed plus the body's rate times the target's distance from the body's origin plus
its own velocity. A sampled model's speed is that of its knots (their velocities and each
interval's mean velocity: the bound applies to the knots, not to the cubic Hermite between them,
which stays within 3.5 times it per component), and its position the knots' plus the longest
interval times 3.5 times that speed. The bounds are conservative: a configuration within the
speed of light whose bound exceeds it (an oscillation's composed bound, a far lever arm on a
fast-rotating body) is refused. With these bounds no accepted input reaches the carrier
kernel's single-precision limit (`simulator.motion.bounds`, `simulator.motion.refusals`). The
rule for a plain target is per component, as at `update_targets`: a target without a body moving
at (2.5e8, 2.5e8, 0) m/s runs, and one on a body whose composed bound overflows to infinity (a
far offset on a body turning at 1e300 rad/s) is refused.

**A leg of zero length.** The scatter stage flags a leg of zero length (a target on a transmit or
receive phase center) as a fault and still writes the carrier, so the dwell would be corrupted
without a report. When the platforms stand still (as for the land clutter pre-check) and a target
stands still (knots of one position and zero velocity, or a plain target without velocity or
body) exactly on a phase center (exact coincidence only: a target a nanometer away is
accepted), `execute()` refuses the dwell with `invalid_argument` at the
target (`targets.targets[i]`, `targets.plain[i]`), in pulse-Doppler, FMCW and the SAR time
domain; the frequency domain's host certification refuses it already. A moving target or
platform whose phase center meets it at a pulse is not foreseen (`simulator.motion.bounds`).

**Interpolation.** As [`curf.simulation.platform.sampled`](../plugins/simulation.md#curfsimulationplatformsampled)
does: a query exactly at a knot returns that knot's row; between knots the position is the
cubic Hermite of the two bracketing knots (positions and velocities) and the velocity its
analytic derivative; the attitude is the shortest-arc slerp with constant angular velocity on
each interval; nothing is extrapolated. Velocities left empty are the centered difference of
the neighboring positions, one-sided at the ends, zero with one knot. Query and knot times are
compared as exact instants (integer nanoseconds plus the double offset, without rounding).
Targets are interpolated on the device by the point scene's
[trajectory mode](../plugins/simulation.md#curfsimulationscenepoints); the platform by the
sampled platform model. Frames and quaternions follow [conventions](../conventions.md#coordinate-frames).

**Coverage.** Each set of knots must span every instant the dwell queries:

```text
first knot <= start + first_query_s     and     last knot >= start + last_query_s
```

`next_dwell(sim::NextDwell&)` reports `start`, `duration_s`, `first_query_s` and
`last_query_s` for the next `execute()`, with the pending updates applied (call it after
`update_timing`). `first_query_s` is the first nominal transmit time minus
`timing.jitter_bound_s`: 0 without history pulses, −(`history_pulses` + 1) PRIs with them.
`last_query_s` is the last pulse's nominal transmit time plus the jitter bound, below
`duration_s` (equal to `first_query_s` for a single pulse; knot times must increase
strictly, so give one knot then). Without history pulses and jitter, knots at `start` and `start + duration_s`
suffice. FMCW queries the ramp starts and the dwell's start ([FMCW](#fmcw)). One interval
covers every trajectory (the targets, and the monostatic platform or both bistatic
platforms), so for some it is wider than what the pipeline queries: a bistatic receiver is
queried at the windows' reference times (the pulses' transmit times, not the history fills'),
and in FMCW the platforms are queried at the ramp starts only, the dwell's start being the
targets' snapshot. Knots may span many dwells; they need no update until the motion changes.
The same bounds hold for any `execute(start)`. Knots that do not cover the dwell are refused by
`execute()` with `invalid_argument` at `targets.times`, `platform.times` or (bistatic)
`platforms[i].trajectory.times`, with nothing changed.

**Capacities.** `scene.max_targets` target slots and `scene.max_knots` knots per trajectory
(shared by the targets' grid and every platform) are reserved when the pipeline is built:
a host and a device table of `max_targets × max_knots × 48` bytes for the targets. An update
within them is applied in place unless something else rebuilds the pipeline
([in place or rebuilt](#in-place-or-rebuilt)). A larger one rebuilds the pipeline with that
capacity raised to the larger of the need and twice the old value; capacities never shrink
until the next `setup()`. Size them for the largest update the program will make.

## Motion models

`SimulatorConfig::motions` holds the scenario's built-in motion models, its `kinematics`
section, as typed values (`sim::MotionModel`). Model i is the scenario's `kinematics.m<i>`,
the pipeline's model `kinematics_m<i>`, and its entity ID is the scenario's: the largest
platform entity ID (1 with no platform given) plus 1 + i. The models are set by `setup()` only.
Knots stay the way a program moves things itself; a motion model is the alternative for motion
the scenario describes in closed form.

| `kind` | Fields it reads | Model | Extrapolates |
|---|---|---|---|
| `linear` | `position_m`, `velocity_m_s` (finite), `attitude` (norm within 1e-3 of 1) | [`curf.simulation.platform.linear`](../plugins/simulation.md#curfsimulationplatformlinear) | yes |
| `track` | `track` (`stationary`, `constant_velocity`, `constant_turn_rate`, `serpentine`), `position_m`, `heading_rad`; `speed_m_s` (≥ 0; serpentine > 0); `turn_rate_rad_s`; serpentine `lateral_amplitude_m`, `wavelength_m` (> 0), `phase_rad` | [`curf.simulation.platform.track`](../plugins/simulation.md#curfsimulationplatformtrack) | yes |
| `oscillation` | `base` (required: another model, no cycle), `surge`, `sway`, `heave` (m), `roll`, `pitch`, `yaw` (rad): 0 to 64 `Sinusoid` terms each (`amplitude`, `period_s` > 0, `phase_rad`) | [`curf.simulation.platform.oscillation`](../plugins/simulation.md#curfsimulationplatformoscillation) over its base | as its base |
| `sampled` | `trajectory` (at least one knot, the platform trajectory's rules) | [`curf.simulation.platform.sampled`](../plugins/simulation.md#curfsimulationplatformsampled) | no: its knots must cover every dwell that evaluates it (`motions[i].trajectory.times`) |
| `seakeeping` | `base` (required: another model, no cycle), `seakeeping` (the hull, the method, an RAO file, the step); needs `SimulatorConfig::sea` | [`curf.simulation.platform.seakeeping`](../plugins/simulation.md#curfsimulationplatformseakeeping) over its base | as its base; see [ship motion](#ship-motion) |

Every kind but `sampled` and `seakeeping` reads `reference`, the epoch of its time zero (a
seakeeping model refuses one); absent, it is the
[motion reference](#the-motion-reference-across-dwells), the start of the first dwell after
`setup()`. Each value is refused with `invalid_argument` at its field (`motions[i].speed_m_s`,
`motions[i].roll[k].period_s`, `motions[i].base`, ...), with the models' ranges.
`MotionModel::base` is a `std::optional<std::size_t>`: an oscillation or a seakeeping model
without one is refused at `motions[i].base`, and so is a base set on a linear, track or sampled
model, as the scenario writes `base` for those two kinds only.

**Platforms.** `Platform::motion` moves a platform by a linear, track, oscillation or seakeeping
model instead of knots (a seakeeping platform model is also the ship's body: one model, see
[ship motion](#ship-motion)). A linear model is written as the scenario's own platform keys
(`position_m`, `velocity_m_s`, `attitude`), so its pipeline is the scenario's; a track or an
oscillation as the platform's `kinematics`
([scenario reference](../scenario-reference.md#platform-and-platforms)), whose platform model
is that model with the platform's entity ID. Either platform of a bistatic pair may use one. A
`sampled` model is refused as a platform's motion (the platform's knots are its
`trajectory`), and so are an index out of range and a motion together with knots
(`invalid_argument`, `platforms[i].motion`).

**Targets.** `TargetUpdate::plain` gives the scenario's plain targets: `id`, the scattering
fields of a trajectory target, `position_m` and `velocity_m_s` (finite), and `body`, an index
into `motions` (absent: the scene frame). At time t a plain target is at x = `position_m` +
`velocity_m_s` (t − S₀), S₀ the motion reference; on a body with pose (p, R, ω) at p + R x,
moving with v + ω × (R x) + R `velocity_m_s`. A body index out of range is refused at
`targets.plain[i].body`; forward-scatter IDs must be distinct over both lists.

**The two scene forms.** The point scene is built in one of two forms, from the targets of the
dwell:

| Targets | Form | What the pipeline holds |
|---|---|---|
| no plain target (every target on knots, or none) | trajectory | the trajectory form as before: every target on the shared knot grid, interpolated on the device; no body is bound to the scene, and the motion models no platform uses are left out |
| at least one plain target | plain | the scenario's own scene: each trajectory target first, on a sampled body `k<j>` of its own (its knots, the target at the body's origin, knot capacity `scene.max_knots`), then the plain targets; every motion model is a body bound to the scene |

So a scene of plain targets is the expansion of the scenario with the same `kinematics`
section, and a mixed scene that of the scenario with the trajectory targets on sampled bodies
listed after the models (`simulator.motion.trees`, `simulator.motion.bodies`). The plain form
evaluates every body on the host for every queried time of a block; the trajectory form
avoids that cost, which is why it stays the form for knots. A knot target gives the same samples in
both forms: one knot target alone (trajectory form) equals, byte for byte, the same target on
its sampled body beside a plain target of zero RCS (`simulator.motion.plain`).

**What rebuilds.** Every target update of a plain scene rebuilds the pipeline (replacing plain
targets in place would drop their bodies), and so does one that switches the form. A pipeline
with motion models re-arms otherwise: every model supports a next collection. An
`update_platform` on a platform that moves by a model replaces the model with the knots given
and rebuilds; with no knots the platform becomes static at the origin. The model cannot be
restored without `setup()`; later knot updates of that platform are in place.

**Finite poses and bounds.** Before each dwell `execute()` evaluates every model the dwell uses
(all of them in the plain form; a platform's model and its base chain in the trajectory form)
at the dwell's first and last queried instants on the host, with the models' own laws, and every
plain target's position, and refuses a pose that is not finite (`invalid_argument`,
`motions[i]` or `targets.plain[i]`): at run time it would fail the dwell and leave the
Simulator broken. It also checks the [bounds](#trajectories) over the
dwell. A model that extrapolates has no knots to cover; a `sampled` model's knots
are covered like a platform's (`motions[i].trajectory.times`).

### The motion reference across dwells

A re-armed pipeline keeps every motion clock where it was set when the pipeline was built. The
Simulator builds the first dwell's pipeline with every motion reference at S₀, the start of
the first dwell after `setup()` (`config.epoch`, or the start given to the first
`execute(start)`): a linear platform's `reference_epoch_gps_ns`, each model's without a
`reference` of its own, and the plain scene's anchor `epoch_gps_ns`. A pipeline built for a
later dwell (every FMCW dwell after the first, every pulse-Doppler rebuild) writes the same
references, so the motion continues instead of restarting at the dwell's epoch, and the dwell
is the same on either route. Dwell k equals, byte for byte, the scenario configured for it
(its epoch, collection ID and transmission-ID offset or first window) with those references at
S₀ (`simulator.motion.dwells`, which also shows that with the references at the dwell's own
epoch the dwells differ). Land clutter's internal-motion clock is pinned the same way
([land clutter](#land-clutter)).

## Explicit pulse times

`timing.pulse_times_s` gives each pulse's transmit time, seconds after the dwell's start (the
timeline's explicit `pulse_times_s`, which no scenario key sets). The Simulator writes the
timeline without its generated `timing` block, with the times and the transmission IDs as a
list (1 to `pulses`, or `timing.transmission_ids`). The typed rules are stricter than the
timeline's, so that dwells never overlap and the times repeat every dwell: one time per pulse
(`timing.pulses`), finite, the first at or after 0, strictly increasing
(`timing.pulse_times_s[k]`); `prf_hz` 0 (`timing.prf_hz`) and no `pri_pattern_s`
(`timing.pri_pattern_s`), all `invalid_argument`; history pulses and jitter are `not_supported`
(`timing.history_pulses`, `timing.jitter_bound_s`); and `Mode::fmcw` (the dechirped timeline
takes none) is `not_supported` (`timing.pulse_times_s`). In the frequency domain the times must
be uniform (below), since a pulse there has no receive window to end a non-uniform dwell
(`not_supported`, `timing.pulse_times_s`). SAR in the time domain and the bistatic geometry take
explicit times as pulse-Doppler does (`simulator.motion.explicit`: the generated times given
explicitly give the generated dwell, byte for byte).

**Duration.** A dwell lasts as the timeline's explicit times end: last + (t₁ − t₀) when every
interval is within 64 ulp of the first (two or more pulses), otherwise last + `sample_delay_s`
+ `samples` × (1 / `sample_rate_hz`). That end, rounded to the nanosecond, must come after the
last pulse (`invalid_argument`, `timing.pulse_times_s`). `next_dwell()` reports it, with
`first_query_s` 0 (the point scene's snapshot at the dwell's start) and `last_query_s` the last
pulse.

**Dwells.** Every dwell repeats the same offsets from its own start, and its identity advances
as for any pulse-Doppler dwell (O_{k+1} = O_k + max(T)); such a pipeline re-arms. A change of
the times is a timing change and rebuilds. `examples/pulse-doppler-radar/simulate-data/config/pd.yaml`
and `pd-array.yaml` list explicit times; the Simulator with the same times equals them byte for
byte, and equals `pd-scenario.yaml` (generated) given its generated times explicitly
(`simulator.motion.explicit`).

## The dwell cycle

```cpp
curf::Simulator simulator;
config.targets = first_targets;           // optional: the first dwell's targets and beams
simulator.setup(config);                  // checks, copies, prepares the first dwell's pipeline
for (int dwell = 0;; ++dwell) {
  sim::NextDwell next;
  simulator.next_dwell(next);             // start and the interval to cover
  if (dwell > 0) {
    simulator.update_targets(targets);    // knots over [start + first_query_s, start + last_query_s]
    simulator.update_platform(platform);
  }
  simulator.execute();                    // the whole dwell; returns when its IQ is written
  sim::DwellOutput iq;
  simulator.device_output(iq);            // or host_output(iq)
}
```

**Updates.** `update_timing`, `update_waveform`, `update_receiver`, `update_beam` (both forms),
`update_targets` and `update_platform` (both forms) check their part's ranges and copy it now, and apply it
at the next `execute()`. A refusal leaves the pending state unchanged. A later update of the
same part replaces an earlier one. Rules between parts are checked by `execute()`, which then
refuses with the offending update still pending (correct it with another update of that
part): `invalid_argument` for a phase-error table without one phase per pulse, jitter not
below half of every PRI and `pulses_per_block` above `pulses`; `not_supported` for a staggered
PRI or jitter with history pulses ([timing](#timing)). `update_timing`
does not change the collection counter. Before `setup()` every update returns
`invalid_argument`.

**Beam.** Each antenna side has its own `sim::Beam{azimuth_rad, elevation_rad}`, in the body
frame of the platform that carries that antenna. `update_beam(beam)` gives both sides the same
angles (replacing a pending update of either side); `update_beam(sim::AntennaSide::transmit,
beam)` or `update_beam(sim::AntennaSide::receive, beam)` steers one side and keeps the other,
in every geometry (paths `beam.transmit.azimuth_rad` and so on; a side that is no enumerator:
`invalid_argument` at `side`). Each steered `pattern_to_body` is R_z(azimuth) R_y(−elevation)
times the configured one, so with the identity mounting the boresight is (cos el cos az, cos el
sin az, sin el). Each update rotates the configured pattern, not the last steered one (nor the
configuration's `beam`, which it replaces). Isotropic patterns ignore it. No scan loss or beam broadening is modeled. A steer that pitches
or rolls an analytic pattern makes it polarized; the [bistatic](#bistatic) geometry refuses
that.

**Execute.** `execute()` starts the dwell where the last one ended (`config.epoch` for the
first), rounded to the nanosecond as the timeline rounds it; `execute(start)` starts it at
`start`, which may not precede the last dwell's end ("start", `invalid_argument`). It applies
the pending updates, in place or by a rebuild, runs every block, gathers each block's IQ into
the dwell buffer and returns when all of it is written.

**Output.** `sim::DwellOutput`:

| Field | Meaning |
|---|---|
| `data` | First sample: complex float32 `[re, im]` pairs, row-major `[channels, pulses, samples]`, channel outermost |
| `device` | Where the samples are (`Device::cuda`, `cuda_managed`, `host_pinned`, `host`) |
| `channels`, `pulses`, `samples` | Shape: receive-array rows (1 without an array), `timing.pulses` (FMCW: the ramps), `timing.samples` |
| `bytes` | `channels × pulses × samples × 8` |

The sample type is always complex float32, also after an ADC. Pulse `p` of channel `c` is the
receive window of the dwell's `p`-th pulse; sample `s` is at `sample_delay_s + s /
sample_rate_hz` after that pulse's transmit time (FMCW: that ramp's start). The pointer stays
valid until the next successful `execute()` or `setup()`, a failed `execute()` (a runtime
failure, which leaves the Simulator broken: the dwell buffer may have been replaced and the
per-pulse vectors refilled before it failed), or destruction; a refused `execute()` or
`setup()`, and `set_output_storage()`, leave it valid.

| Call | Returns |
|---|---|
| `device_output(out)` | The dwell in device memory (library-owned, or caller device or managed storage). `invalid_argument` before the first dwell or when caller host storage holds it. |
| `host_output(out)` | The dwell in host memory: caller host or managed storage as it is, otherwise a pinned copy the library makes once per dwell on the first call. A failed pinned allocation returns `out_of_memory` and changes nothing else. |
| `set_output_storage({data, bytes, device})` | Write the next dwells into caller storage, 8-byte aligned: `Device::cuda` (device memory of logical device 0, or managed), `cuda_managed`, `host_pinned` (page-locked) or `host` (any host memory); the kind is checked against the CUDA runtime's view of the pointer. A null `data` returns to library-owned device storage. Storage too small for a dwell is refused by that `execute()` ("storage"). |
| `dwell_start(start)` | The last dwell's start. |
| `pulse_times(times_s, count)` | Each pulse's transmit time, s after `dwell_start()`, staggering and jitter included (FMCW: each ramp's start); a span shorter than `count` is refused. |
| `pulse_info(info, count)` | Each pulse's transmit row as the schedule wrote it: `transmission_id` (the key of its draws), `waveform_id` (1 for a triangle's down ramp, else 0) and `transmit_antenna` (the TDM-MIMO antenna, else 0); on the terms of `pulse_times()` (path `info` for a short span). |
| `noise_power(power_w)` | The noise power per complex sample of the output as the receive chain declares it (W): k T F B for hardware noise, times the square of later gains; 0 without noise. |
| `collection(description)` | SAR only: the last dwell's timing, sampling, waveform and per-pulse transmit times and phase centers, for image formation ([SAR](#sar)); `invalid_argument` at `mode` in another mode once a dwell has run (before the first dwell the path is empty, in every mode). |
| `next_dwell(start, duration_s)`, `next_dwell(next)` | The next dwell, with the pending updates applied ([coverage](#trajectories)). |
| `last_error()` | Path and message of the last refusal or failure ([failures](#failures)). |

The accessors of the last dwell return `invalid_argument` before the first dwell. A
successful `setup()` discards the pending updates and the last dwell, restarts the dwell
counter and the IDs, and returns to library-owned storage.

## In place or rebuilt

`execute()` applies the pending changes to the prepared pipeline with one `Session::rearm`
when the pipeline can take them all, and otherwise builds and prepares a new pipeline for the
dwell. After the first dwell, a part updated to values equal (bit for bit) to the current ones
counts as unchanged, with one exception: a target update is always applied (re-armed in place,
or with the rebuild), even with values equal to the current ones. The comparison runs over
every field of the part, whether or not the pipeline reads it: a change to any waveform field
rebuilds even when the selected `family` does not read that field (the pipeline's content is
then the same, and so is the dwell), and likewise any field of a receiver effect.

| Pending change | Applied |
|---|---|
| The first dwell after `setup()`, nothing pending, at `config.epoch` | as prepared: the pipeline `setup()` built runs it, with the configuration's targets and beams ([targets and beam](#targets-and-beam)) |
| The first dwell after `setup()` with any update pending (the first targets, a `collection_id` alone, or values equal to the current ones included), or `execute(start)` at a start other than `config.epoch` | rebuild: a re-arm always starts the next collection, and the first dwell's identity (collection `timing.collection_id`, offset 0) needs the pipeline as built |
| Later dwells: none; a new start (`execute()` or `execute(start)`) | in place |
| Targets and knots within `max_targets` and `max_knots`, including to and from zero targets | in place |
| Targets whose forward-scatter list (IDs with `silhouette_area_m2`, and the areas, in order) changed | rebuild |
| Platform knots within `max_knots`, when the pipeline's platform already has knots, with or without velocities and attitudes; bistatic: the transmitter's, the receiver's or both (two motion entries in one re-arm), each under that condition | in place |
| A platform (any of them) that gains or loses its trajectory | rebuild |
| A platform that moves by a [motion model](#motion-models) given knots, or none | rebuild (the model is replaced) |
| Any target update of a scene with a plain target, or one that adds or removes the last plain target | rebuild ([the two scene forms](#motion-models)) |
| `phase_code` chips of the same count, every other waveform field equal | in place |
| Chips together with another waveform field (the carrier, say), chips of another count, any other waveform change | rebuild |
| `collection_id` alone, after the first dwell | ignored: in place, and the collection counter continues ([dwell identity](#dwell-identity)) |
| Any other timing change | rebuild |
| Any receiver change | rebuild |
| Any beam change, either side | rebuild |
| Targets or knots beyond a capacity | rebuild, with the capacity raised |
| Anything, while the receive chain has a phase error (the effect cannot be re-armed) | rebuild, every dwell |
| Anything in `Mode::fmcw` after the first dwell (a dechirped timeline cannot restart) | rebuild, every dwell ([FMCW](#fmcw)) |
| Anything in `Mode::sar` with `SampleDomain::frequency` after the first dwell (a stepped-frequency timeline cannot restart) | rebuild, every dwell ([SAR in the frequency domain](#sar-in-the-frequency-domain)) |
| No prepared pipeline (a refusal at prepare released it) | rebuild |
| An in-place change whose re-arm is refused before anything is applied (`invalid_argument`, `not_supported` or `work_limit` from the re-arm's check phase) | rebuild, silently and once per `execute()`; a refusal of the rebuilt pipeline is returned |

**A pipeline that cannot be re-armed.** A re-arm needs every model and stage of the pipeline
to support a next collection, and the timeline to restart. When the configuration's pipeline
cannot (a receive chain with a phase error, FMCW, or SAR in the frequency domain), the Simulator builds a pipeline for every
dwell after the first, configured for that dwell's identity ([dwell identity](#dwell-identity)).
It decides this from the configuration before the dwell (`rearm_blocker` in
`src/simulator/embedded/src/dwell.cpp`), never by trying a re-arm and falling back; the dwells
are the same as on the in-place route, byte for byte (`simulator.dwell.rebuild_route`).

The table follows the code in `src/simulator/embedded/src/simulator.cpp` (`classify` and
`apply`). `simulator.dwell.equivalence` checks the route of each dwell of a scripted sequence
and that every dwell equals the same dwell rebuilt; `simulator.dwell.paths` checks the
`collection_id`, platform, chips-with-carrier and refused re-arm rows against references.

**Phase error.** A receiver phase error works on every dwell: the Simulator configures the
effect for each dwell's transmission IDs T_k + O_k ([dwell identity](#dwell-identity)), and its
polynomial or table runs over that dwell's pulses in order, so a table gives pulse `p` the
phase `phase_rad[p]` on every dwell. The pipeline is rebuilt every dwell while the chain has
one (`simulator.dwell.phase_error`).

## Dwell identity

The Simulator keeps a running transmission-ID offset O and collection counter C. The first
dwell after `setup()` has O₀ = 0 and C₀ = `timing.collection_id` (of `setup()`, or of an
`update_timing()` made before the first dwell). Dwell k runs with collection ID C_k and
transmission IDs T_k + O_k, where T_k are its base IDs (`timing.transmission_ids`, or 1 to
`pulses`) followed, with history pulses, by the fill IDs max + 1 to max + `history_pulses` + 1.
Then O_{k+1} = O_k + max(T_k), fills included, and C_{k+1} = C_k + 1.

- **No repeated draws.** Neither counter decreases, also when the timing changes, so no
  transmission ID repeats within one `setup()`. Receiver noise is drawn per transmission ID,
  channel and sample, Swerling 1 and 3 per collection ID, Swerling 2 and 4 per transmission ID
  ([random numbers](../conventions.md#random-numbers-seeds-and-run-identity)), and jitter per
  transmission ID, so no draw repeats across the dwells of one `setup()`. Land clutter is the
  exception: its draws are keyed by region seed, region index and lattice cell, and repeat in
  every dwell by design, the same ground ([land clutter](#land-clutter)).
- **Equal to a fresh pipeline.** Dwell k equals, byte for byte, a pipeline configured fresh with
  its epoch, collection ID C_k, base IDs T_k and `transmission_id_offset` O_k, and every
  motion reference at the first dwell's start ([the motion reference](#the-motion-reference-across-dwells))
  ([a pipeline configured for a later dwell](../extending/collection-and-rearm.md#a-pipeline-configured-for-a-later-dwell));
  with unchanged timing, a pipeline re-armed k times gives the same IDs. FMCW carries the
  offset in its first window ([FMCW](#fmcw)) and SAR in the frequency domain in its scenario
  transmission IDs T_k + O_k ([SAR in the frequency domain](#sar-in-the-frequency-domain)).
- **Reproducible.** The same `setup()` configuration and the same sequence of updates and starts
  give the same bytes, in any process and in several Simulators at once. A new `setup()`
  restarts O and C, so it repeats the earlier draws; a different `advanced.rng` gives an
  independent realization.

Which tests show the equalities: the `simulator.dwell.*` tests compare the Simulator's dwells
with the YAML path (`tests/simulator/reference_pd.yaml` through `Session::configure_yaml`, with
the same epoch, IDs and offset), `simulator.mapping.scenario` with the expansion of a scenario
file (`tests/simulator/scenario_pd.yaml`), `simulator.example.*` with repository examples
through the example-comparison harness, `simulator.sar.example` and `simulator.sar.dwells`
the SAR mode with the spotlight example, `simulator.sar_fd.example` and `simulator.sar_fd.dwells`
SAR in the frequency domain, `simulator.dwell.identity` with the reference re-armed
twice and configured fresh, `simulator.dwell.rebuild_route` the route that rebuilds every
dwell with the in-place route, and `simulator.state.concurrent` two Simulators against each
alone ([tests](#tests)).

## SAR

`mode = Mode::sar` with `domain = SampleDomain::time` is the scenario's `mode: sar`,
`domain: td` ([scenario reference](../scenario-reference.md)): a SAR collection in fast time. Its
pipeline is the pulse-Doppler one (schedule, scatter, synthesize, receive) without a receive
array and without history pulses; for the same values the two generated pipelines are equal
(`simulator.mapping.trees`). The output is the collected phase history: one channel,
`[1, pulses, samples]`, complex float32 in sqrt(W), neither range compressed nor motion
compensated. The Simulator stops there; image formation is the caller's. With
`domain = SampleDomain::frequency` it is the scenario's `domain: fd`, a stepped-frequency
collection ([SAR in the frequency domain](#sar-in-the-frequency-domain)).

What changes against pulse-Doppler:

- **Refused**, as the scenario refuses them, with `invalid_argument`: a receive array
  (`antenna.array`; the scenario's "sar images from a single phase center") and history pulses
  (`timing.history_pulses` above 0). Both are checked by `setup()` and again by `execute()`, so
  an `update_timing()` with history pulses is refused by the next `execute()` and the last
  dwell stays.
- **Allowed**: a staggered PRI and jitter (the time-domain imager does not need a uniform PRI),
  every receiver effect, every antenna type and beam steering.
- **Refused by the Simulator, not by the scenario**: the direct path
  (`advanced.synthesis.direct_path`, `invalid_argument`): with one phase center the transmitter
  and the receiver coincide, and synthesis would fail the dwell at run time
  ([advanced](#advanced)).
- **Unchanged**: the update calls, the in-place route (a SAR dwell re-arms like a pulse-Doppler
  one), the [dwell identity](#dwell-identity) and the knot coverage.
- **Not typed**: the scenario's `processing.image` section, which a SAR scenario requires. In the
  time domain only the imaging stages read it, and the Simulator builds none of them, so the
  library writes a fixed placeholder that cannot change the IQ.

**A straight-line platform.** A scenario's platform moves at constant velocity. To reproduce it
exactly, give the platform one knot at each pulse time, `k * (1 / prf_hz)` after the dwell's
start for k = 0 to `pulses` - 1, at `x0 + v * t` with the velocity `v` given at every knot: the
sampled motion returns a knot's row exactly, so the poses equal the scenario's
(`simulator.sar.example` compares them byte for byte). Between knots the cubic Hermite
interpolation reproduces a straight line only to rounding.

### The collection description

`collection(sim::SarDescription& d)` describes the last SAR dwell, from the rows synthesis used:

| Field | Meaning |
|---|---|
| `start` | The dwell's start, as `dwell_start()` |
| `pulses`, `samples` | The output's rows and samples per row |
| `sample_rate_hz`, `sample_delay_s` | Sample `s` of pulse `p` is received at `transmit_time_s[p] + sample_delay_s + s / sample_rate_hz` |
| `waveform` | The dwell's `sim::Waveform`, `carrier_hz` and `chips` included |
| `transmit_time_s` | `[pulses]`, s after `start`, as `pulse_times()` (staggering and jitter included) |
| `transmit_position_m` | `[pulses]`, the transmit phase center at the pulse's transmit time, scene frame, m |
| `receive_position_m` | `[pulses]`, the receive phase center at the receive window's reference time, which for this monostatic radar is the transmit time; equal to `transmit_position_m` |
| `domain` | The sample domain; the fields below are 0 in the time domain |
| `first_frequency_hz`, `frequency_step_hz` | Frequency domain: sample `k` is at the RF frequency `first_frequency_hz + k frequency_step_hz`, as the pipeline's signal blocks declare it |
| `scene_reference_m` | Frequency domain: the scene reference point the phase is referenced to |
| `delay_support_s` | Frequency domain: the delay support the dwell declared (`[0, 0]` without targets) |

The rest of this section is the time domain's; the frequency domain's convention is in
[SAR in the frequency domain](#sar-in-the-frequency-domain).

The signal convention:

- Sample `s` of pulse `p` is taken `t = sample_delay_s + s / sample_rate_hz` after the pulse's
  transmit time. An echo from a scatterer at `x` has the two-way delay
  `tau = (|x - transmit_position_m[p]| + |x - receive_position_m[p]|) / c` and is the
  transmitted baseband pulse `u` at `t - tau`, times `exp(-i 2 pi carrier_hz tau)`: a negative
  propagation phase, with the positions held at the transmit instant for the whole pulse. The
  baseband pulse of each family is in [the waveform model](../plugins/simulation.md); an LFM
  pulse is `exp(i 2 pi (0.5 (B / T) t^2 - 0.5 B t))` on `[0, T)`, with `B = bandwidth_hz` and
  `T = duration_s`.
- That envelope holds for `Synthesis::delay_sampling` `automatic` (the default) and
  `analytic_fractional`. With `integer_sample_hold` the envelope is
  `u((round(t fs) - floor(tau fs)) / fs)`, `fs = 1 / (1 / sample_rate_hz)`, rounding to
  nearest with ties to even, like an integer-sample delay line (a `stepped_fm` pulse received
  at its own `sample_rate_hz` takes its sample of index `round(t fs) - floor(tau fs)`); the
  carrier phase keeps the exact `tau`.
- With `Synthesis::motion = intra_pulse_velocity` the phase gains `exp(-i 2 pi f_D t)` with
  `f_D = carrier_hz / c * ((v - v_tx) . (x - transmit_position_m[p]) / |x - transmit_position_m[p]| +
  (v - v_rx) . (x - receive_position_m[p]) / |x - receive_position_m[p]|)`: the two-way range
  rate of the scatterer (velocity `v`) relative to the transmitter (velocity `v_tx`) and the
  receiver (velocity `v_rx`) at pulse `p`, with `tau` and the positions still those of the
  transmit instant. With `stop_and_hop` (the default) there
  is no such term. Motion compensation should therefore not remove it twice.
- The transmitter and the receiver share one phase reference, so no clock phase term applies.
- The samples are neither range compressed nor motion compensated. The receive chain is applied
  as configured, and the effects that change the samples' amplitude, phase or timing are not in
  the description: the gate and the blanks (zeroed samples), STC (a range-dependent
  attenuation), the phase error (a phase per pulse), the filter (its phase response, and its
  group delay unless `compensate_delay`), the gain, IQ imbalance, DC offset, the ADC
  (quantization) and the correction (a complex factor). The noise power is `noise_power()`.
- There is no scene reference point in the description: in the time domain it is the imager's
  choice.

The spans (and `waveform.chips`) stay valid on the terms of the output pointer: until the next
successful `execute()` or `setup()`, a failed `execute()` (a runtime failure, after which the
Simulator is broken), or destruction; a refused `execute()` or `setup()`, and
`set_output_storage()`, leave them valid. `collection()` is refused with `invalid_argument`
before `setup()` and before the first dwell (path empty) and in another mode (path `mode`),
checked in that order, so before the first dwell of a pulse-Doppler Simulator the path is
empty; it leaves `description` unchanged then. It follows the other const queries: it takes the object's
call reservation, so it returns `work_limit` while another call on the object is active.

### Imaging the data with the processing library

The processing library (`cuRF::processing`, `<curf/signal/sar.h>`, built in every
configuration) forms an image from a negative-phase frequency history referenced to a scene
reference point. It has no public call that turns fast-time samples into one, so the caller
does that step on the host. For pulse `p` with the samples `y_p[n]`, a transform length `F`
(the sample count), `K` bins `q` around zero (for example `F / 4 + 1`, as the scenario's
imager), `dt = 1 / sample_rate_hz`, `df = 1 / (F dt)`, `nu = q df` and `f = carrier_hz + nu`:

1. `W[q] = sum_m u(m dt) exp(-i 2 pi q m / F)` over every integer `m` with `m dt` in the
   pulse's support: the baseband pulse `u` sampled on the receive grid, negative times
   included, transformed on the same bins. An LFM pulse's support is `[0, T)`, but a Gaussian
   pulse's is `[-K sigma, K sigma]` and a rectangular or coded pulse's starts at
   `support_origin_s`, which may be negative; summing over `m >= 0` only would cut those
   pulses.
2. With a scene reference point `s` of the caller's choice and
   `tau_s = (|transmit_position_m[p] - s| + |receive_position_m[p] - s|) / c`:
   `X[p, q] = exp(-i 2 pi nu sample_delay_s) * (sum_n y_p[n] exp(-i 2 pi q n / F)) * conj(W[q])
   * exp(+i 2 pi f tau_s)`. Then `X ≈ |W|^2 exp(-i 2 pi f (tau - tau_s))`. The transform is
   circular, so this holds when every echo lies inside the receive window: its samples from
   `tau` plus the support's start to `tau` plus the support's end fall within
   `[sample_delay_s, sample_delay_s + F dt)`.
3. `curf_derive_sar_range_sampling(&sampling, carrier_hz + q_first df, df, K, L, nullptr)`
   for a profile length `L >= K`, `curf_sar_range_compress` of `X` (`[pulses, K]`, complex
   float32) to `[pulses, L]` with `CURF_FFT_FORWARD`. Pass `transmit_position_m` and
   `receive_position_m` as separate float64 trajectories to `curf_backproject_configured`,
   with `s` on every reference row, a scene-local `curf_image_grid` and the derived
   sampling triple. Select `CURF_BACKPROJECTION_EXPLICIT_TX_RX` with
   `CURF_BACKPROJECTION_DIRECT_FP64`. See the
   [backprojection guide](../processing/backprojection.md#explicit-txrx) for the model and the
   anchored alternative.

`simulator.sar.image` does exactly this with the description and the output alone: the
example's radar with the platform at 5000 m/s and one target at (7, 1003, 0) m, `s` = (0, 1000,
0) m, `K` = 65, `L` = 2048 and a 61 by 61 grid of 0.05 m with the target on pixel (25, 25). The
peak lands on (25, 25); motion compensation with the wrong sign, or the positions of a static
platform, leave that pixel at 0.011 and 0.19 of the correct peak. Only an LFM pulse (support
from 0) is imaged by the test; the sum over a support that starts before 0 is not exercised.

### SAR in the frequency domain

`mode = Mode::sar` with `domain = SampleDomain::frequency` is the scenario's `mode: sar`,
`domain: fd`: a stepped-frequency collection whose timeline is `fd_stepped`
([the timeline](../plugins/simulation.md#curfsimulationtimeline)). Each pulse is sampled at
`timing.samples` RF frequencies around the carrier; synthesis evaluates every echo at each
frequency, with its phase referenced to a scene reference point. The pipeline is the scenario's
up to the raw IQ (schedule, scatter, synthesize, receive); its imaging stage, matched reference
and writer are not built. The output is `[1, pulses, samples]`, complex float32 in sqrt(W), the
sample axis frequency steps.

**The `sar` part** (`sim::SarCollection`, `SimulatorConfig::sar`), read in this mode and domain
only and set by `setup()` only:

| Field | Unit | Range | Default | Scenario key |
|---|---|---|---|---|
| `scene_reference_m` | m | finite | (0, 0, 0) | `processing.image.center_m` |
| `delay_support_s` | s | finite, earliest ≤ latest | [−1e-6, 1e-6] | `processing.image.delay_support_s` |
| `frequency_step_hz` | Hz | > 0, with a first frequency `carrier_hz − (samples − 1) / 2 × frequency_step_hz` above 0 and a finite last one | required | `radar.frequency_step_hz` |

The library writes the reference point and the support as the scenario's image section's
`center_m` and `delay_support_s`, the rest of that section as the time domain's placeholder.
The first-frequency rule involves the carrier and the sample count, so `execute()` checks it
again after `update_waveform` or `update_timing` (`invalid_argument`,
`sar.frequency_step_hz`).

**What the other parts read.**

| Part | Read | Refused |
|---|---|---|
| `timing` | `prf_hz` (or uniform `pulse_times_s`), `pulses`, `samples` (the frequency steps), `transmission_ids`, `first_window`, `collection_id` | `sample_rate_hz` and `sample_delay_s` other than 0 (`invalid_argument`: the scenario forbids them in `fd`; 0 means absent); `pri_pattern_s`, `jitter_bound_s` (`not_supported`: the timeline takes fixed-PRF or explicit times); non-uniform `pulse_times_s` (`not_supported`); `history_pulses` (`invalid_argument`, as in the time domain). `jitter_seed` is ignored |
| `waveform` | `carrier_hz`, `peak_power_w`, `tx_loss` and every pulsed family's fields, `ideal_fd`'s `pulse_energy_s` | `gaussian` (`not_supported`: synthesis does not synthesize it in this domain) |
| `receiver` | noise (off, hardware, RMS), phase error, gain, correction | `gate_s`, `stc`, `filter`, `iq`, `dc_sqrt_w`, `adc`, `blanks_s` (`not_supported`: the effects do not take stepped-frequency samples); `noise.bandwidth_hz` in hardware mode (`invalid_argument`: the noise bandwidth is the signal's, `samples / E`, E the pulse energy) |
| `advanced.synthesis` | | `delay_sampling` other than `automatic` (`advanced.synthesis.delay_sampling`), `intra_pulse_velocity` (`advanced.synthesis.motion`), `direct_path` (`advanced.synthesis.direct_path`), all `invalid_argument` |
| `platforms` | one monostatic platform on knots, on a linear motion model, or static | a track or oscillation platform (`not_supported`, `platforms[0].motion`; the scenario refuses a platform's `kinematics` in `fd`); bistatic (`not_supported`, `mode`) |
| `antenna` | as in the time domain | a receive array (`invalid_argument`, as in the time domain) |

**The output and the description.** Sample `k` of pulse `p` is at the RF frequency
`f_k = first_frequency_hz + k frequency_step_hz`, with `first_frequency_hz = carrier_hz −
(samples − 1) / 2 × frequency_step_hz` computed as the scenario computes it; `collection()` takes
the axis from the gathered blocks' headers, so it is what the pipeline used.
`sample_rate_hz` and `sample_delay_s` read 0. With `s = scene_reference_m`,
`x_tx = transmit_position_m[p]`, `x_rx = receive_position_m[p]`:

```text
Z[p, k] = sum_j A_{j,p} w_k exp(-i 2 pi f_k d_p(x_j))
d_p(x)  = (|x - x_tx| - |s - x_tx| + |x - x_rx| - |s - x_rx|) / c
w_k     = W(f_k - carrier_hz) / T_ref,   W(nu) = integral of u(t) exp(-i 2 pi nu t) dt,
T_ref   = sqrt(E / (samples x frequency_step_hz));   w_k = 1 for ideal_fd
```

- **Referenced to the scene reference point**: the phase is the negative propagation phase of
  the differential two-way delay `d_p`, so a scatterer on `s` has phase 0 at every frequency
  (`SteppedFd` in `src/simulation/builtin/synthesis/synthesis_kernels.cuh`: `-f d` with `d`
  from `length_difference` against the window's SRP).
- **Stop-and-hop**: the positions are the transmit instant's (intra-pulse motion is refused in
  this domain; the motion term is zero).
- **No clock phase**: the transmitter and the receiver share one phase reference, so the
  oscillator term `Phi(f_k)` is 0.
- **Amplitude** `A_{j,p}`: the scatterer's coefficient, antenna fields and propagation loss
  times `sqrt(peak_power_w / tx_loss) / (4 pi |x_j - x_tx| |x_j - x_rx|)`, as in the time domain.
- **Matched weights** `w_k`: the pulse's spectrum `W` (closed form for the rectangular,
  phase-code and stepped-FM families, Gauss-Legendre panels for LFM) at the baseband offset
  `f_k − carrier_hz`, divided by `T_ref = sqrt(E) / sqrt(samples) / sqrt(frequency_step_hz)`
  (`fd_scales` in `src/simulator/plugins/simulation/radio/radio_models.hpp`), E the energy the
  waveform model declares for its unit-power pulse (`src/simulator/plugins/simulation/radio/waveform.cpp`),
  in seconds:

  | Family | E |
  |---|---|
  | `lfm`, `rectangular` | `duration_s` |
  | `barker13`, `phase_code`, `barker`, `polyphase` | chips × `chip_duration_s` (13; the number of `chips`; `chip_count`; `chip_count`) |
  | `stepped_fm` | `num_steps` × round(`step_duration_s` × `sample_rate_hz`) / `sample_rate_hz`, rounded to nearest with ties to even as the waveform model rounds it |
  | `ideal_fd` | `pulse_energy_s`, with `w_k = 1` |

  The `gaussian` family is refused in this domain. The Simulator does not expose `w_k`: an
  imager computes `W` from `waveform`.
- There is no noise-equivalent value to report: synthesis declares none in this domain (its
  `nesz_m2` is NaN). `noise_power()` is the per-sample noise variance; hardware noise uses the
  bandwidth `samples / E`.

**Imaging.** No time-to-frequency step is needed: multiply each pulse by `conj(W(f_k −
carrier_hz))` computed on the host (nothing for `ideal_fd`), call
`curf_derive_sar_range_sampling(&sampling, first_frequency_hz, frequency_step_hz, samples,
L, nullptr)`, `curf_sar_range_compress` the `[pulses, samples]` history to `[pulses, L]`
with `CURF_FFT_FORWARD`, and `curf_backproject` with the positions
`(transmit_position_m + receive_position_m) / 2`, the description's `scene_reference_m` on every
row, a scene-frame grid and the sampling triple. `simulator.sar_fd.image` does this for the
spotlight example at 5000 m/s with the target at (7, 1003, 0) m and 5 MHz steps (`L` = 1024, a
61 by 61 grid of 0.05 m): the peak lands on pixel (25, 25); a reference point displaced by 20 m
leaves that pixel at 0.116 of the correct peak and the positions of a static platform at 0.125.

**The platform and the SRP Doppler.** The stepped-frequency timeline declares, per pulse, the
SRP Doppler `sar_afdop`, `-(2 v . (x - s) / |x - s|) / c` at the platform's phase center `x`
and velocity `v`, and the schedule and the point mechanism certify it while the dwell runs
against the platform's transmit and receive rows, with outward-rounded interval arithmetic
(`include/curf/simulation/sar/fd_sar_support.hpp`); a value it does not certify fails the
dwell. The value never enters the samples. The scenario computes it from its platform keys at
the generated pulse times. The Simulator:

- writes a typed linear platform as the scenario's platform keys, so the scenario computes the
  value (the first dwell, and every dwell whose epoch is the motion reference);
- for a platform on knots, for explicit pulse times, and for a linear platform in a later
  dwell (its motion reference, the first dwell's start, is not the dwell's epoch), computes each
  pulse's pose with the sampled platform's own functions (`locate_knot` and `local_seconds` in
  `src/simulation/builtin/radio/knot_rules.hpp`, `hermite_knot`, velocities given or derived
  by `derive_knot_velocities`) or the linear law, and the value with the scenario's own formula
  (`srp_doppler_value` in the scenario builders), and writes it as the timeline's `sar_afdop`.
  The poses are the rows the pipeline certifies bit for bit, so the value is certified by
  construction; `simulator.sar_fd.curved` checks each value against the certified interval;
- writes a platform on knots at its first pulse's position in the scenario tree, so the scenario
  does not refuse a reference point at the origin for a platform that is elsewhere (the sampled
  model replaces the scenario's platform);
- refuses a track or oscillation platform (`not_supported`).

Curved knot paths are accepted: the values pass the certification by construction and never
change the samples.

**When the dwell equals the YAML path.** Byte equality holds for a typed linear platform and
for a straight line given as one knot per pulse time (`k * (1 / prf_hz)`, the linear position,
the velocity given): `simulator.sar_fd.example` compares `sar-fd-scenario.yaml`, its 5000 m/s
variant and `sar-fd.yaml` byte for byte. A curved path has no scenario counterpart; it equals,
byte for byte, the expanded scenario with its platform replaced by the same sampled platform and
its `sar_afdop` by the Simulator's values (`simulator.sar_fd.curved`).

**Dwells and identity.** The stepped-frequency timeline cannot restart for a next collection,
so every dwell after the first is a pipeline built for it ("a stepped-FD timeline cannot
restart for a next collection"). It takes no transmission-ID offset either: dwell k writes its
IDs `T + O_k` as the scenario's `radar.transmission_ids`, with collection ID `C_k` and epoch
`E_k`, so the scenario moves the timeline's and the phase error's IDs together (the
library does not move the phase error's again). `O_{k+1} = O_k + max(T)` and
`C_{k+1} = C_k + 1`, as in the time domain. Dwell k equals, byte for byte, the plain scenario
configured with that epoch, collection ID and ID list (and the platform's position at the
epoch); `simulator.sar_fd.dwells` shows it for three dwells with noise, with no transmission ID
and no sample value repeated, and the same for a typed linear platform (byte equality held).

**Rebuild cost.** The cost of a rebuild is the pipeline's configuration and prepare;
a larger collection adds its synthesis time.

**A dwell without targets** declares the delay support [0, 0] (the point mechanism requires a
zero support of an empty scene), and the description reports it. With targets in the
configuration the first dwell declares `sar.delay_support_s`, and `setup()` refuses a target
outside it (`targets.targets[i]`, `targets.plain[i]`; `simulator.sar_fd.initial`).

**Checks before a dwell.** `execute()` runs the pipeline's certification on the host with
`fd_sar_support.hpp`, on the poses the pipeline will use, before the dwell runs: a pulse whose
phase center is on the scene reference point (or too close to certify a distance) is refused at
`sar.scene_reference_m`, and a target whose differential delay leaves the support at a pulse at
its target (`targets.targets[i]`, `targets.plain[i]`), both `invalid_argument` with nothing
changed. The target positions are the point scene's (knots through the same functions as the
platform; plain targets at `x0 + elapsed u`; a target on a motion model with the model's law),
evaluated on the host at the dwell's epoch, while the point scene evaluates every target at each
block's epoch with its times rebased to it. So for every kind of target (on knots, plain, on a
motion model) a host position can differ from the pipeline's in the last bits, and a delay
within rounding of the support's edge may pass here and fail the dwell.

**Refusals** (`simulator.sar_fd.refusals`): the timing, waveform, receiver, synthesis, platform
and antenna refusals of the table above, each with its code and path, `sar.frequency_step_hz`
(0, not a number, a first frequency at or below 0), `sar.scene_reference_m` (not finite) and
`sar.delay_support_s` (earliest after latest, not a number), `ideal_fd` in the time domain or
FMCW (`not_supported`) and without a pulse energy (`invalid_argument`,
`waveform.pulse_energy_s`); through updates, a sample rate at `update_timing`, a `gaussian`
pulse at `update_waveform`, and a carrier that puts the first frequency at or below 0 at
`execute()`, with the last dwell kept.

## FMCW

`mode = Mode::fmcw` is the scenario's `mode: fmcw` ([scenario reference](../scenario-reference.md)):
a radar that transmits frequency ramps and samples the dechirped beat signal, `LO * conj(RX)`,
after each ramp's start ([the dechirped timeline](../plugins/simulation.md#curfsimulationtimeline),
[the FMCW waveform](../plugins/simulation.md#curfsimulationwaveformfmcw)). The pipeline is
the scenario's up to the raw IQ: the dechirped timeline bound to the FMCW waveform, then
schedule, scatter, synthesize and receive; the domain is time only (`SampleDomain::frequency`
is `invalid_argument`, as the scenario refuses `domain: fd` with FMCW).

**The ramp part** (`sim::Ramp`, the scenario's `radar.ramp`; read with `Mode::fmcw` only and
changed through `setup()` only):

| Field | Unit | Range | Default | Scenario key |
|---|---|---|---|---|
| `duration_s` | s | > 0 | required | `radar.ramp.duration_s` |
| `slope_hz_per_s` | Hz/s | finite, nonzero: > 0 with `up` and `triangle`, < 0 with `down` | required | `radar.ramp.slope_hz_per_s` |
| `sweep` | | `Sweep::up`, `down`, `triangle` | `up` | `radar.ramp.sweep` |
| `author_sample_rate_hz` | Hz | `triangle`: > 0, with `slope_hz_per_s × duration_s` and the last sampled up frequency at most half of it; `up`, `down`: 0 | 0 (not written) | `radar.ramp.author_sample_rate_hz` |
| `origin_s` | s | finite, negative allowed (any value the scenario accepts) | 0 | `radar.ramp.origin_s` |
| `history_ramps` | | 0 to 2^31−1 | 0 | `radar.ramp.history_ramps` |
| `sweep_interval_s` | s | `triangle` only: > 0, at least two ramps on the authoring grid | absent: two ramps | `radar.ramp.sweep_interval_s` |
| `tx_sequence` | | 1 to 4096 entries, each a transmit antenna index | empty: antenna 0 | `radar.ramp.tx_sequence` |

The ramp law and the schedule are checked with the functions the FMCW waveform and the
dechirped timeline call (`radio::prepare_fmcw_chirp`, `radio::prepare_fmcw_schedule`), so the
typed checks refuse what the models refuse, each at its typed field.

**What FMCW reads of the other parts.**

| Part | Read | Ignored | Refused |
|---|---|---|---|
| `timing` | `prf_hz` (> 0; the sawtooth ramp interval `1 / prf_hz`, at least `duration_s`; a triangle does not use it, but the scenario requires it), `pulses` (the ramps; even for a triangle; a whole number of `tx_sequence` repetitions), `samples`, `sample_rate_hz`, `sample_delay_s` (finite and ≥ 0: the ADC samples within each ramp, so a delay below 0, which would only add samples with no echo before the ramp starts, is refused with `invalid_argument`, as the dechirped timeline refuses `axis0` below 0; the last sample, `sample_delay_s + (samples - 1) / sample_rate_hz`, must come before the ramp ends, `invalid_argument` at `timing.samples`), `first_window` (the first ramp ID; 0 is read as 1, the scenario's FMCW default, and below 0 is refused), `collection_id` | `jitter_seed` | `transmission_ids` and `history_pulses` above 0 (`invalid_argument`: the ramp IDs are the transmission IDs, `ramp.history_ramps` is the look-back), `pri_pattern_s` and `jitter_bound_s` (`not_supported`) |
| `waveform` | `carrier_hz` (the RF start frequency of every ramp), `peak_power_w`, `tx_loss` | every family field | `family = fmcw` (`not_supported`, the message names `SimulatorConfig::mode`) |
| `antenna` | everything; `array.tx_offsets_body_m` with `ramp.tx_sequence` for TDM-MIMO | | |
| `receiver` | every effect but STC | | `stc` (`not_supported`: the dechirped samples are beat frequencies, not echo delays) |
| `advanced` | everything; `pulses_per_block` 0 gives blocks of at most 512 ramps (one block of min(pulses, 512) ramps, then the rest), and above 512 is refused at `advanced.pulses_per_block` (`invalid_argument`, in every mode: the memory plan's own limit) | | `synthesis.delay_sampling` other than `automatic` (`invalid_argument` at `advanced.synthesis`) |

**The output.** `[channels, pulses, samples]` as in every mode: channel `c` is receive element
`c`, the pulse axis holds the dwell's ramps in transmit order and the sample axis the ADC
samples of the beat signal, sample `s` of ramp `p` taken `sample_delay_s + s / sample_rate_hz`
after the ramp's start (`pulse_times()[p]`). For a sawtooth up ramp a static scatterer at
two-way delay `tau` beats at `slope_hz_per_s × tau`; the signal model, the sign of each law and
the Doppler term are on [the simulation page](../plugins/simulation.md#curfsimulationstagesynthesize)
and in [the FMCW example](../../examples/fmcw-radar/plugin-point-target/README.md).
`pulse_info()` gives each ramp's `waveform_id` (a triangle alternates up 0 and down 1 from the
dwell's first ramp) and `transmit_antenna` (`tx_sequence[p mod length]`). Every dwell restarts
the triangle and the sequence at its first ramp, which continues them across dwells because a
triangle's ramp count is even and the sequence divides the ramp count.

**Timing.** The dwell's ramps start at `origin_s + i × (1 / prf_hz)` (sawtooth) or, pair `j`,
at `origin_s + j × P` and `L` later (triangle: `L` = `duration_s` on the authoring grid, `P` =
`sweep_interval_s` on that grid or `2 L`), after the dwell's start, as the timeline computes
them. A sawtooth dwell lasts `pulses` ramp intervals and a triangle dwell `pulses / 2` pair
periods, plus `origin_s` when it is positive: computed as the timeline computes one interval
after the last ramp's start (sawtooth) or the next pair's start (triangle) of the same ramps
with origin `max(origin_s, 0)`, rounded to the nanosecond. So the duration is always positive,
and the next dwell's first ramp starts one interval (or pair period) after this dwell's last,
plus a positive `origin_s`: the ramp trains of consecutive dwells never overlap, whatever the
origin. Any `origin_s` the scenario accepts is accepted, also one so negative that every ramp
starts before the dwell (`simulator.fmcw.timing`, `simulator.fmcw.dwells` with −200 µs and
−150 µs).

**Coverage.** The point scene takes a snapshot of the targets at the dwell's start, and the
schedule queries the platform's poses at the ramp starts only (it reads the platform at each
window's and each transmission's time, which are ramp starts), so `first_query_s` is
`min(0, first ramp's start)` and `last_query_s` is `max(0, last ramp's start)`
(`simulator.fmcw.timing`). One interval covers every trajectory, so for the platform the rule
is wider than what the pipeline queries: with `origin_s` +25 µs, platform knots from the first
ramp's start are refused by the coverage check and run when the check is left to the pipeline
(test hook, `simulator.fmcw.timing`). With `origin_s` at least 0, knots at `start` and
`start + duration_s` suffice.

**Dwell identity.** The ramp IDs are the transmission IDs, and the dechirped timeline has no
ID offset. Dwell k writes the scenario's `radar.first_window` as `F_k + O_k` (`F_k` its
`timing.first_window`, 0 read as 1), which moves the timeline's first window and first ramp
ID, every block's first window and the phase-error IDs together, so its ramps have the IDs
`F_k + O_k` to `F_k + O_k + N_k - 1`. Then `O_{k+1} = O_k + F_k + N_k - 1` (the largest base
ID) and `C_{k+1} = C_k + 1`. Every ID of dwell k lies in `[O_k + 1, O_{k+1}]`, so no ID
repeats even when `first_window` changes between dwells (`simulator.fmcw.dwells` changes it
from 100 to 93 to 1 to 5). Receiver noise and Swerling 2 and 4 are drawn per ramp ID, Swerling
1 and 3 per collection ID, so no draw repeats. Dwell k equals, byte for byte, the scenario
configured with its epoch, collection ID `C_k` and `first_window` `F_k + O_k`
(`simulator.fmcw.dwells`, `simulator.mapping.fmcw_trees`). The dechirped timeline needs
`F + O + N` to be representable, so a dwell's IDs must leave one ID to spare below 2^63−1
(`work_limit` at `timing.first_window`).

**History ramps.** `ramp.history_ramps` lets each ramp's samples hear the echoes of earlier
ramps of the same dwell. A rebuilt dwell declares only its own ramps, so its first ramps hear
nothing of the previous dwell's last ones: each dwell equals the scenario configured for it,
but the ramp train is not continuous across dwells for history. A dwell split into blocks
(`pulses_per_block` below `pulses`, or more than 512 ramps) gives each later block the earlier
ramps its windows hear as extra transmit rows, which the memory plan reserves; and every
ramp's samples must end by the next ramp's start (`invalid_argument` at
`timing.sample_delay_s`), as the timeline requires of a look-back.

**TDM-MIMO.** `antenna.array.tx_offsets_body_m` lists the transmit antennas (1 to 64 rows) and
`ramp.tx_sequence` the antenna of each ramp. Every entry must name a row
(`ramp.tx_sequence[i]`), every row must be named (`antenna.array.tx_offsets_body_m`) and the
ramp count must be a whole number of repetitions (`ramp.tx_sequence`), all `invalid_argument`
as the schedule and the timeline refuse them. Without `tx_offsets_body_m` there is one transmit
antenna (`tx_offset_body_m` or the body origin), so every entry must be 0. The virtual array of
antenna `a` is `iq[:, a::length, :]` when the sequence is a permutation
([TDM-MIMO example](../../examples/fmcw-radar/tdm-mimo/README.md)).

**DDM-MIMO.** Set `ramp.ddm_doppler_offsets` and optional
`ramp.ddm_initial_phase_rad` to author linear codes, or supply the TX-major
`ramp.ddm_phase_codes_rad` table for nonlinear codes. Code samples follow the
transmit offsets and advance once per sawtooth ramp or up/down pair from the
start of each dwell. The output still has one receive window per ramp.
`pulse_info()` identifies the TX-zero emission for each ramp.
`ddm_description()` returns the last dwell's authored codes and TX/RX
geometry. Each default single-element array reports one offset at the body origin.
See the [scenario reference](../scenario-reference.md#fmcw-ddm)
for the emission ID convention. Apply `conjugate()` to native IQ before the checked
range and Doppler FFTs and standalone DDM processing.

**Every dwell is rebuilt.** A dechirped timeline cannot restart for a next collection and the
FMCW waveform cannot be re-armed, so every dwell after the first is a pipeline built and
prepared for that dwell's identity, whatever changed (the first dwell after `setup()` with
nothing pending at `config.epoch` runs the prepared pipeline). Every update call works, by that
rebuild: `update_targets`, `update_platform`, `update_timing`, `update_waveform` (carrier,
power, transmit loss), `update_receiver` and `update_beam`; an update that breaks a rule (a ramp
interval shorter than the ramp, an odd triangle ramp count, a ramp count that is no whole number
of sequence repetitions, STC) is refused by `execute()` with the
update still pending (`simulator.fmcw.updates`). The ramp changes through `setup()` only.

`simulator.fmcw.cost` prints `setup()` and per-dwell wall times of rebuilt FMCW dwells and of
pulse-Doppler dwells re-armed in place; it checks only that the dwells run.

**Refusals** (each with its code and typed path, `simulator.fmcw.refusals`): the frequency
domain (`domain`), two monostatic platforms (`platforms[0].role`), a bistatic pair (`mode`,
`not_supported`), `pulses_per_block` above 512 (`advanced.pulses_per_block`),
`WaveformFamily::fmcw` (`waveform.family`), transmission IDs, history pulses, a staggered PRI,
jitter, a negative first window, the ramp law (duration, slope and its sign, sweep, authoring
rate, Nyquist of a triangle), a non-finite origin (`ramp.origin_s`), negative history ramps, a
sweep interval with a sawtooth or shorter than a pair, the transmit sequence's entries, count,
antennas and repetitions, a sawtooth interval shorter than the ramp (`timing.prf_hz`), an odd
triangle ramp count (`timing.pulses`), history ramps sampling outside their ramp, a delay sampling, STC, the direct path with a receive element on a transmit antenna
([advanced](#advanced)), and IDs without one to spare.

## Bistatic

Two platforms with the roles `PlatformRole::transmitter` and `PlatformRole::receiver` (either
order, distinct entity IDs) make the radar bistatic: the scenario's `platforms` with
`radar.transmitter` and `radar.receivers` holding one receiver
([scenario reference](../scenario-reference.md), [bistatic physics](../physics/bistatic.md)).
The pipeline is the scenario's bistatic pulse-Doppler one up to the raw IQ: the transmitter is
the model `platform`, the receiver `receiver_platform`, which the schedule binds; the
timeline's geometry is `bistatic`. `simulator.mapping.bistatic_trees` compares the generated
pipeline with the scenario expansion.

**What changes in the signal.** The transmit pattern, its mounting and the transmit offset
(`antenna.transmit`, `antenna.array.tx_offset_body_m`) ride the transmitter's body; the receive
pattern, its mounting and the receive offsets (`antenna.receive`,
`antenna.array.rx_offsets_body_m`) ride the receiver's, each in its own platform's attitude.
Each pulse's transmitter pose is taken at its transmit time, the receiver's at the window's
reference time (the same instant), and a scatterer at the transmit time; the delay is the
range sum `(R_t + R_r) / c` and the amplitude the two-leg radar equation. The direct path, when
enabled, is the free-space signal from the transmitter to each receive element; forward
scatter is `TargetTrajectory::silhouette_area_m2`. The output's shape, the pulse times
(transmit times), the noise power and the [dwell identity](#dwell-identity) are those of a
monostatic dwell.

**The examples' recipe.** [`examples/pulse-doppler-radar/bistatic`](../../examples/pulse-doppler-radar/bistatic/README.md)
moves everything at constant velocity. The Simulator reproduces each example byte for byte
(`simulator.bistatic.example`) with:

- a platform at rest away from the origin (the transmitter at (0, 0, 10), a static receiver)
  on two knots with the same position and zero velocity (here 0 and 1 s after the epoch): the
  Hermite between equal knots returns that position exactly. A platform without knots is at
  the origin;
- a moving receiver and every target on one knot per pulse time, `k × (1 / prf_hz)` for
  k = 0 to `pulses` − 1, at `p + t v` with the velocity `v` given at every knot: the queries
  land on the knots, which return their rows exactly.

**Coverage.** One interval covers every trajectory: the targets, the transmitter and the
receiver must each cover `[start + first_query_s, start + last_query_s]`
([trajectories](#trajectories)); `NextDwell` is the same as monostatic. A receiver is queried
at the windows' reference times only, so with history pulses its rule is wider than its
queries by the fill span. Knots that do not cover the dwell are refused with
`invalid_argument` at `platforms[i].trajectory.times`, `i` the platform's index in
`SimulatorConfig::platforms` (`simulator.bistatic.coverage`).

**The per-platform calls.** `update_platform(entity_id, trajectory)` replaces the trajectory of
the platform with that entity ID: either bistatic platform (paths
`platforms[i].trajectory.<field>`) or the monostatic one (entity 1 without platforms; then it is
`update_platform(trajectory)`, paths `platform.<field>`). An ID that names no platform is
refused with `invalid_argument` at `entity_id`. With two platforms the one-argument
`update_platform(trajectory)` is refused with `invalid_argument` at `platform`.

**Beams per side and the tilt rule.** Each side has its own beam
([the dwell cycle](#the-dwell-cycle)), in the body frame of the platform that carries that
antenna: `update_beam(sim::AntennaSide::transmit, beam)` steers the transmit pattern on the
transmitter, `receive` the receive pattern on the receiver, and `update_beam(beam)` both alike.
The bistatic scatter stage takes scalar patterns only, and an analytic pattern whose mounting,
after the steer, pitches or rolls it (a nonzero x or y component of the normalized
`pattern_to_body`) counts as polarized. The Simulator refuses that before any pipeline is built,
with the steering arithmetic the pipeline uses, at `setup()` and at `execute()`:
`not_supported` at `antenna.transmit.pattern_to_body` (or `receive`) for a mounting that is
already tilted, and at `beam.transmit.elevation_rad` (or `receive`) for a steer that tilts an
untilted mounting (`beam.elevation_rad` when the one-argument `update_beam` set that side's
beam). Every nonzero elevation of an analytic pattern does; an azimuth steer of a
mounting that turns about z only, and an elevation of −0.0, do not. A pending `update_beam`
that would tilt is refused by `execute()` with the update kept pending and nothing changed.
Isotropic patterns ignore the beams.

**In place or rebuilt.** A bistatic pulse-Doppler pipeline re-arms like a monostatic one. New
knots for the transmitter, the receiver or both go in place, two motion entries in one
`Session::rearm` (the models `platform` and `receiver_platform`), when that platform already
has knots and the knots fit `scene.max_knots`; a platform that gains or loses its trajectory
rebuilds, with the reason naming the transmitter or the receiver. Every other row of
[in place or rebuilt](#in-place-or-rebuilt) applies (`simulator.bistatic.dwells`).

**Refusals.**

| Refused | Code | Path |
|---|---|---|
| a lone transmitter or receiver, two monostatic platforms, monostatic with another role, two transmitters or two receivers, a role that is no enumerator | `invalid_argument` | `platforms[i].role` |
| two platforms with one entity ID | `invalid_argument` | `platforms[1].entity_id` |
| three or more platforms | `not_supported` | `platforms` |
| bistatic with `Mode::sar` or `Mode::fmcw` | `not_supported` | `mode` |
| a polarized or table antenna | `not_supported` | `antenna.transmit.type`, `antenna.receive.type` |
| an analytic pattern tilted by its mounting or its side's beam | `not_supported` | `antenna.*.pattern_to_body`, `beam.*.elevation_rad` |
| STC (at `setup()`, or brought by `update_receiver` at `execute()`) | `not_supported` | `receiver.stc` |
| scene content other than point targets (land clutter; each kind states whether it supports bistatic) | `not_supported` | the content's typed part (`clutter`) |
| the direct path with a receive phase center on the transmit one while both platforms stand still (no knots, or knots with one position, zero velocity and one attitude; the attitude may change on a side whose offsets are all zero), compared in the scene frame after each platform's attitude and the single-precision rounding of the receive offset | `invalid_argument` | `advanced.synthesis.direct_path` |
| the direct path while both platforms move on the same trajectory (equal reference, knot times, positions, velocities and attitudes): always without offsets, otherwise when a receive phase center falls on the transmit one at a knot under its attitude | `invalid_argument` | `advanced.synthesis.direct_path` |
| the direct path while both platforms move by the same motion model, or by two linear or two track models with equal values and references: always without offsets, otherwise when a receive offset (rounded to single precision) is a transmit offset, which then meet at every pose | `invalid_argument` | `advanced.synthesis.direct_path` |

The direct-path rule approximates the run-time test (synthesis refuses a zero distance); it is
not a guarantee. Other moving platforms whose phase centers meet at a pulse, or centers that
coincide only after rounding far from the origin, are not foreseen and fail the dwell at run
time, which leaves the Simulator broken.

**Limits.** Pulse-Doppler only; one receiver; point targets only; scalar antennas; no STC. The
receiver's coverage is checked against the transmitter's interval.

## Land clutter

`SimulatorConfig::clutter` (a `sim::LandClutter`, absent by default) adds statistical ground
clutter: the scenario's `clutter` section ([scenario reference](../scenario-reference.md)),
which builds the model `curf.land_clutter.clutter`
([land clutter plug-in](../plugins/land_clutter.md), [physics](../physics/land-clutter.md)).
Its patch centers lie on a square lattice of each region's spacing on the ground plane
z = 0 and scatter every transmit row of every block. The model is linked into
`libcurf_simulator`, so linking `cuRF::simulator` alone is enough; no plug-in file is
loaded.

| Typed field | Scenario key | Values |
|---|---|---|
| `clutter` present | `clutter:` | the model `clutter`, bound to the timeline and the waveform; the scatter stage's mechanisms become `[points, clutter]` |
| `max_patches` | `clutter.max_patches` | 1 to 2^31−1, default 100000; always written |
| `regions` | `clutter.regions` | 1 to 256 |
| `regions[i].shape.kind` `annulus`, `.annulus.center_m`, `.range_m` | `shape: {annulus: {center_m, range_m}}` | center within 1e9 m; 0 <= min < max <= 1e9 m |
| `regions[i].shape.annulus.azimuth_deg` | `shape.annulus.azimuth_deg` | written only when given; 0 < max − min <= 360, \|min\| <= 1e6 |
| `regions[i].shape.kind` `polygon`, `.polygon` | `shape: {polygon: [[x, y], ...]}` | 3 to 1024 vertices within 1e9 m; simple, nonzero area |
| `regions[i].terrain.kind` `preset`, `.preset` (`sim::ClutterTerrainPreset`) | `terrain: <preset name>` | carrier 30 MHz to 12 GHz |
| `regions[i].terrain.kind` `gamma`, `.gamma_db` | `terrain: {gamma_db}` | finite |
| `regions[i].terrain.kind` `sigma0_table`, `.sigma0_table.{grazing_deg, sigma0_db}` | `terrain: {sigma0_table: {grazing_deg, sigma0_db}}` | 2 to 64 nodes, grazing strictly increasing in [0, 90] |
| `regions[i].distribution` (`family`, `shape`) | `distribution: {family, shape}` | written only when given (absent: the model's default, K with shape 1); `shape` left out for Rayleigh; K 0.05 to 1000, Weibull 0.1 to 50, lognormal 0.01 to 8 |
| `regions[i].wind_mps` | `wind_mps` | 0 (the scenario's `off`, left out) or 0.44704 to 26.8224 m/s; on only at carriers of 30 MHz to 12 GHz |
| `regions[i].patch_spacing_m` | `patch_spacing_m` | absent: automatic, c / (2 B) for the waveform's bandwidth B (left out, the scenario's `auto`); else (0, 1e5] m |
| `regions[i].seed` | `seed` | >= 0, always written |

The model's `motion_phasors` and `receive_span` are not exposed: a scenario cannot set them
either. `simulator.mapping.clutter_trees` compares the generated pipeline with the scenario
expansion, the clutter model included.

**Where it is allowed.** As the scenario allows it: `Mode::pulse_doppler` and `Mode::fmcw`,
with or without targets, with any antenna, receive array, history pulses or ramps, TDM-MIMO
and receive chain. `Mode::sar` is refused with `invalid_argument` and the bistatic geometry
with `not_supported`, both at `clutter`. The clutter is set by `setup()` only: no update call
changes it. Without targets the Simulator keeps its point scene, so `update_targets` still
applies in place; the scatter stage then binds `[points, clutter]` where a scenario without
targets binds `[clutter]`, and the dwell is the same byte for byte
(`simulator.clutter.example_surveillance`).

**Dwells and the motion reference.** With wind, each patch moves (internal motion) on a clock
that the model fixes when it is bound and that a re-arm keeps: a dwell applied in place has its
clock at the start of the first dwell after `setup()` (S₀: `config.epoch`, or the start given to
the first `execute(start)`). A pipeline built for a dwell whose epoch is not S₀ (every FMCW
dwell after the first, and every pulse-Doppler rebuild: a timing, waveform, receiver or beam
change, a phase error, a refused re-arm; the first dwell at the configured epoch runs the
prepared pipeline and writes nothing) writes `motion_reference_epoch_gps_ns` = S₀ into the clutter model, so the dwell is the
same whichever route it takes. Dwell k equals, byte for byte, the scenario configured for it
(its epoch, collection ID and transmission-ID offset or first window) with the clutter's
`motion_reference_epoch_gps_ns` at S₀ (`simulator.clutter.dwells_pd`,
`simulator.clutter.dwells_fmcw`, which also show that without it the rebuilt dwells differ).
Without wind the clock does not enter the IQ. A carrier or bandwidth change is a waveform
change, which rebuilds; the new pipeline derives an automatic spacing from the new bandwidth.

**The clutter's draws repeat.** Every draw of the clutter field (texture, speckle, the motion
phasors' frequencies and phases) is keyed by the region's seed, the region's index and the
lattice cell, and by nothing that changes between dwells: the ground is the same in every dwell
of one `setup()`, and a different realization takes different region seeds. This is the
exception to [no repeated draws](#dwell-identity): receiver noise, Swerling and jitter draws
still never repeat (`simulator.clutter.draws`).

**Device memory.** The field takes about 24 bytes per patch from the pipeline's setup pool,
and each block's clutter carriers at least 44 bytes per patch and transmit row (a 128-pulse
block of 27,892 patches about 157 MB, a 64-pulse block of 40,282 patches with one history
pulse about 115 MB), all within `advanced.device_memory_budget_bytes`. The default 256 MiB is
often too small: raise it with the patch count times the transmit rows of a block. Without
history pulses the memory plan shrinks the blocks to fit; with history pulses (authored
blocks) a budget the blocks do not fit is refused at prepare (the airborne example with
64 MiB is refused with `work_limit`). The examples and the tests use 2 GiB. The work limits
the Simulator sizes count `max_patches` carriers per window, transmit row and channel, at least
what the scenario's sizing admits (`simulator.mapping.clutter_trees`).

**Refusals.** The values the model refuses are refused by `setup()` with the model's own
reading of them, named at the field (`clutter.max_patches`, `clutter.regions[0].wind_mps`, ...).
What depends on the carrier, the bandwidth or the lattice is the model's at bind, which the
pipeline reports at configure; the Simulator names it at the typed part (the pipeline's
`$.models.clutter.params...` becomes `clutter...`) and it is a refusal: the previous pipeline
and the pending updates stay.

| Refused | Code | Path |
|---|---|---|
| clutter with `Mode::sar` | `invalid_argument` | `clutter` |
| clutter in the bistatic geometry (after the value checks: a value the model refuses is refused first, `invalid_argument` at its field) | `not_supported` | `clutter` |
| a number that is not finite, a kind or preset that is not an enumerator | `invalid_argument` | the field |
| a value outside the model's range, a polygon that is not simple, a sigma0 table out of order | `invalid_argument` | the field, as the model names it |
| a preset or wind at a carrier outside 30 MHz to 12 GHz | `not_supported` | `clutter.regions[i].terrain`, `clutter.regions[i].wind_mps` |
| an automatic spacing without bandwidth (a rectangular waveform) or above 1e5 m | `invalid_argument` | `clutter.regions[i].patch_spacing_m` |
| a patch total above `max_patches` (at `setup()`, or at `execute()` after a bandwidth change) | `invalid_argument` | `clutter.regions[i]`, the first region that exceeds it |
| a region with no patch center | `invalid_argument` | `clutter.regions[i]` |
| a platform staying at one position within half a patch spacing of a region's patch centers | `invalid_argument` | `clutter.regions[i]` |
| a platform staying at one position whose grazing span over a region leaves its sigma0 table | `invalid_argument` | `clutter.regions[i].terrain.sigma0_table` |

**Geometry limits.** The model refuses, block by block at run time, a transmitter within half a
patch spacing of a patch center and a grazing span outside a region's sigma0 table. For a
platform that stays at one position (no knots, knots with one position and zero velocity, a
linear [motion model](#motion-models) without velocity, a stationary track, or a
constant-velocity or constant-turn-rate track with zero speed and no turn) every block's
transmit phase centers lie in one known box, so `setup()` and `execute()` check both rules
first, with the model's own lattice and bounds: at the transmit offsets turned by the
platform's attitude when that attitude is fixed or every offset is zero, and otherwise (a
platform on knots that turns in place) at its transmit phase centers at every transmit time of
the dwell (history fills, pulses or ramp starts), each attitude interpolated as the sampled
platform interpolates it (the knot location of `radio/knot_rules.hpp`, then the model's slerp,
reproduced in the Simulator), every transmit offset at every time; the box of the whole dwell
holds every block's box. With jitter, whose times are drawn, the box is the one within the
largest offset's norm of the position along every axis, which can refuse a geometry that would
run. An oscillation with all-zero amplitudes over a still base is not recognized as standing
still. The verdict is kept while the clutter, the transmit phase centers, the carrier and the bandwidth
stay, so a dwell applied in place does not repeat the lattice enumeration. For a moving
platform they are not checked: such a dwell fails at run time and leaves the Simulator broken
until the next `setup()` (`simulator.clutter.refusals` shows both).

**Cost.** A rebuilt dwell pays the lattice and the device field again; the in-place
pulse-Doppler dwell of a static platform reuses the geometry check's verdict.
`simulator.clutter.cost` prints `setup()` and per-dwell wall times with and without clutter.

## Terrain

`SimulatorConfig::terrain` (a `sim::Terrain`, absent by default) adds terrain and vegetation to a
SAR collection: the scenario's `terrain: {surface, clutter}` section
([scenario reference](../scenario-reference.md)), whose two parts are the params of the models
`curf.terrain.surface` and `curf.terrain.clutter` ([terrain plug-in](../plugins/terrain.md),
[physics](../physics/terrain.md)). The surface generates raster layers (elevation, land cover,
canopy, soil, a table of vegetation instances) on the GPU when the pipeline is prepared; the
clutter turns them into diagonal [HH, VV] carriers (ground, canopy layers, trunk-ground) at
true heights with terrain and crown shadow, speckle and Billingsley wind motion. Both models are
linked into `libcurf_simulator`, so linking `cuRF::simulator` alone is enough; no plug-in
file is loaded. Objects on the surface (`Terrain::objects`, model `curf.terrain.placement`, the
clutter's `objects` slot) and the meshes that stand on them and shade the clutter (its `meshes`
slot) are described under [meshes](#meshes).

The typed fields mirror the models' keys; every value rule is the model's (the
[terrain plug-in](../plugins/terrain.md#parameters) gives the ranges):

| Typed field | Scenario key | Written |
|---|---|---|
| `terrain` present | `terrain:` | the models `terrain` and `terrain_clutter` (bound to the surface, the timeline, the waveform and the platform); the scatter stage's mechanisms are `[points, terrain_clutter]` with targets and `[terrain_clutter]` without |
| `surface.seed`, `origin_m`, `extent_m`, `spacing_m`, `preset` (`sim::SurfacePreset`) | `terrain.surface.<same>` | always |
| `surface.terrain.{style, elevation_range_m, roughness, rolloff_length_m}` (`sim::Relief`) | `terrain.surface.terrain.<same>` | each when set (absent: the preset's style, the style's values) |
| `surface.land_cover.fractions` (all eight classes) | `terrain.surface.land_cover.fractions` | when set |
| `surface.land_cover.{parcel_size_m, road_width_m, forest_clumping, terrain_preference, isolated_trees_per_km2, stand_spacing, height_correlation_m, hedgerows.{enabled, gap_fraction}, riparian, river}` | `terrain.surface.land_cover.<same>` | each when set (absent: the preset's) |
| `surface.soil.{moisture_mean, valley_wetness, rms_height_m, correlation_length_m}` | `terrain.surface.soil.<same>` | each when set |
| `surface.templates.{variations, crown_scale, foliage_variation.{tree_db, clump_db, clump_scale_m}}` | `terrain.surface.templates.<same>` | each when set |
| `surface.layers_import` | `terrain.surface.layers_import` | when not empty: a directory path, made absolute, read at every pipeline build |
| `clutter.seed`, `region.{origin_m, extent_m}`, `canopy_layers`, `wind_mps`, `max_tile_carriers`, `max_block_rows` | `terrain.clutter.<same>` | always |
| `clutter.components.{ground, canopy, trunk, shadow, motion}` | `terrain.clutter.components` | all five when one is off |
| `clutter.patch_spacing_m`, `visibility_interval_ns`, `footprint_radius_m`, `max_trunks` | `terrain.clutter.<same>` | each when set (absent: automatic, or no culling) |
| (none) | `terrain.clutter.motion_reference_epoch_gps_ns` | by the Simulator in every pipeline built for a later dwell |

The surface's `georeference` and `layers_export` are not exposed: the georeference is metadata
of the exported manifest, and an export is a file writer that would rewrite the layers at every
rebuilt dwell. The clutter's `motion_reference_epoch_gps_ns` has no typed field either: the
Simulator sets it (see the motion reference below). `simulator.mapping.terrain_trees` compares the generated pipeline with the scenario
expansion, every optional field absent and set.

**Where it is allowed.** As the scenario allows it: `Mode::sar` in both domains, monostatic,
with or without targets; any other mode is refused with `invalid_argument` and the bistatic
geometry with `not_supported`, both at `terrain`. Terrain is set by `setup()` only.

**Requirements.** Checked by `setup()` and every `execute()` (the rules relate several parts):

| Rule | Code | Path |
|---|---|---|
| a carrier in the C band [4, 8) GHz or the X band [8, 12) GHz (the clutter's sigma0 tables; it binds to the timeline carrier's band and refuses a row outside it) | `invalid_argument` | `waveform.carrier_hz` |
| a polarized capability on the transmit or receive antenna: a polarized or table antenna, or an analytic pattern its mounting or its side's beam pitches or rolls (the scatter stage needs one to project diagonal carriers) | `invalid_argument` | `antenna` |
| blocks of at most `clutter.max_block_rows` pulses: with `advanced.pulses_per_block` 0 the memory plan's `maximum_windows` is capped there, and a larger `pulses_per_block` is refused (the clutter refuses a larger block at run time) | `invalid_argument` | `advanced.pulses_per_block` |
| `footprint_radius_m` in the frequency domain only (it reads each window's scene reference point, which only frequency-domain blocks carry; a time-domain scenario takes it and fails every block at run time) | `not_supported` | `terrain.clutter.footprint_radius_m` |
| a layer directory that holds a readable `layers.json` whose listed layer and instance files are readable regular files (a file the model cannot read at prepare would fail the pipeline with `io_error`) | `invalid_argument` | `terrain.surface.layers_import` |
| at `execute()`: `layers.json` and every file it lists with the size, modification time and inode `setup()` recorded, before anything runs (every dwell after the first rebuilds the pipeline and imports the layers again, so a rewritten directory would otherwise change later dwells silently; call `setup()` again to use changed layers) | `invalid_argument` | `terrain.surface.layers_import` |
| with an automatic `patch_spacing_m` or `visibility_interval_ns`, platform knots that cover the first dwell, at `setup()` already: the clutter reads the platform's pose at every planned transmission when the pipeline is prepared (the same rule holds with a mesh of method `sbr`, with `mesh_scene` and with wake vessels, see [meshes](#meshes) and [wakes](#wakes); otherwise `setup()` without targets in the configuration takes knots that do not cover the dwell, which an update may replace, and `execute()` refuses the dwell) | `invalid_argument` | `platform.times` |

An automatic patch spacing needs a waveform bandwidth above 0 (no `rectangular` or `ideal_fd`
pulse); the clutter refuses it when the pipeline is configured, at
`terrain.clutter.patch_spacing_m`.

**The frequency domain and the delay support.** Without targets the scatter stage binds the
terrain clutter alone, as the scenario does, so the dwell declares the user's
`sar.delay_support_s` (the point mechanism, which needs [0, 0] for an empty scene, is not bound)
and `collection()` reports it. The terrain clutter certifies nothing against the support: a
scene whose delays leave it, or exceed the unambiguous delay `c / (2 frequency_step_hz)`, wraps
in the phase history without a report, as in the scenario. The rural example sizes the support
over the region's 33 × 33 grid from its lowest elevation to its highest plus 40 m with a 20 m
margin and a guard of 1.25 (`scripts/sar_case.py`). The host checks of a frequency-domain dwell
(a pulse on the scene reference point, targets against the support) are unchanged; terrain adds
none.

**Dwells.** No terrain model can restart for a next collection, so every dwell after the first is
a pipeline built for that dwell's identity, chosen from the configuration (the reason "the
terrain models cannot restart for a next collection"; in the frequency domain the
stepped-frequency timeline's reason comes first), never from a re-arm that was tried and
refused. Each rebuild regenerates the surface's layers and the clutter's tables and carrier
lists. Dwell k equals, byte for byte, the scenario configured for it (its epoch, collection ID
and IDs) with `motion_reference_epoch_gps_ns` at the first dwell's start
(`simulator.terrain.dwells`).

**The ground's draws repeat.** The surface's layers are generated from its seed, and the
clutter's draws (speckle, canopy dither, the motion draws) are keyed by its seed, the draw's kind
and the patch: they are the same in every dwell of one `setup()`. This is the exception to
[no repeated draws](#dwell-identity) that land clutter makes too; receiver noise still never
repeats (`simulator.terrain.dwells`). What the clutter derives from each dwell's planned platform
poses is not repeated: the automatic visibility interval (and so its grid of shadow knots) and
the aperture rule of the automatic patch spacing. For a moving platform a later dwell can differ
in them, and can be refused at prepare (an aperture that needs a finer spacing than the one
bound) where an earlier dwell ran.

**The motion reference.** With `components.motion` the vegetated classes move by the Billingsley
law on a clock whose origin is the clutter's `motion_reference_epoch_gps_ns`, by default the
collection epoch of the pipeline. A pipeline built for a later dwell writes it at the start of
the first dwell after `setup()` (S₀: `config.epoch`, or the start of a first `execute(start)`),
so the motion continues across dwells as one collection's would; without it every rebuilt dwell
would restart the motion (the second dwell against its scenario without the reference does not
agree). Shadows are tested at knots of absolute GPS time and need no pin.

**Device memory.** The models allocate their device memory themselves when the pipeline is
prepared, outside `advanced.device_memory_budget_bytes`: the surface's 11 layers take 38 bytes
per cell (a 128 m surface at 0.5 m 2.5 MB, the example's 2 km surface at 0.5 m 608 MB, the
largest, 2 km at 0.25 m, 2.4 GB) plus 64 bytes per vegetation instance, and the clutter its
sigma0 tables, carrier lists, row scratch for `max_block_rows` and a knot cache (32 bytes per
carrier). An allocation that fails there is a runtime failure (`out_of_memory`), not a refusal:
it leaves the Simulator broken until the next `setup()`. The scatter stage's carrier buffers,
sized by the clutter's capacity per transmit row (patches × (1 + `canopy_layers`) plus the trunk
capacity, in tiles of `max_tile_carriers`), and synthesis count against the budget; the work
limits the Simulator sizes admit the scatter stage's int32 carrier capacity per transmit row,
window and channel, as the scenario's sizing does.

**Refusals.** The values the models refuse are refused by `setup()` with the models' own reading
of them, at the field their message names: `terrain.surface.spacing_m`,
`terrain.surface.land_cover.fractions`, `terrain.clutter.canopy_layers`,
`terrain.clutter.region`, and so on; a number that is not finite and a preset or style that is
not an enumerator are refused first at their field. What needs the layer grid or the waveform
(the region off the layer grid or outside the surface, a patch spacing that does not divide the
layer spacing, an automatic spacing without bandwidth) is refused when the pipeline is
configured, at the field the clutter's message names (`terrain.clutter.region`,
`terrain.clutter.patch_spacing_m`), and the previous pipeline stays. What needs the generated
layers (more trunks than `max_trunks`, an aperture that needs a finer automatic spacing than the
one bound, an automatic visibility interval with the platform below the surface) is refused at
prepare with the executor's path `$.execution`, which releases the prepared pipeline.

### The full-size rural example

Case 1 of the [rural-scene SAR example](../../examples/synthetic-aperture-radar/rural-scene-sar/README.md),
`flat-x-vv-45` (flat farmland, X VV, 45°, 1 m: a 1 km region on a 2 km surface at 0.5 m, six
canopy layers, 1104 pulses of 1003 frequency steps, four pulses per block, a 32 GB device budget),
was run by hand, not as a CTest: the example's `scripts/sar_case.py` wrote its `pipeline.yaml`
and `case.json`, and `curf_simulator_terrain_test terrain.full_size` with
`CURF_RURAL_CASE` naming that directory ran the example's own pipeline through the harness
(its image stage and writer left out; its point-target scatter stage, which feeds only the
writer, kept and unused) and the Simulator configured from `case.json` (a typed linear platform,
polarized isotropic V antennas). The dwell equals the example's byte for byte. The clutter held
4,372,644 carriers per row (its capacity 29,360,128), and the run took about 32 GB of device
memory. Synthesis of 1104 × 1003 samples from 4.4 million carriers per pulse dominates the
dwell; rebuilding (the 2 km surface generated again and the clutter prepared again) adds
little to it.

## Sea

`SimulatorConfig::sea` (a `sim::Sea`, absent by default) adds the ocean surface and its sea
clutter to a pulse-Doppler or SAR collection: the scenario's `sea: {surface, clutter}` section
([scenario reference](../scenario-reference.md#sea)), whose two parts are the params of the
models `curf.ocean_surface.sea` and `curf.sea_clutter.ocean`
([ocean_surface](../plugins/ocean_surface.md), [sea_clutter](../plugins/sea_clutter.md),
[ocean surface physics](../physics/ocean-surface.md), [sea clutter physics](../physics/sea-clutter.md)).
The sea is a deep-water JONSWAP surface from a sea-state preset, created on the GPU when the
pipeline is prepared (a cascade of FFT tiles, choppy waves, optional second-order waves); the
clutter samples it on a grid of moving patches and writes diagonal [HH, VV] carriers (Bragg
toward and away, specular, breakers) with speckle and hydrodynamic modulation. Both models are
linked into `libcurf_simulator`, so linking `cuRF::simulator` alone is enough; no plug-in
file is loaded. The clutter's hulls (`Sea::hulls`, meshes that hide patches) are described under
[meshes](#meshes), the wakes over the sea under [wakes](#wakes), and a sea without clutter that
seakeeping models ride under [ship motion](#ship-motion).

The typed fields mirror the models' keys; every value rule is the model's (the plug-in pages
give the ranges). The surface's fields are all optional, since the model's schema fills in no
default: an absent field is not written, as a scenario that omits the key.

| Typed field | Scenario key | Written |
|---|---|---|
| `sea` present | `sea:` | the models `sea` and `ocean` (bound to `sea`); `ocean` runs in the scatter stage `sea_scatter` (on `synthesize.carrier` without targets; with targets the points run in `scatter` on `carrier` and the sea on `carrier_1`) |
| `surface.seed`, `sea_state`, `direction_deg`, `current_mps`, `choppiness`, `mean_level_m`, `max_device_bytes` | `sea.surface.<same>` | each when set |
| `surface.overrides.{hs_m, tp_s, gamma, spreading_s_max, wind_speed_mps}` | `sea.surface.overrides.<same>` | each when set; `overrides` only when one is |
| `surface.region.{center_m, extent_m, spacing_m}` | `sea.surface.region.<same>` | each when set; `region` only when one is |
| `surface.cascade` (`sim::SeaTile` `{size_m, n}`) | `sea.surface.cascade` | when not empty |
| `surface.second_order.{enabled, rank}` | `sea.surface.second_order.<same>` | each when set |
| `surface.epoch` | `sea.surface.epoch_gps_ns` | when set; otherwise by the Simulator in every pipeline built for a later dwell (see below) |
| `clutter` present (`std::optional<sim::SeaClutter>`) | `sea.clutter` | when present; absent: the sea without clutter ([ship motion](#ship-motion)) |
| `clutter.seed`, `region.{origin_m, extent_m}`, `patch_spacing_m` | `sea.clutter.<same>` | always with the clutter |
| `clutter.frequency_hz`, `breaker_pool_capacity`, `sea_time_step_s` | `sea.clutter.<same>` | each when set (absent: the carrier, derived, derived) |
| `clutter.components.{bragg, specular, breaking, modulation, speckle}` | `sea.clutter.components` | all five when one is off |
| (none) | `execution.pulses_per_block` | always: the block size, which the scenario makes the clutter's `max_block_rows` |
| `hulls` (indices into `SimulatorConfig::meshes`) | `sea.hulls` | when not empty (see [meshes](#meshes)) |

The clutter's `diagnostics` (a log record per block) is not exposed; it does not change the IQ.
`simulator.mapping.sea_trees` compares the generated pipeline with the scenario expansion, every
optional field absent and set.

**Where it is allowed.** As the scenario allows it: `Mode::pulse_doppler` and `Mode::sar` in both
domains, monostatic, with or without targets, as the only surface. `Mode::fmcw` and a sea
together with land clutter or terrain are refused with `invalid_argument` at `sea`, the bistatic
geometry with `not_supported` at `sea`. The sea is set by `setup()` only; in pulse-Doppler the
update calls keep working, each dwell being rebuilt anyway.

**Blocks.** The clutter holds the scratch of one block of `max_block_rows` transmit rows, and
refuses a larger block at run time. The Simulator therefore writes the block size into the
scenario's `execution.pulses_per_block`, which the scenario makes the clutter's
`max_block_rows`: `advanced.pulses_per_block`, or with 0 the smaller of the pulses and 16 (the
scenario's default with a sea), and the memory plan holds blocks of exactly that size.

**Requirements.** Checked by `setup()` and every `execute()` (the rules relate several parts),
each refused with `invalid_argument`:

| Rule | Path |
|---|---|
| no history pulses (the clutter refuses look-back rows at run time) | `timing.history_pulses` |
| without `clutter.frequency_hz`, a carrier in the C band [4, 8) GHz or the X band [8, 12) GHz; with it, a carrier within 1% of it (the clutter refuses either at run time) | `waveform.carrier_hz` |
| a polarized capability on the transmit or receive antenna: a polarized or table antenna, or an analytic pattern its mounting or its side's beam pitches or rolls (the scatter stage needs one to project diagonal carriers) | `antenna` |

**Refusals of values.** `setup()` runs the two models' own factories on the host, on the params
the pipeline gets: the surface reads its params, resolves its sea state and plans its FFT
cascade; the clutter reads its params and lays out its patches. A refusal is named at the field
the model's message names (`sea.surface.overrides.hs_m`, `sea.surface.region.extent_m`,
`sea.surface.cascade` for every cascade rule, `sea.clutter.patch_spacing_m`,
`sea.clutter.region` for a region with more patches than one carrier header holds,
`sea.clutter.breaker_pool_capacity`, `sea.clutter.sea_time_step_s`, `sea.clutter.frequency_hz`;
without `frequency_hz`, a carrier outside the band at `waveform.carrier_hz`). A number that is not
finite and an epoch below 0 are refused first at their field; the scenario's
`sea.surface.epoch_gps_ns` takes any integer, but `surface.epoch` is an `Epoch` (GPS nanoseconds
at or above 0, as every epoch of the Simulator). The clutter needs a sea with a wind
above 0 when it is prepared: every sea-state preset has one, and an `overrides.wind_speed_mps` of
0 is refused by `setup()` at that field.

**What remains a run-time outcome.** The sea's device memory is planned when it is created: a sea
that holds more than its `max_device_bytes` (4 GiB by default) is refused at prepare with
`work_limit` at `$.execution` (the executor's path), which releases the prepared pipeline and
leaves the Simulator usable. An allocation that fails at prepare (the sea, or the clutter's
state, knot cache and block scratch) is a runtime failure (`out_of_memory`) that leaves the
Simulator broken until the next `setup()`; neither model's memory counts against
`advanced.device_memory_budget_bytes`, so on a shared GPU it can fail where the budget fits.

**The frequency domain and the delay support.** Without targets the sea clutter runs alone in
`sea_scatter`, as in the scenario (whose SAR block writer then records no carriers; the
Simulator has no writer), so the
dwell declares the user's `sar.delay_support_s`
(the point mechanism, which needs [0, 0] for an empty scene, is not bound) and `collection()`
reports it. The sea clutter certifies nothing against the support: a sea whose delays leave it,
or exceed the unambiguous delay `c / (2 frequency_step_hz)`, wraps in the phase history without
a report, as in the scenario. The sea-clutter example sizes the support over the patch region's
33 × 33 grid at the mean level, with a 40 m slant margin and a guard of 1.25
(`scripts/sar_case.py`).

**Dwells.** Neither sea model can restart for a next collection, so every dwell after the first
is a pipeline built for that dwell's identity, chosen from the configuration (the reason "the
ocean surface and sea clutter cannot restart for a next collection"), never from a re-arm that
was tried and refused. When several reasons apply, the one reported is the first of: the mode's
(a dechirped or stepped-frequency timeline: in SAR's frequency domain "a stepped-FD timeline
cannot restart for a next collection"), the receive chain's (a phase error), then the scene
content's in the order point targets, land clutter, terrain, sea, meshes. Each rebuild creates the sea
again and prepares the clutter again. Dwell k equals, byte for byte, the scenario configured for
it (its epoch, collection ID and IDs) with `sea.surface.epoch_gps_ns` at the first dwell's start
(`simulator.sea.dwells`, in pulse-Doppler with a first dwell started by `execute(start)` and in
SAR's frequency domain).

**The time origin, and what continues, repeats and restarts.** The sea evaluates its waves at
the time since its `epoch_gps_ns`, by default the collection epoch of the pipeline. A pipeline
built for a later dwell writes it at the start of the first dwell after `setup()` (S₀:
`config.epoch`, or the start of a first `execute(start)`), unless `surface.epoch` sets it; without
it every rebuilt dwell would restart the waves (dwell 1 against its scenario without the pin does
not agree). The clutter has no clock of its own to pin: it samples the sea on a grid of knots of
absolute GPS time and places its breakers per GPS second. As measured by `simulator.sea.dwells`
(pulse-Doppler, 32 pulses per dwell at 1 kHz, no noise):

- **Continues:** the sea's motion and the breakers. With Bragg, modulation and speckle switched
  off, dwell 1 equals the second half of one collection of 64 pulses from dwell 0's start, byte
  for byte.
- **Restarts:** the clutter's per-patch state, which prepare sets afresh: the AR(1) speckle
  starts from a new draw, the Bragg phase from 0 and the modulation from its steady state. With
  every component on, dwell 1 differs from that second half by more than its peak magnitude, so
  the sea clutter decorrelates at every dwell boundary. YAML cannot run two collections of one
  pipeline either; the effect is inherent to rebuilding.
- **Repeats:** the sea's realization (its spectrum draws, keyed by the surface's seed and the
  tile), the breaker draws (keyed by the clutter's seed, the patch and the GPS second) and the
  speckle draws (keyed by the clutter's seed, the patch and the transmission ID) do not depend on
  the run's random key or identity, so a second `setup()` repeats every dwell byte for byte. Within
  one `setup()` the transmission IDs advance, so no speckle draw repeats; with receiver noise no
  sample value repeats across the three dwells.

**Device memory.** The sea holds its cascade of FFT tiles and the query buffers, up to
`max_device_bytes`; the clutter its per-patch state, a knot cache of the sea's fields and the
scratch of one block (by its storage layout, an estimate not measured here: about 435 MB for
the example's 262,144 patches and blocks of 16, about 2 MB for 1,024 patches). Both are outside `advanced.device_memory_budget_bytes`. The scatter
stage's carrier buffers (three carriers per patch plus the breaker pool, per transmit row) and
synthesis count against the budget, whose default of 256 MiB is too small at the example's size
(about 725 MB of carriers per block of 16, estimated from 52 bytes per carrier; the tests use the
example's 60 GB budget). The work limits the Simulator sizes admit the
scatter stage's int32 carrier capacity per transmit row, window and channel, as the scenario's
sizing does.

**Cost.** A rebuild is dominated by preparing the two models (the sea's creation; the
clutter's sigma0 tables and sampling reservation), so it costs about the same at every size.

### The sea-clutter example

The reference is case `x-ss3-upwind-vv` of the
[sea-clutter SAR example](../../examples/maritime/sea-clutter-sar/README.md) (X band, 35°, sea
state 3, upwind, VV). `tests/simulator/sea_x_ss3_32m.yaml` is that case with a 32 m patch region
as a scenario with a `sea` section, written by `tests/scenario/sea_example_case.py`, which runs
the example's own `scripts/sar_case.py` steps. Three comparisons tie it to the example:

- `scenario.sea_example` (and `scenario.sea_example_full` at the documented size) expands the
  sea scenario and compares it with the example's own pipeline: they are equal except in the
  work limits and the matched reference's setup limits, which do not change the IQ (both run the
  sea in a scatter stage `sea_scatter` that feeds synthesis and give the block writer no
  carrier input);
- `simulator.sea.example` runs the scenario through the harness and the Simulator: byte for
  byte;
- `simulator.sea.example_script` and `simulator.sea.full_size` run the
  example's own pipeline against the Simulator
  configured from its `case.json`: byte for byte at both sizes.

## Meshes

`SimulatorConfig::meshes` (a span of `sim::Mesh`, empty by default) adds meshes scattered by
physical optics (PO) and shooting-and-bouncing rays (SBR), and `SimulatorConfig::mesh_scene` (a
`sim::MeshScene`, absent by default) one scene over several of them: the scenario's `meshes` and
`mesh_scene` sections ([scenario reference](../scenario-reference.md#meshes-and-mesh_scene)),
whose parts are the params of the models `curf.complex_scene.mesh`, `.po`, `.sbr` and
`.scene_sbr` ([complex_scene](../plugins/complex_scene.md),
[physics](../physics/complex-scene-scattering.md)). The terrain's objects (`Terrain::objects`, the
scenario's `terrain.objects`) give meshes a place on the terrain surface and shadow its clutter;
the sea's hulls (`Sea::hulls`, the scenario's `sea.hulls`) are meshes that hide the sea's patches.
The complex-scene models are linked into `libcurf_simulator` in a build with the OptiX headers
(`CURF_OPTIX_INCLUDE_DIR`, see [building and linking](#building-and-linking)), so linking
`cuRF::simulator` alone is enough; no plug-in file is loaded. A build without OptiX refuses a
mesh, a mesh scene and a hull with `not_supported` at `meshes`, `mesh_scene` and `sea.hulls`;
terrain objects run in every build.

Mesh i is the scenario's `meshes.m<i>`, model `mesh_m<i>`; terrain object k is
`terrain.objects.o<k>`, model `terrain_object_o<k>`. The typed fields mirror the models' keys;
every value rule is the model's ([complex_scene](../plugins/complex_scene.md#parameters),
[terrain](../plugins/terrain.md#curfterrainplacement)). A field the model fills in when it is
absent is optional in the typed part and written only when set, as a scenario that omits the key.

| Typed field | Scenario key | Written |
|---|---|---|
| `meshes[i]` | `meshes.m<i>:` | the model `mesh_m<i>` (its `epoch_gps_ns` the dwell's epoch, its one `kinematics` slot its pose) |
| `meshes[i].mesh.{obj, materials, material_map}` | `meshes.m<i>.mesh.<same>` | each when not empty, as an absolute path (resolved against the working directory at `setup()`) |
| `meshes[i].mesh.procedural` (`sim::ProceduralMesh`, the fields of its `shape`) | `meshes.m<i>.mesh.procedural` | when set |
| `meshes[i].mesh.material_frequency_hz`, `id` | `meshes.m<i>.mesh.<same>` | each when set (absent: the carrier with materials, as the scenario derives it; 0) |
| `meshes[i].body` (`rotation_center_m`, `attitude`) | `meshes.m<i>.body` | when set |
| `meshes[i].position_m`, `velocity_m_s`, `attitude` | `meshes.m<i>.<same>` | without `kinematics` and `placement`: the linear model `mesh_m<i>_motion` |
| `meshes[i].kinematics` = j | `meshes.m<i>.kinematics: m<j>` | the body `kinematics_m<j>` (see [motion models](#motion-models)) |
| `meshes[i].placement` = k | `meshes.m<i>.placement: o<k>` | the placement `terrain_object_o<k>` |
| `meshes[i].terrain_shadow` | `meshes.m<i>.terrain_shadow` | when true: the terrain clutter's `meshes` slot binds `mesh_m<i>` |
| `meshes[i].scattering.method` | `meshes.m<i>.scattering.method` | `po`, `sbr`: the mechanism `mesh_m<i>_po` or `_sbr`; `scene`: one of `mesh_scene`'s meshes; `none`: no `scattering` |
| `meshes[i].scattering.{shadowing, max_chunk_entries, max_bounces, max_paths_per_row, discovery.*, diffuse.*}` | `meshes.m<i>.scattering.<same>` | each when set; `max_tile_m` always (with po and sbr); the solver's `polarization` is derived from the antennas |
| `mesh_scene.surface` (`none`, `terrain`, `sea`) | `mesh_scene.surface` | when not `none`: `mesh_scene`'s `surface` slot binds the model `terrain` or `sea` |
| `mesh_scene.scattering.*`, `surface_patch.*`, `anchor_max_s` | `mesh_scene.<key>` | each when set; `max_tile_m` always |
| `terrain.objects[k]` (`position_m`, `footprint_m`, `height_m`; `heading_deg`, `mode`, `base_offset_m` when set) | `terrain.objects.o<k>.<same>` | the placement `terrain_object_o<k>` on the surface; `shadow` true binds it in the clutter's `objects` slot |
| `sea.hulls` (mesh indices) | `sea.hulls: [m<i>, ...]` | the sea clutter's `hulls` slot |

The scene's `diagnostics` is not exposed (a log record; it does not change the IQ).
`simulator.mapping.mesh_trees` compares the generated pipeline with the scenario expansion.

**Stages.** As the scenario builds them: without another mechanism (no targets, no clutter,
terrain or sea clutter) the mesh mechanisms, each mesh's in order and then `mesh_scene`, are the
scatter stage's; otherwise they run in a further scatter stage `mesh_scatter`, whose carriers
reach synthesis on the port after those of `scatter` and `sea_scatter` (`synthesize.carrier_1`
beside one of them: the shape of the complex-scene boat examples). A target-free
mesh scene binds no point mechanism, so in SAR's frequency domain the dwell declares the user's
`sar.delay_support_s`.

**Where it is allowed.** Every mode in the monostatic geometry: pulse-Doppler, FMCW, SAR in both
domains. Refused: the bistatic geometry (`not_supported` at `meshes`, or at `mesh_scene` without
meshes, before any mesh value is read, as the scenario refuses them; with land clutter, terrain or
a sea that content is named first), history pulses or history
ramps (`invalid_argument` at `timing.history_pulses` or `ramp.history_ramps`: the mechanisms
refuse look-back rows at run time), a placement without terrain (terrain is SAR only). Blocks hold
at most 512 pulses (the mechanisms' limit, and `advanced.pulses_per_block`'s range); with 0 the
Simulator plans blocks of the smaller of the pulses and 512, as the scenario does with meshes.

**Refusals of values.** `setup()` checks numbers that are not finite, kinds that are not
enumerators and every index (`kinematics`, `placement`, `sea.hulls[j]`, a hull named twice),
the placement rules (a linear pose set together with an index, `terrain_shadow` without a
placement or on an object without `shadow`, a mesh that neither scatters nor is a hull or a
terrain shadow or a wake vessel, method `scene` without `mesh_scene` and the reverse, a scene
surface without its part, a surface patch without a surface, an object with `shadow` false that
places no mesh, and a solver control set on a mesh with method `scene` or `none`, which takes none
(at `meshes[i].scattering.<control>`, as the scenario refuses a key besides `method` on a scene
mesh)), then
runs the models' own reading on the host on the params the pipeline gets: the mesh model, which
generates the procedural shape or reads the OBJ, materials and material map files with its own
loaders, and the po, sbr or scene_sbr solver settings. A refusal is named at the field the
model's message names (`meshes[0].mesh.obj` for an unreadable or malformed OBJ,
`meshes[0].mesh.material_map`, `meshes[0].body.attitude`,
`meshes[0].scattering.discovery.grid.launch_nodes`, `mesh_scene.surface_patch.spacing_m`; a key
of another method at `meshes[i].scattering`), and a refusal of the composer's schema validation
(a required `max_paths_per_row`) at the typed part plus the key. `terrain.objects[k]` values are
read by the placement model (`terrain.objects[k].footprint_m`, `height_m`, `mode`). A mesh the
tiler's limits refuse keeps the planner's `work_limit` code. A carrier update needs no new reading
of a mesh's materials: the material models take every positive frequency.

**Files.** The model reads its files whenever a pipeline is built, at `setup()` and for every
rebuilt dwell. `setup()` makes each path absolute and records the file's size, modification
time and inode; every `execute()` compares them before anything runs and refuses a file that
changed, was replaced or
disappeared (`invalid_argument` at its field, the Simulator unchanged), since a later dwell would
otherwise read other content. Keep the files as they are while the Simulator uses them. A mesh
is given as a file or a procedural shape; arrays of vertices and triangles are not accepted (no
model takes them).

**Device memory and the budget.** The meshes' tracer, tiles, diffuse points and path slots are
private allocations of their mechanisms, declared to the memory planner, so they count against
`advanced.device_memory_budget_bytes`, unlike terrain and the sea. Its default of 256 MiB is
too small for the examples: the memory planner needs about 1.03 GiB for the diffuse yard
(0.93 GiB with diffuse scattering off), 350 MiB for the boat with PO and 1.71 GiB with SBR
(`max_paths_per_row` 1,048,576); the example configs set budgets of 1.75 GiB, 1.5 GiB, 512 MiB
and 2.25 GiB. A budget
the plan does not fit is refused when the pipeline is prepared (`work_limit`); with meshes it is
named at `advanced.device_memory_budget_bytes` when the planner's report says the device pool is
short, and otherwise (the pinned or host budget, the latency bound, the block size) at
`$.execution` with the planner's message. The prepared pipeline is released and the Simulator
stays usable. The
work limits admit the scatter stage's int32 carrier capacity per transmit row, window and channel
for the stage that binds the mesh mechanisms, as the scenario's sizing does.

**Knots at `setup()`.** The SBR mechanisms (a mesh with method `sbr`, and `mesh_scene`) discover
their candidate paths from the platform's and the meshes' poses when the pipeline is prepared, so
with either `setup()` already requires the knots of the platform and of every motion model the
dwell evaluates (a sampled model a mesh rides included) to cover the first dwell
(`invalid_argument` at `platform.times` or `motions[i].trajectory.times`), as with terrain's
automatic keys; without them `setup()` takes knots that an update may replace, and `execute()`
refuses a dwell they do not cover. Every motion model that poses a mesh is evaluated by the
dwell, so its knots are checked for coverage and its pose for the Simulator's bounds before every
dwell (`motions[i].trajectory.times`, `motions[i]`).

**Pre-checks of the geometry.** The mechanisms check every block on the host and fail the dwell
when a check fails, which would leave the Simulator broken. Before a dwell, `execute()` runs the
tile-level checks for each mesh with method po or sbr posed by its linear keys or a motion model:
the sphere around its tiles (the mechanism's own: the center of the box of the tile centroids
and the largest distance from it with its 1e-12 relative slack, posed at each transmit time as
the Simulator computes the pose) must not hold a transmit phase center of the radar
(`invalid_argument` at `meshes[i]`), and in SAR's frequency domain its differential delays must
lie in the declared support (`fd_sar::validate_sphere`, the mechanism's test). Every transmit
time of the dwell is checked, in every mode: the history fills and pulses, staggered or explicit
times, or the FMCW ramp starts, the platform posed as the pipeline poses it (its knots, its
motion model, or at rest at the origin) and each transmit offset turned by its attitude; with
jitter, at the nominal times, which the drawn times can miss by up to the jitter bound. Not
pre-checked, and failing the dwell at run time: a mesh on a terrain object (its pose is set on
the device when the pipeline is prepared), a scene mesh, the SBR paths'
equivalent points against the support and their legs (they depend on the discovered paths), and
more candidate paths than `max_paths_per_row` at a later dwell's discovery.

**Dwells.** No complex-scene model can restart for a next collection, so every dwell after the
first is a pipeline built for that dwell's identity, chosen from the configuration (the reason "the
complex-scene models cannot restart for a next collection", after the mode's and the receive
chain's). Each rebuild loads the mesh files again, tiles the meshes, creates the ray tracer and
its acceleration structure, and for SBR discovers the candidate paths from that dwell's own
pulses. Dwell k equals, byte for byte, the scenario configured for it (its epoch, collection ID
and IDs) with each mesh's own linear motion referenced to the first dwell's start
(`simulator.meshes.dwells`). As measured there:

- **Continues:** a mesh's motion. The linear motion of its keys is referenced to the start of the
  first dwell after `setup()` (S₀) in every pipeline built for a later dwell; a mesh on a motion
  model takes that model's reference ([motion models](#motion-models)). Without it a moving mesh
  would restart at every dwell (dwell 1 against its scenario without that reference does not
  agree).
- **Repeats:** everything that does not depend on time: the tiling, the diffuse points and their
  draws (keyed by `diffuse.seed`, the tile and the point, not by the run's key or the dwell), and
  the paths SBR discovers for the same geometry. Without noise, three dwells of the diffuse yard
  standing still with the radar standing still are byte-identical.
- **Restarts:** SBR discovery runs per dwell over that dwell's pulses only, so with a moving
  geometry N dwells are not one N-dwell collection: their anchors and candidate paths can differ.
  Within one `setup()` the transmission IDs advance, so with receiver noise no sample value repeats.

**Cost.** Every dwell after the first is a rebuild, because the complex-scene models cannot restart for a
next collection. The rebuild costs about the first dwell plus a fresh `setup()`.

### The complex-scene examples

The references are the pipelines of the
[complex-scene examples](../../examples/synthetic-aperture-radar/complex-scene-cpp/README.md),
each through the harness against the Simulator configured for the same case:

- `simulator.meshes.example_yard` and `example_yard_off`: the diffuse yard
  (`config/diffuse-yard-fd-sbr.yaml`, `-off.yaml`: 216 pulses of 383 steps, SBR, diffuse
  scattering on and off), byte for byte;
- `simulator.meshes.reference`: `tests/simulator/mesh_yard_16.yaml`, the diffuse yard as a
  scenario at test size (16 pulses of 65 steps), byte for byte;
- `simulator.meshes.example_points`: `config/sar-td-points.yaml` and `sar-fd-points.yaml`, one
  target through `curf.complex_scene.points`, against the Simulator's point targets (a scenario
  has no mesh target list: `scene.targets` is the same physics), byte for byte;
- `simulator.meshes.example_boat`: the four boat-and-reflectors pipelines (PO and SBR in both
  domains; the reflectors in `scatter`, the boat in a second stage feeding `carrier_1`), byte for
  byte. The boat is the tug (`examples/maritime/assets/boat`).

`scenario.expansion` compares each of these pipelines with the expansion of the scenario of the
same case and lists what the format cannot express (none of it reaches the IQ): one row of the
timeline's scene reference point and delay support for every pulse, the example's explicit
defaults, the mesh motion's entity ID, the boat's image grid (not centered on the scene
reference point), the timeline's scene-reference-point Doppler values of the boat in the frequency domain (within
4.3e-16 relative), and the writer's and the matched reference's settings and the work limits.

## Wakes

`SimulatorConfig::wakes` (a `sim::Wakes`, absent by default) layers the wakes of vessels over
the [sea](#sea): the scenario's `wakes` section
([scenario reference](../scenario-reference.md#wakes)), whose keys are the params of the model
`curf.wake.vessels` ([wake](../plugins/wake.md), [wake physics](../physics/wake.md)). The wake
is the sea with each vessel's Kelvin waves, surfactant film, bubbles and stern foam added; the
sea clutter samples it in place of the plain sea (the clutter's `sea` slot binds the wake), and
so does a [mesh scene](#meshes) whose surface is the sea. Each vessel is one of the
[meshes](#meshes), its hull, which carries its motion (its own linear keys or a motion model,
such as a constant-velocity track) and need not scatter (`MeshMethod::none`). The wake model is
linked into `libcurf_simulator` in every build, so linking `cuRF::simulator` alone is
enough; a vessel, being a mesh, needs a build with the complex scene (the OptiX headers): a build
without it refuses a vessel with `not_supported` at `wakes.vessels`, and runs a wake without
vessels.

| Typed field | Scenario key | Written |
|---|---|---|
| `wakes` present | `wakes:` | the model `wake` (bound to `sea`, `timeline` and the vessels' meshes); the clutter `ocean` binds it as its sea |
| `components.{kelvin, film, bubbles, foam}` | `wakes.components` | all four when one is off |
| `max_age_s`, `fade_threshold_db`, `kelvin_k_max_rad_m`, `kelvin_history_s` | `wakes.<same>` | each when set |
| `evaluation` (`WakeEvaluation`) | `wakes.evaluation` | when set |
| `frozen_epoch` | `wakes.frozen_epoch_gps_ns` | when set |
| `kelvin_refinement.{x, z, t}` | `wakes.kelvin_refinement.<same>` | each when set; the mapping only when one is |
| `vessels[j].mesh` (an index into `SimulatorConfig::meshes`) | `wakes.vessels[j].mesh: m<i>` | always; the model's `mesh_id` is that mesh's `MeshSource::id` (0 when absent) |
| `vessels[j].<override>` | `wakes.vessels[j].<same>` | each when set |

The wake's `diagnostics` (a log record per reservation) is not exposed; it does not change the
IQ. `simulator.mapping.wake_trees` compares the generated pipeline with the scenario expansion.

**A wake without vessels** is the plain sea: its IQ is the plain sea's, byte for byte, in
pulse-Doppler and in SAR's frequency domain (`simulator.wakes.none`), and the wake model passes a
sea through unchanged when its four components are off (`wake.model.pass_through_*`). It runs in
every build.

**Where it is allowed.** With `SimulatorConfig::sea` only (`invalid_argument` at `wakes`), so
where the sea is: `Mode::pulse_doppler` and `Mode::sar` in both domains, monostatic. `Mode::fmcw`
is refused at `sea` (`invalid_argument`) and the bistatic geometry at `sea` (`not_supported`), as
the scenario refuses them. The wakes are set by `setup()` only; the update calls keep working,
every dwell being rebuilt.

**Refusals of values.** `setup()` checks numbers that are not finite and kinds that are not
enumerators (at their field), each vessel's mesh (an index into the meshes, each mesh at most
once, and a `MeshSource::id` that no other vessel's mesh has: the model tells its vessels apart by
it; at `wakes.vessels[j].mesh`), then runs the model's own reading of its params on the host
(`curf::wake::read_wake_parameters`, the factory's), first the wake's keys alone and then each
vessel's overrides alone, and names a refusal at the field the model's message names
(`wakes.max_age_s`, `wakes.fade_threshold_db` for a threshold of 0 with the film on and no
`max_age_s`, `wakes.frozen_epoch` with the per-pulse evaluation, `wakes.kelvin_refinement`,
`wakes.vessels[j].initial_width_m`, ...). A vessel that sets `film_yield_mol_m2` without
`bubble_source_m` while a film component is on is refused at
`wakes.vessels[j].film_yield_mol_m2` (the model refuses it when it is prepared). A mesh that does
not scatter is accepted when it is a vessel.

**Knots.** The wake reads its vessels' tracks when the pipeline is prepared, so with vessels
`setup()` requires the knots of the sampled motion models on each vessel's motion chain to cover
the first dwell and its last window's receive span, and with `max_age_s` that long before the
dwell too (`invalid_argument` at `motions[i].trajectory.times`): the model checks every track
over [first − `max_age_s`, last] when it is prepared, whatever its components read
(`wake_model.cpp`). Every `execute()` checks that again. The platform's knots are not read at
prepare: without targets in the configuration `setup()` takes platform knots that do not cover
the first dwell yet, and `execute()` checks them as usual (with `update_platform` in between). Without `max_age_s` the history is each
component's measured horizon, which only the model knows: a sampled track that covers the dwell
but not that horizon is refused when the pipeline is prepared (at `$.execution`, the Simulator
usable).

**What remains a refusal at prepare.** Every rule of the wake that needs the run (a track that
does not cover the run and its measured history, a `frozen_epoch` outside the window below, a hull
that does not cross the waterline) is checked by the model when the pipeline is prepared, and so
is its memory: **the Kelvin grids are admitted against 0.9 of the device memory free at that
moment**, so on a GPU that other processes share a dwell can be refused where the same dwell ran
before. Each is a refusal (`invalid_argument` at `$.execution`, the executor's path, with the
model's message in the log), not a failure: the prepared pipeline is released and the Simulator
stays usable, so the next `execute()` rebuilds and may run (a refused `setup()` leaves the
Simulator as it was). The wake's device memory (the Kelvin grids, the film's sections and grid
nodes, the per-point buffers) is allocated by the model outside
`advanced.device_memory_budget_bytes`; an allocation that fails there is a runtime failure
(`out_of_memory`) that leaves the Simulator broken. `simulator.wakes.refusals` refuses a frozen
epoch an hour away and a track shorter than the history at prepare and runs after each; the
Kelvin admission depends on the other processes' memory and is not reproduced by a test.

**Dwells.** The wake model cannot restart for a next collection, and it always rides a sea, so
every dwell after the first is a pipeline built for that dwell's identity, chosen from the
configuration with the sea's reason ("the ocean surface and sea clutter cannot restart for a next
collection"; in SAR's frequency domain the timeline's, which comes first). Each rebuild prepares
the wake again: the Kelvin source over its whole history, the film's sections and the grids.
Dwell k equals, byte for byte, the scenario configured for it (its epoch, collection ID and IDs)
with the sea's time origin and each vessel's motion model referenced to the first dwell's start
(`simulator.wakes.dwells`, in pulse-Doppler with the Kelvin waves, per pulse and frozen, and in
SAR's frequency domain); dwell 1 against its scenario without those references does not agree.

**A wake's film, bubbles and foam reach across a rebuilt dwell's ends.** The sea clutter reads the
wake outside a pipeline's run span by design: its cubic stencil spans t − dt to t + 2 dt (dt the
sea knot step, up to 50 ms) and, with breaking on, each breaker slot starts on a whole GPS second,
up to 1 s before the pulse. It declares that reach when it reserves the wake
(`EnvSampleCapacity::time_before_s` and `time_after_s`: before, the larger of two knot steps and,
with breaking on, one breaker slot; after, two knot steps), and the film, bubble and foam fields answer in the
run span widened by the largest reach any consumer declared, each vessel's wake as far as its own
track covers those times, and NaN (which the sea clutter reads as no wake) beyond
(`film_field.cpp`). With the box's film, bubbles and foam at constant speed a
rebuilt dwell 1 equals pulses 32 to 63 of one collection of 64 pulses byte for byte (the clutter's
per-patch recursions off), and every row of a dwell sees the wake (`simulator.wakes.dwells`). A
vessel that changes speed is not continued so: each pipeline takes a vessel's film width, contents
and fade age from its mean speed over that pipeline's run, so a short dwell and a long collection
give it other film histories. A
motion model that ends inside that reach (trajectory knots that stop at the dwell's end, say)
cuts it for that vessel alone, with a warning naming its mesh id: the configuration is accepted
as before, and that vessel's wake is then missing from the rows and breaker slots whose reads
fall outside what its track covers.
**With the Kelvin waves on a rebuilt dwell still differs** from the long collection (about 0.2 of
the peak in the test), a known limitation whose cause is not traced yet. The wake has no clock
key to pin: its Kelvin and film time origins are each pipeline's run center.
A frozen wake (`WakeEvaluation::frozen` without `frozen_epoch`) freezes
again at each rebuilt dwell's run center; with `frozen_epoch` it freezes there in every dwell.
With the Kelvin waves on, that epoch must lie at most 0.5 s after the dwell's last window and,
when the Kelvin history is known (`kelvin_history_s`, else `max_age_s`), no earlier than that
history before its first window, or the dwell is refused at prepare; the film, bubbles and foam
take any epoch. As measured by `simulator.wakes.dwells` (pulse-Doppler, 32 pulses per dwell at
1 kHz, no noise, the sea clutter's Bragg, modulation and speckle off so that the sea clutter
itself continues):

- **Continues:** the sea and the vessels' motion. Without vessels, and with every wake
  component off, dwell 1 equals the second half of one collection of 64 pulses from dwell 0's
  start, byte for byte.
- **Continues too:** with the box's film, bubbles and foam, dwell 1 equals that second half
  byte for byte (the film, bubbles and foam reach across the dwell's ends, above).
- **Differs:** with every component, the Kelvin waves included, dwell 1 differs from that second
  half by 0.22 of its peak (`simulator.wakes.dwells`). The sea clutter's own
  per-patch state restarts as described under [sea](#sea).
- **Repeats:** the wake draws nothing at random, and the sea's and the clutter's draws are keyed
  by their seeds, so a second `setup()` repeats every dwell byte for byte.

**Cost.** A wake adds its preparation to every pipeline, on top of the sea's ([sea](#sea)).

### The wake references and the wake-sar example

The repository's wake pipelines are those of the [wake SAR example](../../examples/maritime/wake-sar/README.md)
(`scripts/w5.py`), whose hull is the container feeder's OBJ file. The references of
the tests are smaller scenario files with a procedural hull, the closed 60 m × 10 m × 8 m box of
[the wake plug-in's page](../plugins/wake.md#how-to-enable), over the sea of
`tests/simulator/sea_x_ss3_32m.yaml`: `tests/simulator/wake_box_32m.yaml` (the Kelvin waves off,
a 120 s history cap) and `tests/simulator/wake_kelvin_32m.yaml` (every component, the short
Kelvin history of 30 s and the coarse band of π/8 rad/m that `wake.kelvin_consumers` uses).
`simulator.wakes.box` and `simulator.wakes.kelvin` run each through the harness and the
Simulator: byte for byte. The example itself is tied to the scenario format and to the
Simulator by:

- `scenario.wake_example.*`: the example's own pipeline of case `fdr7-u7-xvv30` (the feeder at
  7 m/s, written by `tests/scenario/wake_example_case.py` with the example's own `w5.py` steps)
  against the expansion of the scenario of the same case, at its documented size and with a 96 m
  patch region: equal but for the work limits and setup limits, the derived model names and the track's entity ID
  ([scenario reference](../scenario-reference.md#wakes));
- `simulator.wakes.example`: that pipeline with a 96 m patch region (2000 pulses of 1965 steps,
  9216 patches, the feeder's OBJ file read in place) against the Simulator, under the rule of
  equality with YAML. It can also be run by hand at the documented size (`CURF_WAKE_CASE` set
  to the fixture's `fdr7-u7-xvv30` directory: 1,048,576 patches, the sea over 1152 m, measured
  horizons).

## Ship motion

A motion model of kind `MotionKind::seakeeping` (`sim::Seakeeping`) is a hull riding
`SimulatorConfig::sea`: the scenario's `kinematics.<name>` with `type: seakeeping`
([scenario reference](../scenario-reference.md#kinematics)), the model
[`curf.simulation.platform.seakeeping`](../plugins/simulation.md#curfsimulationplatformseakeeping)
([ship motion physics](../physics/ship-motion-and-ship-sea.md)). It adds the hull's heave, roll
and pitch (or, with the RAO method, its six response DOFs) about its center of gravity to its
base motion (`MotionModel::base`, such as a constant-velocity track), driven by the sea's waves.
A program does not pass the motion: the model computes it from the sea. Plain targets ride it as
a body, a platform moves by it (a shipborne radar), and a mesh rides it (a hull, which may also be
a sea hull and a wake vessel). The model is part of the simulation models that
`libcurf_simulator` already links, in every build.

| Typed field | Scenario key | Written |
|---|---|---|
| `motions[i].kind == seakeeping` | `kinematics.m<i>: {type: seakeeping}` | the model `kinematics_m<i>`, bound to its base, to the sea `sea` (never the wakes over it) and to the timeline; no reference epoch |
| `motions[i].base` | `base: m<base>` | always |
| `seakeeping.method` (`SeakeepingMethod`) | `method` | when set (absent: `wave_follower`) |
| `seakeeping.hull.length_m`, `beam_m`, `draft_m`, `center_of_gravity_m`, `damping_ratio` | `hull.<same>` | always |
| `seakeeping.hull.natural_periods_s`, `gm_t_m`, `gm_l_m` | `hull.<same>` | each when set (exactly the periods, or both heights) |
| `seakeeping.hull.waterplane.shape`, `points` | `hull.waterplane.<same>` | each when set |
| `seakeeping.rao_path` | `rao_path` | when set, made absolute |
| `seakeeping.step_s` | `step_s` | when set (absent: 0.05 s) |
| `Platform::motion` naming it | `platform.kinematics: m<i>` | the platform model `platform` is the seakeeping model, with the platform's entity ID, and is the body the scene and the meshes bind for that ship: one response table per ship |
| `Sea::clutter` absent | `sea` without `clutter` | the sea alone, which the seakeeping models (or a mesh scene) read |

The model's `diagnostics` (a log record of the table) is not exposed. `simulator.mapping.seakeeping_trees`
compares the generated pipeline with the scenario expansion (targets on the ship, a shipborne
radar, the metacentric heights in place of the periods).

**Where it runs.** With `SimulatorConfig::sea` only (`invalid_argument` at `motions[i]`), so where
the sea is: `Mode::pulse_doppler` and `Mode::sar` in the time domain, monostatic. `Mode::fmcw` is
refused at `sea` (`invalid_argument`) and the bistatic geometry at `sea` (`not_supported`), as the
scenario refuses them. **SAR's frequency domain refuses a seakeeping model** (`not_supported` at
`motions[i].kind`): the host certification of a frequency-domain dwell (the targets' and the
meshes' delays against `sar.delay_support_s`) cannot evaluate the wave response, and a delay the
pipeline then refused while it ran would break the Simulator. The ship-sea SAR runs with motion
are in that domain, so they do not run through the Simulator; their pose runs (pulse-Doppler) and
their runs without motion do. There is no sea of explicit waves (`curf.ocean_surface.components`)
in the scenario or the typed part.

**A sea without clutter.** A `sim::Sea` whose `clutter` is absent (`std::nullopt`, the default) is a sea that scatters nothing itself: the
clutter's rules (a polarized antenna, the C or X band, no history pulses, blocks of 16) do not
apply, and the blocks are those of the mode. It needs a reader, a seakeeping model or a mesh
scene with `MeshSurface::sea` (`invalid_argument` at `sea.clutter`); hulls need the clutter
(`sea.hulls`), and wakes need the clutter or a mesh scene tracing the sea (`wakes`). A sea that
only a seakeeping model reads is left out of a pipeline that evaluates no seakeeping model (no
target on the ship yet, say).

**Refusals of values.** `setup()` checks the base (present, another model; no base chain comes
back to itself: `motions[i].base`), a `reference` (refused: the model has none, its table follows each
collection; `motions[i].reference`), numbers that are not finite and kinds that are not
enumerators, makes `rao_path` absolute and requires a readable regular file
(`motions[i].seakeeping.rao_path`), then runs the model's own registered factory on the host (its
schema, its hull reading and its RAO file reader) and names a refusal at the field the model's
message names (`motions[i].seakeeping.hull.damping_ratio`, `...hull.natural_periods_s` for both
or neither of the periods and the heights, `...hull.waterplane.points`, `...step_s`, `...rao_path`
for the RAO method without a file, a file with the wave follower or a file the reader refuses).
Every `execute()` refuses an RAO file whose size, modification time or inode changed since
`setup()`, before anything runs. A mesh on a seakeeping model rotates about the hull's center of
gravity, as the mesh model requires: without a `MeshBody` the scenario gives it that center, and
a `MeshBody::rotation_center_m` more than 1e-9 m from it is refused at
`meshes[j].body.rotation_center_m`.

**Knots and pulse times.** The model reads its base when the pipeline is prepared, over its
response table: the dwell's windows, the spin-up before them (`SeakeepingMethod::wave_follower`:
max(5, 1.1 / least damping ratio) times the longest natural period, 134.4 s for the ship-sea
feeder) and the receive span plus one second after them, in rows of `step_s` whose last lies up
to one step past that. A sampled model on the base chain of a seakeeping model the dwell
evaluates must cover the table (`invalid_argument` at `motions[k].trajectory.times`; the bound
takes twice the receive span and three steps after the dwell, so it is conservative by about one
receive span and one step); `setup()` checks it for the first dwell when the pipeline it prepares
evaluates the model (a shipborne radar, a hull), and every `execute()` checks it. A seakeeping
model whose base is another seakeeping model with a shorter spin-up is refused when the pipeline
is prepared (at `$.execution`, the Simulator usable): the outer table reads its base before the
inner table begins. The plain scene (any plain target) binds every model as a body and reads every
body's pose at the dwell's start, so there, with explicit pulse times, the first pulse may come
at most the table's lead (the spin-up and two steps) after the dwell's start
(`timing.pulse_times_s`; otherwise the dwell would fail while it runs). The trajectory form, the
schedule (a shipborne radar) and the meshes read a seakeeping model within its table only and
take later first pulses (`simulator.seakeeping.explicit`); the example's pose runs start their
timeline within the lead.

**Host checks.** The finite-pose check, the [bounds](#trajectories) and the meshes' reach check
take a seakeeping model's pose and bounds from its base, without the wave response (small at sea state 3: about 0.14 m of heave and 0.017 rad of roll over the pose run of the
earlier review's 81 m trawler; not re-measured for the ship-sea feeder, which is larger and
moves less); a mesh on the model without a `MeshBody` is posed about the hull's
center of gravity, as the scenario poses it. What they guard is far from that scale, except the
reach check: **if the wave response brings a mesh within reach of a radar on another body, the
check does not see it, the dwell fails while it runs and the Simulator is broken until the next
`setup()`**. A response that is not finite is refused by the model when the pipeline is prepared
(a refusal at `$.execution`, the Simulator usable).

**Dwells.** The model cannot restart for a next collection, and it always rides a sea, so every
dwell after the first is a pipeline built for that dwell's identity, with the sea's reason. Each
rebuild computes the response table again, spin-up included, so the cost of a dwell hardly
shrinks with its length. Dwell k equals, byte for byte, the scenario configured for it (its epoch,
collection ID and IDs) with the sea's time origin and the base track's reference at the first
dwell's start (`simulator.seakeeping.dwells`); without those references dwell 1 does not agree.

**Continuity across dwells.** The table of a rebuilt dwell is anchored to that dwell's start and
begins from the steady response of its first row; nothing of the model can be pinned to the first
dwell. As measured by `simulator.seakeeping.dwells` (64 pulses per dwell at 100 Hz, no noise):

- **Continues:** the sea (its time origin pinned), the base track (its reference pinned) and the
  ship motion to within the table's interpolation and the decayed start transient: dwell 1 differs
  from the second half of one collection of 128 pulses by 2.4e-6 of the peak, not byte for byte.
- **Restarts:** the response table (its rows and its steady start).
- **Repeats:** the model draws nothing at random and the sea's draws are keyed by its seed, so a
  second `setup()` repeats every dwell byte for byte.

**Cost.** The table's spin-up is rebuilt for every dwell and is accepted for this effort; the RAO
method has no spin-up and is the cheap option per dwell. A turning course costs more, because
the waves are summed for every row and waterplane node; the ship-sea runs sail straight. The model's memory (the wave list, the rows and sums on the device, the table on
the host) is allocated outside `advanced.device_memory_budget_bytes` and freed after prepare, but
for the table.

### The ship-sea example

The [ship-sea SAR example](../../examples/maritime/ship-sea-sar/README.md) builds its runs in
`scripts/ss5.py`; `tests/scenario/ship_sea_case.py` runs those steps and the fixture
`scenario.ship_sea_cases` writes:

- `simulator.seakeeping.pose`: the pose run `p-ss3-30-up` (the feeder and its four body targets,
  explicit pulse times at 10 Hz and 100 Hz, a static radar) with a 20 s record and its timeline
  10 s before the SAR epoch, against the Simulator with `Timing::pulse_times_s`: byte for byte;
- `simulator.seakeeping.pose_full`: the same at the documented 1800 s record (18,432 pulses):
  byte for byte;
- `simulator.seakeeping.example`: the SAR run `c-ss3-30-up-rest` (sea clutter with the feeder at
  rest on its track as a sea hull, no ship motion) with a 128 m patch region: the example's own
  pipeline, the same collection as a scenario (`ship-sea-scenario.yaml`) and the Simulator, byte
  for byte. It reads the feeder's OBJ file in place and is skipped (exit 77) only in a build
  without OptiX. It can be run by hand at the documented 512 m region
  (`CURF_SHIP_SEA_CASE`; 1008 pulses).

## Failures

Every call returns a `curf::Status`; its `message` is always static text.

- **Refusal.** An invalid value, knots that do not cover the dwell, an unsupported request, a
  configuration or a budget the pipeline refuses: the call returns `invalid_argument`,
  `not_supported` or `work_limit`. The typed checks refuse with those codes only. Whether a
  failure of the pipeline is a refusal depends on the stage that reports it (table below); the
  thread's CUDA error state is never consulted. A refusal changes no configuration, pending
  update, dwell counter, ID bookkeeping or output: the pending updates stay pending and the
  last dwell's outputs stay valid. The one thing a refusal can change is the prepared
  pipeline. A `setup()` refused by a check before the pipeline is built, and a rebuilt
  pipeline refused at its build or configuration, keep it. A refusal at the new pipeline's
  prepare (budgets or the memory plan it does not fit), in `setup()` or in a rebuild by
  `execute()`, has already released it: the object stays usable with its previous
  configuration, and the next `execute()` builds the pipeline again (one rebuild) with the
  same results. While the refused updates stay pending, each `execute()` is refused the same
  way (`simulator.state.prepare`).
- **Runtime failure.** A device fault, out of memory, an I/O or internal error or a failed
  dwell, once the call has begun to change the Simulator, leaves it broken: no part of the
  failed dwell is exposed, no copy of it writes into the output storage after `execute()`
  returns, and every later call except `setup()`, moving and destruction returns the same
  status and detail. A successful `setup()` recovers it; a refused one leaves it broken. This
  covers every pipeline failure the table below does not count as a refusal, applying updates
  in place, allocating the library's dwell buffer, running the dwell, copying it to the host,
  and an allocation failure outside the input checks (for example while `execute()` copies the
  pending configuration).
- **Runtime failure before anything changes.** These return their runtime code and leave the
  object as it was, usable, because nothing was changed yet: logical device 0 cannot be made
  current (any call that touches CUDA); the consumer stream cannot be created (`setup()`); the
  pinned host copy cannot be allocated (`host_output()`, `out_of_memory`;
  [output](#the-dwell-cycle)); and an allocation failure (`out_of_memory`) or an unexpected
  error (`internal`) inside the input checks: checking and copying a part (`setup()` and the
  `update_*` calls), the rules between parts (`setup()`, `execute()`), forming the dwell
  timing (`setup()`, `execute()`, `next_dwell()`) and the knot coverage check (`execute()`).

Which pipeline failures are refusals, by the stage that reports them (in `setup()` and in a
rebuild by `execute()`):

| Stage | A refusal when | Otherwise |
|---|---|---|
| Building the pipeline from the typed values (scenario rules) | the code is `invalid_argument` | runtime failure, broken |
| `Session::configure` of the pipeline | its failure origin is `configuration` or `factory` and the code is `invalid_argument`, `not_supported` or `work_limit` | runtime failure, broken |
| `RunContextOwner::from_params` (the run context) | never | runtime failure, broken |
| Prepare (consumer stream, `Session::prepare`, output endpoints) | the code is `invalid_argument`, `not_supported` or `work_limit` | runtime failure, broken |
| `Session::rearm` of an in-place update (`execute()`) | the code is `invalid_argument`, `not_supported` or `work_limit`; the dwell then falls back to one rebuild | runtime failure, broken |

- **A CUDA error the caller left pending.** `setup()` and `execute()` first clear a non-sticky
  CUDA error pending in the calling thread (`cudaGetLastError`): the pipeline's kernel-launch
  checks read that state and would report the caller's error as their own failure. A sticky
  error (a device fault) stays, and the pipeline reports it. The other calls do not clear a
  pending error, and leave it as they find it while their own CUDA calls succeed. A failing
  CUDA call records its own error as the thread's last error, replacing any pending one: when
  one of their own CUDA calls fails, `set_output_storage()` and `host_output()` clear that
  error again only if none was pending when they began (so a pending error of the caller is
  then replaced by theirs), and the other failures leave it pending
  (`simulator.state.pending_error`).

| Code | Typical causes |
|---|---|
| `invalid_argument` | A value out of range, including the [bounds on positions and velocities](#trajectories); `SampleDomain::frequency` with `Mode::pulse_doppler` or `Mode::fmcw`; a sample rate or delay, a hardware noise bandwidth, a delay sampling or intra-pulse motion in the frequency domain, and a frequency-domain geometry the pipeline would not certify (a pulse on the scene reference point, a target outside the delay support); platform roles other than none, one monostatic, or a transmitter and a receiver, and a repeated entity ID; an unknown entity ID or the one-argument `update_platform` with two platforms; a rule between parts, among them a receive array or history pulses with `Mode::sar`, the FMCW ramp schedule and transmit sequence, and the direct path with a receive element on a transmit antenna; knots that do not cover the dwell or exceed the interpolation bound; forward-scatter targets sharing an ID; a non-finite attitude slerp rate; overlapping `execute(start)`; caller storage too small, misaligned or of another kind; a call before `setup()`; an accessor before the first dwell; `collection()` outside `Mode::sar` |
| `not_supported` | In the frequency domain a staggered PRI, jitter, non-uniform explicit times, the `gaussian` pulse, the receive effects other than noise, phase error, gain and correction, and a track or oscillation platform; `ideal_fd` outside it; several transmit antennas outside `Mode::fmcw`, in `Mode::fmcw` a staggered PRI, jitter, STC or history ramps beyond one block, three or more platforms, in the bistatic geometry a mode other than pulse-Doppler, a polarized, table or tilted antenna and STC ([bistatic](#bistatic)), the `fmcw` waveform family, `device_index` other than 0, a staggered PRI or jitter with history pulses, STC, filter or ADC in a build without the receiver hardware effects |
| `work_limit` | The dwell's IDs, collection ID or byte size overflow; budgets the memory plan does not fit; an overlapping call on the same object |
| `out_of_memory`, `cuda_error`, `internal`, `io_error`, other codes | Runtime failures |

`last_error()` (`config::Error`, `path` and `message`) holds the detail of the last refusal
or failure of a call that ran, and is empty after a success:

| `path` | When |
|---|---|
| A typed field: `timing.prf_hz`, `targets.targets[2].position_m[0]`, `targets.targets[1].id`, `platform.attitude[1]`, `receiver.phase_error.phase_rad`, `sar.scene_reference_m`, `motions[1]` | Range checks, the update calls' trajectory rules and rules between parts |
| `timing.collection_id` (at `setup()`), `timing.transmission_ids` (at `execute()`; `timing.first_window` in FMCW), `timing` | The dwell's collection or transmission IDs overflow; `timing` for a dwell timing that cannot be formed (its IDs or length out of range) |
| `start`, `storage`, `storage.bytes`, `storage.data`, `storage.device`, `targets.times`, `platform.times`, `platforms[i].trajectory.times`, `times_s`, `info`, `entity_id`, `platform`, `side` | An overlapping start or a dwell that leaves the `Epoch` range, unsuitable caller storage, knots that do not cover the dwell, a `pulse_times()` or `pulse_info()` span that is too short, an unknown entity ID, the one-argument `update_platform` with two platforms, an antenna side that is no enumerator |
| A pipeline path starting with `$.`, such as `$.models.waveform.params.chips` or `$.execution` | A refusal by the pipeline that the typed checks do not foresee, including budgets |
| A typed part and the scenario key below it (`timing.pulses`, `waveform.duration`), or `scenario $...` | A scenario rule that refuses a key |
| empty | Refusals without a field (before `setup()`, no dwell yet) and runtime failures, except as below |
| The path the pipeline reported, often a `$.` pipeline path | A runtime failure at the pipeline's configure or prepare, or of its run context, that breaks the Simulator: the detail is kept as the pipeline wrote it |

For a runtime failure the message is the pipeline's status text (for example "executor
invalid argument"), or the Simulator's own text when the pipeline gave none; the pipeline's
own error is logged on stderr. A broken Simulator returns that same path and message from
every later call.

### Plausibility warnings at setup

`setup()` runs the scenario's [plausibility checks](../scenario-reference.md#plausibility-checks)
on the pipeline it builds, and only there: `execute()`, its rebuilds and the update calls never
run them, so they cost nothing per dwell. Each check logs at most one warning, named by the
typed field, and `setup()` still succeeds:

| Check | Example warning |
|---|---|
| carrier below 1 MHz | `waveform.carrier_hz: 10 Hz is below 1 MHz (a wavelength of 3e+07 m); ...` |
| receive window past the next pulse, with no history pulses | `timing.samples: the receive window runs to 2218.46 m (timing.sample_delay_s to sample_delay_s + samples / sample_rate_hz), past the next pulse at 1 / timing.prf_hz = 1e-06 s (the unambiguous range, 149.896 m); ... gate the window to the PRI with receiver.gate_s: [0, 1e-06] (such targets then vanish) or set timing.history_pulses with a window within the PRI (they then fold)` |
| a plain target's echo outside the receive window | `targets.plain[0]: its echo at the first pulse, from 5000 m, falls outside the receive window, 299.792 to 2218.46 m (...)` |
| a plain target beyond the unambiguous range, with no history pulses | `targets.plain[i]: at the first pulse it is at ... m, beyond the unambiguous range ...` |
| FMCW beat above `timing.sample_rate_hz` / 2 | `targets.plain[i]: at ... m its dechirped beat, \|ramp.slope_hz_per_s\| x delay = ... Hz, ...` |
| SAR platform that does not move | `platforms[0].trajectory: the SAR platform does not move, ...` |

With staggered or explicit pulse times the window is checked against the shortest interval
(`the shortest interval of timing.pri_pattern_s`, or `timing.pulse_times_s`), and the warnings
do not suggest history pulses, which those timings, and jitter, refuse.

A plain target on a transmit or receive phase center for the whole collection is refused with
`invalid_argument` at `targets.plain[i]` (`the target is at the radar for the whole
collection ...`): one moving with its platform (the same position and velocity, the platform on
a linear motion model) or riding the platform's own motion model at its origin. The typed checks
already refuse a target and a platform that both stand still (`the target stands still on a
transmit or receive phase center ...`).

What `setup()` cannot judge it leaves alone: trajectory targets (their knots), platforms on knots,
a platform on a linear motion model whose reference is not the first dwell's start, targets and
platforms on other motion models, and the targets an `update_targets()` brings. Positions are
taken at the first and last pulse of the first dwell, from the platform origins. Test:
`simulator.refusal.plausibility`.

## Threads and devices

- **One caller at a time per object.** A call that overlaps another call on the same
  Simulator returns `work_limit` ("another Simulator call is active") and changes nothing,
  `last_error()` included. Several Simulators may run concurrently in one process. Underneath,
  the executor runs blocks on its own threads and streams.
- **Moves.** The Simulator is movable, not copyable. A moved-to Simulator takes the
  moved-from one's state, a broken state included, and continues where it was; the moved-from
  one behaves as newly constructed (or, when allocating its new empty state fails, refuses
  every call with `out_of_memory`). Move assignment first releases the assigned-to object's
  state, waiting for its outstanding work, so assigning a working Simulator onto a broken one
  replaces the broken one. Moving an object while a call on it is active is undefined
  (`simulator.state.move`, `simulator.state.move_broken`).
- **Device.** Every call that touches CUDA (`setup`, `execute`, `host_output`,
  `set_output_storage`, move assignment, destruction) makes logical device 0 current and
  restores the caller's current device before it returns. Only logical device 0 is
  supported: choose the physical GPU with `CUDA_VISIBLE_DEVICES` before the process starts.
  `setup()` and `execute()` clear a non-sticky CUDA error pending in the calling thread
  ([failures](#failures)).

## Limits

- Point-target pulse-Doppler (monostatic, or bistatic with one receiver), SAR in fast time and
  in stepped frequency, and FMCW with one monostatic platform; `SampleDomain::frequency` is
  refused with `invalid_argument` with any mode but SAR; a bistatic setup has one receiver.
  The mode and the domain
  change only through a new `setup()`.
- Land clutter: pulse-Doppler and FMCW, monostatic, set by `setup()` only; its draws repeat in
  every dwell; the default device budget is often too small; for a moving platform the model's
  geometry rules are not checked before the dwell ([land clutter](#land-clutter)).
- Terrain: SAR only, monostatic, set by `setup()` only; every dwell after the first is rebuilt,
  which regenerates the surface; its draws repeat in every dwell; its device memory is outside
  the budget and an allocation that fails at prepare leaves the Simulator broken;
  `layers_export` and `georeference` are not exposed ([terrain](#terrain)).
- Meshes: a build with OptiX only (`not_supported` otherwise), monostatic, no history pulses or
  ramps, blocks of at most 512 pulses, set by `setup()` only; every dwell after the first is
  rebuilt; files only (no mesh arrays), which must not change while the Simulator uses them; their
  device memory counts against the budget, whose default is too small for the examples; SBR
  paths, scene meshes, meshes on terrain objects and a moving platform outside the frequency
  domain are checked by the mechanisms at run time only, where a failure leaves the Simulator
  broken ([meshes](#meshes)).
- Bistatic: point targets, scalar antennas (no polarized or table type, no pitch or roll by
  mounting or beam), no STC, pulse-Doppler only ([bistatic](#bistatic)).
- Logical device 0 only.
- Every change other than targets (within the capacities, with an unchanged forward-scatter
  list), platform knots (within `max_knots`, for a platform that already has a trajectory),
  same-count `phase_code` chips and the start rebuilds the pipeline: timing (PRF, pulse count,
  samples, ...), any other waveform change, the receiver, the beam, a capacity exceeded, a
  platform that gains or loses its trajectory and a changed forward-scatter list. An in-place
  update whose re-arm is refused falls back to one rebuild. After the first dwell, a timing
  update that differs only in `collection_id` stays in place, and that `collection_id` is
  ignored: the collection counter continues. A point-target rebuild is quick; with terrain, a
  sea or a wake a rebuild prepares those models again, which dominates the dwell
  ([terrain](#terrain), [sea](#sea), [wakes](#wakes)).
- The first dwell after `setup()` with updates pending, which includes the first targets,
  or started by `execute(start)` anywhere but `config.epoch`, is a rebuild.
- A receive chain with a phase error rebuilds the pipeline every dwell, and so do FMCW
  ([FMCW](#fmcw)) and SAR in the frequency domain
  ([SAR in the frequency domain](#sar-in-the-frequency-domain)).
- FMCW: no STC, no delay sampling other than automatic; history ramps hear only the same
  dwell's earlier ramps and need one block of at most 512 ramps; the ramp part changes through
  `setup()` only.
- The direct path needs every receive element away from every transmit antenna (monostatic:
  no direct path without a receive array, so none in SAR). The typed rule approximates the
  run-time test and is not a guarantee ([advanced](#advanced), [bistatic](#bistatic)).
- FMCW: a dwell lasts its ramps' span (plus a positive `ramp.origin_s`), so consecutive dwells
  never overlap.
- Jitter with history pulses, and a staggered PRI with history pulses, are refused
  (`not_supported`).
- SAR: no receive array and no history pulses (`invalid_argument`, as the scenario refuses
  them); image formation is the caller's, with the [collection description](#sar).
- SAR in the frequency domain: a platform on knots, a linear motion model or static (no track or
  oscillation), fixed-PRF or uniform explicit times, noise, phase error, gain and correction
  only; the matched weights are not exposed; the targets are pre-checked against the delay
  support with host positions that may differ from the pipeline's in the last bits
  ([SAR in the frequency domain](#sar-in-the-frequency-domain)).
- Target and platform knots never extrapolate; targets share one knot grid per update; every
  knot interval must satisfy the interpolation bound, and every position and velocity the
  pipeline sees the bounds of [trajectories](#trajectories) (half the largest single-precision
  value, the speed of light); the bounds over a dwell are conservative.
- Forward-scatter targets need distinct IDs.
- A refusal at the pipeline's prepare releases the prepared pipeline, so the next dwell pays
  one rebuild.
- Capacities grow (by at least a factor of two) and never shrink within one `setup()`.
- `stc`, `filter` and `adc` need an SDK built with `CURF_BUILD_RECEIVER_HW=ON`.
- The output is always complex float32 in one buffer per dwell; there is no per-block
  notification.
- Trajectory inputs are host arrays; the library copies them at each update.

Runtime limits that the Simulator inherits are in [limitations](../limitations.md#simulator).

## Tests

| Test | What it checks |
|---|---|
| `simulator.dwell.first` | The first dwell of a single-channel phase-coded radar with three sampled targets and a sampled platform equals the YAML reference byte for byte: samples, pulse times, noise power, dwell start and block identity; a changed RCS changes the bytes. |
| `simulator.dwell.blocks` | 1024 pulses in two planned blocks of 512 and in forced 16-pulse blocks, each against the reference with the same partition; the IQ does not depend on the partition: 512 against 16 pulses per block, and one 64-pulse block against four of 16, byte for byte. |
| `simulator.dwell.channels` | A four-element receive array, `[channels, pulses, samples]`. |
| `simulator.dwell.second` | Dwell 1 after new trajectories and a new phase code equals a fresh reference configured with dwell 1's epoch, collection ID and transmission IDs, and carries the targets' signal (mean sample power above 10 times the declared noise power). |
| `simulator.dwell.rearm` | Dwell 1 after a new phase code equals the reference's own `Session::rearm` and a fresh reference; dwell 2 at an explicit start likewise. |
| `simulator.dwell.slow` | A PRF and pulse-count change between dwells equals a fresh reference and carries the targets' signal. |
| `simulator.dwell.zero_targets` | Before any target update and after an update with no target the dwell is noise only and equals the reference with an empty target list. |
| `simulator.dwell.jitter` | Jittered pulse times; a staggered PRI with transmit loss and the next dwell's start; history pulses and their pulse times. |
| `simulator.dwell.equivalence` | Thirteen scripted dwells (no change, targets up, down, to zero and back, platform, chips, a start after a gap, pulse count down and up, receiver, beam): each takes the expected route (prepared, in place or rebuilt) and equals the same dwell with every dwell rebuilt; collection ID 1 + k; every dwell with targets carries their signal (mean sample power above 10 times the declared noise power). |
| `simulator.dwell.noise` | After timing changes, with and without fill pulses, no transmission ID is used by two dwells and no noise window repeats; the offsets are the running sum of max(T). |
| `simulator.dwell.identity` | Dwells 1 and 2 re-armed in place with history pulses, jitter and a staggered PRI equal the reference re-armed alike and a fresh reference for that dwell. |
| `simulator.dwell.updates` | `update_platform` in place and `update_receiver` rebuilt against references; a static platform that gains a trajectory rebuilds; unchanged forward-scatter lobes stay in place and changed ones rebuild. |
| `simulator.dwell.gather` | `first_window` 5, three channels and 1024 pulses in planned and 16-pulse blocks: each block lands at its window offset in every channel. |
| `simulator.dwell.phase_error` | A receiver phase error (polynomial, table, and polynomial with jitter) on dwells 0 and 1, each against a reference whose effect lists that dwell's offset transmission IDs (1 to 64, then 65 to 128); then custom transmission IDs, neither contiguous nor sorted (max(T) 191), in table and polynomial mode, and two history pulses in polynomial mode (max(T) 67), each dwell against a reference authored for its own IDs; the two dwells of each case differ. |
| `simulator.dwell.paths` | Seven dwells, each with its expected route and collection ID 1 + k and against a YAML reference configured for it: the first dwell with targets pending (rebuilt), `collection_id` 99 after the first dwell (in place, ignored), platform knots without and then with velocities and attitudes (in place), the platform losing its trajectory (rebuilt), chips changed with the carrier (rebuilt), and an in-place update whose re-arm a test hook refuses (rebuilt, reason "the re-arm was refused: the test probe refused the re-arm"). |
| `simulator.dwell.rebuild_route` | The scripted sequence of `simulator.dwell.equivalence` with the pipeline marked as one that cannot be re-armed (test hook): the first dwell runs as prepared, every later dwell is rebuilt for that reason, and each equals the normal route's dwell byte for byte (receiver noise included) with the same collection ID, ID offset and transmission IDs. Then the same route with an `execute()` refused for target knots that do not cover the dwell and one refused at the rebuild's prepare (windows of 2^31−1 samples: `work_limit` at `$.execution`, "the pipeline does not fit its budgets or plan") before dwell 2: every dwell and its identity are unchanged. |
| `simulator.dwell.initial` | The three trajectory targets in `SimulatorConfig::targets`: the first dwell runs as prepared and equals, byte for byte, `setup()` without them followed by `update_targets()` (rebuilt, "the first dwell after setup() cannot be re-armed") and the YAML reference; capacities too small for them grow at `setup()`; dwell 1 with new targets runs in place and equals the updates' path and its reference; an `update_targets()` before the first dwell replaces the configuration's list; no targets, an empty list given and an empty update give the same dwell. |
| `simulator.motion.initial` | Plain targets on every kind of motion model in the configuration against the updates' path and their scenario, byte for byte, the first dwell as prepared; the configuration's pipeline equals the updates' and the scenario expansion; with plain targets in the configuration a later target update rebuilds and equals the updates' path and its scenario. |
| `simulator.motion.initial_refusals` | Every refusal targets and beams in the configuration add to `setup()`, at its path and code, each followed by a `setup()` and a dwell that run: the update's value checks (`targets.plain[0].rcs_sqm`, `targets.plain[0].body`, `targets.targets[0].position_m`), non-finite beam angles (`beam.transmit.azimuth_rad`, `beam.receive.elevation_rad`), target and platform knots that do not cover the first dwell (`targets.times`, `platform.times`; platform knots taken without targets and refused by `execute()`), a target on the platform's phase center, and the motion bounds (`motions[1]`, `targets.plain[0]`). |
| `simulator.sar.initial`, `simulator.sar_fd.initial`, `simulator.fmcw.initial` | The modes' example targets in the configuration against the updates' path and the example, byte for byte (FMCW under the example rule), the first dwell as prepared; in the frequency domain the declared delay support is the real one and a configuration target outside it is refused by `setup()`; an FMCW dwell 1 after a target update is rebuilt as after the updates. |
| `simulator.bistatic.initial` | The moving-receiver example's targets in the configuration against the updates' path and the example; separate transmit and receive beams in the configuration against `update_beam(side, ...)` and the patterns mounted at those angles; a later `update_beam` replaces the configuration's beam (equal to a configuration with that beam); a tilted configuration beam refused by `setup()` (`not_supported`, `beam.receive.elevation_rad`, `beam.transmit.elevation_rad`). |
| `simulator.sea.initial` | The pulse-Doppler mast over the sea with polarized Gaussian antennas, a buoy and both beams steered down, in the configuration: the first dwell as prepared and equal, byte for byte, to the updates' path (rebuilt); prints `setup()` and first-`execute()` times of both paths. |
| `simulator.capacity.growth` | Capacities grow to the larger of the need and twice the old value; each dwell equals the reference configured with the grown capacities and carries the targets' signal. Targets beyond both capacities at the first dwell (rebuilt, reason: the first dwell after `setup()`); after a dwell, targets in a scene with no slot, five target knots over `max_knots` 2 with no platform trajectory, and ten platform knots over `max_knots` 8, each rebuilt with the reason "a scene capacity was raised" (route and reason from the test record); 300 targets, beyond the composer's default model limit, rebuilt for the raised capacity, with a mean sample power above 10 times the declared noise power. |
| `simulator.refusal.coverage` | Knots that do not cover the dwell are refused with nothing changed; knots at the instants `next_dwell()` reports are accepted and one nanosecond short at either end refused, for a PRI of no whole nanoseconds, history pulses, jitter, and a staggered PRI of no whole nanoseconds with jitter, over two dwells; jitter with history pulses is refused with `not_supported` at `timing.jitter_bound_s`, the message naming both fields. |
| `simulator.refusal.unsupported` | Two monostatic platforms and a lone transmitter return `invalid_argument` at `platforms[0].role`; the FMCW waveform family and device index 1 return `not_supported`; out-of-range values return `invalid_argument` naming the field; the direct path without a receive array and with a receive element on the transmit offset refused at `advanced.synthesis.direct_path`, and run with them apart; calls before `setup()`; a rule between parts and a rule only the pipeline knows refused by `execute()`, which leaves the Simulator usable. |
| `simulator.output.storage` | Library, caller device, caller pageable host and library storage across dwells give the same dwells; pinned and managed caller storage; one host copy per dwell; misaligned and wrong-kind storage refused; caller device or host storage too small refused before running, the last dwell unchanged; a larger dwell grows the library buffer. |
| `simulator.state.broken` | A failure while running (knots ending inside the dwell, the coverage check skipped by a test hook) breaks the Simulator: later calls return the same status and detail until `setup()`; a broken object is destroyed cleanly. |
| `simulator.state.midway` | A failure in the gather of the second block exposes no part of the dwell. |
| `simulator.state.prepare` | A device budget the pipeline does not fit is refused at `setup()` (the object stays empty) and at `execute()` after an update (the last dwell stays valid), and again by the next `execute()` while the update is pending; a later update that fits rebuilds and equals the reference. |
| `simulator.state.setup` | A `setup()` refused by a range check or at prepare leaves a working object working; a refused `setup()` leaves a broken object broken, a valid one recovers it. |
| `simulator.state.reentrancy` | Reading and mutating calls that overlap a running `execute()` return `work_limit`, at least one of each in each of two dwells, and change nothing. |
| `simulator.state.concurrent` | Two Simulators on two threads give the dwells each gives alone. |
| `simulator.state.device` | Every call leaves the caller's current CUDA device as it found it. With one visible device the switch to device 0 and back is not exercised; the test then prints `SKIPPED (device switch)` and checks only that device 0 stays current. |
| `simulator.state.move` | A moved-to Simulator continues the dwells; the moved-from one is empty and can be set up again. |
| `simulator.yaml.none` | `setup`, updates, `execute` (built and in place) and the outputs make no call into the YAML reader. |
| `simulator.state.pending_error` | With a non-sticky CUDA error left pending by the caller (a failed 4 EiB `cudaMalloc`), a budget refusal at `setup()` and at a rebuild in `execute()` stays a refusal; `set_output_storage()` leaves the error pending; the next dwell equals the reference. |
| `simulator.state.late_writes` | After a failure injected into the second of 16-pulse blocks, with caller device storage: a fill of the storage from another stream, read back after the whole device is synchronized, is intact, so nothing of the failed dwell writes after `execute()` returned. |
| `simulator.state.move_broken` | Moving a broken Simulator moves its failure (the moved-from one is empty); assigning a working one onto a broken one gives the working dwells (equal to the reference); assigning a broken one onto a working one breaks it, and `setup()` recovers it. |
| `simulator.refusal.identity` | `collection_id` 2^63−1 is refused at `setup()` with `work_limit` at `timing.collection_id`; with 2^63−2 one dwell runs and the next is refused at `execute()` with `work_limit`, the last dwell still available. |
| `simulator.refusal.mode` | `mode` and `domain` default to pulse-Doppler in the time domain; `Mode::fmcw` without a ramp is refused with `invalid_argument` at `ramp.duration_s`, `SampleDomain::frequency` with `Mode::sar` without a frequency step with `invalid_argument` at `sar.frequency_step_hz`, `SampleDomain::frequency` with pulse-Doppler with `invalid_argument` at `domain`, values that are no enumerator with `invalid_argument`, and `WaveformFamily::fmcw` (in `setup()` and `update_waveform()`) with `not_supported` and a message that points to `mode`; a dwell after the refusals runs. SAR in the frequency domain has the time domain's pulse timing; the internal dwell rules refuse a mode that is no enumerator, and the re-arm rule reports a phase error, FMCW and SAR in the frequency domain. |
| `simulator.refusal.updates` | `update_targets` refuses velocities beyond the interpolation bound (`targets.targets[0].position_m[1]`) and two forward-scatter targets with one ID (`targets.targets[1].id`); `update_platform` refuses a quarter turn in 1e-320 s (`platform.attitude[1]`) and positions beyond the bound (`platform.position_m[1]`); plain targets sharing an ID are accepted and run. |
| `simulator.refusal.plausibility` | `setup()` warns of a 10 Hz carrier (`waveform.carrier_hz`), a window past the 1 us PRI (`timing.samples`, with the gate and history-pulse hints) and past the shortest staggered interval (no history-pulse hint), and a plain target beyond the window (`targets.plain[0]`); the reference configuration (knot platform, no targets), a window gated to the PRI and a target inside the window do not warn; a plain target moving with its platform is refused at `targets.plain[0]`; an `update_timing` that execute() applies does not warn. |
| `simulator.mapping.trees` | For every antenna type and family, polarization, receive array, nominal Jones vector, propagation, synthesis option, waveform family, receiver effect (alone and as one chain), history pulses with listed IDs, forward scatter and radar ID, the generated pipeline equals the expansion of a hand-written scenario (the direct-path case with a receive array whose transmit offset is apart), parameters normalized against their schemas. A SAR configuration equals the expansion of the same scenario with `mode: sar` and its required image section, and the pulse-Doppler pipeline of the same values. Without the receiver hardware effects their cases are skipped with a `SKIPPED` line naming them, and the test still requires its minimum count of compared configurations. |
| `simulator.mapping.bistatic_trees` | Bistatic configurations equal the expansion of the same scenario with `platforms`, `radar.transmitter` and `radar.receivers`: static platforms in order and swapped with entities 3 and 5; per-side beams on analytic patterns (the transmit pattern steered by the transmit beam, the receive pattern as mounted), with the two sides' beams swapped seen as a difference; a receive array with the direct path, history pulses, forward scatter and the receiver on knots; both platforms on knots (the expansion's linear models replaced by sampled ones on the same knots). Each has the models `platform` and `receiver_platform` and a bistatic timeline. |
| `simulator.mapping.fmcw_trees` | FMCW configurations (up and down sawtooth, triangle with and without `sweep_interval_s`, `origin_s` +10 and −10 µs, one history ramp, TDM-MIMO, a phase error with a first window and collection ID) equal the expansion of the same scenario with `mode: fmcw`; a later dwell (epoch, collection ID 9, ID offset 200) equals the scenario with that epoch, collection ID and `first_window` F + O, its blocks starting at F + O; another offset is seen as a difference. |
| `simulator.mapping.sar_fd_trees` | SAR in the frequency domain (static and typed linear platforms, a delay support, a phase error with listed IDs, `ideal_fd`) equals the expansion of the same scenario with `domain: fd`; a later dwell equals the scenario with that epoch, collection ID and IDs T + O as its list (the phase error's IDs moved once), and another offset is seen; a platform on knots is the sampled model with the Simulator's SRP Doppler. |
| `simulator.mapping.receive_chain` | STC, noise, filter, gain and ADC (receiver hardware build) or noise, gain, IQ and DC (with a `SKIPPED` line for the hardware chain): the dwell equals the reference with that chain. |
| `simulator.mapping.analytic` | Analytic Gaussian antennas, then steered in azimuth and elevation by `update_beam`: both dwells equal the reference with that mounting. |
| `simulator.mapping.beam` | Steering polarized and table patterns with a non-identity mounting gives the expansion with the steered mounting; a narrow Gaussian beam steered at a static target gives the largest echo, and steering off by δ lowers it by the two-way Gaussian exp(−8 ln 2 (δ / beamwidth)²) within 1%. |
| `simulator.mapping.antenna_table` | A 40 by 30 table antenna: the dwell equals, byte for byte, the typed pipeline with the node counts replaced by the same grid inline and run through `Session::configure_yaml`, and a Session given the grids with `load_antenna_table`. Refusals of `load_antenna_table` (before configure, an unknown model, a model that is no table antenna, differing node counts, an axis that does not increase or leaves its range, a field component above 1e6 or not a number, after prepare) and of prepare without a grid; a refused load changes nothing. A 600 by 400 table and a 2 by 2 table of the same bilinear field agree in mean power within 1e-5; 4097 nodes on an axis are refused and 4096 accepted. |
| `simulator.mapping.scenario` | `tests/simulator/scenario_pd.yaml` expanded by `scenario::expand` and run through `Session::configure_yaml`: the typed dwell (targets on knots, the scenario's on sampled bodies) equals it byte for byte on x86-64, and elsewhere within 1e-6 of the peak IQ magnitude. |
| `simulator.mapping.scenario_tolerance` | `simulator.mapping.scenario` under the comparison it uses off x86-64 (shape, start, pulse times and noise power exact, IQ within 1e-6 of the peak magnitude), from a build of the test with `CURF_TEST_TOLERANCE_COMPARISON`, so it runs on any architecture; one IQ value moved by 2e-6 of the peak and a noise power one ulp away must be reported as mismatches, one IQ value moved by 0.5e-6 of the peak accepted. The test prints the comparison it used and fails unless it is the tolerance. |
| `simulator.example.pd_ideal` | The example-comparison harness (`tests/simulator/example.hpp`) on [`examples/pulse-doppler-radar/receiver-hardware/ideal.yaml`](../../examples/pulse-doppler-radar/receiver-hardware/README.md): the scenario expanded, reduced to its simulation stages (processing and writers dropped) and run through a Session, against the Simulator configured for the same radar with the two constant-velocity targets on two knots each. Shape, start, pulse times and noise power are exact and the IQ agrees within 1e-6 of the peak magnitude (not byte for byte: the knots' Hermite interpolation and the constant-velocity law round differently); the test prints the criterion that held and the largest difference. Negative controls: one IQ value moved by 2e-6 of the peak, a noise power one ulp away, a dwell start 1 ns later, one pulse time one ulp away and another shape of the same size are reported, one IQ value moved by 0.5e-6 of the peak accepted under the tolerance. |
| `simulator.example.pipeline_file` | The harness's pipeline-file route on `tests/simulator/reference_pd.yaml` against the Simulator configured as that reference: byte for byte. |
| `simulator.sar.example` | The harness on [`examples/synthetic-aperture-radar/spotlight-sar/config/sar-td-scenario.yaml`](../../examples/synthetic-aperture-radar/spotlight-sar/README.md) (its imaging stage, writer and matched reference left out) against the Simulator in `Mode::sar`, the platform on one knot per pulse time: byte for byte (the test requires it); then the same with the platform at 5000 m/s and the target at (7, 1003, 0) m: byte for byte (required). |
| `simulator.sar.image` | The 5000 m/s case imaged with the processing library's C API from the output and `collection()` alone ([recipe](#imaging-the-data-with-the-processing-library)): the peak of a 61 by 61 image of 0.05 m pixels is within one pixel of the target's (measured: on it); motion compensation with the wrong sign and the positions of a static platform each leave the target pixel below half the correct peak. Only an LFM pulse is imaged. |
| `simulator.sar.refusals` | A receive array, history pulses and the direct path with `Mode::sar` refused with `invalid_argument` at `setup()`, and history pulses through a pending `update_timing()` at `execute()` with the last dwell and its description kept; a time-domain sample rate in the frequency domain refused at `timing.sample_rate_hz`; `collection()` before `setup()`, before a dwell and in pulse-Doppler refused, the description unchanged; the description against `dwell_start()`, `pulse_times()` and the platform knots, bit for bit, its frequency-domain fields zero (`domain` time), and refreshed by the next dwell; a staggered PRI with jitter and receiver effects accepted, the phase centers on the straight line within 1e-9 m. |
| `simulator.sar.dwells` | With receiver noise: the first dwell against the example's pipeline, then a second dwell with the target and the platform knots updated, re-armed in place, against the example's pipeline configured for it (its epoch, the next collection ID, the IDs moved by the first dwell's largest): byte for byte (required), and no complex sample value of the second dwell occurs anywhere in the first. |
| `simulator.sar_fd.example` | The harness on [`sar-fd-scenario.yaml`](../../examples/synthetic-aperture-radar/spotlight-sar/README.md) (its imaging stage and writer left out, and its matched reference with them) against the Simulator with a typed linear platform and with the platform as one knot per pulse time; its 5000 m/s variant with the target at (7, 1003, 0) m and 5 MHz steps the same two ways; and the hand-written `sar-fd.yaml` (its run identity set to the Simulator's): every comparison byte for byte (required). |
| `simulator.sar_fd.image` | The 5000 m/s case imaged from the output and `collection()` alone ([recipe](#sar-in-the-frequency-domain)): the conjugate LFM spectrum computed on the host, range compression and backprojection with the description's axis, phase centers and scene reference point; the peak on pixel (25, 25) of a 61 by 61 grid of 0.05 m (required within one pixel); a reference point displaced by 20 m and the positions of a static platform leave that pixel at 0.116 and 0.125 of the peak (required below 0.5). |
| `simulator.sar_fd.dwells` | Three dwells with receiver noise and the knots given per dwell: dwells 1 and 2 rebuilt with the stepped-FD reason; each byte for byte the scenario configured for it (epoch, collection ID, IDs T + k max(T), the platform's position); `pulse_info()` IDs those IDs, no ID and no sample value repeated; the same three dwells with a typed linear platform against the same scenarios, byte for byte (required). Prints the wall time of `setup()` and of each dwell. |
| `simulator.sar_fd.curved` | A curved platform path on knots runs; each SRP Doppler the Simulator writes lies in the certified interval of `fd_sar_support.hpp`; the dwell equals the expanded scenario with the same sampled platform and those Doppler values, byte for byte (required). |
| `simulator.sar_fd.hermite` | The same curved pass on knots every 1 ms from −1 to 4 ms, so five of the eight pulses fall between knots (the cubic Hermite branch of the platform model and of the Simulator's poses): each SRP Doppler inside the certified interval of `fd_sar::doppler` at the Simulator's pose of its pulse; the dwell equals the expanded scenario with the same sampled platform and Doppler values, byte for byte (required). |
| `simulator.sar_fd.ideal` | `WaveformFamily::ideal_fd` without and with receiver noise against the scenario with `waveform: {family: ideal_fd, pulse_energy: 2.0e-6}`, byte for byte. |
| `simulator.sar_fd.support` | A dwell without targets runs and reports the support [0, 0]; a target outside the support and a pulse on the scene reference point refused by `execute()` (`targets.targets[0]`, `sar.scene_reference_m`) with the Simulator usable; the description's frequency fields; a reference point at the origin with the platform on knots elsewhere sets up and runs; knots that begin after the first pulse with the first on that reference point set up, the dwell is refused at `platform.times`, and covering knots then run. |
| `simulator.sar_fd.explicit` | The generated pulse times given explicitly give the generated dwell and the same next dwell, byte for byte. |
| `simulator.sar_fd.refusals` | 32 refusals at `setup()` (the timing, `sar`, waveform, receiver, synthesis, antenna, platform and domain refusals of [SAR in the frequency domain](#sar-in-the-frequency-domain), each with its code and path) and the update refusals (a sample rate at `update_timing`, a `gaussian` pulse at `update_waveform`, a carrier below half the span at `execute()` with the last dwell kept); the Simulator keeps running. |
| `simulator.fmcw.example` | The harness on [`examples/fmcw-radar/plugin-point-target/fmcw-scenario.yaml`](../../examples/fmcw-radar/plugin-point-target/README.md) (processing, beamforming, CFAR and writers left out) against the Simulator with the targets on two knots and the platform on one knot per ramp start: within 1e-6 of the peak (measured 4.6e-13 against a peak of 1.0e-5; the targets' Hermite knots and the constant-velocity law round differently), with shape, start, ramp times, noise power and `pulse_info()` (IDs 1 to 8 from `first_window` 0) exact; [`examples/fmcw-radar/tdm-mimo/tdm-mimo-scenario.yaml`](../../examples/fmcw-radar/tdm-mimo/README.md) the same way (measured byte for byte), ramp `p` from antenna `p mod 2`. The test requires the tolerance and prints which criterion held. |
| `simulator.fmcw.sweeps` | The plugin-point-target example with a down sawtooth, a triangle with and without `sweep_interval_s`, `origin_s` +25 µs and −10 µs (sawtooth and triangle), one history ramp (sawtooth and triangle) and a sample delay of −2 µs, each against the scenario with the same keys under the same rule (measured: six byte for byte, three within 4.6e-13 of a 1e-5 peak); `pulse_times()` bit for bit the independently computed ramp starts and `pulse_info()` the sweep law of each ramp. |
| `simulator.fmcw.dwells` | Four dwells each of a sawtooth, a triangle, a TDM-MIMO radar, a sawtooth whose `first_window` changes (100, 93, 1, 5) by `update_timing`, a sawtooth with `origin_s` −200 µs and a triangle with −150 µs; three dwells each of 600 ramps (blocks of 512 and 88), 8 ramps in blocks of 3, a phase-error table and TDM-MIMO with `tx_sequence` [1, 0, 2] over three antennas; with receiver noise and Swerling 0 to 4 targets on sampled trajectories: each dwell after the first rebuilt for the dechirped timeline; each byte for byte (required) the scenario configured with its epoch, collection ID and `first_window` F + O, the identity computed independently and against the dwell's record; each dwell's first ramp after the previous dwell's last; no transmission ID listed by the blocks of one dwell in another, and no complex sample value of one dwell anywhere in another; `pulse_info()` IDs, laws and antennas. |
| `simulator.fmcw.swerling` | One static target without noise over two dwells: Swerling 0 gives equal bytes, Swerling 1 and 3 one RCS per dwell (the peak ratio is one value for all ramps, not 1), Swerling 2 and 4 one per ramp (the ratio varies). |
| `simulator.fmcw.timing` | `next_dwell()` for sawtooth and triangle ramps with `origin_s` 0, +25 and −10 µs against independently computed ramp starts (first and last query including the dwell's start, the duration of the same ramps with origin max(`origin_s`, 0), the next start); `pulse_times()` bit for bit; knots exactly at the queried instants accepted, one nanosecond short at either end refused at `targets.times` or `platform.times`. `next_dwell()` with a pending timing of 7 ramps all before the dwell (`origin_s` −375 µs) reports 350 µs, and the dwell runs; with `origin_s` +25 µs, platform knots from the first ramp's start are refused by the coverage check and run with the check left to the pipeline (test hook). |
| `simulator.fmcw.updates` | `update_targets`, `update_platform`, `update_timing`, `update_waveform` (carrier, power, transmit loss), `update_receiver` and `update_beam`, one per dwell: each rebuilt and byte for byte a fresh Simulator set up with that dwell's configuration and identity; a ramp interval shorter than the ramp, STC, an odd triangle ramp count, history ramps beyond one block and a ramp count that is no whole number of sequence repetitions refused at `execute()`, twice, with the last dwell and the next dwell's start unchanged; `WaveformFamily::fmcw` refused by `update_waveform()`. |
| `simulator.fmcw.refusals` | The refusals of [FMCW](#fmcw), each with its code and path (44 with the receiver hardware effects), the message of `WaveformFamily::fmcw` naming `SimulatorConfig::mode`; the direct path with the elements apart runs; a pulsed waveform's family fields are ignored; with a first window leaving one ID to spare one dwell runs and the next is refused with `work_limit` at `timing.first_window`, the Simulator still usable; the first dwell with nothing pending runs the prepared pipeline and the second is rebuilt. |
| `simulator.fmcw.pulse_doppler` | `pulse_info()` in pulse-Doppler: base IDs 65 to 128 on the second dwell, law and antenna 0; one row of `tx_offsets_body_m` equals `tx_offset_body_m` byte for byte; two rows are refused with `not_supported`. |
| `simulator.fmcw.cost` | Prints `setup()` and per-dwell wall times of FMCW (rebuilt) and pulse-Doppler (in place) dwells ([FMCW](#fmcw)); checks only that they run. |
| `simulator.clutter.example_surveillance` | The harness on [`examples/pulse-doppler-radar/ground-clutter/surveillance-pd.yaml`](../../examples/pulse-doppler-radar/ground-clutter/README.md) (27,892 patches, no targets, wind 10 m/s; processing and writers left out) against the Simulator with the platform on one knot per pulse time: byte for byte, although the Simulator's scatter stage binds `[points, clutter]` and the example's `[clutter]`. |
| `simulator.clutter.example_airborne` | The harness on `airborne-pd.yaml` (40,282 patches, a platform at 150 m/s on one knot per transmit time with the two fill pulses, an eight-element array, history pulses, a sinc pattern, a preset with Weibull statistics): byte for byte. |
| `simulator.clutter.example_fmcw` | The harness on [`examples/fmcw-radar/ground-clutter/fmcw-ground-clutter.yaml`](../../examples/fmcw-radar/ground-clutter/README.md) (7,540 patches at 77 GHz with a sigma0 table, four targets): the platform and the targets on one knot per ramp start, byte for byte. |
| `simulator.clutter.dwells_pd` | Six dwells of an X-band radar with wind (6,062 patches), noise and two targets on a moving platform: started by `execute(start)` 5 ms after `config.epoch` (rebuilt), in place, new targets (in place), new platform knots (in place), a beam change (rebuilt), in place; each equals, byte for byte, the scenario configured for it (epoch, collection ID, `transmission_id_offset`, its targets and platform knots) with `motion_reference_epoch_gps_ns` at the first dwell's start, and the same calls with every dwell rebuilt give the same bytes; the second dwell's scenario without the motion reference does not agree. |
| `simulator.clutter.dwells_fmcw` | Three dwells of an X-band FMCW radar with wind, each rebuilt: each equals, byte for byte, the scenario configured for it (epoch, collection ID, first window) with the motion reference at the first dwell's start; the second and third against their scenario without it do not agree. |
| `simulator.clutter.draws` | Clutter alone (wind off, no noise, the platform standing still): three dwells give the same bytes; with noise no complex sample value repeats across dwells; with a Swerling 1 target beyond the clutter, the samples before its echo are the same in every dwell and the target's differ. |
| `simulator.clutter.refusals` | Clutter with `Mode::sar` (`invalid_argument`) and bistatic (`not_supported`) at `clutter`; 25 values the land clutter model refuses, each with `invalid_argument` at its field; a preset and wind at 77 GHz (`not_supported`), an automatic spacing with a rectangular waveform, and a patch total above `max_patches` (at `setup()`, and through `update_waveform` at `execute()`, twice, the update pending, then reverted and run) refused at configure at the typed part; the static-platform pre-check (a transmitter over its region, one turning in place over it without offsets and with a transmit offset, checked at its transmit phase centers at every pulse: a mast 8 m up with a 1 m lever arm runs and 7.4 m up is refused; the verdict after `update_platform` over the region and away again; a still linear model and a stationary track, two TDM-MIMO transmit antennas over it in FMCW, a grazing span outside a sigma0 table); a moving transmitter over its region fails its dwell at run time; the airborne example with a 64 MiB budget refused at prepare (`work_limit` at `$.execution`, the executor's own path: its message is the same for every work limit, so the Simulator does not name the budget). After each refusal the Simulator sets up and runs. |
| `simulator.clutter.sequences` | An FMCW first dwell started 2 ms after `config.epoch` and the next one equal their scenario with the clock at that start (the clock at `config.epoch` does not agree: negative control); after two dwells a new `setup()` restarts the clock at its own first dwell (two dwells against their scenario; the earlier setup's clock does not agree); a rebuild refused at configure (an automatic spacing without bandwidth) and then retried with another waveform equals its scenario with the clock kept; an FMCW dwell with a history ramp and clutter equals its scenario. All byte for byte. |
| `simulator.clutter.cost` | Prints `setup()` and per-dwell wall times with and without clutter, in place and rebuilt ([land clutter](#land-clutter)); checks only that they run. |
| `simulator.mapping.clutter_trees` | Land clutter in pulse-Doppler and FMCW (each shape, terrain kind and family, wind on and off, automatic and explicit spacing, several regions, a receive array with history pulses, a history ramp, a history ramp with a receive array and the direct path) equals the expansion of the same scenario with its `clutter` section, the clutter model and the scatter mechanisms included, and each of the Simulator's work limits is at least the expansion's; another seed is seen; without targets the clutter model equals the expansion's while the mechanisms are `[points, clutter]` against `[clutter]`; a later dwell's clutter is pinned to the motion origin only when that differs from the dwell's epoch; with a target and without, `[points, terrain_clutter]` and `[terrain_clutter]`, the declared delay support the configuration's in both. |
| `simulator.mapping.terrain_trees` | Terrain in the SAR mode (the test-size rural scene with every optional field absent; two objects shading the clutter without meshes, in every build; every optional field set, in the frequency domain with footprint culling and in the time domain) equals the expansion of the same scenario with its `terrain` section, the surface and clutter models and the scatter mechanisms `[terrain_clutter]` included; the memory plan's blocks are capped at `max_block_rows`; each of the Simulator's work limits is at least the expansion's; another clutter seed is seen; a later dwell's clutter is pinned to the motion origin only when that differs from the dwell's epoch. |
| `simulator.terrain.example` | The harness on `tests/simulator/terrain_rural_64m.yaml` (the rural-scene example at test size, derived with its `sar_case.py`: a 64 m region on a 128 m flat-farmland surface, six canopy layers, X VV 45°, 80 pulses of 153 steps, terrain only) against the Simulator with a typed linear platform: byte for byte; both bind `[terrain_clutter]`; `collection()` reports the declared delay support. Prints the wall time of `setup()` and the dwell. |
| `simulator.terrain.variants` | Against the reference scenario changed the same way, byte for byte: C band with H polarization on the hilly forest; blocks of 2 and 8 pulses and the planner's choice (the reference's bytes); footprint culling of 20 m; two terrain objects shading the clutter without meshes (every build; they change the dwell); each component off, and all five on written in the scenario (the reference's bytes); a point target at the scene reference point (`[points, terrain_clutter]`); `layers_import` of the layers the reference pipeline exported (against the export run and the reference). |
| `simulator.terrain.time_domain` | The same scene in the time domain (an LFM pulse of 1 µs and 150 MHz sampled at 200 MHz, 320 samples) against its scenario, byte for byte. |
| `simulator.terrain.dwells` | Three dwells in each domain with noise and vegetation motion, the platform standing still on knots given per dwell: every dwell rebuilt with the reason asserted; each equals, byte for byte, the scenario configured for it with `motion_reference_epoch_gps_ns` at the first dwell's start; the second against its scenario without it does not agree; no noisy sample value repeats; with motion and noise off the three dwells are equal. Prints the wall time of `setup()` and of each dwell. |
| `simulator.terrain.refusals` | Terrain with pulse-Doppler and FMCW (`invalid_argument`) and bistatic (`not_supported`) at `terrain`; 28 values the models refuse, each at its field; at configure a region off the layer grid or outside the surface, a patch spacing that does not divide the layer spacing and an automatic spacing with `ideal_fd`, at the field the model names; the band, scalar antennas, a block size above `max_block_rows`, footprint culling in the time domain; a layer directory without its manifest and with a listed file removed (at `execute()` and at `setup()`); a layer file and the manifest rewritten between dwells (refused at `execute()` until restored, content and time; a new `setup()` takes a changed file); `max_trunks` 0 refused at prepare at `$.execution`; a rolled analytic antenna accepted; platform knots that do not cover the first dwell, at `setup()` with the automatic patch spacing and visibility interval and at `execute()` with both given (`platform.times`). After each refusal the Simulator sets up and runs. |
| `simulator.terrain.sequence` | A first dwell started by `execute(start)` half a second after `config.epoch` equals the scenario at that epoch, byte for byte; a target added (`[points, terrain_clutter]`) and removed again (`[terrain_clutter]`), `collection()` reporting the configuration's delay support in each state. |
| `simulator.mapping.sea_trees` | The sea in SAR (the 32 m case of `sea_x_ss3_32m.yaml`; every optional field absent; every optional field set, in the frequency and the time domain) and in pulse-Doppler (the default block) equals the expansion of the same scenario with its `sea` section: the models `sea` and `ocean` and the mechanisms `[ocean]` in `sea_scatter` (and `[points]` in `scatter` with a target); the blocks are the clutter's 16 rows; each work limit at least the expansion's; another clutter seed is seen; a later dwell's sea takes the motion origin as its `epoch_gps_ns` only when that differs from the dwell's epoch, an authored epoch always; a refusal of the composer's schema validation at the sea clutter's and the terrain clutter's params is named at the typed part followed by the rest of the path. |
| `simulator.sea.example` | The harness on `tests/simulator/sea_x_ss3_32m.yaml` (the sea-clutter example's case `x-ss3-upwind-vv` with a 32 m region, written by `tests/scenario/sea_example_case.py`: 1,024 patches, 64 pulses of 281 steps, the sea over 160 m at 0.5 m) against the Simulator with `SimulatorConfig::sea` and a typed linear platform; `sea_scatter` binds `[ocean]` (the scenario has no stage `scatter`): byte for byte; the description reports the declared delay support. |
| `simulator.sea.example_script`, `simulator.sea.full_size` | The example's own pipeline of that case (32 m) and of the case at its documented size (512 m, 262,144 patches, 1008 pulses of 1087 steps), written by the fixture `scenario.sea_example_cases` with the example's `sar_case.py` steps and run under the Simulator's run identity, against the Simulator configured from its `case.json`: byte for byte at both sizes; `full_size` also runs a rebuilt second dwell and prints the wall times. |
| `simulator.sea.variants` | Against the reference scenario changed the same way, byte for byte: blocks of 4 and the default 16 (the reference's bytes); all five components on written (the reference's bytes); specular and speckle off; a point target 5 m from the scene reference point (`[points]` in `scatter`, `[ocean]` in `sea_scatter`). The other sea parameters (overrides, cascade, current, clutter frequency, breaker pool, sampling, epoch) are `simulator.mapping.sea_trees`'s: the typed pipeline equals the scenario expansion. |
| `simulator.sea.time_domain` | The same scene in SAR's time domain (an LFM pulse of 1 µs and 150 MHz sampled at 200 MHz from 32 µs, 240 samples) against its scenario, byte for byte. |
| `simulator.sea.pd` | Pulse-Doppler from a 60 m mast over a 20 m region at 80 to 100 m (the 64 m sea at 0.25 m without second order, H polarization): without targets, with a plain point target, 40 pulses in the default blocks (16, 16, 8) and in blocks of 5, and with a receive array of three elements (three channels), each against its scenario, byte for byte; a staggered PRI and explicit pulse times against the scenario with its timeline edited as the Simulator edits it (the scenario cannot author either), byte for byte. |
| `simulator.sea.dwells` | Three pulse-Doppler dwells with noise, the first started by `execute(start)` 0.25 s after `config.epoch`, and three frequency-domain dwells with noise: dwells 1 and 2 rebuilt with the reason asserted (the sea's; the stepped-FD timeline's); each equals, byte for byte, the scenario configured for it with `sea.surface.epoch_gps_ns` at the first dwell's start; dwell 1 against its scenario without it differs; no noisy sample value repeats. Without Bragg, modulation and speckle, dwell 1 equals the second half of one 64-pulse collection byte for byte (the sea and the breakers continue); with every component it differs by more than the peak (the per-patch state restarts). Prints the wall times. |
| `simulator.sea.updates` | A carrier change to 9.7 GHz by `update_waveform` after the first dwell (no `clutter.frequency_hz`, so the clutter follows the carrier): the rebuilt dwell equals, byte for byte, the scenario configured for it at the new carrier. |
| `simulator.sea.refusals` | The sea with FMCW, with land clutter and with terrain (`invalid_argument`) and bistatic (`not_supported`) at `sea`; 24 values the models refuse, each with `invalid_argument` at the field the message names; history pulses, a carrier at 3 and 12.5 GHz and 7% from the clutter's frequency, scalar antennas at setup; a carrier update to 77 GHz and a timing update with history pulses refused at `execute()` and kept pending until replaced; a sea above its `max_device_bytes` refused at prepare (`work_limit`, `$.execution`), after which the Simulator sets up and runs. A refusal at `setup()` leaves the Simulator as it was (`simulator.state.setup`). |
| `simulator.needed_libraries` | The shipped library's needed libraries (`readelf -d`): no `libcuda` (although the linked OptiX tracer links the driver library), no `libnvoptix` and no other cuRF shared library (a plug-in or a content library); the SDK libraries the Simulator needs (`libcurf_simulation`, `_runtime`, `_radio`, `_contracts`, `_taper`, `_core`, `_config`), the CUDA runtime and cuFFT present. The toolchain's libraries are not checked. |
| `simulator.mapping.mesh_trees` | In a build with the complex scene: the diffuse yard of `mesh_yard_16.yaml` (an OBJ with materials, SBR with diffuse scattering, alone in `scatter`), point targets with a PO plate and an SBR trihedral (`[points]` and `mesh_scatter` feeding `synthesize.carrier_1`), one `mesh_scene` of two meshes (one on a track model with a body transform), two terrain objects with a mesh on each (one shading the clutter) and a sea hull that does not scatter equal the expansion of the same scenario; each work limit at least the expansion's; a later dwell's mesh motion referenced to the motion origin only when that differs from the dwell's epoch; the typed parts of the meshes' scenario keys and model params. |
| `simulator.meshes.reference` | The harness on `tests/simulator/mesh_yard_16.yaml` (the diffuse yard at test size: 16 pulses of 65 steps) against the Simulator: byte for byte. Prints the wall times. |
| `simulator.meshes.example_yard`, `example_yard_off` | The diffuse-yard example's own pipelines (216 pulses of 383 steps, SBR with diffuse scattering on and off) under the Simulator's run identity against the Simulator: byte for byte; a second dwell is rebuilt. Prints the wall times. |
| `simulator.meshes.example_points` | `config/sar-td-points.yaml` and `sar-fd-points.yaml` (a target through `curf.complex_scene.points`) against the Simulator's point target: byte for byte. |
| `simulator.meshes.example_boat` | The four boat-and-reflectors pipelines (PO and SBR, both domains; `[points]` and the boat in a second stage) against the Simulator: byte for byte. The boat is the tug (`examples/maritime/assets/boat`). |
| `simulator.meshes.variants` | Procedural meshes in SAR against their scenarios, byte for byte: a PO plate; an SBR trihedral; both in the frequency domain; a body transform; a moving plate; a plate on a track model; point targets and two meshes (`mesh_scatter`); one `mesh_scene` of two meshes; a sphere (VV) and a box (no shadowing, small chunks) in the frequency domain; a dihedral with every discovery control; and pulse-Doppler (with and without a target) and FMCW (a PO plate at 77 GHz). |
| `simulator.meshes.terrain` | `terrain_rural_64m.yaml` with two terrain objects, then with the building mesh on one of them scattered by PO, with and without mesh shadows, each against its scenario, byte for byte; the mesh shadow changes the dwell. |
| `simulator.meshes.sea` | `sea_x_ss3_32m.yaml` with a procedural closed box as a hull, once not scattering and once scattered by PO, each against its scenario, byte for byte; the hull changes the dwell. |
| `simulator.meshes.dwells` | Three pulse-Doppler dwells with noise of a moving PO plate and the diffuse yard (SBR, diffuse on) standing still: dwells 1 and 2 rebuilt with the reason asserted; each equals, byte for byte, the scenario configured for it with the plate's motion referenced to the first dwell's start; dwell 1 against its scenario without it differs; no noisy sample value repeats; without noise the still yard repeats byte for byte. A mesh file changed between dwells is refused at its field by `execute()`, the dwell runs once the file is restored, and a removed file is refused by `execute()` and `setup()`. Prints the wall times. |
| `simulator.meshes.refusals` | Every typed refusal of the meshes at its path and code (42), among them the files, the model's values, the placements, the scene, the bistatic geometry, history pulses, a block of 513 pulses, a device budget the plan does not fit (`work_limit` at `advanced.device_memory_budget_bytes`), the radar within a mesh's tile sphere and a tile sphere outside the frequency-domain support (both by `execute()`), hulls and terrain objects; after each the Simulator sets up and runs. In a build without the complex scene: meshes, `mesh_scene` and hulls refused with `not_supported`, terrain objects running. |
| `simulator.meshes.combinations` | Against their scenarios, byte for byte: land clutter with a PO plate in pulse-Doppler (the radar 100 m up; the clutter changes the dwell), a receive array of three elements with a plate, an SBR trihedral in FMCW, and TDM-MIMO (two transmit antennas, four receive elements) with the trihedral. |
| `simulator.meshes.checks` | A sampled body only a mesh rides that does not cover the dwell (`motions[1].trajectory.times`) and an oscillation only a mesh rides faster than light (`motions[1]`), by `execute()`; `setup()` with an SBR mesh and with a mesh scene and platform knots that do not cover the first dwell (`platform.times`); a platform passing within a plate's reach mid-dwell, its first and last pulse outside it, refused by `execute()` at `meshes[0]` in pulse-Doppler, FMCW, SAR's time domain and with explicit times; a pinned budget of 4 KiB (`work_limit` at `$.execution`) and a device budget of 1 MiB (`work_limit` at `advanced.device_memory_budget_bytes`); a bistatic mesh with a bad value (`not_supported` at `meshes`); a solver control on a scene mesh. After each the Simulator sets up and runs. |
| `simulator.mapping.wake_trees` | The wakes over the 32 m sea case equal the expansion of the same scenario: without vessels (every build); with the complex scene `wake_box_32m.yaml`, `wake_kelvin_32m.yaml`, every optional field set with two vessels (the second's mesh without an id: `mesh_id` 0), and a mesh scene tracing the sea, which binds the wake; a later dwell's wake model is the first dwell's; the typed parts of the wake model's params. |
| `simulator.wakes.none` | A wake without vessels, in SAR's frequency domain (`sea_x_ss3_32m.yaml`) and in pulse-Doppler: its scenario through the harness equals the plain sea's scenario, the Simulator equals its scenario and the Simulator's plain sea, each byte for byte. Every build. |
| `simulator.wakes.box`, `simulator.wakes.kelvin` | `wake_box_32m.yaml` and `wake_kelvin_32m.yaml` through the harness against the Simulator: byte for byte; each differs from the plain sea, and the Kelvin waves change the dwell. Print the wall times. |
| `simulator.wakes.variants` | Against the box's scenario changed the same way, byte for byte: a vessel whose mesh scatters (PO, in `mesh_scatter`); the mesh's linear keys; SAR's time domain; a point target (`[points]` in `scatter`, `[ocean]` in `sea_scatter`); pulse-Doppler with Kelvin off and on (each differs from the plain sea). The other wake parameters (components, evaluation, fade, overrides, two vessels) are `simulator.mapping.wake_trees`'s. |
| `simulator.wakes.dwells` | Pulse-Doppler dwells with noise and the Kelvin waves, three per pulse and two frozen, the first by `execute(start)`, and two in SAR's frequency domain: dwells after the first rebuilt with the reason asserted, each equal byte for byte to the scenario configured for it with the sea's time origin and the track's reference at the first dwell's start; dwell 1 without them differs. Continuation (no noise; Bragg, modulation, speckle off): dwell 1 equals the second half of a 64-pulse collection without vessels and with every component off, equals it with the box's film, bubbles and foam (the film reaches across the dwell's ends), and differs with every component (0.22 of the peak: the Kelvin waves restart); one dwell of the box's wake against the plain sea with Bragg on and breaking off prints the rows the film reaches. Prints the wall times. |
| `simulator.wakes.refusals` | A wake without a sea (`wakes`), FMCW (`sea`, `invalid_argument`) and bistatic (`sea`, `not_supported`); ten wake values at their field; the vessels' meshes (an index, twice, one id) and four override refusals; a mesh that is no vessel; a vessel's sampled body not covering the first dwell (`motions[0].trajectory.times`, at `setup()`); a track shorter than `max_age_s` (`motions[0].trajectory.times`, at `setup()`), and one that covers it running; refused when the pipeline is prepared, the Simulator usable after each: a frozen epoch an hour away and a track shorter than the measured history without `max_age_s`; platform knots that do not cover the first dwell accepted by `setup()` with vessels, then `update_platform` and a dwell. Without the complex scene: a vessel refused with `not_supported` at `wakes.vessels`. |
| `simulator.wakes.example` | The wake-sar example's own pipeline of case `fdr7-u7-xvv30` with a 96 m patch region (2000 pulses of 1965 steps; written by the fixture `scenario.wake_example_cases`) against the Simulator, under the rule of equality with YAML. |
| `simulator.mapping.seakeeping_trees` | The seakeeping pipelines equal the expansion of `seakeeping_pd.yaml` (targets on the ship), of the same with a shipborne radar (one seakeeping model, the platform's), and with the metacentric heights, an ellipse and another step; the model binds the sea `sea` and the timeline and has no reference epoch. |
| `simulator.seakeeping.targets`, `simulator.seakeeping.platform`, `simulator.seakeeping.rao` | `seakeeping_pd.yaml` through the harness against the Simulator, a shipborne radar and the RAO method against their scenarios: byte for byte; the targets on the track alone and the wave follower differ. Print the wall times. |
| `simulator.seakeeping.dwells` | Three dwells with noise, rebuilt with the reason asserted, each equal byte for byte to the scenario configured for it with the sea's time origin and the track's reference at the first dwell's start; dwell 1 without them differs. Continuation without noise: dwell 1 against the second half of a 128-pulse collection, below 1e-5 of the peak (2.4e-6 measured). |
| `simulator.seakeeping.refusals` | Every typed refusal at its path and code (no sea, FMCW, bistatic, SAR's frequency domain, a reference, the base, a cycle, the values the model's factory reads, a sea without clutter nothing reads), a sampled base that does not cover the spin-up (at `execute()`, and at `setup()` with a shipborne radar) or that ends within the table's last step, late explicit pulse times, a seakeeping base with a shorter spin-up (at `$.execution`), bistatic SAR with a bad sea value (`mode`, `not_supported`), wakes and hulls over a sea without clutter, a changed RAO file; the Simulator runs after each refusal past `setup()`, and a refusal at `setup()` leaves it as it was (`simulator.state.setup`). |
| `simulator.seakeeping.meshes` | With the complex scene: a box hull on the ship that is a sea hull, a PO scatterer and a wake vessel, over a sea with its clutter, against its scenario, byte for byte; the reach check posing a mesh without a body about the hull's center of gravity; an unridden seakeeping model beside a mesh on the track running; exit 77 without it. |
| `simulator.seakeeping.explicit` | Explicit pulse times against the response table's lead: a shipborne radar without plain targets runs with its first pulse at 200 s, the same with a plain target is refused at `timing.pulse_times_s` (the Simulator usable after), targets on the ship run with their first pulse just inside the lead, and (with the complex scene) a mesh on the ship runs with late times. |
| `simulator.seakeeping.pose`, `simulator.seakeeping.pose_full`, `simulator.seakeeping.example` | The ship-sea example's own pipelines (fixture `scenario.ship_sea_cases`): the pose run with a 20 s record and at 1800 s against the Simulator with explicit pulse times, byte for byte; the SAR run `c-ss3-30-up-rest` at a 128 m region against its scenario and the Simulator, byte for byte, with the tug as the sea hull (skipped, exit 77, only in a build without OptiX). |
