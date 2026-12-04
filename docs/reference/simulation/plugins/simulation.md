<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# simulation

## Purpose

The `simulation` plug-in is the common signal chain of the SDK. It registers the seven stages that turn a scene into received samples and images, and the models those stages bind: scene and target models, platform motion, timelines and waveforms, antennas and propagation, receiver effects and the SAR reference. Pulse-Doppler (PD), FMCW and SAR scenarios all run through it; the processing plug-ins (`dsp_*`) and the clutter plug-ins read its output.

```mermaid
flowchart LR
  schedule[curf.simulation.stage.schedule] -->|pulse| scatter[curf.simulation.stage.scatter]
  scatter -->|carrier| synthesize[curf.simulation.stage.synthesize]
  schedule -->|pulse| synthesize
  synthesize -->|signal| receive[curf.simulation.stage.receive]
  receive -->|signal| process[processing stage]
  mech[scattering mechanisms] -.->|bound in scatter| scatter
```

A scattering mechanism (`curf.simulation.scattering.points` here, and the mechanisms of [complex_scene](complex_scene.md), [land_clutter](land_clutter.md), [sea_clutter](sea_clutter.md) and [terrain](terrain.md)) is bound to the scatter stage, which applies antennas and propagation. The synthesize stage sums the carriers into one coherent signal block; the receive stage applies an ordered list of receiver effects; a processing stage (`curf.simulation.sar.image`, `curf.simulation.sar.image_td` or a `dsp_*` stage) consumes the signal; `curf.simulation.io.block_writer` records the blocks.

The physics of point-target synthesis, waveforms, antennas and propagation, SAR matched imaging and receiver effects is on [Signal synthesis](../../../explanation/simulation/physics/signal-synthesis.md), [Waveforms and processing](../../../explanation/simulation/physics/waveforms-and-processing.md), [physics/antenna-and-propagation.md](../../../explanation/simulation/physics/antenna-and-propagation.md), [SAR imaging](../../../explanation/simulation/physics/sar-imaging.md) and [physics/receiver-hardware.md](../../../explanation/simulation/physics/receiver-hardware.md). Bistatic geometry is on [physics/bistatic.md](../../../explanation/simulation/physics/bistatic.md); platform and hull motion on [physics/ship-motion-and-ship-sea.md](../../../explanation/simulation/physics/ship-motion-and-ship-sea.md). The data blocks that the stages pass are described in [Data contracts](../contracts.md).

The plug-in is `<install-prefix>/lib/curf/plugins/libcurf_simulation_plugin.so` (plug-in name `curf.simulation`); its library target is `cuRF::simulator_models` (`curf_simulation`; `cuRF::simulation` is the interface library of the radio and coordinate code it builds on). It is always built, with no build options.

What cannot be replaced or configured:

- Signal synthesis is one closed stage, `curf.simulation.stage.synthesize`. Its synthesis engine (fast time, stepped frequency or dechirped, chosen by the bound timeline's domain) is a private part of the stage, not a model: no other stage or plug-in binds, replaces or reads it. Only the settings in the table of that stage are configurable.
- Waveforms are a closed family list: `lfm`, `gaussian`, `rectangular`, `ideal_fd`, `phase_code`, `stepped_fm`, `sampled` and `fmcw` (`WaveformFamily`). The `barker13`, `barker` and `polyphase` families of `curf.simulation.waveform.pulsed` are `phase_code` forms. Synthesis evaluates the first six exactly and `fmcw` for dechirped synthesis. A new waveform from another plug-in enters as a `sampled` form (a table interpolated with a Catmull-Rom cubic), not as a new family.
- The SAR image reference slot accepts only the shipped reference class: a model from another plug-in that implements `ISarImageReference` is refused ("SAR reference needs the installed reference model").
- The receiver is an ordered list of `IReceiverEffect` models in the `receive` stage; the SAR imagers read the signal description from their input port and do not bind a receiver model.

## What it registers

Seven stages:

| Type | Kind | Role |
|---|---|---|
| `curf.simulation.stage.schedule` | stage | Builds each block's `PulseBlock` (transmit and receive rows, poses, carriers) from the timeline, the platform, an optional receiver platform and an optional array. |
| `curf.simulation.stage.scatter` | stage | Publishes the bound mechanisms' carriers, applies the transmit and receive antennas and the propagation to every carrier, and publishes optional truth. |
| `curf.simulation.stage.synthesize` | stage | Sums up to four carrier inputs and two signal inputs into one coherent `SignalBlock`, in the domain of the timeline. |
| `curf.simulation.stage.receive` | stage | Applies an ordered list of receiver effects to the signal. |
| `curf.simulation.sar.image` | stage | Matched SAR image from a stepped-frequency (physical FD) signal. |
| `curf.simulation.sar.image_td` | stage | Matched SAR image from a fast-time (TD) signal through a sampled zero-order-hold transform. |
| `curf.simulation.io.block_writer` | stage | Writes each block's records to a fresh raw directory. |

Twenty-nine models:

| Type | Kind | Interface | Role |
|---|---|---|---|
| `curf.simulation.scene.points` | model | `IPointScene` 1.1 | Point-target list with optional bodies, or trajectory targets (`ITrajectoryScene`). |
| `curf.simulation.rcs.swerling` | model | `IRcsModel` 1.2 | Swerling 0 to 4 RCS. |
| `curf.simulation.rcs.forward_scatter` | model | `IRcsModel` 1.2 | Forward-scatter lobe on a base RCS model. |
| `curf.simulation.scene.array` | model | `IArrayGeometry` 1.0 | Receive element offsets and transmit antenna offsets. |
| `curf.simulation.scattering.points` | model | `IScatteringMechanism` 1.1 | Point scattering mechanism over a scene and an RCS model. |
| `curf.simulation.timeline` | model | `ITimeline` 1.0 | Immutable timeline: fast time, stepped frequency or dechirped FMCW. |
| `curf.simulation.waveform.pulsed` | model | `IWaveform` 1.0 | Pulsed waveform families. |
| `curf.simulation.waveform.fmcw` | model | `IWaveform` 1.0 | FMCW ramp law. |
| `curf.simulation.antenna.isotropic` | model | `IAntennaPattern` 1.0 | Isotropic scalar antenna. |
| `curf.simulation.antenna.analytic` | model | `IAntennaPattern` 1.0 | Gaussian, sinc or cos^n scalar antenna. |
| `curf.simulation.antenna.polarized` | model | `IAntennaPattern` 1.0 | Polarized antenna (Jones vector). |
| `curf.simulation.antenna.table` | model | `IAntennaPattern` 1.0 | Complex azimuth/elevation table antenna. |
| `curf.simulation.propagation.vacuum` | model | `IPropagation` 1.0 | No loss. |
| `curf.simulation.propagation.constant_loss` | model | `IPropagation` 1.0 | One constant one-way power-loss ratio. |
| `curf.simulation.platform.linear` | model | `IKinematics` 1.0 | Constant-velocity platform. |
| `curf.simulation.platform.sampled` | model | `IKinematics` 1.0 | Platform from sampled poses. |
| `curf.simulation.platform.track` | model | `IKinematics` 1.0 | Analytic horizontal track. |
| `curf.simulation.platform.oscillation` | model | `IKinematics` 1.0 | Sinusoidal motion added to a base motion. |
| `curf.simulation.platform.seakeeping` | model | `IKinematics` 1.0 | Hull motion on a sea added to a base motion. |
| `curf.simulation.receiver.gate` | model | `IReceiverEffect` 1.0 | Time gate. |
| `curf.simulation.receiver.thermal_noise` | model | `IReceiverEffect` 1.0 | System loss and noise. |
| `curf.simulation.receiver.phase_error` | model | `IReceiverEffect` 1.0 | Residual phase per transmission. |
| `curf.simulation.receiver.gain` | model | `IReceiverEffect` 1.0 | Voltage gain error. |
| `curf.simulation.receiver.iq_imbalance` | model | `IReceiverEffect` 1.0 | IQ imbalance. |
| `curf.simulation.receiver.dc_offset` | model | `IReceiverEffect` 1.0 | DC offset. |
| `curf.simulation.receiver.correction` | model | `IReceiverEffect` 1.0 | Complex correction coefficient. |
| `curf.simulation.receiver.blank` | model | `IReceiverEffect` 1.0 | Hard blanking intervals. |
| `curf.simulation.sar.matched_fd` | model | `ISarImageReference` 1.0 | Matched FD SAR reference. |
| `curf.simulation.sar.matched_td` | model | `ISarImageReference` 1.0 | Matched TD (sampled ZOH) SAR reference. |

Registration constructs no model.

## Inputs and outputs

Ports of the stages (contract types: PulseBlock, CarrierBatch, SignalBlock, TruthRecord, ComplexRasterBlock; see [Data contracts](../contracts.md)):

| Stage | Input ports | Output ports | Model slots (interface; required unless noted) |
|---|---|---|---|
| `curf.simulation.stage.schedule` | none | `pulse` (PulseBlock) | `timeline` (`ITimeline` 1.0), `platform` (`IKinematics` 1.0), `array` (`IArrayGeometry` 1.0, optional), `receiver_platform` (`IKinematics` 1.0, optional; used with a bistatic timeline) |
| `curf.simulation.stage.scatter` | `pulse` | `carrier` (CarrierBatch), `truth` (TruthRecord; optional when truth is disabled with `execution.truth_enabled: false`; enabled truth needs a bound mechanism that provides it) | `mechanism` (`IScatteringMechanism` 1.1, list, at least one, no model twice), `tx_antenna`, `rx_antenna` (`IAntennaPattern` 1.0), `propagation` (`IPropagation` 1.0), `timeline` (`ITimeline` 1.0) |
| `curf.simulation.stage.synthesize` | `pulse`, `carrier`, optional `carrier_1`, `carrier_2`, `carrier_3` (CarrierBatch), optional `signal_0`, `signal_1` (SignalBlock) | `signal` (SignalBlock) | `waveform` (`IWaveform` 1.0), `timeline` (`ITimeline` 1.0), `tx_pattern`, `rx_pattern` (`IAntennaPattern` 1.0, optional; bound only for the direct path) |
| `curf.simulation.stage.receive` | `pulse`, `signal` | `signal` | `effects` (`IReceiverEffect` 1.0, list, may be empty) |
| `curf.simulation.sar.image` | `pulse`, `signal` | `product` (ComplexRasterBlock) | `timeline` (`ITimeline` 1.0), `waveform` (`IWaveform` 1.0), `reference` (`ISarImageReference` 1.0) |
| `curf.simulation.sar.image_td` | `pulse`, `signal` | `product` | as `curf.simulation.sar.image` |
| `curf.simulation.io.block_writer` | `pulse`, optional `carrier`, `signal`, `truth` (optional when truth is disabled), optional `product` | none | `waveform` (`IWaveform` 1.0), `timeline` (`ITimeline` 1.0), `reference` (`ISarImageReference` 1.0, optional) |

Slots of models:

| Model | Slot | Interface | Required |
|---|---|---|---|
| `curf.simulation.scattering.points` | `scene` | `IPointScene` 1.1 | yes |
| `curf.simulation.scattering.points` | `rcs` | `IRcsModel` 1.2 | yes |
| `curf.simulation.scene.points` | `kinematics` | `IKinematics` 1.0 (list) | optional; bodies that carry targets by `kinematics_entity`, with distinct entity IDs; none with `trajectory` |
| `curf.simulation.rcs.forward_scatter` | `base` | `IRcsModel` 1.2 | yes |
| `curf.simulation.timeline` | `waveform` | `IWaveform` 1.0 | optional; required by a dechirped timeline, which binds its FMCW ramp law |
| `curf.simulation.platform.oscillation` | `base` | `IKinematics` 1.0 | yes |
| `curf.simulation.platform.seakeeping` | `base` | `IKinematics` 1.0 | yes |
| `curf.simulation.platform.seakeeping` | `sea` | `IEnvironmentModel` 1.0 that lists its waves (`IWaveComponents`) | yes; a base sea such as `curf.ocean_surface.sea` or `curf.ocean_surface.components`, not a layer over a sea such as `curf.wake.vessels` |
| `curf.simulation.platform.seakeeping` | `timeline` | `ITimeline` 1.0 | yes; must be bounded |

The models are plain data providers; the other models listed above have no slots. Truth is optional: a mechanism provides it by setting `kMechanismProvidesTruth`; `curf.simulation.scattering.points` does (range, Doppler, look angles and received signal power per window and target). Clutter and mesh mechanisms do not.

### Domains and waveform forms

The bound timeline's `domain` selects the synthesis branch. The accepted waveform forms follow from it:

| Domain | Timeline `domain` | Accepted waveform forms |
|---|---|---|
| Fast time (PD, SAR TD) | `fast_time` | all forms except `ideal_fd` and `fmcw` |
| Stepped frequency (SAR FD) | `fd_stepped` | all forms except `gaussian` and `fmcw`; the exact families use closed-form spectra and `sampled` uses its `spectrum()` on the RF grid |
| Dechirped (FMCW) | `dechirped` | `fmcw` only |

Other combinations are refused at composition. The SAR imagers need a bounded timeline with one carrier for every pulse. `curf.simulation.sar.image` needs a `fd_stepped` signal and `curf.simulation.sar.matched_fd`; `curf.simulation.sar.image_td` needs a `fast_time` signal and `curf.simulation.sar.matched_td`. A direct FD image refuses a signal with a gate or blank intervals.

## Parameters

Unit `1` means dimensionless. Every table is the schema printed by `curf-run --describe <type> --plugin <install-prefix>/lib/curf/plugins/libcurf_simulation_plugin.so`. Defaults, ranges and effects that the schema does not state come from the parsing code under `src/simulator/plugins/simulation` (`scene/point_scene.cpp`, `scene/swerling_rcs.cpp`, `scene/array_geometry.cpp`, `radio/timeline.cpp`, `radio/seakeeping.cpp`, `receiver/effects.cpp`, `sar/image_stage.cu`). Unknown keys are refused. Stage and model parameters are validated when the pipeline is composed.

### Stages

#### curf.simulation.stage.schedule

No parameters.

With an `array` bound, each transmission's `TxPos` is the platform position at its time plus the
offset of its transmit antenna, rotated by the platform attitude at that time. The antenna is the
row of the array's `tx_offsets_body_m` that the transmission's `tx_config_id` names; a
`dechirped` timeline sets it per ramp from `fmcw.tx_sequence`, and every other timeline uses
antenna 0. The stage refuses, before the first block:

- a `tx_config_id` that is not below the array's transmit antenna count (1 without an array);
- a transmit antenna that no ramp of the timeline uses, so an array with several transmit
  antennas needs an `fmcw.tx_sequence` that lists each of them (an error log line names the
  unused antennas);
- an array with more than one transmit antenna on a timeline that is not `dechirped`.

With an array the block also carries the transmit antenna offsets as `PulseBlock.tx_antennas`
(see [contracts](../contracts.md)), which `curf.simulation.io.block_writer` writes into the
pulse sidecar.

For every bound array the stage writes one info line through the SDK logger when it is prepared,
for example `array: 4 receive elements, 3 transmit antennas, order 0,1,2`, where the order is one
repetition of the antennas of consecutive ramps.

#### curf.simulation.stage.scatter

No parameters.

#### curf.simulation.stage.synthesize

| Key | Type | Unit | Default | Valid range | Effect |
|---|---|---|---|---|---|
| `delay_sampling` | string |  | none in the schema; when absent the envelope uses the analytic fractional delay | one of `analytic_fractional`, `integer_sample_hold`; fast time only | Evaluate the analytic fractional delay or hold the envelope at whole samples. Refused in stepped-frequency and dechirped synthesis. |
| `motion` | string |  | stop_and_hop | one of `stop_and_hop`, `intra_pulse_velocity` | Per-transmission geometry, with optional relative velocity (scatterer minus transmitter on the transmit leg, minus receiver on the receive leg) within each transmission: a Doppler phase ramp within a pulse (envelope delay fixed), or a two-way delay that grows within a dechirped ramp. Both start at the transmission time. With `direct_path`, the direct path takes the same ramp or delay growth from the rate of change of the transmitter-to-receiver distance ([signal synthesis](../../../explanation/simulation/physics/signal-synthesis.md)). |
| `sum` | string |  | compensated_f64 | one of `compensated_f64` | Accumulate complex contributions with compensated double-precision sums. |
| `direct_path` | boolean |  | false |  | Adds the free-space transmit-to-receive (direct) path. Refused in stepped FD. |

`motion: intra_pulse_velocity` is refused in stepped FD. `delay_sampling` applies to fast time only. `direct_path: true` adds the free-space transmit-to-receive link in fast time or dechirped synthesis and needs scalar `tx_pattern` and `rx_pattern` antennas. The transmit loss comes from the timeline's `tx_loss`.

#### curf.simulation.stage.receive

No parameters.

At a collection start (`Session::rearm`, `Session::restage`) that replaced an effect's parameters (a new gain, `DwellUpdate::params`; the effect's `IParamUpdate::params_revision()` changed), the stage describes its effect chain again from that effect, over the description before it, and installs the result, so each block's `noise_power` is that of a chain composed with the new parameters; the effects before it are not described again, and a collection start that replaced no parameter of the chain describes nothing. An effect that refuses the new description (an ADC whose step would move) refuses the re-arm with `not_supported`, and so does a changed output description that another stage consumes (`IStageDescriptionUpdate`; [collection and re-arm](../../../how-to/simulation/plugins/support-rearm.md#replaceable-parameters)).

#### curf.simulation.sar.image and curf.simulation.sar.image_td

Both stages have the same parameters.

| Key | Type | Unit | Default | Valid range | Effect |
|---|---|---|---|---|---|
| `nx` | integer | 1 | required | >= 1; <= 2147483647 | Configured image pixels; checked storage/index limits apply. |
| `ny` | integer | 1 | required | >= 1; <= 2147483647 | Configured image pixels; checked storage/index limits apply. |
| `dx` | number | m | required | > 0; finite | Image pixel spacing. |
| `dy` | number | m | required | > 0; finite | Image pixel spacing. |
| `grid_origin_m` | array[3] of number | m | required |  | Position of image pixel (0, 0) in the scene frame. |
| `grid_x_direction` | array[3] of number | 1 | required |  | Three scene-frame direction components; setup requires orthonormal image axes. |
| `grid_y_direction` | array[3] of number | 1 | required |  | Three scene-frame direction components; setup requires orthonormal image axes. |
| `frequency_window` | one of | |  | one object per `family` | Frequency or pulse window used when the corresponding explicit weights are absent, by family: rectangular (default), hann, hamming, blackman, blackman_harris, taylor (nbar, sidelobe_db), chebyshev (sidelobe_db), kaiser (beta) or custom (coefficients: one nonnegative weight per frequency or pulse). The named families use SciPy symmetric definitions; the image scale divides by the window sums. |
| `frequency_window<0>` | object |  | absent |  |  |
| `frequency_window<0>.family` | string |  | required | one of `rectangular` |  |
| `frequency_window<1>` | object |  | absent |  |  |
| `frequency_window<1>.family` | string |  | required | one of `hann` |  |
| `frequency_window<2>` | object |  | absent |  |  |
| `frequency_window<2>.family` | string |  | required | one of `hamming` |  |
| `frequency_window<3>` | object |  | absent |  |  |
| `frequency_window<3>.family` | string |  | required | one of `blackman_harris` |  |
| `frequency_window<4>` | object |  | absent |  |  |
| `frequency_window<4>.family` | string |  | required | one of `taylor` |  |
| `frequency_window<4>.nbar` | integer | 1 | 4 | >= 1; <= 1000 | Taylor: nearly constant sidelobes next to the main lobe, 1 to 1000. |
| `frequency_window<4>.sidelobe_db` | number | dB | 35 | > 0; finite | Taylor: sidelobe level in dB below the main lobe, positive. |
| `frequency_window<5>` | object |  | absent |  |  |
| `frequency_window<5>.family` | string |  | required | one of `chebyshev` |  |
| `frequency_window<5>.sidelobe_db` | number | dB | 60 | > 0; finite | Dolph-Chebyshev: sidelobe level in dB below the main lobe, positive. |
| `frequency_window<6>` | object |  | absent |  |  |
| `frequency_window<6>.family` | string |  | required | one of `kaiser` |  |
| `frequency_window<6>.beta` | number | 1 | 6 | >= 0; <= 700; finite | Kaiser: shape beta, 0 to 700. |
| `frequency_window<7>` | object |  | absent |  |  |
| `frequency_window<7>.family` | string |  | required | one of `blackman` |  |
| `frequency_window<8>` | object |  | absent |  |  |
| `frequency_window<8>.family` | string |  | required | one of `custom` |  |
| `frequency_window<8>.coefficients` | array of number | 1 | required | length >= 1; finite; not all zero | Custom: one coefficient per sample the window covers, applied as given. The stage also requires each to be >= 0 and their count to equal the frequency or pulse count. |
| `pulse_window` | one of | |  | one object per `family` | Frequency or pulse window used when the corresponding explicit weights are absent, by family: rectangular (default), hann, hamming, blackman, blackman_harris, taylor (nbar, sidelobe_db), chebyshev (sidelobe_db), kaiser (beta) or custom (coefficients: one nonnegative weight per frequency or pulse). The named families use SciPy symmetric definitions; the image scale divides by the window sums. |
| `pulse_window<0>` | object |  | absent |  |  |
| `pulse_window<0>.family` | string |  | required | one of `rectangular` |  |
| `pulse_window<1>` | object |  | absent |  |  |
| `pulse_window<1>.family` | string |  | required | one of `hann` |  |
| `pulse_window<2>` | object |  | absent |  |  |
| `pulse_window<2>.family` | string |  | required | one of `hamming` |  |
| `pulse_window<3>` | object |  | absent |  |  |
| `pulse_window<3>.family` | string |  | required | one of `blackman_harris` |  |
| `pulse_window<4>` | object |  | absent |  |  |
| `pulse_window<4>.family` | string |  | required | one of `taylor` |  |
| `pulse_window<4>.nbar` | integer | 1 | 4 | >= 1; <= 1000 | Taylor: nearly constant sidelobes next to the main lobe, 1 to 1000. |
| `pulse_window<4>.sidelobe_db` | number | dB | 35 | > 0; finite | Taylor: sidelobe level in dB below the main lobe, positive. |
| `pulse_window<5>` | object |  | absent |  |  |
| `pulse_window<5>.family` | string |  | required | one of `chebyshev` |  |
| `pulse_window<5>.sidelobe_db` | number | dB | 60 | > 0; finite | Dolph-Chebyshev: sidelobe level in dB below the main lobe, positive. |
| `pulse_window<6>` | object |  | absent |  |  |
| `pulse_window<6>.family` | string |  | required | one of `kaiser` |  |
| `pulse_window<6>.beta` | number | 1 | 6 | >= 0; <= 700; finite | Kaiser: shape beta, 0 to 700. |
| `pulse_window<7>` | object |  | absent |  |  |
| `pulse_window<7>.family` | string |  | required | one of `blackman` |  |
| `pulse_window<8>` | object |  | absent |  |  |
| `pulse_window<8>.family` | string |  | required | one of `custom` |  |
| `pulse_window<8>.coefficients` | array of number | 1 | required | length >= 1; finite; not all zero | Custom: one coefficient per sample the window covers, applied as given. The stage also requires each to be >= 0 and their count to equal the frequency or pulse count. |
| `frequency_weights` | array of number | 1 | none (window used) | length >= 1 | Explicit weights in stepped-frequency sample order; replace `frequency_window`. |
| `pulse_weights` | array of number | 1 | none (window used) | length >= 1 | Explicit weights in planned timeline order; replace `pulse_window`. |
| `normalization_id` | string |  | required | 1 to 63 bytes of letters, digits, `.`, `_`, `-` and `+` | Caller-chosen image normalization label recorded in product provenance. |
| `method` | string |  | required | one of `exact`, `backprojection` | Image formation: exact sums every frequency per pixel and pulse; backprojection range-compresses each pulse with one FFT and interpolates it per pixel. |
| `backprojection` | object |  | absent |  | Back-projection settings; required with method backprojection. |
| `backprojection.range_oversample` | integer | 1 | required | >= 4; <= 64 | Range FFT oversampling, a power of two: the FFT length is this times the next power of two at or above the frequency count. |

#### curf.simulation.io.block_writer

| Key | Type | Unit | Default | Valid range | Effect |
|---|---|---|---|---|---|
| `output_dir` | string |  | required |  | Absolute fresh output directory; missing parents are created and its final leaf must be absent. |
| `file_limit_bytes` | integer | 1 | 67108864 | >= 1; <= 67108864 | Maximum byte count of one raw payload file. |
| `metadata_limit_bytes` | integer | 1 | 262144 | >= 1; <= 262144 | Maximum byte count of bounded writer metadata. |
| `chunk_bytes` | integer | 1 | 65536 | >= 1; <= 65536 | Maximum byte count written in one bounded payload I/O chunk. |
| `overwrite` | boolean |  | false | one of `False` | Must be false; preserve every existing output leaf. |

**What a run directory holds.** Without a `carrier` input the writer writes no carrier records (no `block-N-carrier-*` files). Every record's sidecar has, in its `execution` object, a `scene_contents` object that names what the run simulated, as the composition describes it:

| Key | Meaning |
|---|---|
| `signal_mechanisms` | The registry types of the scattering mechanisms behind the IQ, each once, for example `["curf.simulation.scattering.points", "curf.sea_clutter.ocean"]`, plus `"direct_path"` when synthesis adds the transmitter-to-receiver path; `null` when the signal's producer published no list (a stage between synthesis and the writer that does not forward it). |
| `signal_mechanisms_complete` | `false` when the list is a lower bound: some input of synthesis had no list (a scatter stage with authored capacities), or more than 16 names. |
| `carriers_recorded` | Whether the run directory holds carrier records (the `carrier` input is connected). |
| `carrier_mechanisms` | The mechanisms behind the carrier records: those of the scatter stage connected to `carrier` (`[]` without carrier records, `null` when its producer published no list). |
| `carrier_mechanisms_complete` | As `signal_mechanisms_complete`, for the carrier records. |

The carrier records may cover fewer mechanisms than the IQ: a scenario's writer records the stage `scatter` only, not `sea_scatter` or `mesh_scatter` ([scenario reference](../scenario.md#sea-stages)). Receiver effects (thermal noise, for example) are in the signal description, not in this list.

`output_dir` must be absolute and its final directory must be absent: the writer never overwrites an existing leaf. Missing parent directories are created when the writer opens its output; a parent path that exists but is not a directory is refused at prepare (`src/simulator/plugins/simulation/io/raw_writer.cpp`). With a SAR image reference bound, the writer needs a physical stepped-FD signal (a waveform with a spectrum) or a fast-time one: `ideal_fd` is refused at configuration with `SAR writer requires physical FD or native TD input`.

### Scene models

#### curf.simulation.scene.points

| Key | Type | Unit | Default | Valid range | Effect |
|---|---|---|---|---|---|
| `epoch_gps_ns` | integer | ns | 0 |  | Time origin: each target advances from this epoch by its velocity times the elapsed seconds. |
| `targets` | array of object | 1 | [] | length >= 0 | Point targets. An empty list is valid. |
| `targets[]` | object |  | absent |  | One point target. |
| `targets[].position_m` | array[3] of number | m | required |  | Position at the epoch in the scene frame; with `kinematics_entity`, a body-frame position. |
| `targets[].velocity_m_s` | array[3] of number | m/s | [0, 0, 0] |  | Constant velocity in the scene frame (body frame with `kinematics_entity`). |
| `targets[].rcs_sqm` | number | m^2 | required | >= 0; finite | Nominal radar cross section. The RCS model resolves the realized value. |
| `targets[].id` | integer | 1 | index in the list | >= 0 | Stable target ID; it keys the RCS draws and the truth rows. Targets may share an ID (shared target IDs, below). |
| `targets[].fluctuation_model` | string |  | `swerling_0` | one of `swerling_0`, `swerling_1`, `swerling_2`, `swerling_3`, `swerling_4` | Fluctuation law of the target: S0 constant, S1/S3 slow (per collection), S2/S4 fast (per transmission). |
| `targets[].coefficient` | array[2] of number | 1 | [1, 0] |  | Complex coefficient [real, imaginary] that multiplies the return. It does not replace the RCS. |
| `targets[].kinematics_entity` | integer | 1 | absent (target in the scene frame) | >= 1 | `entity_id` of a bound `IKinematics` model (slot `kinematics`) that carries the target: the target is placed at p + R x and moves at v + omega x (R x) + R u. |
| `target_capacity` | integer | 1 | target count | >= 0 in the schema; at least the target count | Reserved target capacity; sizes the carrier and truth storage. A larger value leaves room for later replacement of the targets. |
| `trajectory` | object |  | absent (constant-velocity targets) |  | Trajectory targets on one shared knot grid, interpolated on the device; excludes a nonempty `targets` and `epoch_gps_ns`. With it, `target_capacity` defaults to `trajectory.targets`' count. |
| `trajectory.epoch_gps_ns` | integer | ns | required |  | Absolute GPS epoch of the knot times in signed 64-bit nanoseconds. |
| `trajectory.times_s` | array of number | s | required | length >= 1; finite; strictly increasing; each a representable instant (within 2^35 s) | Knot times after `trajectory.epoch_gps_ns`, shared by every target. |
| `trajectory.knot_capacity` | integer | 1 | knot count | >= 1; <= 2147483647; at least the knot count | Knots reserved per target; a re-arm may replace the knots with up to this many. |
| `trajectory.targets` | array of object | 1 | [] | length >= 0 | Trajectory targets, in the scene frame. |
| `trajectory.targets[].positions_m` | array of array[3] of number | m | required | one row per knot; finite | Scene-frame position [x, y, z] at each knot. |
| `trajectory.targets[].velocities_m_s` | array of array[3] of number | m/s | centered differences of the positions (one-sided at the ends); zero with one knot | one row per knot; finite | Scene-frame velocity at each knot. |
| `trajectory.targets[].rcs_sqm`, `id`, `fluctuation_model`, `coefficient` |  |  |  |  | As for `targets[]`. A trajectory target has no `position_m`, `velocity_m_s` or `kinematics_entity`. |

**Trajectory targets.** With `trajectory`, every target follows its own knots on the shared grid with the method of `curf.simulation.platform.sampled`: query and knot times compare as exact instants, a query exactly at a knot returns that knot's row, between knots the position is the cubic Hermite of the bracketing knots and the velocity its analytic derivative, and nothing is extrapolated. The host locates each query time on the grid once per `evaluate` call (O(times)) and the device interpolates every (time, target) from a resident knot table, so the per-block cost is close to that of constant-velocity targets instead of growing with a host pose per body per transmission; the host `snapshot` repeats the device arithmetic bit for bit (`point_legs.scene_trajectory`). The same knots given as one sampled body per target, each target at its body's origin, run the same knot search and Hermite arithmetic: on x86-64, `point_legs.scene_trajectory` asserts that the device states of the two routes are byte-identical, and `session_rearm.trajectories` that the raw IQ of a whole PD run through `curf-run` is byte-identical; on other architectures they assert the states to within 1e-12 max(1, \|value\|) and the raw IQ to within 1e-6 of the peak \|IQ\|.

The knots must cover every time a block queries: each transmit time of the block (fill transmissions of a look-back included; truth reads these too) and the block epoch (the scattering mechanism's per-block snapshot). A query outside the first and last knot fails the block with `not_supported` ("point scene trajectory query is outside coverage"). A scene with no targets places nothing and needs no coverage. Trajectory targets ride no body: binding a model to the `kinematics` slot is refused. Memory: a host table and a device table of `target_capacity` x `knot_capacity` x 48 bytes each (a position and a velocity per knot), plus `knot_capacity` x 8 bytes of host knot times, all reserved at prepare against the run's host and device budgets; configuration keeps only the authored knots (48 bytes per target and authored knot), so a `knot_capacity` the budgets cannot hold is refused at prepare with `work_limit` instead of being allocated. `evaluate` uploads 24 bytes per query time.

Configuration refusals, all `invalid_argument`: a nonempty `targets` or `epoch_gps_ns` next to `trajectory`; knot times that do not increase strictly or are not representable; `positions_m` or `velocities_m_s` without one row per knot; nonfinite values or derived velocities that overflow; knots whose interpolation could overflow; `knot_capacity` below the knot count; `target_capacity` below the target count. A re-arm replaces the targets and knots through `DwellTargets::trajectory` (`ITrajectoryScene`, [collection and re-arm](../../../how-to/simulation/plugins/support-rearm.md#replaceable-trajectory-targets)); a plain target list is refused for a trajectory scene, and a trajectory for a scene configured without one.

**Shared target IDs.** Targets may share an ID on purpose: they then share their RCS fluctuation draws (for example several scatterers of one body that fade together), and their truth rows carry the same ID. The point scene logs one warning per configuration naming the first repeat (`curf.simulation.scene.points: targets[2] has the id 3 of targets[0] (1 target repeats an earlier target's id); targets with one id share their RCS fluctuation draws, so give each target its own id unless that is intended`), with `trajectory.targets` for trajectory targets. An omitted `id` is the target's list index, so it can repeat an explicit one. A scene configured with distinct IDs warns at its first re-arm whose targets share one (`replacement targets[i]` or `replacement trajectory targets[i]`), and a scene warns at most once; a re-arm checks only when its IDs differ, in order, from the rows it replaces, so a dwell loop that keeps its targets pays one comparison per re-arm (`point_legs.scene_shared_ids`). `curf.simulation.rcs.forward_scatter` refuses a repeated ID in its own list, and its lobe applies to every scene target with that ID.

**Run-time target checks.** The point carriers are checked on the device at every transmit time: a finite state, an anchor-relative position and velocity that fit f32, a positive finite leg to the transmitter and to every receive element, and a finite sampled RCS. A failure fails the run with `invalid_argument` (`point physical geometry is nonfinite`, `point carrier position or velocity is not representable`, `point physical legs must be positive finite`) or `not_supported` (`point sampled RCS is nonfinite`), reported at a later block or when the run drains. A log line before it names the first faulting target, its transmit time and what it failed, for example a target authored at 30 m moving at -12 m/s toward the radar in a 65536-pulse `pd-scenario.yaml`: `point target 100 at 2.5 s after the first block (GPS 1400000002500000000 ns): it is at the transmit or a receive position (a zero-length leg); move it or end its trajectory before it reaches the radar`.

**Interpolation bound.** On every knot interval of h seconds (the difference of the two knot times formed in long double and rounded to double, as the knot search forms it), with P the largest \|position component\| and V the largest \|velocity component\| of the two knots (velocities given or derived), the scene requires P <= DBL_MAX / 8, P / h <= DBL_MAX / 8, V <= DBL_MAX / 8 and h V <= DBL_MAX / 8 ("point scene trajectory knots can overflow the interpolation"). Then every intermediate of the cubic Hermite stays below DBL_MAX for every fraction in [0, 1] (the position terms sum to at most 3P + (8/27) h V, the velocity terms to at most 3 P / h + 2V), so the device `evaluate` never writes a nonfinite state for accepted knots. The bound refuses only positions or velocities above about 2.2e307 m or m/s, or knots so close that P / h exceeds that. Configuration and `check_trajectories` apply it with the same function (`point_legs.scene_trajectory_limits`).

#### curf.simulation.rcs.swerling

| Key | Type | Unit | Default | Valid range | Effect |
|---|---|---|---|---|---|
| `seed` | integer | 1 | 0 | >= 0 | Seed of the RCS draws. The draw keys are physical IDs, so the same IDs give the same realization. |

#### curf.simulation.rcs.forward_scatter

| Key | Type | Unit | Default | Valid range | Effect |
|---|---|---|---|---|---|
| `targets` | array of object | 1 | required | length >= 1 | Targets with a forward-scatter lobe; IDs are unique and at least one entry is required. Other targets get the base RCS unchanged. |
| `targets[]` | object |  | absent |  | Forward-scatter parameters of one target. |
| `targets[].id` | integer | 1 | required | >= 0 | Target `id` of the point scene. |
| `targets[].silhouette_area_m2` | number | m^2 | required | > 0; finite | Silhouette area A of the target. |

#### curf.simulation.scene.array

| Key | Type | Unit | Default | Valid range | Effect |
|---|---|---|---|---|---|
| `rx_offsets_body_m` | array of array[3] of number | m | required | 1..64 elements | Receive element offsets [x, y, z] in the platform body frame, one signal channel per element. |
| `tx_offsets_body_m` | array of array[3] of number | m | [[0, 0, 0]] | 1..64 elements | Transmit phase centers in the platform body frame. Multiple rows require a dechirped timeline with a TDM firing sequence or DDM phase codes. |

#### curf.simulation.scattering.points

No parameters.

### Platform models

#### curf.simulation.platform.linear

| Key | Type | Unit | Default | Valid range | Effect |
|---|---|---|---|---|---|
| `entity_id` | integer | 1 | 1 | >= 1 | Entity ID of the body (matched by `kinematics_entity` of scene targets). |
| `reference_epoch_gps_ns` | integer | ns | 0 |  | Reference epoch; position advances by velocity times the time since it. |
| `position_m` | array[3] of number | m | required |  | Position [x, y, z] in the scene frame at the reference epoch. |
| `velocity_m_s` | array[3] of number | m/s | [0, 0, 0] (static) |  | Constant velocity. |
| `attitude` | array[4] of number | 1 | [1, 0, 0, 0] | quaternion [w, x, y, z], norm within 1e-3 of 1 | Body-to-scene attitude, scaled to unit norm. The angular velocity is zero. |

#### curf.simulation.platform.sampled

| Key | Type | Unit | Default | Valid range | Effect |
|---|---|---|---|---|---|
| `entity_id` | integer | 1 | 1 | >= 1 | Entity ID of the body (matched by `kinematics_entity` of scene targets). |
| `epoch_gps_ns` | integer | ns | required |  | Absolute GPS reference epoch in signed 64-bit nanoseconds. |
| `times_s` | array of number | s | required | length >= 1; strictly increasing | Knot times relative to `epoch_gps_ns`. A query at a knot returns the authored row exactly; queries outside the knots fail (no extrapolation). |
| `positions_m` | array of array[3] of number | m | required | length >= 1 | Position rows [x, y, z], one per knot; cubic Hermite between knots with analytic velocity. Attitude uses shortest-arc SLERP with constant angular velocity on each interval. |
| `velocities_m_s` | array of array[3] of number | m/s | centered differences of the positions (one-sided at the ends); zero with one knot | length >= 1 | Velocity rows, one per knot. |
| `attitudes` | array of array[4] of number | 1 | identity | length >= 1; each row's norm within 1e-3 of 1 | Attitude quaternion rows [w, x, y, z], one per knot, scaled to unit norm. |
| `knot_capacity` | integer | 1 | knot count | >= 1; <= 2147483647; at least the knot count | Knots reserved at prepare, 112 bytes each (time, position, velocity, attitude and interval rate). Capacity beyond the authored knots is first checked against what the run's host pool has left of its budget, and refused with `work_limit` when it does not fit. The check guards against absurd values; it is not a reservation: the knots come from the C++ heap and nothing is drawn from the pool, so several sampled models can each pass while together they exceed the budget. A re-arm may replace the knots with up to this many (`DwellUpdate::motions`, `IKnotMotion`); replacement checks the new knots as construction does and allocates nothing. |

#### curf.simulation.platform.track

The parameters are a tagged union selected by `kind`; the keys `entity_id` (default 1) and `reference_epoch_gps_ns` (default 0, ns) apply to every kind.


**Branch `kind: stationary`.** Stationary track.

| Key | Type | Unit | Default | Valid range | Effect |
|---|---|---|---|---|---|
| `entity_id` | integer | 1 | 1 | >= 1 | Entity ID of the body (matched by `kinematics_entity` of scene targets). |
| `reference_epoch_gps_ns` | integer | ns | 0 |  | Absolute GPS reference epoch in signed 64-bit nanoseconds. |
| `kind` | string |  | required | one of `stationary` | Fixed position and heading. |
| `position_m` | array[3] of number | m | required |  | Position [x, y, z] in the scene frame at the reference epoch. |
| `heading_rad` | number | rad | 0 | finite | Course heading at the reference epoch, radians counterclockwise from scene +X. |

**Branch `kind: constant_velocity`.** Straight track.

| Key | Type | Unit | Default | Valid range | Effect |
|---|---|---|---|---|---|
| `entity_id` | integer | 1 | 1 | >= 1 | Entity ID of the body (matched by `kinematics_entity` of scene targets). |
| `reference_epoch_gps_ns` | integer | ns | 0 |  | Absolute GPS reference epoch in signed 64-bit nanoseconds. |
| `kind` | string |  | required | one of `constant_velocity` | Straight line at speed_m_s along heading_rad. |
| `position_m` | array[3] of number | m | required |  | Position [x, y, z] in the scene frame at the reference epoch. |
| `heading_rad` | number | rad | 0 | finite | Course heading at the reference epoch, radians counterclockwise from scene +X. |
| `speed_m_s` | number | m/s | required | >= 0; finite | Speed along the course in meters per second. |

**Branch `kind: constant_turn_rate`.** Constant-turn-rate track.

| Key | Type | Unit | Default | Valid range | Effect |
|---|---|---|---|---|---|
| `entity_id` | integer | 1 | 1 | >= 1 | Entity ID of the body (matched by `kinematics_entity` of scene targets). |
| `reference_epoch_gps_ns` | integer | ns | 0 |  | Absolute GPS reference epoch in signed 64-bit nanoseconds. |
| `kind` | string |  | required | one of `constant_turn_rate` | Circular arc: heading turns at turn_rate_rad_s at constant speed. |
| `position_m` | array[3] of number | m | required |  | Position [x, y, z] in the scene frame at the reference epoch. |
| `heading_rad` | number | rad | 0 | finite | Course heading at the reference epoch, radians counterclockwise from scene +X. |
| `speed_m_s` | number | m/s | required | >= 0; finite | Speed along the course in meters per second. |
| `turn_rate_rad_s` | number | rad/s | required | finite | Signed yaw rate in radians per second; positive turns counterclockwise. |

**Branch `kind: serpentine`.** Serpentine track.

| Key | Type | Unit | Default | Valid range | Effect |
|---|---|---|---|---|---|
| `entity_id` | integer | 1 | 1 | >= 1 | Entity ID of the body (matched by `kinematics_entity` of scene targets). |
| `reference_epoch_gps_ns` | integer | ns | 0 |  | Absolute GPS reference epoch in signed 64-bit nanoseconds. |
| `kind` | string |  | required | one of `serpentine` | Sine weave about the heading_rad course, referenced to t = 0. |
| `position_m` | array[3] of number | m | required |  | Position [x, y, z] in the scene frame at the reference epoch. |
| `heading_rad` | number | rad | 0 | finite | Course heading at the reference epoch, radians counterclockwise from scene +X. |
| `speed_m_s` | number | m/s | required | > 0; finite | Speed along the course in meters per second. |
| `lateral_amplitude_m` | number | m | required | finite | Signed lateral amplitude in meters; positive is to port. |
| `wavelength_m` | number | m | required | > 0; finite | Wavelength of the weave along the course. |
| `phase_rad` | number | rad | 0 | finite | Phase in radians. |


#### curf.simulation.platform.oscillation

| Key | Type | Unit | Default | Valid range | Effect |
|---|---|---|---|---|---|
| `entity_id` | integer | 1 | 1 | >= 1 | Entity ID of the body (matched by `kinematics_entity` of scene targets). |
| `reference_epoch_gps_ns` | integer | ns | 0 |  | Time zero of the sinusoids (seconds from this epoch). |
| `surge` | array of object | 1 | [] (no terms) | 0..64 terms | Sum of sinusoids along a base body axis, in meters. |
| `surge[]` | object |  | absent |  | One term a sin(2 pi t / period_s + phase_rad). |
| `surge[].amplitude_m` | number | m | required | finite | Signed amplitude in meters. |
| `surge[].period_s` | number | s | required | > 0; finite | Period of the term. |
| `surge[].phase_rad` | number | rad | 0 | finite | Phase in radians. |
| `sway` | array of object | 1 | [] (no terms) | 0..64 terms | Sum of sinusoids along a base body axis, in meters. |
| `sway[]` | object |  | absent |  | One term a sin(2 pi t / period_s + phase_rad). |
| `sway[].amplitude_m` | number | m | required | finite | Signed amplitude in meters. |
| `sway[].period_s` | number | s | required | > 0; finite | Period of the term. |
| `sway[].phase_rad` | number | rad | 0 | finite | Phase in radians. |
| `heave` | array of object | 1 | [] (no terms) | 0..64 terms | Sum of sinusoids along a base body axis, in meters. |
| `heave[]` | object |  | absent |  | One term a sin(2 pi t / period_s + phase_rad). |
| `heave[].amplitude_m` | number | m | required | finite | Signed amplitude in meters. |
| `heave[].period_s` | number | s | required | > 0; finite | Period of the term. |
| `heave[].phase_rad` | number | rad | 0 | finite | Phase in radians. |
| `roll` | array of object | 1 | [] (no terms) | 0..64 terms | Sum of sinusoids of a body angle, in radians. |
| `roll[]` | object |  | absent |  | One term a sin(2 pi t / period_s + phase_rad). |
| `roll[].amplitude_rad` | number | rad | required | finite | Signed amplitude in radians. |
| `roll[].period_s` | number | s | required | > 0; finite | Period of the term. |
| `roll[].phase_rad` | number | rad | 0 | finite | Phase in radians. |
| `pitch` | array of object | 1 | [] (no terms) | 0..64 terms | Sum of sinusoids of a body angle, in radians. |
| `pitch[]` | object |  | absent |  | One term a sin(2 pi t / period_s + phase_rad). |
| `pitch[].amplitude_rad` | number | rad | required | finite | Signed amplitude in radians. |
| `pitch[].period_s` | number | s | required | > 0; finite | Period of the term. |
| `pitch[].phase_rad` | number | rad | 0 | finite | Phase in radians. |
| `yaw` | array of object | 1 | [] (no terms) | 0..64 terms | Sum of sinusoids of a body angle, in radians. |
| `yaw[]` | object |  | absent |  | One term a sin(2 pi t / period_s + phase_rad). |
| `yaw[].amplitude_rad` | number | rad | required | finite | Signed amplitude in radians. |
| `yaw[].period_s` | number | s | required | > 0; finite | Period of the term. |
| `yaw[].phase_rad` | number | rad | 0 | finite | Phase in radians. |

#### curf.simulation.platform.seakeeping

| Key | Type | Unit | Default | Valid range | Effect |
|---|---|---|---|---|---|
| `entity_id` | integer | 1 | 1 | >= 1 | Positive entity ID of the moving body. |
| `method` | string |  | `wave_follower` | one of `wave_follower`, `rao` | wave_follower: heave, roll and pitch modes driven by the waterplane's mean height and slopes; rao: the RAO table at rao_path. |
| `hull` | object |  | required |  | The hull in its body frame. |
| `hull.length_m` | number | m | required | > 0; finite | Hull length. |
| `hull.beam_m` | number | m | required | > 0; finite | Hull beam. |
| `hull.draft_m` | number | m | required | > 0; finite | Hull draft. |
| `hull.center_of_gravity_m` | array[3] of number | m | required |  | Center of gravity [x, y, z] in m, in mesh coordinates (those of body.rotation_center_m); z = 0 is the design waterline. |
| `hull.natural_periods_s` | object |  | absent |  | Undamped natural periods; give these or gm_t_m and gm_l_m. |
| `hull.natural_periods_s.heave` | number | s | required | > 0; finite | Undamped natural heave period. |
| `hull.natural_periods_s.roll` | number | s | required | > 0; finite | Undamped natural roll period. |
| `hull.natural_periods_s.pitch` | number | s | required | > 0; finite | Undamped natural pitch period. |
| `hull.gm_t_m` | number | m | none | > 0; finite | Transverse metacentric height. Give both `gm_t_m` and `gm_l_m`, or `natural_periods_s`, exactly one of the two forms; the natural periods are then derived from the GMs. |
| `hull.gm_l_m` | number | m | none | > 0; finite | Longitudinal metacentric height; see `gm_t_m`. |
| `hull.damping_ratio` | object |  | required |  | Modal damping ratios. |
| `hull.damping_ratio.heave` | number | 1 | required | (0, 1); finite | Damping ratio in (0, 1). |
| `hull.damping_ratio.roll` | number | 1 | required | (0, 1); finite | Damping ratio in (0, 1). |
| `hull.damping_ratio.pitch` | number | 1 | required | (0, 1); finite | Damping ratio in (0, 1). |
| `hull.waterplane` | object |  | absent |  | The waterplane rule, centered on the center of gravity. |
| `hull.waterplane.shape` | string |  | rectangle | one of `rectangle`, `ellipse` | Waterplane outline, length_m by beam_m. |
| `hull.waterplane.points` | array[2] of integer | 1 | [64, 16] | each in 2..512 | Gauss-Legendre nodes [along the length, across the beam]. |
| `rao_path` | string |  | none |  | Path of a `curf.rao` JSON file. Required with `method: rao`, refused with `wave_follower`. |
| `step_s` | number | s | 0.05 | > 0; finite | Response table step. |
| `diagnostics` | boolean |  | false |  | Log a summary of the response table. |

A scenario writes this model as a `kinematics` entry with `type: seakeeping` and `base: <name>`;
the expander binds its `sea` slot to the base sea `sea` and its `timeline` slot, and a platform,
targets and meshes ride it ([scenario reference](../scenario.md#kinematics)).
`curf::Simulator` offers it as `MotionKind::seakeeping`
([ship motion](../simulator-config.md#ship-motion-setup-checks)).

### Radio models

#### curf.simulation.timeline

The parameters are a tagged union selected by `domain`.


**Branch `domain: fast_time`.** Fast-time collection, source identities and sampling axes in seconds. Exactly one of explicit pulse_times_s or generated timing, and exactly one of transmission_ids or timing.first_transmission_id (explicit times need the list); the factory enforces both.

| Key | Type | Unit | Default | Valid range | Effect |
|---|---|---|---|---|---|
| `collection_id` | integer | 1 | required | >= 1 | Collection identifier carried by the blocks of this timeline. |
| `first_window` | integer | 1 | required | >= 0 | Global index of receive window 0; window k is `first_window` + k. |
| `epoch_gps_ns` | integer | ns | required |  | Absolute GPS reference epoch in signed 64-bit nanoseconds. |
| `pulse_times_s` | array of number | s | none | length >= 1 | Explicit pulse times. Exactly one of `pulse_times_s` or the generated `timing`; explicit times need `transmission_ids`. |
| `transmission_ids` | array of integer | 1 | none | length >= 1 | Positive, unique transmission IDs, including generated fill pulses first. Exactly one of `transmission_ids` or `timing.first_transmission_id`. |
| `carrier_hz` | number | Hz | required | > 0; <= 1e12; finite | Carrier (RF) frequency. |
| `peak_power_w` | number | W | required | >= 0; <= 3.4e38 (float max); finite | Transmitter peak power in watts. |
| `receiver_id` | integer | 1 | required | >= 0; <= 4294967295 | Receiver ID recorded in the blocks. |
| `transmitter_id` | integer | 1 | required | >= 0; <= 4294967295 | Transmitter ID recorded in the blocks. |
| `tx_phase_ref_id` | integer | 1 | required | >= 0; <= 4294967295 | Transmit phase-reference ID recorded in the blocks. |
| `rx_phase_ref_id` | integer | 1 | required | >= 0; <= 4294967295 | Receive phase-reference ID recorded in the blocks. |
| `waveform_id` | integer | 1 | 0 | 0 only | Waveform ID; the point timeline accepts only waveform 0. |
| `tx_loss` | number | 1 | 1 | >= 1; finite | Transmit power-loss ratio applied to the transmitted power. |
| `domain` | string |  | required | one of `fast_time` | Select the fast-time sampling branch. |
| `sample_count` | integer | 1 | required | >= 1; <= 2147483647 | Fast-time samples per receive window; storage follows configured capacities and budgets. |
| `axis0` | number | s | required | finite | Time of sample 0 after the window's transmission time. |
| `axis_step` | number | s | required | > 0; finite | Fast-time sample interval. |
| `timing` | object |  | absent |  | Generated PD timing; fixed_prf requires only prf_hz, staggered_pri only pri_pattern_s. Independent bounded Philox jitter uses stable transmission IDs; twice the jitter bound must be less than every PRI. Times retain binary64 second precision. Exactly one of first_transmission_id F and the timeline's transmission_ids list gives the IDs: with F, receive window k is F + k and fill row r (time order) is F + pulse_count + r. |
| `timing.mode` | string |  | required | one of `fixed_prf`, `staggered_pri` | Generated PD interval rule. |
| `timing.pulse_count` | integer | 1 | required | >= 1; <= 2147483647 | Number of receive windows. |
| `timing.start_time_s` | number | s | required | finite | Time of receive window 0 relative to `epoch_gps_ns`. |
| `timing.prf_hz` | number | Hz | none | > 0; finite | Pulse repetition frequency; required by `mode: fixed_prf`, refused with `staggered_pri`. |
| `timing.pri_pattern_s` | array of number | s | none | 1..64 values > 0 | Repeating PRI pattern; required by `mode: staggered_pri`. |
| `timing.fill_count` | integer | 1 | 0 | >= 0; <= 2147483647 | Earlier transmissions with no recorded receive window. |
| `timing.jitter_bound_s` | number | s | 0 | >= 0; finite | Bound of the per-transmission time jitter (keyed Philox draws); 0 is no jitter. Twice the bound must be less than every PRI. |
| `timing.jitter_seed` | integer | 1 | 0 | >= 0 | Seed of the jitter draws. |
| `timing.lookback_s` | number | s | 0 | >= 0; finite | Receive history: echoes of transmissions up to this long before a window reach it. Must be > 0 when `fill_count` > 0. |
| `timing.first_transmission_id` | integer | 1 | none | >= 1 | Transmission ID of receive window 0 (window k is F + k). Exactly one of this and `transmission_ids`. |
| `nominal_rx_jones` | array[2] of array[2] of number | 1 | not authored |  | Nominal receive Jones reference as two [real, imaginary] pairs [H, V]; normalized once with its global phase. A polarized antenna needs it authored; a scalar antenna pair needs it absent or H. |
| `geometry` | string |  | `monostatic` | one of `monostatic`, `bistatic` | `monostatic`: one platform transmits and receives. `bistatic`: the schedule stage's `receiver_platform` gives the receive poses and processing reports range sums and range-rate sums. Fast time only. |
| `transmission_id_offset` | integer | 1 | 0 | >= 0; the offset IDs must stay <= 2^63 - 1 | Offset O added to every transmission ID: the authored IDs T (the `transmission_ids` list, or the `first_transmission_id` rule with its fill IDs F + pulse_count + r) run as T + O, as if configured with those IDs. Re-arm j then uses T + O + j max(T), with max(T) the largest authored ID, fills included (after a re-arm whose parameters replaced T, T + O plus the sum of the earlier collections' max(T)). A pipeline configured for dwell k of a sequence sets `collection_id` + k and O = the sum of max(T) of the earlier dwells (k max(T) when the timing is unchanged). Fast time only. |

A re-arm or restage can replace a fast-time timeline's `carrier_hz`, `peak_power_w` and `tx_loss` in place (`DwellUpdate::params`, `IParamUpdate`): the transmit rows of the next blocks and the description every component takes at the collection start carry them. With generated `timing` and no fill pulses or look-back it can also replace the receive layout: `timing.pulse_count`, the PRF or PRI pattern (`mode`, `prf_hz`, `pri_pattern_s`, `start_time_s`), `timing.jitter_bound_s` and `jitter_seed`, the transmission IDs and `axis0`. The timeline keeps answering for the current collection and lays the next one out with the new layout, as a timeline configured with it for that collection would (pulse times, jitter draws and IDs), from its collection start on; a new pulse count needs a memory plan, whose blocks of the prepared shape then cover the new count. The entry is the whole parameter object; its `epoch_gps_ns`, `collection_id` and `transmission_id_offset` are ignored (the re-arm or restage sets the collection's identity), and any other difference (the sample count and step, fills and look-back, explicit pulse times, the domain, ...) is refused with `not_supported` ([collection and re-arm](../../../how-to/simulation/plugins/support-rearm.md#replaceable-parameters)). Parameter entries need every stage of the pipeline to follow parameter replacement (`IParamUpdateStage`, which the four simulation stages implement), so a pipeline with processing or writer stages refuses them ([stages and parameter replacement](../../../how-to/simulation/plugins/support-rearm.md#stages-and-parameter-replacement)). Each collection start reports how far the transmission IDs moved from the configured ones (`CollectionStart::transmission_id_shift`: the sum of the earlier collections' max(T), j max(T) at re-arm j while T is unchanged), or `kUnknownTransmissionIdShift` for a collection whose authored IDs a replacement changed.

**Branch `domain: fd_stepped`.** Stepped-frequency collection, source identities, frequency axes and scene SRP rows. Exactly one of explicit pulse_times_s or strict fixed timing, and exactly one of transmission_ids or timing.first_transmission_id (explicit times need the list); the factory enforces both.

| Key | Type | Unit | Default | Valid range | Effect |
|---|---|---|---|---|---|
| `collection_id` | integer | 1 | required | >= 1 | Collection identifier carried by the blocks of this timeline. |
| `first_window` | integer | 1 | required | >= 0 | Global index of receive window 0; window k is `first_window` + k. |
| `epoch_gps_ns` | integer | ns | required |  | Absolute GPS reference epoch in signed 64-bit nanoseconds. |
| `pulse_times_s` | array of number | s | none | length >= 1 | Explicit pulse times. Exactly one of `pulse_times_s` or the generated `timing`; explicit times need `transmission_ids`. |
| `transmission_ids` | array of integer | 1 | none | length >= 1 | Positive, unique transmission IDs, including generated fill pulses first. Exactly one of `transmission_ids` or `timing.first_transmission_id`. |
| `carrier_hz` | number | Hz | required | > 0; <= 1e12; finite | Carrier (RF) frequency; the stepped samples are RF frequencies `axis0` + k `axis_step`. |
| `peak_power_w` | number | W | required | >= 0; <= 3.4e38 (float max); finite | Transmitter peak power in watts. |
| `receiver_id` | integer | 1 | required | >= 0; <= 4294967295 | Receiver ID recorded in the blocks. |
| `transmitter_id` | integer | 1 | required | >= 0; <= 4294967295 | Transmitter ID recorded in the blocks. |
| `tx_phase_ref_id` | integer | 1 | required | >= 0; <= 4294967295 | Transmit phase-reference ID recorded in the blocks. |
| `rx_phase_ref_id` | integer | 1 | required | >= 0; <= 4294967295 | Receive phase-reference ID recorded in the blocks. |
| `waveform_id` | integer | 1 | 0 | 0 only | Waveform ID; the point timeline accepts only waveform 0. |
| `tx_loss` | number | 1 | 1 | >= 1; finite | Transmit power-loss ratio applied to the transmitted power. |
| `domain` | string |  | required | one of `fd_stepped` | Select the stepped-frequency sampling branch. |
| `sample_count` | integer | 1 | required | >= 1; <= 2147483647 | Stepped-frequency samples per receive window. |
| `axis0` | number | Hz | required | > 0; finite | RF frequency of sample 0. |
| `axis_step` | number | Hz | required | > 0; finite | Frequency step between samples. |
| `srp_scene_m` | array of array[3] of number | m | required | length >= 1 | Scene-frame position or SRP rows, with the row count checked against the timeline. |
| `sar_afdop` | array of number | 1 | required | length >= 1 | Authored FD Doppler ratios; one value broadcasts, otherwise one per pulse. |
| `sar_toa1_s` | array of number | s | required | length >= 1 | Authored lower FD residual-delay support; one value or one per pulse. |
| `sar_toa2_s` | array of number | s | required | length >= 1 | Authored upper FD residual-delay support; one value or one per pulse. |
| `timing` | object |  | absent |  | Strict fixed-PRF FD/path timing: finite positive PRI, representable strictly increasing binary64 knots start_time_s + i*(1/prf_hz), and a finite next terminal edge. No staggered PRI, fills, look-back or jitter keys. Exactly one of first_transmission_id F (window k is F + k) and the timeline's transmission_ids list gives the IDs. |
| `timing.mode` | string |  | required | one of `fixed_prf` | Fixed pulse repetition rate. |
| `timing.pulse_count` | integer | 1 | required | >= 1; <= 2147483647 | Number of receive windows. |
| `timing.start_time_s` | number | s | required | finite | Time of receive window 0 relative to `epoch_gps_ns`. |
| `timing.prf_hz` | number | Hz | required | > 0; finite | Pulse repetition frequency. |
| `timing.first_transmission_id` | integer | 1 | none | >= 1 | Transmission ID of receive window 0 (window k is F + k). Exactly one of this and `transmission_ids`. |
| `nominal_rx_jones` | array[2] of array[2] of number | 1 | not authored |  | Nominal receive Jones reference as two [real, imaginary] pairs [H, V]; normalized once with its global phase. A polarized antenna needs it authored; a scalar antenna pair needs it absent or H. |
| `geometry` | string |  | `monostatic` | one of `monostatic` | One platform transmits and receives. `bistatic` is supported in fast time only; the schema of this branch refuses it. |

**Branch `domain: dechirped`.** Dechirped FMCW collection: carrier_hz is the RF start frequency, axis0 the first ADC time after each ramp start and axis_step the ADC interval in seconds. Binds its FMCW waveform: models: {waveform: <name>}.

| Key | Type | Unit | Default | Valid range | Effect |
|---|---|---|---|---|---|
| `collection_id` | integer | 1 | required | >= 1 | Collection identifier carried by the blocks of this timeline. |
| `first_window` | integer | 1 | required | >= 0 | Global index of receive window 0; window k is `first_window` + k. |
| `epoch_gps_ns` | integer | ns | required |  | Absolute GPS reference epoch in signed 64-bit nanoseconds. |
| `carrier_hz` | number | Hz | required | > 0; <= 1e12; finite | RF start frequency of each ramp. |
| `peak_power_w` | number | W | required | >= 0; <= 3.4e38 (float max); finite | Transmitter peak power in watts. |
| `receiver_id` | integer | 1 | required | >= 0; <= 4294967295 | Receiver ID recorded in the blocks. |
| `transmitter_id` | integer | 1 | required | >= 0; <= 4294967295 | Transmitter ID recorded in the blocks. |
| `tx_phase_ref_id` | integer | 1 | required | >= 0; <= 4294967295 | Transmit phase-reference ID recorded in the blocks. |
| `rx_phase_ref_id` | integer | 1 | required | >= 0; <= 4294967295 | Receive phase-reference ID recorded in the blocks. |
| `waveform_id` | integer | 1 | 0 | 0 only | Waveform ID; the point timeline accepts only waveform 0. |
| `tx_loss` | number | 1 | 1 | >= 1; finite | Transmit power-loss ratio applied to the transmitted power. |
| `domain` | string |  | required | one of `dechirped` | Select the dechirped FMCW sampling branch. |
| `sample_count` | integer | 1 | required | >= 1; <= 2147483647 | Fast-time samples per receive window; storage follows configured capacities and budgets. |
| `axis0` | number | s | required | >= 0; finite | First ADC time after each ramp start. Every ADC sample lies within the ramp support [0, L): before the ramp start no echo of it has arrived, so the schema refuses a negative value, and the last sample `axis0` + (`sample_count` − 1) `axis_step` must come before the ramp's end L, past which the LO law would be extrapolated (refused when the waveform binds, which `--validate` does). |
| `axis_step` | number | s | required | > 0; finite | ADC sample interval. |
| `fmcw` | object |  | required |  | FMCW ramp schedule. The bound waveform gives each ramp's support and law. Sawtooth ramps start every interval_s (ramp plus idle); with a two-law (triangle) waveform each up/down pair spans sweep_interval_s on the authoring grid, or exactly two ramps. Every declared ramp from first_window on is one receive window; ramp IDs are transmission IDs. |
| `fmcw.first_ramp_id` | integer | 1 | required | >= 0 | Ramp ID (transmission ID) of the first declared ramp. |
| `fmcw.ramp_count` | integer | 1 | required | >= 1; <= 2147483647 | Number of declared ramps from first_ramp_id. |
| `fmcw.origin_s` | number | s | 0 | finite | Start time of ramp `first_ramp_id` relative to `epoch_gps_ns`. |
| `fmcw.interval_s` | number | s | none | >= 0; finite; at least the ramp duration | Sawtooth ramps only: start-to-start interval (ramp plus idle), required for a sawtooth; not used for a triangle. |
| `fmcw.sweep_interval_s` | number | s | none | > 0; finite; at least two ramp durations | Triangle only: span of one up/down pair on the authoring grid; without it a triangle pair is exactly two ramps. Refused for a sawtooth. |
| `fmcw.history_ramps` | integer | 1 | 0 | >= 0; <= 2147483647 | Earlier declared ramps whose echoes reach each receive window. |
| `fmcw.tx_sequence` | array of integer | 1 | [0] | 1..4096 elements, each >= 0 | Time-division transmit antennas: ramp k (counted from `first_ramp_id`) transmits from antenna `tx_sequence[k mod length]`, an index into the array's `tx_offsets_body_m`, written as the transmission's `tx_config_id`. `ramp_count` must be a whole number of repetitions. Ramp timing does not depend on the antenna. |
| `nominal_rx_jones` | array[2] of array[2] of number | 1 | not authored |  | Nominal receive Jones reference as two [real, imaginary] pairs [H, V]; normalized once with its global phase. A polarized antenna needs it authored; a scalar antenna pair needs it absent or H. |
| `geometry` | string |  | `monostatic` | one of `monostatic` | One platform transmits and receives. `bistatic` is supported in fast time only; the schema of this branch refuses it. |


#### curf.simulation.waveform.pulsed

The parameters are a tagged union selected by `family`. `phase_policy: reset` is the only value and resets the baseband phase at each pulse.

The model implements `IParamUpdate` ([collection and re-arm](../../../how-to/simulation/plugins/support-rearm.md#replaceable-parameters)): a re-arm or restage may replace every parameter of the configured family whose tables keep their size, a code of up to `chip_capacity` chips (another `chips` count, `chip_count`, `code` or `sequence_index`) and a stepped-FM pulse of the configured `num_steps` included. Another family, another `chip_capacity` and another `num_steps` are refused (`not_supported`), a longer code with `work_limit`. The new host form applies at once and the device tables are rewritten at the next collection start; the synthesize stage takes the new form there.


**Branch `family: lfm`.** Unit-power pulsed LFM waveform defined by duration and swept bandwidth.

| Key | Type | Unit | Default | Valid range | Effect |
|---|---|---|---|---|---|
| `family` | string |  | required | one of `lfm` | Select a pulsed linear-frequency-modulated envelope. |
| `duration` | number | s | required | > 0; finite | Pulse duration. |
| `bandwidth` | number | Hz | required | finite | Swept bandwidth (signed: negative sweeps down). |
| `phase_policy` | string |  | reset | one of `reset` | Reset baseband waveform phase at each pulse. |

**Branch `family: gaussian`.** Unit-peak Gaussian waveform defined by sigma and support in multiples of sigma.

| Key | Type | Unit | Default | Valid range | Effect |
|---|---|---|---|---|---|
| `family` | string |  | required | one of `gaussian` | Select a Gaussian envelope with bounded support. |
| `sigma` | number | s | required | > 0; finite | Gaussian standard deviation in time. |
| `support_sigma` | number | 1 | required | > 0; <= 8 | Half-width of the support in multiples of `sigma`. |
| `phase_policy` | string |  | reset | one of `reset` | Reset baseband waveform phase at each pulse. |

**Branch `family: rectangular`.** Unit-power rectangular waveform with an explicit local support origin.

| Key | Type | Unit | Default | Valid range | Effect |
|---|---|---|---|---|---|
| `family` | string |  | required | one of `rectangular` | Select a rectangular envelope with an explicit support origin. |
| `duration` | number | s | required | > 0; finite | Pulse duration. |
| `support_origin` | number | s | required | finite | Start of the pulse support relative to the transmission time. |
| `phase_policy` | string |  | reset | one of `reset` | Reset baseband waveform phase at each pulse. |

**Branch `family: ideal_fd`.** Ideal frequency-domain waveform with unit spectrum and declared unit-power pulse energy.

| Key | Type | Unit | Default | Valid range | Effect |
|---|---|---|---|---|---|
| `family` | string |  | required | one of `ideal_fd` | Select the ideal post-match frequency-domain waveform. |
| `pulse_energy` | number | s | required | > 0; finite | Declared pulse energy in s (unit-power normalization). |
| `phase_policy` | string |  | reset | one of `reset` | Reset baseband waveform phase at each pulse. |

**Branch `family: barker13`.** Fixed Barker-13 signs +++++--++-+-+ with positive chip duration in seconds, explicit half-open support and duration/energy 13 times chip_duration.

| Key | Type | Unit | Default | Valid range | Effect |
|---|---|---|---|---|---|
| `family` | string |  | required | one of `barker13` | Select the fixed unit-power Barker-13 phase code. |
| `chip_duration` | number | s | required | > 0; finite | Chip duration. |
| `support_origin` | number | s | required | finite | Start of the pulse support relative to the transmission time. |
| `phase_policy` | string |  | reset | one of `reset` | Reset baseband waveform phase at each pulse. |
| `chip_capacity` | integer | 1 | the code's chip count | >= the chip count; <= 2147483647 | Chips the device table reserves at prepare (24 bytes each: the chip and its boundary, charged to the device budget); a re-arm may replace the parameters with a code of up to this many chips (`DwellUpdate::params`). |

**Branch `family: phase_code`.** Variable-length normalized unit-magnitude complex chips with positive chip duration in seconds; duration and pulse energy are chip count times chip_duration.

| Key | Type | Unit | Default | Valid range | Effect |
|---|---|---|---|---|---|
| `family` | string |  | required | one of `phase_code` | Select a variable-length authored unit-magnitude phase code. |
| `chip_duration` | number | s | required | > 0; finite | Chip duration. |
| `support_origin` | number | s | required | finite | Start of the pulse support relative to the transmission time. |
| `chips` | array of array[2] of number | 1 | required | length >= 1 | Nonempty ordered unit-power complex chips; storage is sized at setup. Configuration parser limits and runtime memory budgets apply. |
| `phase_policy` | string |  | reset | one of `reset` | Reset baseband waveform phase at each pulse. |
| `chip_capacity` | integer | 1 | the code's chip count | >= the chip count; <= 2147483647 | Chips the device table reserves at prepare (24 bytes each: the chip and its boundary, charged to the device budget); a re-arm may replace the parameters with a code of up to this many chips (`DwellUpdate::params`). |

**Branch `family: barker`.** Exact named Barker signs with positive chip duration in seconds and half-open support; duration/energy is chip_count times chip_duration.

| Key | Type | Unit | Default | Valid range | Effect |
|---|---|---|---|---|---|
| `family` | string |  | required | one of `barker` | Select a named Barker code with an exact supported length. |
| `chip_count` | integer | 1 | required | one of `2`, `3`, `4`, `5`, `7`, `11`, `13` | Exact supported Barker chip count: 2, 3, 4, 5, 7, 11 or 13. |
| `chip_duration` | number | s | required | > 0; finite | Chip duration. |
| `support_origin` | number | s | required | finite | Start of the pulse support relative to the transmission time. |
| `phase_policy` | string |  | reset | one of `reset` | Reset baseband waveform phase at each pulse. |
| `maximum_setup_bytes` | integer | 1 | 9223372036854775807 | >= 0 | Requested host chip-plus-edge payload budget in bytes; excludes vector overhead and independently budgeted runtime device storage. |
| `chip_capacity` | integer | 1 | the code's chip count | >= the chip count; <= 2147483647 | Chips the device table reserves at prepare (24 bytes each: the chip and its boundary, charged to the device budget); a re-arm may replace the parameters with a code of up to this many chips (`DwellUpdate::params`). |

**Branch `family: polyphase`.** Named Frank/P1/P2/P3/P4/Zadoff–Chu code generation. Frank and P1–P4 use their literal binary64 phases. Zadoff–Chu reduces its integer phase numerator modulo twice the code length before evaluating sine and cosine, using the same generator as the checked SDK. Chip magnitude is one to floating-point rounding. Duration/energy is chip_count times chip_duration in seconds.

| Key | Type | Unit | Default | Valid range | Effect |
|---|---|---|---|---|---|
| `family` | string |  | required | one of `polyphase` | Select setup-generated Frank, P1, P2, P3, P4 or Zadoff-Chu chips. |
| `code` | string |  | required | one of `frank`, `p1`, `p2`, `p3`, `p4`, `zadoff_chu` | Named unit-power phase code with exp(+i*phase) chips. |
| `chip_count` | integer | 1 | required | >= 1; <= 2147483647 | Positive chip count representable by the int32 chip view. Frank/P1/P2 require a square count and P2 an even square side. Setup and runtime memory budgets also apply. |
| `chip_duration` | number | s | required | > 0; finite | Chip duration. |
| `support_origin` | number | s | required | finite | Start of the pulse support relative to the transmission time. |
| `phase_policy` | string |  | reset | one of `reset` | Reset baseband waveform phase at each pulse. |
| `sequence_index` | integer | 1 | 1 |  | Signed Zadoff-Chu root with gcd(abs(root), chip_count) equal to one; ignored for other polyphase codes. |
| `maximum_setup_bytes` | integer | 1 | 9223372036854775807 | >= 0 | Requested host chip-plus-edge payload budget in bytes; excludes vector overhead and independently budgeted runtime device storage. |
| `chip_capacity` | integer | 1 | the code's chip count | >= the chip count; <= 2147483647 | Chips the device table reserves at prepare (24 bytes each: the chip and its boundary, charged to the device budget); a re-arm may replace the parameters with a code of up to this many chips (`DwellUpdate::params`). |

**Branch `family: stepped_fm`.** Unit-power time-domain stepped FM. Round step_duration_s*sample_rate_hz with ties to even; actual support is num_steps*samples_per_step/sample_rate_hz. Each step resets phase, and its signed baseband frequency must be within inclusive Nyquist bounds.

| Key | Type | Unit | Default | Valid range | Effect |
|---|---|---|---|---|---|
| `family` | string |  | required | one of `stepped_fm` | Select a time-domain stepped-frequency pulse with reset phase per step. |
| `sample_rate_hz` | number | Hz | required | > 0; finite | Sample rate of the step grid; each step lasts round(`step_duration_s` x `sample_rate_hz`) samples (ties to even). |
| `num_steps` | integer | 1 | required | >= 1 | Positive frequency-step count. Setup checks sample/edge integer products, host storage and representable physical boundaries. |
| `step_duration_s` | number | s | required | > 0; finite | Requested duration of one step. |
| `frequency_step_hz` | number | Hz | required | finite | Frequency increment between steps. |
| `start_frequency_hz` | number | Hz | 0 | finite | Baseband frequency of step 0. |
| `frequency_offset_hz` | number | Hz | 0 | finite | Offset added to every step frequency: f_k = start + k step + offset. |
| `phase_policy` | string |  | reset | one of `reset` | Reset baseband waveform phase at each pulse. |
| `maximum_setup_bytes` | integer | 1 | 9223372036854775807 | >= 0 | Host frequency-plus-edge payload budget in bytes: 16*num_steps+8. Excludes old retained storage, vector overhead and runtime pool bytes. |


#### curf.simulation.waveform.fmcw

| Key | Type | Unit | Default | Valid range | Effect |
|---|---|---|---|---|---|
| `sweep` | string |  | required | one of `up`, `down`, `triangle` | Up or down sawtooth ramps with matching signed slope, or triangle up/down pairs with positive slope. |
| `slope_hz_per_s` | number | Hz/s | required | finite; > 0 for `up` and `triangle`, < 0 for `down` | Signed chirp slope. |
| `ramp_duration_s` | number | s | required | > 0; finite | Nominal ramp duration T. A triangle rounds it to a whole number of authoring samples. |
| `author_sample_rate_hz` | number | Hz | none in the schema; 0 when absent (`src/simulator/plugins/simulation/radio/fmcw_waveform.cpp`) | finite; > 0 for `triangle`; 0 or absent for `up` and `down` (the schema states >= 0) | Sample rate of the authoring grid of a triangle ramp; a triangle samples each ramp on it. |

#### curf.simulation.antenna.isotropic

Every antenna type (isotropic, analytic, polarized, table) can replace its `pattern_to_body` at a re-arm (`DwellUpdate::params`, `IParamUpdate`); new parameters that differ in anything else are refused with `not_supported`, and a table keeps the grid it loaded ([collection and re-arm](../../../how-to/simulation/plugins/support-rearm.md#replaceable-parameters)). The isotropic type does not read the mounting.

| Key | Type | Unit | Default | Valid range | Effect |
|---|---|---|---|---|---|
| `power_gain` | number | 1 | 1 | >= 0; finite | Linear antenna power-gain ratio. |

#### curf.simulation.antenna.analytic

The parameters are a tagged union selected by `family`. The pattern is finite and defined in the front hemisphere only. A `pattern_to_body` that rolls or pitches the pattern (a rotation other than the identity with a nonzero x or y component) tilts its H axis and gives a cross-polar V component, so the antenna then reports itself polarized (`Antenna::capabilities` in `src/simulator/plugins/simulation/radio/antenna.cpp`) and the scatter stage needs an authored `nominal_rx_jones` on the timeline. A yaw-only mount keeps it scalar.


**Branch `family: gaussian`.** Fixed HH Gaussian; widths are full one-way half-power beamwidths.

| Key | Type | Unit | Default | Valid range | Effect |
|---|---|---|---|---|---|
| `family` | string |  | required | one of `gaussian` | Gaussian voltage pattern. |
| `az_beamwidth_rad` | number | rad | required | > 0; finite | Full one-way half-power beamwidth. |
| `el_beamwidth_rad` | number | rad | required | > 0; finite | Full one-way half-power beamwidth. |
| `power_gain` | number | 1 | 1 | >= 0; finite | Linear antenna power-gain ratio. |
| `pattern_to_body` | array[4] of number | 1 | [1, 0, 0, 0] | norm within 1e-3 of 1 | Scalar-first active unit quaternion rotating pattern vectors into body; scaled to unit norm. |

**Branch `family: sinc`.** Fixed HH product of signed sinc_pi cuts; angles are first-null half-angles.

| Key | Type | Unit | Default | Valid range | Effect |
|---|---|---|---|---|---|
| `family` | string |  | required | one of `sinc` | Signed sinc voltage pattern. |
| `az_null_rad` | number | rad | required | > 0; finite | First-null half-angle. |
| `el_null_rad` | number | rad | required | > 0; finite | First-null half-angle. |
| `power_gain` | number | 1 | 1 | >= 0; finite | Linear antenna power-gain ratio. |
| `pattern_to_body` | array[4] of number | 1 | [1, 0, 0, 0] | norm within 1e-3 of 1 | Scalar-first active unit quaternion rotating pattern vectors into body; scaled to unit norm. |

**Branch `family: cos_n`.** Fixed HH product of azimuth and elevation cos-power voltage cuts.

| Key | Type | Unit | Default | Valid range | Effect |
|---|---|---|---|---|---|
| `family` | string |  | required | one of `cos_n` | Cos-power voltage pattern. |
| `az_exponent` | number | 1 | required | >= 0; finite | Voltage exponent of the cos-power cut. |
| `el_exponent` | number | 1 | required | >= 0; finite | Voltage exponent of the cos-power cut. |
| `power_gain` | number | 1 | 1 | >= 0; finite | Linear antenna power-gain ratio. |
| `pattern_to_body` | array[4] of number | 1 | [1, 0, 0, 0] | norm within 1e-3 of 1 | Scalar-first active unit quaternion rotating pattern vectors into body; scaled to unit norm. |


#### curf.simulation.antenna.polarized

The parameters are a tagged union selected by `family`; every family also needs a `polarization` (a tagged union selected by `kind`: `H`, `V`, `RHC`, `LHC`, `slant` with `angle_rad`, or `explicit` with `jones`), `power_gain` (default 1) and `pattern_to_body` (default [1, 0, 0, 0]). A scatter stage with a polarized antenna needs a timeline with an authored `nominal_rx_jones`.

| Family | Required keys | Optional keys |
|---|---|---|
| `isotropic` | `family`, `polarization` | `power_gain`, `pattern_to_body` |
| `gaussian` | `family`, `az_beamwidth_rad`, `el_beamwidth_rad` (> 0, rad, full one-way half-power widths), `polarization` | `power_gain`, `pattern_to_body` |
| `sinc` | `family`, `az_null_rad`, `el_null_rad` (> 0, rad, first-null half-angles), `polarization` | `power_gain`, `pattern_to_body` |
| `cos_n` | `family`, `az_exponent`, `el_exponent` (>= 0, 1, voltage exponents), `polarization` | `power_gain`, `pattern_to_body` |

| Key | Type | Unit | Default | Valid range | Effect |
|---|---|---|---|---|---|
| `polarization.kind` | string | | required | one of `H`, `V`, `RHC`, `LHC`, `slant`, `explicit` | Local unit Jones vector for the exp(+j omega t) convention. `RHC` is [H - jV] / sqrt(2) and `LHC` is [H + jV] / sqrt(2), the IEEE Std 145 senses on the pattern basis H = normalize(z x d), V = d x H with d the outgoing direction; `slant` is cos(angle) H + sin(angle) V. |
| `polarization.angle_rad` | number | rad | required with `slant` | finite | Linear polarization angle. |
| `polarization.jones` | array[2] of array[2] of number | 1 | required with `explicit` | finite, nonzero | Local [H, V] complex pairs [[H.real, H.imag], [V.real, V.imag]]; normalized once with a scaled norm, authored global phase kept. |
| `power_gain` | number | 1 | 1 | >= 0 | Linear antenna power-gain ratio. |
| `pattern_to_body` | array[4] of number | 1 | [1, 0, 0, 0] | quaternion [w, x, y, z], norm within 1e-3 of 1 | Rotation of pattern vectors into the body frame; scaled to unit norm. |

#### curf.simulation.antenna.table

| Key | Type | Unit | Default | Valid range | Effect |
|---|---|---|---|---|---|
| `coordinate_system` | string |  | required | one of `az_el` | Azimuth/elevation in radians. |
| `field_unit` | string |  | required | one of `sqrt_gain` | Complex voltage in square-root gain units. |
| `reference_frequency_hz` | number | Hz | required | >= 1; <= 1000000000000; finite | Calibration frequency in hertz. |
| `table_path` | string |  | none |  | Path of a curf.antenna_table JSON file holding azimuth_rad, elevation_rad, field_h and field_v. Give either this or those four fields inline. |
| `azimuth_count` | integer |  | none | >= 2; <= 4096 | Node count of one axis of a grid loaded as arrays (IAntennaTable::load_table). Give both counts instead of table_path and the inline grid. |
| `elevation_count` | integer |  | none | >= 2; <= 4096 | Node count of one axis of a grid loaded as arrays (IAntennaTable::load_table). Give both counts instead of table_path and the inline grid. |
| `azimuth_rad` | array of number | rad | none | length >= 2; length <= 4096 | Strictly increasing azimuth nodes. Inline grid only. |
| `elevation_rad` | array of number | rad | none | length >= 2; length <= 4096 | Strictly increasing elevation nodes. Inline grid only. |
| `field_h` | array of array of array[2] of number | 1 | none | 2..4096 rows; shape [elevation nodes][azimuth nodes][2] | Complex field [elevation][azimuth][real,imag]. Inline grid only. |
| `field_v` | array of array of array[2] of number | 1 | none | 2..4096 rows; shape [elevation nodes][azimuth nodes][2] | Complex field [elevation][azimuth][real,imag]. Inline grid only. |
| `outside` | object |  | required |  | Constant field outside the closed angular grid. |
| `outside.kind` | string |  | required | one of `constant` | Constant complex outside field. |
| `outside.h` | array[2] of number | 1 | required |  | Complex [real,imag]. |
| `outside.v` | array[2] of number | 1 | required |  | Complex [real,imag]. |
| `phase_center_body_m` | array[3] of number | m | required |  | Three zero phase-center coordinates. |
| `power_gain` | number | 1 | 1 | >= 0; <= 1000000000000; finite | Linear overall power gain. |
| `pattern_to_body` | array[4] of number | 1 | [1, 0, 0, 0] | norm within 1e-3 of 1 | Scalar-first active unit quaternion rotating pattern vectors into body; scaled to unit norm. |

#### curf.simulation.propagation.vacuum

No parameters.

#### curf.simulation.propagation.constant_loss

| Key | Type | Unit | Default | Valid range | Effect |
|---|---|---|---|---|---|
| `one_way_power_loss` | number | 1 | required | >= 1; finite | Constant one-way power-loss ratio, applied on each leg: an echo's power is divided by its square. |

### Receiver effects

In the order that does not break an effect's meaning: gate, thermal noise, phase error, gain, IQ imbalance, DC offset, correction, blank. The stage chains each effect's `describe()` at composition and rejects an order that breaks an effect: a gate after noise, DC, blanking or another gate; noise or DC after blanking; a second blank; IQ imbalance after a non-identity IQ imbalance or on non-circular noise. Outside dechirped FMCW, `phase_error` needs transmission IDs >= 1. Gate, IQ imbalance, DC offset and blank apply to the time domains only.

#### curf.simulation.receiver.gate

| Key | Type | Unit | Default | Valid range | Effect |
|---|---|---|---|---|---|
| `receive_gate_s` | array[2] of number | s | required |  | Finite nonempty half-open [begin,end] seconds from the receive-window reference. |

#### curf.simulation.receiver.thermal_noise

| Key | Type | Unit | Default | Valid range | Effect |
|---|---|---|---|---|---|
| `system_loss` | number | 1 | 1 | >= 1; finite | System power-loss ratio; scales the signal, so the SNR falls by it. |
| `noise` | one of |  | required | one object per `mode` | Strict receiver noise selection. |
| `noise<0>` | object |  | absent |  | No noise; loss only. |
| `noise<0>.mode` | string |  | required | one of `off` | No noise. |
| `noise<1>` | object |  | absent |  | Hardware noise of power k T F B. Time domains: B is `noise_bandwidth_hz`, else the signal sample rate. Stepped FD: B is the signal's noise bandwidth and `noise_bandwidth_hz` is refused. |
| `noise<1>.mode` | string |  | required | one of `hardware` | SI kTF noise. |
| `noise<1>.temperature_k` | number | K | 290 | >= 0; finite | Noise temperature T; 0 turns the noise off. |
| `noise<1>.noise_factor` | number | 1 | 1 | >= 1; finite | Noise factor F (linear). |
| `noise<1>.noise_bandwidth_hz` | number | Hz | the signal sample rate (time domains) | > 0; finite; time domains only | Noise bandwidth B. |
| `noise<2>` | object |  | absent |  | RMS of the complete complex input-referred sample, sqrt(W). |
| `noise<2>.mode` | string |  | required | one of `rms` | Complex RMS noise. |
| `noise<2>.complex_rms_sqrt_w` | number | sqrt(W) | required | >= 0; finite | Complex RMS of the added noise per sample. |

#### curf.simulation.receiver.phase_error

Each window takes the phasor of its nominal transmission ID, the ID the timeline gives it, which includes the timeline's `transmission_id_offset` O. With an offset, `transmission_ids` or `first_transmission_id` must therefore list the offset IDs T + O (a window whose ID is absent fails its block with "receiver nominal ID is absent from phase map"). The phases stay in the listed order: a polynomial runs over the listed IDs in order, and a table's `phase_rad[i]` belongs to `transmission_ids[i]`. `curf::Simulator` configures each dwell's effect this way (`simulator.dwell.phase_error`). A re-arm or restage moves every listed ID by the collection's `transmission_id_shift` (j max(T) at re-arm j, the timeline's own step), so the phases stay with the same pulses: dwell j runs as a pipeline configured with the listed IDs moved by j max(T) would (`session.params.phase_error`). A timeline that does not report the shift is refused at the re-arm (`not_supported`), and so is a re-arm or restage that gives the built-in timeline another pulse count or other transmission IDs (it then reports no shift: the effect has no phase for the new IDs).

**Branch `mode: polynomial`.** quadratic u^2 + cubic u^3 with u in [-1, 1] across the collection. The collection's TX IDs are exactly one of the transmission_ids list or first_transmission_id F with transmission_count N (IDs F to F + N - 1 in order).

| Key | Type | Unit | Default | Valid range | Effect |
|---|---|---|---|---|---|
| `mode` | string |  | required | one of `polynomial` | Collection phase polynomial. |
| `transmission_ids` | array of integer | 1 | none | length >= 1 | Complete, distinct original transmission IDs in collection order. Exactly one of `transmission_ids` or `first_transmission_id` with `transmission_count`. |
| `first_transmission_id` | integer | 1 | none | >= 0 | First transmission ID; with `transmission_count` N gives IDs F to F + N - 1. |
| `transmission_count` | integer | 1 | none | >= 1; <= 2147483647 | Number of consecutive original TX IDs from first_transmission_id. |
| `quadratic_rad` | number | rad | 0 | finite | Phase coefficient of u^2, u in [-1, 1] across the collection. |
| `cubic_rad` | number | rad | 0 | finite | Phase coefficient of u^3. |

**Branch `mode: table`.** One literal phase per original TX ID.

| Key | Type | Unit | Default | Valid range | Effect |
|---|---|---|---|---|---|
| `mode` | string |  | required | one of `table` | Imported collection phase screen. |
| `transmission_ids` | array of integer | 1 | required | length >= 1 | Complete, distinct original transmission IDs in collection order, one per `phase_rad` entry. |
| `phase_rad` | array of number | rad | required | length >= 1 | Complete original-ID phase angles in radians. |
| `source_id` | string |  | required |  | Stable 1..63 byte identifier label. |


#### curf.simulation.receiver.gain

| Key | Type | Unit | Default | Valid range | Effect |
|---|---|---|---|---|---|
| `gain` | number | 1 | required | > 0; finite | Voltage gain. |

A re-arm can replace the gain (`DwellUpdate::params`, `IParamUpdate`); the receive stage then describes the chain again, so the noise power after the gain follows ([collection and re-arm](../../../how-to/simulation/plugins/support-rearm.md#replaceable-parameters)).

#### curf.simulation.receiver.iq_imbalance

| Key | Type | Unit | Default | Valid range | Effect |
|---|---|---|---|---|---|
| `gain_i` | number | 1 | 1 | > 0; finite | In-phase voltage gain. |
| `gain_q` | number | 1 | 1 | > 0; finite | Quadrature voltage gain. |
| `quadrature_error_rad` | number | rad | 0 | finite | Quadrature phase error. |

#### curf.simulation.receiver.dc_offset

| Key | Type | Unit | Default | Valid range | Effect |
|---|---|---|---|---|---|
| `dc_sqrt_w` | array[2] of number | sqrt(W) | required |  | DC offset [I, Q] added to every sample. |

#### curf.simulation.receiver.correction

| Key | Type | Unit | Default | Valid range | Effect |
|---|---|---|---|---|---|
| `coefficient` | array[2] of number | 1 | required |  | Complex coefficient [real, imaginary] that multiplies the signal; nonzero. |
| `id` | string |  | required |  | Stable 1..63 byte identifier label. |

#### curf.simulation.receiver.blank

| Key | Type | Unit | Default | Valid range | Effect |
|---|---|---|---|---|---|
| `blank_intervals_s` | array of array[2] of number | s | required | length >= 1 | Sorted, disjoint hard blanks; adjacent intervals are valid. |
| `maximum_setup_bytes` | integer | bytes | 9223372036854775807 | >= 0 | Setup payload budget for the blank intervals; pool caps also apply. |

### SAR references

#### curf.simulation.sar.matched_fd

| Key | Type | Unit | Default | Valid range | Effect |
|---|---|---|---|---|---|
| `setup_work_limits` | object |  | required |  | Setup-only WorkLimits: paths count spectrum nodes/intervals; zero is zero. |
| `setup_work_limits.max_carriers` | integer | 1 | required | >= 0 | Setup allowance of carriers. |
| `setup_work_limits.max_paths` | integer | 1 | required | >= 0 | Setup allowance of paths (spectrum nodes and intervals). |
| `setup_work_limits.max_bytes` | integer | 1 | required | >= 0 | Setup allowance of bytes. |

#### curf.simulation.sar.matched_td

| Key | Type | Unit | Default | Valid range | Effect |
|---|---|---|---|---|---|
| `setup_work_limits` | object |  | required |  | Setup-only WorkLimits: paths count spectrum nodes/intervals; zero is zero. |
| `setup_work_limits.max_carriers` | integer | 1 | required | >= 0 | Setup allowance of carriers. |
| `setup_work_limits.max_paths` | integer | 1 | required | >= 0 | Setup allowance of paths (spectrum nodes and intervals). |
| `setup_work_limits.max_bytes` | integer | 1 | required | >= 0 | Setup allowance of bytes. |
| `fft_length` | integer | 1 | required | >= 1; <= 2147483647 | FFT length of the TD reference transform. |
| `first_bin` | integer | 1 | required | >= -2147483648; <= 2147483647 | First signed FFT bin. |
| `frequency_count` | integer | 1 | required | >= 1; <= 2147483647 | Number of frequencies of the TD reference transform. |
| `processing_srp_scene_m` | array of array[3] of number | m | required | length >= 1 | One xyz row broadcasts; otherwise one xyz row per receive aperture. |

## How to enable

The plug-in is loaded with `--plugin <install-prefix>/lib/curf/plugins/libcurf_simulation_plugin.so`. The shipped SAR scenario `examples/simulation/scenarios/sar/spotlight/config/sar-fd-scenario.yaml` runs the whole chain with only this plug-in. It validates with:

```bash
<install-prefix>/bin/curf-run <repo>/examples/simulation/scenarios/sar/spotlight/config/sar-fd-scenario.yaml --validate \
  --plugin <install-prefix>/lib/curf/plugins/libcurf_simulation_plugin.so
```

The scenario:

```yaml
curf: {scenario: 1}
mode: sar
domain: fd
epoch_gps_ns: 1300000000000000000
scene:
  rcs_seed: 1
  targets:
    - {id: 1, position_m: [0, 1000, 0], coefficient: [1, 0]}
platform: {entity_id: 7, velocity_m_s: [50, 0, 0]}
radar:
  collection_id: 282195190
  first_window: 1000000
  transmission_ids: [7000000001, 7000000012, 7000000023, 7000000034, 7000000045, 7000000056, 7000000067, 7000000078]
  carrier_hz: 10.0e9
  pulses: 8
  prf_hz: 3000
  samples: 33
  frequency_step_hz: 6.25e6
  waveform: {family: lfm, duration: 2.0e-6, bandwidth: 2.0e8, phase_policy: reset}
processing:
  image: {center_m: [0, 1000, 0], nx: 3, ny: 3, dx_m: 1, dy_m: 1, normalization_id: phy00_physical_image, method: exact}
output: {dir: examples/simulation/scenarios/sar/spotlight/data/output/sar-fd-scenario}
execution:
  pulses_per_block: 2
  rng: ['0xc5d8c32abc74eca3', '0xfbf577f43cf3541c']
  provenance_hash: 9007199254740993
```

`curf-run <scenario> --expand <out>` writes the pipeline config a scenario expands to. `examples/simulation/scenarios/sar/spotlight/config/sar-fd.yaml` is a hand-written pipeline config of the same collection (it validates with the same command); it differs from the expansion in model names (`timing`, `tx_pattern`, `rx_pattern`), an explicit `noise` receiver effect, explicit rectangular windows, smaller execution budgets, and a `write` stage (`curf.simulation.io.block_writer`) whose `output_dir` is a placeholder to replace with a fresh absolute path before a run. Its models:

```yaml
models:
  timing:
    type: curf.simulation.timeline
    params:
      domain: fd_stepped
      collection_id: 282195190
      first_window: 1000000
      epoch_gps_ns: 1300000000000000000
      transmission_ids: [7000000001, 7000000012, 7000000023, 7000000034, 7000000045, 7000000056, 7000000067,
        7000000078]
      carrier_hz: 10000000000
      peak_power_w: 1
      tx_loss: 1
      sample_count: 33
      axis0: 9900000000
      axis_step: 6250000
      receiver_id: 7
      transmitter_id: 7
      tx_phase_ref_id: 1
      rx_phase_ref_id: 1
      srp_scene_m:
      - [0, 1000, 0]
      - [0, 1000, 0]
      - [0, 1000, 0]
      - [0, 1000, 0]
      - [0, 1000, 0]
      - [0, 1000, 0]
      - [0, 1000, 0]
      - [0, 1000, 0]
      sar_afdop: [0.0, -5.559401585863728e-12, -1.1118803167094621e-11, -1.6678204739059848e-11, -2.2237606297126565e-11,
        -2.779700783666195e-11, -3.335640935303316e-11, -3.891581084160736e-11]
      sar_toa1_s: [-1e-06, -1e-06, -1e-06, -1e-06, -1e-06, -1e-06, -1e-06, -1e-06]
      sar_toa2_s: [1e-06, 1e-06, 1e-06, 1e-06, 1e-06, 1e-06, 1e-06, 1e-06]
      timing: {mode: fixed_prf, pulse_count: 8, start_time_s: 0.0, prf_hz: 3000}
  platform:
    type: curf.simulation.platform.linear
    params:
      entity_id: 7
      reference_epoch_gps_ns: 1300000000000000000
      position_m: [0.0, 0.0, 0.0]
      velocity_m_s: [50.0, 0.0, 0.0]
      attitude: [1, 0, 0, 0]
  waveform:
    type: curf.simulation.waveform.pulsed
    params: {family: lfm, duration: 2.0e-06, bandwidth: 200000000.0, phase_policy: reset}
  tx_pattern:
    type: curf.simulation.antenna.isotropic
    params: {power_gain: 1}
  rx_pattern:
    type: curf.simulation.antenna.isotropic
    params: {power_gain: 1}
  propagation:
    type: curf.simulation.propagation.vacuum
    params: {}
  noise:
    type: curf.simulation.receiver.thermal_noise
    params:
      noise: {mode: 'off'}
  scene:
    type: curf.simulation.scene.points
    params:
      epoch_gps_ns: 1300000000000000000
      target_capacity: 1
      targets:
      - id: 1
        position_m: [0, 1000, 0]
        velocity_m_s: [0, 0, 0]
        rcs_sqm: 1
        coefficient: [1, 0]
  rcs:
    type: curf.simulation.rcs.swerling
    params: {seed: 1}
  points:
    type: curf.simulation.scattering.points
    models: {scene: scene, rcs: rcs}
  reference:
    type: curf.simulation.sar.matched_fd
    params:
      setup_work_limits: {max_carriers: 0, max_paths: 10000000, max_bytes: 67108864}
```

Its stages (the `write` stage is omitted here) and the connections between them:

```yaml
stages:
  schedule:
    type: curf.simulation.stage.schedule
    models: {timeline: timing, platform: platform}
  scatter:
    type: curf.simulation.stage.scatter
    models:
      mechanism: [points]
      tx_antenna: tx_pattern
      rx_antenna: rx_pattern
      propagation: propagation
      timeline: timing
  synthesize:
    type: curf.simulation.stage.synthesize
    models: {waveform: waveform, timeline: timing}
  receive:
    type: curf.simulation.stage.receive
    models:
      effects: [noise]
  process:
    type: curf.simulation.sar.image
    models: {timeline: timing, waveform: waveform, reference: reference}
    params:
      nx: 3
      ny: 3
      dx: 1
      dy: 1
      grid_origin_m: [-1, 999, 0]
      grid_x_direction: [1, 0, 0]
      grid_y_direction: [0, 1, 0]
      frequency_window: {family: rectangular}
      pulse_window: {family: rectangular}
      normalization_id: phy00_physical_image
      method: exact
flows:
- [schedule.pulse, scatter.pulse]
- [schedule.pulse, synthesize.pulse]
- [scatter.carrier, synthesize.carrier]
- [schedule.pulse, receive.pulse]
- [synthesize.signal, receive.signal]
- [schedule.pulse, process.pulse]
- [receive.signal, process.signal]
- [schedule.pulse, write.pulse]
- [scatter.carrier, write.carrier]
- [receive.signal, write.signal]
- [process.product, write.product]
```

`examples/simulation/scenarios/sar/spotlight/config/sar-td-scenario.yaml` is the fast-time (TD) counterpart; `examples/simulation/scenarios/fmcw/point-target/fmcw-scenario.yaml` is an FMCW scenario that also needs the `dsp_*` and `signal_io` plug-ins ([dsp_fmcw_fft](dsp_fmcw_fft.md), [dsp_beamforming](dsp_beamforming.md), [dsp_cfar](dsp_cfar.md), [signal_io](signal_io.md)). Both validate with all plug-ins loaded. The raw writer's `output_dir` of a pipeline file must be an absolute, fresh directory; the scenario front end takes `output: {dir: ...}` instead, and resolves a relative `dir` against the current working directory when it expands the scenario (`--expand` shows the absolute path).

## Cost and memory

What drives run time and device memory, from the code:

- Synthesis cost per block grows with carriers x transmission rows x receive samples (fast time), x frequencies (stepped FD) or x ADC samples (dechirped). The carrier batch holds, per carrier and transmission row, an f64 position, a velocity and a complex amplitude; the scatter stage's sink and the synthesize stage's scratch are sized from the mechanisms' `capacity()` (`carriers x sub_batches`, which must fit a 32-bit count).
- The signal output is a `c64` tensor of `channels x windows x samples`. Channels equal the receive elements of `curf.simulation.scene.array` (1 to 64); without an array a block has up to 4 polarization channels; see [Signal synthesis](../../../explanation/simulation/physics/signal-synthesis.md#limits).
- With PD receive history (`timing.lookback_s > 0`), synthesis allocates its recurrence scratch outside the memory plan, at most one eighth of the device budget (at least one window), and checks on the device that the look-back covers every echo before it writes output.
- Pipeline-level keys bound the run (see [Scenario reference](../scenario.md)): `execution.device_budget_bytes`, `execution.pinned_budget_bytes`, `execution.host_budget_bytes`, `execution.work_limits` (`max_carriers`, `max_paths`, `max_bytes`), `execution.blocks_in_flight`, `execution.stream_capacity`, and `execution.memory_plan` (`pulses_per_block`, `maximum_windows`). All seven stages implement stage planning, so a pipeline made only of them accepts `execution.memory_plan`. Two shipped stages of other plug-ins do not implement it (`curf.dsp_mti.mti`, `curf.ocean_surface.probe`); a pipeline with `execution.memory_plan` cannot contain them, and composition (so also `--validate`) refuses such a pipeline, naming the stage and its type (see [Simulation architecture](../../../explanation/simulation/architecture.md#memory-plan)).
- `curf.simulation.sar.image`: `method: exact` sums every frequency for every pixel and pulse (cost proportional to `nx x ny x frequencies x pulses`); `method: backprojection` range-compresses each pulse with one FFT of length `range_oversample` x the next power of two at or above the frequency count, then interpolates per pixel. The image keeps a persistent per-pixel sum across blocks. The TD stage also copies each block's history to pinned memory for the raw writer.
- The SAR references are sealed once at prepare; their setup work is bounded by `setup_work_limits`.
- Blank intervals, phase codes and polyphase waveforms allocate setup storage bounded by `maximum_setup_bytes`; a phase code allocates one device buffer at setup.
- `curf.simulation.io.block_writer` runs on the host and writes synchronously; `file_limit_bytes`, `metadata_limit_bytes` and `chunk_bytes` bound each file, the metadata and each I/O chunk.
- `curf.simulation.platform.seakeeping` builds a response table over the whole run at prepare; its length grows with the timeline span divided by `step_s`.

## Limits

- The chain has one synthesis stage and one set of waveform families (see the list under Purpose).
- A mechanism listed in the scatter stage's `mechanism` slot must be written as a list, even for one mechanism; an empty list or a model listed twice is refused. The first failing mechanism stops the block.
- Diagonal carriers (`[S_hh, S_vv]`, as written by the clutter mechanisms of `sea_clutter` and `terrain`) need a polarized `tx_antenna` or `rx_antenna`. A polarized antenna (`polarized`, `table`, or `analytic` rolled or pitched by `pattern_to_body`) needs a timeline with an authored `nominal_rx_jones`, in every timeline domain; scalar antennas need it absent or H (`check_models` in `src/simulator/plugins/simulation/synthesis/scatter_stage.cu`). Stepped FD refuses antennas that depend on frequency. Propagation that adds carriers is refused.
- `curf.simulation.stage.synthesize` expects projected carriers with the applied transmit gain, receive gain and atmosphere bits, as the scatter stage publishes them; it binds no antenna or propagation model (except `tx_pattern` and `rx_pattern` for the direct path).
- `motion: intra_pulse_velocity` is refused in stepped FD; `delay_sampling` and `direct_path` have the domain limits stated above.
- Membership and order of the targets of the point scene must stay fixed inside a block; split the timeline when they change.
- Trajectory targets of the point scene never extrapolate: every queried time (each transmit time and the block epoch) must lie within the knots. They share one knot grid and ride no kinematics body.
- Multiple transmit phase centers require a dechirped FMCW timeline. Choose a TDM firing sequence or DDM phase codes. The transmit antennas share the configured pattern and peak power. Check the [scenario constraints](../scenario.md) before selecting a scene and schedule.
- Re-arm (`Session::rearm`) is refused when the pipeline contains a stage or model without `ICollectionStart`. In this plug-in those are `curf.simulation.sar.image`, `curf.simulation.sar.image_td`, `curf.simulation.sar.matched_fd`, `curf.simulation.sar.matched_td`, `curf.simulation.io.block_writer`, `curf.simulation.waveform.fmcw` and `curf.simulation.platform.seakeeping`; the list across all plug-ins is in [Simulation architecture](../../../explanation/simulation/architecture.md#limits). A `fast_time` timeline restarts for the next collection; a stepped-FD or dechirped timeline does not.
- A TD image needs an unblanked proper-noise signal when noise is on (FFT length equal to the sample count).
- A stepped-FD image of a noisy signal needs every echo's support width plus its delay spread (TOA2 - TOA1) to fit in 1/df, df the frequency step.
- The SAR reference binds one image only.
- `curf.simulation.platform.seakeeping` needs a bounded timeline and a base sea that lists its waves; it refuses a wake layer.
- `curf.simulation.rcs.swerling` draws are keyed by physical IDs: the same IDs give the same realization; the draws are not NumPy-identical.
- The radio models are processing-independent: the DSP plug-ins read the timeline and waveform through `ITimeline` and `IWaveform` only.

## Tests

Every ctest test that links the simulation library or runs a pipeline through `curf-run` with the installed plug-ins (every such pipeline loads this plug-in).  How to run a named test is in [the testing guide](../../../../tests/README.md).

Unit tests that link the library or its sources:

```text
kinematics.track_stationary, kinematics.track_constant_velocity, kinematics.track_turn,
kinematics.track_turn_limit, kinematics.track_serpentine, kinematics.oscillation_identity,
kinematics.oscillation_roll_sign, kinematics.oscillation_pitch_sign, kinematics.oscillation_heave,
kinematics.oscillation_combined, kinematics.sampled_omega,
kinematics.knots_replace, kinematics.knots_refusals,
point_legs.far_targets_clear, point_legs.coincident_rejected, point_legs.underflow_rejected,
point_legs.overflow_rejected, point_legs.never_accepts_a_rejected_target,
point_legs.states_match_host, point_legs.swerling_matches_host, point_legs.swerling_split_matches,
point_legs.forward_scatter_law, point_legs.forward_scatter_model_host,
point_legs.forward_scatter_params, point_legs.forward_scatter_model_device,
point_legs.trajectory_states_match_host, point_legs.scene_batching, point_legs.scene_trajectory,
point_legs.scene_trajectory_limits, point_legs.scene_trajectory_tolerance,
timeline_ids.equivalence, timeline_ids.refusals, timeline_ids.phase_error, timeline_ids.nominal_jones,
timeline_ids.id_offset,
session.tree_pd,
schedule_antennas.offsets, schedule_antennas.refusals,
scenario.expansion,
schema_bounds.simulation,
wake.seakeeping.base_kinematics, wake.seakeeping.refuses_wake,
wake.seakeeping.refuses_layer,
ship_sea.seakeeping.components_fields, ship_sea.seakeeping.components_one_wave,
ship_sea.seakeeping.components_three_waves, ship_sea.seakeeping.components_band_limit,
ship_sea.seakeeping.components_flat, ship_sea.seakeeping.components_grid, ship_sea.seakeeping.components_moments,
ship_sea.seakeeping.seakeeping_open_ended,
terrain.objects.objects_slot, terrain.objects.objects_refusals, terrain.objects.clearing,
terrain.objects.shadow_length, terrain.objects.scene,
terrain.mesh_occlusion.reflectivity, terrain.mesh_occlusion.placement_source, terrain.mesh_occlusion.other_terrain, terrain.mesh_occlusion.ridge,
terrain.mesh_occlusion.materials_chain, terrain.mesh_occlusion.shadow_box, terrain.mesh_occlusion.shadow_raised,
terrain.mesh_occlusion.shadow_trunk, terrain.mesh_occlusion.shadow_clearing, terrain.mesh_occlusion.shadow_off,
terrain.mesh_occlusion.determinism, terrain.mesh_occlusion.knots, terrain.mesh_occlusion.mesh_refusals, terrain.mesh_occlusion.capture
```

See [Simulation validation](../../../explanation/simulation/validation.md) for embedded and pipeline evidence.

All 23 `receiver_hw.` tests also link this library (the receiver effects); they are listed on [receiver_hw](receiver_hw.md).

Pipeline and scenario tests that load the installed plug-in:

```text
physics.pipeline.pd, physics.pipeline.fmcw, physics.pipeline.sar, physics.pipeline.complex_scene,
physics.pipeline.receiver, physics.pipeline.antenna_loss, physics.pipeline.scatter,
physics.pipeline.waveform, physics.pipeline.timeline, physics.pipeline.writer,
physics.pipeline.kinematics, physics.pipeline.ship_motion, physics.pipeline.bistatic,
physics.pipeline.cpi_end_to_end, physics.pipeline.diagonal_carriers, physics.pipeline.sea_clutter,
physics.pipeline.scatter_mechanisms,
physics.pipeline.land_clutter, physics.pipeline.ground_clutter_examples,
physics.pipeline.receiver_hw,
cpi_blocks.equivalence, cpi_blocks.reference, cpi_blocks.errors,
cpi_windows.weights, cpi_windows.fmcw, cpi_windows.endtoend, cpi_windows.errors,
session_rearm.equivalence, session_rearm.generated, session_rearm.ids, session_rearm.codes,
session_rearm.codes_taper, session_rearm.refusals, session_rearm.motions,
session_rearm.trajectories, session_rearm.trajectories_tolerance, session_rearm.combined,
session_rearm.id_offset,
absent_outputs.cfar_writer_run, scenario.compose, map_axes.compose, custom_cfar.runs,
terrain.scenario.sar,
wake.one_sea.setup, wake.one_sea.scene_sbr, wake.one_sea.sea_clutter,
wake.kelvin_consumers.sea_clutter, wake.kelvin_consumers.scene_sbr
```

The other 59 `ship_sea.` tests (all except the eight above and the build fixture `ship_sea.surfaces.surface_plugin`) run pipelines with this plug-in:

```text
ship_sea.scene_sbr.setup, ship_sea.scene_sbr.split, ship_sea.scene_sbr.parity, ship_sea.scene_sbr.shadow,
ship_sea.scene_sbr.doppler, ship_sea.scene_sbr.determinism, ship_sea.scene_sbr.capacity, ship_sea.scene_sbr.anchors,
ship_sea.scene_sbr.diagnostics, ship_sea.seakeeping.setup, ship_sea.seakeeping.parity, ship_sea.seakeeping.regular,
ship_sea.seakeeping.rao, ship_sea.seakeeping.wigley, ship_sea.seakeeping.interpolation, ship_sea.seakeeping.flat,
ship_sea.seakeeping.determinism, ship_sea.seakeeping.diagnostics, ship_sea.seakeeping.refusals,
ship_sea.seakeeping.rotation_center, ship_sea.sea.setup, ship_sea.sea.calm, ship_sea.sea.seawater,
ship_sea.sea.roughness, ship_sea.sea.motion, ship_sea.sea.anchoring, ship_sea.sea.ownership,
ship_sea.sea.refusals, ship_sea.sea.determinism, ship_sea.sea.extent, ship_sea.sea.fft,
ship_sea.sea.montecarlo, ship_sea.clutter.setup, ship_sea.clutter.masking, ship_sea.clutter.shadowing,
ship_sea.clutter.moving, ship_sea.clutter.breaking, ship_sea.clutter.nohulls, ship_sea.clutter.refusals,
ship_sea.clutter.determinism, ship_sea.clutter.diagnostics, ship_sea.surfaces.setup, ship_sea.surfaces.still,
ship_sea.surfaces.dihedral, ship_sea.surfaces.trihedral, ship_sea.surfaces.materials, ship_sea.surfaces.height,
ship_sea.surfaces.extent, ship_sea.surfaces.velocity, ship_sea.surfaces.ownership, ship_sea.surfaces.refusals,
ship_sea.surfaces.calls, ship_sea.occlusion.setup, ship_sea.terrain.setup, ship_sea.terrain.dihedral,
ship_sea.terrain.trihedral, ship_sea.terrain.image, ship_sea.terrain.fresnel, ship_sea.terrain.placement
```

`curf.simulation.platform.seakeeping` is exercised by the `ship_sea.seakeeping.` tests and `wake.seakeeping.*`.
