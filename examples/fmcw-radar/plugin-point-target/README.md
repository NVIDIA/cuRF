<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
SPDX-License-Identifier: Apache-2.0
-->

# FMCW point targets through the shared plugins

FMCW uses the same scene models and point pipeline as pulse-Doppler and SAR.
Only the timeline and the waveform differ: the timeline schedules FMCW ramps
in the dechirped domain, the FMCW waveform gives each ramp's law, and the
synthesize stage evaluates the dechirped mixer output `LO * conj(RX)` for each
ramp.

```text
scene.points + motion + scene.rcs.swerling + scene.array
        |
stage.schedule (dechirped timeline) -> stage.scatter -> stage.synthesize
        |
optional stage.receive, FFTs, beamforming, CFAR and writers
```

| File | Content |
| --- | --- |
| `pipeline-physical.yaml` | Received dechirped IQ of an eight-element array, written as `[element,chirp,ADC]` c64. |
| `pipeline-rdm.yaml` | The same scene with receiver effects and noise, range FFT, one beam, Doppler FFT, CFAR and detections. |
| `fmcw-scenario.yaml` | The `pipeline-rdm.yaml` collection as a short scenario file; expands to the same pipeline and output. |

## Build and run

Build and install the SDK with its default options ([getting started](../../../docs/getting-started.md));
the plug-ins this example loads are always built. Include the SDK `lib` directory in `LD_LIBRARY_PATH`.
Replace `/REPLACE_WITH_FRESH_OUTPUT_PATH` with a new directory beneath this
example's `data/output/`, then run:

```bash
SDK_PREFIX/bin/curf-run pipeline-physical.yaml \
  --plugin SDK_PREFIX/lib/curf/plugins/libcurf_simulation_plugin.so \
  --plugin SDK_PREFIX/lib/curf/plugins/libcurf_dsp_fmcw_fft_plugin.so \
  --plugin SDK_PREFIX/lib/curf/plugins/libcurf_dsp_cfar_plugin.so \
  --plugin SDK_PREFIX/lib/curf/plugins/libcurf_signal_io_plugin.so
```

`fmcw-scenario.yaml` runs the same way (add the `dsp_beamforming` plugin); set
its `output.dir` with `--set output.dir=DIR` instead of editing paths.
`--set` edits the scenario before expansion, and `--expand OUT.yaml` writes
the expanded pipeline config without running it. See
the [scenario reference](../../../docs/scenario-reference.md#scenario).

## FMCW timeline and waveform

The timeline schedules the ramps; the waveform shapes them. The waveform model
`curf.simulation.waveform.fmcw` takes:

| Field | Meaning |
| --- | --- |
| `sweep` | `up`, `down` or `triangle`. |
| `slope_hz_per_s`, `ramp_duration_s` | Signed slope and nominal ramp duration T; the bandwidth is slope × T. |
| `author_sample_rate_hz` | Triangle only: authoring rate of the sampled up/down pair. |

A sawtooth has one waveform ID; a triangle has two, the up (0) and down (1)
ramps. The timeline model `curf.simulation.timeline` with `domain: dechirped`
binds it (`models: {waveform: waveform}`) and takes the common collection
fields plus:

| Field | Meaning |
| --- | --- |
| `carrier_hz` | RF start frequency of each ramp, Hz. |
| `sample_count`, `axis0`, `axis_step` | ADC samples per ramp, first ADC time after the ramp start and ADC interval, s. |
| `first_window` | First receive ramp ID. Every declared ramp from it on is one receive window. |
| `fmcw.first_ramp_id`, `fmcw.ramp_count`, `fmcw.origin_s` | Declared ramp IDs and the start of the first ramp. |
| `fmcw.interval_s` | Sawtooth ramp-to-ramp interval (ramp plus idle). |
| `fmcw.sweep_interval_s` | Triangle only: optional pair interval on the authoring grid; otherwise each pair is exactly two ramps. |
| `fmcw.history_ramps` | Earlier declared ramps whose echoes reach each window. |
| `fmcw.tx_sequence` | Repeating list of transmit antenna indices, one per ramp (default `[0]`); see the [TDM-MIMO example](../tdm-mimo/README.md). |

Ramp k uses waveform ID (k − `first_ramp_id`) mod the waveform's ID count, and
a triangle's down ramp starts one ramp support after its up ramp. The scatter
and synthesize stages bind the same waveform, and `curf.dsp_fmcw_fft.doppler_fft`
in `pipeline-rdm.yaml` binds the timeline and waveform to check its chirp
selection. Ramp IDs are transmission IDs, so Swerling draws and noise keep
their identity across block splits. Each ramp's field wavelength uses its RF
frequency at the midpoint of the ADC samples; the dechirp phase uses the RF
start frequency.

## Signal model

For a target at two-way delay `tau`, the output sample at LO-local time `u` is
`conj(a) * A * exp(+i*2*pi*(f0*tau + phi_rx - phi_tx + psi_LO(u) - psi_TX(u - tau)))`,
where `a` is the target's complex field coefficient, `A` the two-leg radar
equation in receiver-input sqrt(W), `phi` the oscillator references and `psi`
the ramp modulation phases. A source ramp contributes only while its delayed
local time lies in `[0, ramp duration)`. TX geometry is frozen at each source
ramp's start and RX geometry at each receive ramp's start, as for PD pulses.
The optional synthesize-stage param `direct_path: true` adds the one-leg TX-to-element
link with the same mixer law.
