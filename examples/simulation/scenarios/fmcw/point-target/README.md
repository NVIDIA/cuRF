<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
SPDX-License-Identifier: Apache-2.0
-->

# FMCW point targets through the shared plugins

See the [FMCW FFT plug-in reference](../../../../../docs/reference/simulation/plugins/dsp_fmcw_fft.md) for this YAML pipeline. For application-owned samples, see [Form a range–Doppler map from FMCW ramps](../../../../../docs/how-to/core/pulse-doppler.md#form-a-rangedoppler-map-from-fmcw-ramps).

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
| [Complete authored pipeline](pipeline-rdm.yaml) | Explicit stage wiring for the range–Doppler workflow. |
| `pipeline-physical.yaml` | Received dechirped IQ of an eight-element array, written as `[element,chirp,ADC]` c64. |
| `fmcw-scenario.yaml` | The processed point-target workflow, including receive effects and noise, range FFT, one beam, Doppler FFT, and CFAR. |

## Run the range–Doppler scenario

Set `SDK` to a Simulation-enabled install and run from the checkout root:

```bash
E=examples/simulation/scenarios/fmcw/point-target
OUT="$PWD/build/fmcw-point-target"
mkdir -p "$OUT"
plugins=()
for plugin in "$SDK"/lib/curf/plugins/*.so; do plugins+=(--plugin "$plugin"); done
"$SDK/bin/curf-run" "$E/fmcw-scenario.yaml" "${plugins[@]}" \
  --set "output.dir=$OUT/run"
"$SDK/bin/curf-run" "$E/fmcw-scenario.yaml" "${plugins[@]}" \
  --set "output.dir=$OUT/run" --expand "$OUT/pipeline.yaml"
```

Expect dechirped IQ, incident records, and a range–Doppler map with detections.
Check for complete writer manifests under `$OUT/run`. Inspect the expanded
pipeline to see the range FFT, beamforming, Doppler FFT, and CFAR stages.
Move a target and choose a fresh output directory to see the range change.

To run the complete authored pipeline `pipeline-rdm.yaml` directly, set the output directory
of each of its three writers:

```bash
"$SDK/bin/curf-run" "$E/pipeline-rdm.yaml" "${plugins[@]}" \
  --set "stages.raw.params.output_dir=$OUT/rdm/raw" \
  --set "stages.incident.params.output_dir=$OUT/rdm/incident" \
  --set "stages.detections.params.output_dir=$OUT/rdm/detections"
```

## Capture raw IQ with a hand-authored pipeline

```bash
"$SDK/bin/curf-run" "$E/pipeline-physical.yaml" \
  --plugin "$SDK/lib/curf/plugins/libcurf_simulation_plugin.so" \
  --plugin "$SDK/lib/curf/plugins/libcurf_signal_io_plugin.so" \
  --set "stages.raw.params.output_dir=$OUT/physical"
```

This writes complex IQ indexed by element, chirp, and ADC sample. Compare
the wiring with the expanded scenario to see which receive and processing
stages the scenario adds.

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
