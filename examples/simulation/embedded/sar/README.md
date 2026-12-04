<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# SAR in fast time and in stepped frequency, and the collection description

An X-band SAR on an aircraft flies past three corner reflectors, first collecting fast-time
samples (`SampleDomain::time`), then stepped-frequency samples (`SampleDomain::frequency`), two
apertures each. After every aperture the program reads the collection description
(`Simulator::collection()`, a `sim::SarDescription`) and forms a small backprojected image
around each reflector from the raw IQ and that description alone: the description is what a
signal processor needs to focus the data. One of the
[embedded simulator examples](../README.md) (program `sar`).

## What it shows

- **The radar.** 9.6 GHz, 1 kW peak, a Gaussian beam of 4° by 6° (32 dB) on transmit and
  receive, thermal noise at 290 K with noise factor 3. `Mode::sar`, no receive array.
- **The pass.** The aircraft flies east (+x) at 100 m/s, 3000 m up and 4000 m south of the
  scene: 5 km of slant range, 37° of depression. 512 pulses at 1 kHz make an aperture of 51 m,
  a cross-range resolution of λR / 2L ≈ 1.5 m.
- **The scene.** Three trihedral reflectors of 100 m² on flat ground at (0, 0), (12, 8) and
  (−20, −6) m, given once in the configuration (`SimulatorConfig::targets`) on two knots 10 s
  apart (they stand still).
- **Fast time.** An LFM pulse of 2 µs and 100 MHz (1.5 m in range), 512 samples at 120 MHz
  from 32.5 µs (4872 m of slant range).
- **Stepped frequency.** The same pass with 128 frequency steps of 1 MHz around the carrier
  (128 MHz, 150 m unambiguous), each pulse referenced to the scene center
  (`SarCollection::scene_reference_m`), a delay support of ±0.25 µs (±37 m of differential
  range) and the ideal frequency-domain pulse (`WaveformFamily::ideal_fd`): its spectrum is flat,
  so the imager takes the spectral weight w_k = 1.
- **The platform's knots.** The first aperture's knots are in the configuration
  (`SimulatorConfig::platforms`); each later aperture's go in with `update_platform`. In the
  frequency domain `setup()` needs them there: it checks every pulse's phase center against the
  scene reference point, and a platform without knots stands at the origin, which is that point.
- **Spotlight.** The beam points at the scene center from the aperture's middle: for the first
  aperture in the configuration (`SimulatorConfig::beam`, both sides), so `setup()` prepares the
  first dwell; before the second by `update_beam`.
- **The image.** Time domain: each pulse is range compressed with the LFM replica; the image at
  x sums each pulse's compressed sample at delay τ_p(x) = (|x − transmit_position_m[p]| +
  |x − receive_position_m[p]|) / c, times exp(+i 2π f_c τ_p(x)). Frequency domain: the image at x
  sums Z[p, k] exp(+i 2π f_k d_p(x)), d_p(x) the delay of x minus the delay of the scene
  reference point, f_k = first_frequency_hz + k frequency_step_hz. Both conventions are those of
  `sim::SarDescription`.
- **Self-check.** In every aperture each reflector focuses within 0.5 m of where it stands (the
  peak of the image on a 0.25 m grid 3 m around it), and its peak stands at least 15 dB above
  the mean of the image 6 m away. A failed check prints what failed, and the program exits 1.

## Run

```bash
build/example-embedded/sar
```

(Building: see the [index](../README.md#build-and-run).) It takes about 1 s.

## Expected output

From a Release build; times vary, the other
values are the same on every run.

```text
time domain: setup 659.2 ms
domain    dwell  start_ms  shape            execute_ms  mean_power_W  noise_W    aperture_m  PRI_ms  sampling                   focus_m  contrast_dB
time          0       0.0  [1, 512, 512]       34.80     2.455e-10   1.44e-12        51.1   1.000  fs_MHz  120.0 delay_us  32.50     0.25         34.9
time          1     512.0  [1, 512, 512]       31.46     2.454e-10   1.44e-12        51.1   1.000  fs_MHz  120.0 delay_us  32.50     0.25         35.4
frequency domain: setup 22.9 ms
domain    dwell  start_ms  shape            execute_ms  mean_power_W  noise_W    aperture_m  PRI_ms  sampling                   focus_m  contrast_dB
frequency     0       0.0  [1, 512, 128]       20.82     5.222e-10   7.69e-13        51.1   1.000  f0_GHz    9.5 step_MHz   1.00     0.00         35.8
frequency     1     512.0  [1, 512, 128]       40.57     5.217e-10   7.69e-13        51.1   1.000  f0_GHz    9.5 step_MHz   1.00     0.00         35.2
every dwell passed its checks
```

How to read it:

- **Start and shape.** Two apertures of 0.512 s per domain, `[1, 512, 512]` (fast time:
  channels, pulses, samples) and `[1, 512, 128]` (frequency: the samples are the 128 steps).
- **`execute_ms`.** The first dwell of each domain runs the pipeline `setup()` prepared with the
  configuration's knots, reflectors and beam. In the time domain the second dwell re-arms that
  pipeline in place with the new beam; in the frequency domain every dwell after the first is
  rebuilt. The times shown were measured when a beam change still rebuilt the time-domain
  pipeline, so its second dwell now runs faster than shown.
- **Power.** The noise power is k T F B: 1.44e-12 W at the 120 MHz sample rate; in the frequency
  domain the noise bandwidth is samples / pulse energy = 64 MHz, 7.7e-13 W.
- **The description.** `aperture_m` is the distance between the first and the last transmit
  phase center (51.1 m), `PRI_ms` the spacing of `transmit_time_s`; `sampling` gives the sample
  rate and delay (time) or the first frequency and the step (frequency) as the pipeline sampled
  them.
- **The image.** `focus_m` is the largest distance between a reflector and its image peak (the
  grid step is 0.25 m); `contrast_dB` the smallest peak-to-surroundings ratio of the three.

## What to change first

- **The pass.** `aircraft()` is the program's own straight line; any knots that cover each
  dwell work. Longer apertures (more pulses) sharpen the cross-range resolution.
- **The scene.** More reflectors, or moving ones (knots with velocities); `scene.max_targets`
  (4 here) bounds the targets an update applies in place.
- **The waveform.** In the frequency domain any family but `gaussian` works; with an LFM the
  imager must divide by its spectrum W(f_k − f_c) (see `sim::SarDescription`), which this
  program does not compute.
- **The imager.** `pixel()` is a direct backprojection; replace it with the processing library's
  (see [imaging the data](../../../../docs/how-to/simulation/embed-the-simulator.md#form-a-sar-image)).
