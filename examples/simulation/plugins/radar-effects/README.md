<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
SPDX-License-Identifier: Apache-2.0
-->

# Example radar-effects plugin

To try a custom model, [build the plug-in](#build-and-install) and
[run the ADC example](#load-and-use-it).

A cuRF plugin built outside the cuRF source tree, against the installed
SDK only. It shows how an outside party adds its own radar effects,
waveforms and schedules, with its own CUDA kernels, and runs them in cuRF's
PD, FMCW and SAR pipelines without changing cuRF. To write your own, follow
[Write a model](../../../../docs/how-to/simulation/plugins/write-a-model.md).

| Model | Interface | What it does |
| --- | --- | --- |
| `example.receiver.adc` | `IReceiverEffect` | Uniform mid-rise quantizer on the I and Q rails, with clipping. |
| `example.antenna.cos_power` | `IAntennaPattern` | Scalar power pattern `G0 cos(theta)^n` in front of its boresight, zero behind. |
| `example.propagation.range_loss` | `IPropagation` | One-way power loss `10^(-alpha R_km / 10)` on each leg. |
| `example.scattering.static_points` | `IScatteringMechanism` | A scene generator: fixed points emitted as carriers, without cuRF's point model. |
| `example.rcs.scaled` | `IRcsModel` | RCS fluctuation that returns `factor` times the nominal RCS. |
| `example.waveform.nlfm` | `IWaveform` | Tangent-FM nonlinear chirp, delivered to synthesis as a `sampled` form. |
| `example.waveform.sampled_code` | `IWaveform` | Real phase code delivered as a `sampled` form; the smallest sampled waveform. |
| `example.timeline.staggered` | `ITimeline` | Fast-time pulses on a repeating staggered PRI pattern. |

## `example.receiver.adc`

Params:

| Param | Meaning |
| --- | --- |
| `bits` | Bits per rail, 1 to 24. Each rail has 2^bits levels. |
| `full_scale` | Peak amplitude of each rail in sqrt(W), positive. |

The level spacing is `Delta = 2 * full_scale / 2^bits`. A rail value `x`
becomes `(k + 1/2) Delta` with `k = floor(x / Delta)`, clipped to
`[-2^(bits-1), 2^(bits-1) - 1]`. The output stays c64 in sqrt(W), holding the
quantized values, so processing stages downstream are unchanged.

`describe()` adds the quantization noise power `Delta^2 / 6` (`Delta^2 / 12`
per rail) to the signal's noise power and keeps circular noise circular. That
holds when the input noise is much wider than `Delta`; clipping is not
modeled, so choose `full_scale` well above the signal and noise peaks. The ADC
accepts fast-time and dechirped samples and must come before blanking (a
blanked zero would become `+-Delta/2`).

## `example.antenna.cos_power`

Params:

| Param | Meaning |
| --- | --- |
| `peak_gain` | Peak power gain `G0`, linear, at least 0. |
| `exponent` | Power exponent `n`, at least 0. |
| `boresight` | Optional `[x, y, z]` in the platform body frame (default `[1, 0, 0]`). |

For each body-frame direction `d` (antenna to scatterer) it writes the voltage
`sqrt(G0) cos(theta)^(n/2)` on H and zero on V, where `cos(theta) = d . b` for
the unit boresight `b`, and zero for `theta >= 90 deg`. `capabilities()` is 0:
a scalar pattern that depends on neither frequency nor beam. Use it for the
TX and the RX antenna; a target `theta` off boresight then returns
`cos(theta)^(2n)` of the boresight power.

## `example.propagation.range_loss`

Params: `alpha_db_per_km`, the one-way loss in dB per km (at least 0).

`apply()` scales each projected carrier's amplitude by
`10^(-alpha (R_tx + R_rx)_km / 20)`: `R_tx` from the transmission's phase
center to the carrier, `R_rx` from the receive window nominally paired with
the transmission (the TX position when none is paired). It reads positions from
the carrier batch (relative to its anchor) and the pulse block's CUDA caches
(relative to the block anchor), and sets `kAppliedAtmosphere`. It declares no
`kAddsCarriers` capability.

## `example.scattering.static_points`

Params:

| Param | Meaning |
| --- | --- |
| `points` | A list of up to 64 entries, each with `position_m` (scene `[x, y, z]`, m) and `amplitude` (complex `[re, im]` scattering amplitude `a` in sqrt(m^2), so `|a|^2` is the RCS). |
| `sub_batches` | Optional, 1 to 64 (default 1): the points are split into this many contiguous chunks of `ceil(points / sub_batches)`, one sub-batch each. |
| `carrier_capacity` | Optional: carriers declared per sub-batch and source transmission, at least the chunk size (the default). |
| `declared_sub_batches` | Optional, 1 to 64 (default `sub_batches`): the sub-batches `capacity()` declares. Declaring fewer than are emitted shows the scatter stage refusing a sub-batch outside the mechanism's declared range. |

It can replace cuRF's whole point scatterer (`curf.simulation.scattering.points`
with its scene and RCS models) or sit next to it in the scatter stage's
`mechanism` list. It declares `IScatteringMechanism` 1.1. `capacity()`
declares `declared_sub_batches` sub-batches of
`carrier_capacity` carriers per source transmission. `evaluate()` reserves
each sub-batch (numbered from 0) from the scatter stage's sink, fills it with
its chunk of points with its own kernel (the block anchor, positions relative
to it in f64, zero velocity, amplitude `a`, labels) and submits it. The stage
then applies the antennas and propagation, and synthesis adds spreading,
transmit power, delay and Doppler. It provides no truth (no
`kMechanismProvidesTruth` capability), so it costs no truth storage and
contributes no truth rows; bound alone, it needs `truth_enabled: false`.

## `example.rcs.scaled`

Params: `factor`, at least 0. `sample()` returns `factor * nominal_rcs_sqm`
for every query, whatever the fluctuation model; `sample_device()` writes the
same value for every transmission on the device. Bind it in the `rcs` slot of
cuRF's `curf.simulation.scattering.points`, in place of the Swerling model.

## `example.waveform.nlfm`

Params:

| Param | Meaning |
| --- | --- |
| `sample_rate_hz` | Receive sample rate the table is built for, Hz. |
| `oversample` | Table samples per receive sample, at least 2 (default 8). |
| `duration_s` | Pulse length `T`, s. |
| `bandwidth_hz` | Swept band `B`, Hz. |
| `beta_rad` | Shape `beta` in (0, pi/2) (default 1.2); larger is more nonlinear. |

A tangent-FM pulse `s(t) = exp(i phi(t))` on `[0, T)` with instantaneous
frequency

```text
f(t)   = (B / 2) tan(beta (2t/T - 1)) / tan(beta)                 (-B/2 .. +B/2)
phi(t) = -(pi B T) / (2 beta tan(beta)) ln(cos(beta (2t/T - 1)) / cos(beta))
```

The sweep is slow near the band center and fast near its edges, which tapers
the spectrum without amplitude weighting. `form()` returns a `sampled` form:
`oversample * sample_rate_hz` samples per second from `t = 0`, filled at
`prepare` by the model's own kernel; synthesis interpolates them (cubic).
`samples()` evaluates the exact law at any rate, so pulse compression uses the
exact matched filter, and `spectrum()` integrates `s(t) exp(-i 2 pi nu t)` by
16-point Gauss-Legendre on panels of at most 1/8 cycle, so the pulse also
works in physical stepped FD. The energy is `T` and the bandwidth `B`.

```bash
  --set "models.pd_waveform={type: example.waveform.nlfm, params: {sample_rate_hz: 1.0e8, duration_s: 3.2e-7, bandwidth_hz: 4.0e7}}"
```

## `example.waveform.sampled_code`

Params: `chips` (up to 64 real chip values), `chip_duration_s` and
`oversample` (table samples per chip, default 8). Chip `j` covers
`[j, j + 1) * chip_duration_s`. `form()` returns the chips as a `sampled`
table; `samples()` evaluates them exactly. It has no `spectrum()`, so it works
in fast time only.

The physics test `tests/physics_pipeline/test_waveform.py` checks the
nlfm pulse in PD (range-Doppler peak at the predicted bin, equal to
`0.8739 |G| sum(Hamming) V` with `G` the pulse's matched gain at the echo
delay, and `|echo| = V`, within twice the cubic interpolation bound) and in
SAR TD (image peak at the target pixel), and that Barker-13 delivered by
`example.waveform.sampled_code` gives the raw PD IQ of cuRF's exact
phase-code form within 1e-3 relative L2.

## `example.timeline.staggered`

Params: `collection_id`, `first_window` (default 0), `epoch_gps_ns`,
`pulse_count`, `start_time_s` (default 0), `pri_s` (1 to 64 positive
intervals, repeating), `first_transmission_id` (default 1), and the sampling
and identity of a fast-time timeline: `carrier_hz`, `peak_power_w`,
`tx_loss` (linear transmit loss, default 1), `sample_count`, `axis0`,
`axis_step`, `receiver_id`, `transmitter_id`, `tx_phase_ref_id` and
`rx_phase_ref_id`. Pulse `k` is sent at `t_k`, with
`t_0 = start_time_s` and `t_(k+1) = t_k + pri_s[k mod n]`; its receive window
starts at the transmission and window `k`'s nominal transmission ID is
`first_transmission_id + k`. Every pulse uses the one carrier, power and
waveform ID 0, and no pulse echoes into a later window (`lookback_s = 0`).
`describe()` reports `uniform_pri` only when every `pri_s` entry is equal, and
always `bounded` and `constant_carrier`. It is host-only. The PD range-Doppler
stage refuses a timeline that is not `uniform_pri`, so use the staggered
timeline in a pipeline without that stage.

```bash
  --set "models.pd_timing={type: example.timeline.staggered, params: {collection_id: 1, epoch_gps_ns: 1400000000000000000, pulse_count: 32, pri_s: [5.0e-5, 6.0e-5], carrier_hz: 7.7e10, peak_power_w: 1, sample_count: 128, axis0: 0, axis_step: 1.0e-8, receiver_id: 7, transmitter_id: 7, tx_phase_ref_id: 1, rx_phase_ref_id: 1}}"
```

The physics test `tests/physics_pipeline/test_timeline.py` checks, in PD,
that each pulse's echo starts at the round-trip delay of the target at that
pulse's time with the radar-equation voltage and that its phase follows the
actual staggered pulse times (a uniform grid of the mean PRI misses); that PD
range-Doppler on this timeline is rejected at composition with a
`$.stages.doppler` error naming `uniform_pri`; and, in SAR TD, that the image
peaks at the target pixel with the radar-equation amplitude (backprojection
needs no uniform PRI).

## Build and install

You need the installed cuRF SDK, CUDA 13, GCC 13 and the SDK's third-party
dependencies. Set `SDK` to the installed prefix, `DEPS` to the dependency
prefix (`/opt/curf/deps` in the development container), and `PLUGIN_PREFIX`
to an absolute install destination for this plug-in. Run from the checkout root:

```bash
cmake -S examples/simulation/plugins/radar-effects -B build/radar-effects-plugin -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CXX_COMPILER=g++-13 -DCMAKE_CUDA_HOST_COMPILER=g++-13 \
  -DCMAKE_PREFIX_PATH="$SDK;$DEPS" \
  -DCMAKE_INSTALL_PREFIX="$PLUGIN_PREFIX"
cmake --build build/radar-effects-plugin
cmake --install build/radar-effects-plugin
```

`find_package(cuRF CONFIG REQUIRED)` finds the SDK, and
`curf_add_plugin` builds a plugin for the SDK's CUDA architectures with the
loader's build manifest. `src/plugin.cpp` defines the two loader entry points
with `CURF_DEFINE_PLUGIN`. The plugin installs to
`$PLUGIN_PREFIX/lib/curf/plugins/libradar_effects_plugin.so`.

## Load and use it

Load the plugin with `--plugin` next to the SDK's plugins and name its types in
place of cuRF's. For the ADC, define the model and add it to the receive
stage's `effects` list after the noise. Set `SDK` and `PLUGIN_PREFIX` to the
installed SDK and example plug-in prefixes. From the repository root:

```bash
plugins=()
for plugin in "$SDK"/lib/curf/plugins/*.so; do plugins+=(--plugin "$plugin"); done
out="$PWD/build/radar-effects-adc"
"$SDK/bin/curf-run" examples/simulation/scenarios/pulse-doppler/point-target/config/pd.yaml \
  "${plugins[@]}" \
  --plugin "$PLUGIN_PREFIX/lib/curf/plugins/libradar_effects_plugin.so" \
  --set "models.pd_noise={type: curf.simulation.receiver.thermal_noise, params: {noise: {mode: hardware, temperature_k: 290, noise_factor: 2, noise_bandwidth_hz: 1.0e8}}}" \
  --set "models.adc={type: example.receiver.adc, params: {bits: 8, full_scale: 2.0e-5}}" \
  --set "stages.pd_receive.models.effects=[pd_noise, adc]" \
  --set "stages.pd_output.params.output_dir=$out/raw" \
  --set "stages.detections.params.output_dir=$out/detections"
```

Expect raw IQ and detection products with complete writer manifests. Choose
a fresh output directory for each run. In a pipeline config the same wiring is:

```yaml
models:
  adc:
    type: example.receiver.adc
    params: {bits: 8, full_scale: 2.0e-5}
stages:
  pd_receive:
    type: curf.simulation.stage.receive
    models: {effects: [pd_noise, adc]}
```

The receive stage checks the effect's `domains()` against the signal and chains
its `describe()` at composition, so the writers and the SAR imagers see the
added quantization noise in the signal's `noise_power`. The physics test
`tests/physics_pipeline/test_receiver.py` runs this ADC after thermal noise
in a PD and a SAR TD pipeline and checks the measured output noise power and
the per-sample quantization error against `sigma^2 + Delta^2 / 6`.

The antenna and the loss replace the models bound to the scatter stage:

```bash
  --set "models.pd_tx_pattern={type: example.antenna.cos_power, params: {peak_gain: 10.0, exponent: 4.0}}" \
  --set "models.pd_rx_pattern={type: example.antenna.cos_power, params: {peak_gain: 10.0, exponent: 4.0}}" \
  --set "models.pd_propagation={type: example.propagation.range_loss, params: {alpha_db_per_km: 100.0}}"
```

In a scenario file, use the full type names:

```yaml
radar:
  antenna: {type: example.antenna.cos_power, peak_gain: 10.0, exponent: 4.0}
  propagation: {type: example.propagation.range_loss, alpha_db_per_km: 2.0}
```

The scatter stage evaluates both antennas on each carrier's body-frame
directions, projects the scattering coefficient through the two fields and then
applies the propagation, before synthesis. The physics test
`tests/physics_pipeline/test_antenna_loss.py` checks, in PD and SAR TD,
the radar-equation amplitude with `Gt = Gr = G0 cos(theta)^n`, the
`cos(theta)^(2n)` power ratio off boresight and the `10^(-alpha 2 R_km / 10)`
power loss.

The scatterer can replace the point mechanism. The composer rejects unused
models, so a config that uses it alone drops the `scene` and `rcs` models and
defines the mechanism under the name the scatter stage binds
(`mechanism: [pd_points]`); to add it next to the point targets instead,
give it its own name and bind both, `mechanism: [pd_points, static]`:

```yaml
models:
  pd_points:
    type: example.scattering.static_points
    params:
      points:
      - {position_m: [30.0, 0.0, 0.0], amplitude: [1.2, -0.5]}
```

The RCS model is bound by cuRF's point mechanism through its `rcs` slot,
so replacing the `rcs` model is enough:

```bash
  --set "models.rcs={type: example.rcs.scaled, params: {factor: 3.0}}"
```

The physics test `tests/physics_pipeline/test_scatter.py` checks the
static points in PD (range-Doppler peak at the predicted bin, radar-equation
amplitude for `sigma = |a|^2`, and the same raw IQ as cuRF's points with
coefficient `a`) and in SAR TD (image peak at the target pixel with the
radar-equation amplitude), and that `example.rcs.scaled` scales the PD echo
and peak power by `factor`. Its mixed-stage tests bind the static points next to
cuRF's points in one SAR TD scatter stage (also split over two
sub-batches) and check that the carriers, signal and truth are those of the
separate runs.

## Write your own model

[Write a model](../../../../docs/how-to/simulation/plugins/write-a-model.md) shows how to build a
new model end to end against the installed SDK and documents every plug-point
interface; the models above are its reference examples.
