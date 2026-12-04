<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Embed the simulator

Link a C++20 application to `cuRF::simulator`. The
[embedded pulse-Doppler example](../../../examples/simulation-to-processing/pulse-doppler/README.md)
provides a complete starting configuration with one monostatic platform,
a pulsed waveform, and a point target.

## Run the pulse-Doppler example

Start in the source checkout inside the development container. Install the
simulator-enabled SDK by following [the build guide](../install/build-and-install.md).
Set `sdk` to that install directory before running these commands.

```bash
sdk="$PWD/build/install"
cmake -S examples/simulation/embedded -B build/first-embedded -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER=/usr/bin/g++-13 \
  -DCMAKE_PREFIX_PATH="$sdk;/opt/curf/deps"
cmake --build build/first-embedded --target pulse_doppler
build/first-embedded/pulse_doppler
```

The program checks its peak against a target starting at 3,000 m and receding at
12 m/s. Expected output is approximately:

```text
Range 3012.91 m, Doppler -781.25 Hz, radial velocity +12.33 m/s
```

The peak lies on the example's discrete range and Doppler bins.

## Run the dwell cycle

Set up the simulator once with the timing, waveform, platform and target scene.
For each dwell, query `next_dwell()` to find the interval that new trajectory
knots must cover. Apply changes with `update_*`, then execute the dwell and
borrow its output. Inspect `last_error()` on the same simulator when a call
fails. Finish reading the borrowed IQ before the next successful execution
or setup. See [embedded dwell contracts](../../reference/simulation/embedded-dwells.md)
for output lifetime, failures, and pipeline rebuilds.

The beam, the PRF, the pulse count, the range gate start, the waveform within
its family, the carrier, the transmit power and the receiver gain change in
place between pulse-Doppler and time-domain SAR dwells. Reserve the longest
dwell and code with `config.capacity` at setup. `update_antenna()` replaces
the antennas with a pipeline rebuild. Call `last_dwell()` after `execute()` to
see whether the dwell took its changes in place or rebuilt, and why
([in place or rebuilt](../../reference/simulation/embedded-dwells.md#in-place-or-rebuilt)).

```cpp
#include <curf/simulator/simulator.hpp>

namespace sim = curf::sim;

curf::Status collect_dwell(curf::Simulator& simulator,
                          const sim::TargetUpdate& targets,
                          sim::DwellOutput& output) {
  sim::NextDwell next{};
  if (const auto status = simulator.next_dwell(next); !curf::is_ok(status)) {
    return status;
  }
  // Supply target knots covering the interval reported in next.
  if (const auto status = simulator.update_targets(targets); !curf::is_ok(status)) {
    return status;
  }
  if (const auto status = simulator.execute(); !curf::is_ok(status)) {
    return status;
  }
  return simulator.device_output(output);
}
```

Pass the baseline configuration to `setup()` before calling this helper.
Use `host_output()` when processing the returned IQ on the CPU.

## Adapt the configuration

Keep the same dwell loop. Choose the waveform and sampling first, then
place the platforms and add one scene feature at a time. Re-run `setup()`
when a feature requires replacing the configuration.

| Add or change | Configuration contract | Runnable example |
| --- | --- | --- |
| Bistatic pulse-Doppler | [Fields and limits](../../reference/simulation/simulator-config.md#bistatic-setup-checks) | [Bistatic pulse-Doppler](../../../examples/simulation/embedded/bistatic/README.md) |
| FMCW and TDM | [Fields and limits](../../reference/simulation/simulator-config.md#fmcw-ramps) | [FMCW and TDM](../../../examples/simulation/embedded/fmcw-mimo/README.md) |
| Land clutter | [Fields and limits](../../reference/simulation/simulator-config.md#land-clutter) | [Land clutter](../../../examples/simulation/embedded/land-clutter/README.md) |
| Mesh scattering | [Fields and limits](../../reference/simulation/simulator-config.md#meshes) | [Mesh scattering](../../../examples/simulation/embedded/meshes/README.md) |
| SAR phase history | [Fields and limits](../../reference/simulation/simulator-config.md#sardescription) | [SAR phase history](../../../examples/simulation/embedded/sar/README.md) |
| Sea clutter | [Fields and limits](../../reference/simulation/simulator-config.md#sea) | [Sea clutter](../../../examples/simulation/embedded/sea-clutter/README.md) |
| Ship motion | [Fields and limits](../../reference/simulation/simulator-config.md#ship-motion-setup-checks) | [Ship motion](../../../examples/simulation/embedded/ship-motion/README.md) |
| Terrain | [Fields and limits](../../reference/simulation/simulator-config.md#terrain) | [Terrain](../../../examples/simulation/embedded/terrain-sar/README.md) |
| Vessel wakes | [Fields and limits](../../reference/simulation/simulator-config.md#wakes) | [Vessel wakes](../../../examples/simulation/embedded/vessel-wake/README.md) |

## Form a SAR image

Call `collection()` for the phase-center positions, sample axis, waveform,
and reference point. The [collection contract](../../reference/simulation/simulator-config.md#sardescription)
explains the fields and their lifetime.

### Fast-time IQ

The processing library (`cuRF::core`, `<curf/signal/sar.h>`, built in every
configuration) forms an image from a negative-phase frequency history referenced to a scene
reference point. It has no public call that turns fast-time samples into one, so prepare the frequency history before calling the imaging API. For pulse `p` with the samples `y_p[n]`, a transform length `F`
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
   [backprojection guide](../../reference/core/backprojection.md#explicit-txrx) for the model and the
   anchored alternative.

### Stepped-frequency history

No time-to-frequency step is needed: multiply each pulse by `conj(W(f_k −
carrier_hz))` computed on the host (nothing for `ideal_fd`), call
`curf_derive_sar_range_sampling(&sampling, first_frequency_hz, frequency_step_hz, samples,
L, nullptr)`, `curf_sar_range_compress` the `[pulses, samples]` history to `[pulses, L]`
with `CURF_FFT_FORWARD`, and `curf_backproject` with the positions
`(transmit_position_m + receive_position_m) / 2`, the description's `scene_reference_m` on every
row, a scene-frame grid and the sampling triple.

The [embedded SAR example](../../../examples/simulation/embedded/sar/main.cpp)
uses its own host backprojection loop to check the collected signal. Use the
Core SDK calls above to form an image with the public GPU interface.
