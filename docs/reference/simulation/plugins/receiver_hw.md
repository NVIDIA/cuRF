<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# receiver_hw

## Purpose

`receiver_hw` is an optional plug-in that registers three receiver-effect models
for the time-domain receive chain: sensitivity time control (STC), an analog
receiver filter, and two baseband analog-to-digital converters (I and Q) with
quantization and clipping. The effects are placed in the `effects` list of the
`curf.simulation.stage.receive` stage and act on the received IQ signal. With none of
them in a chain, nothing this plug-in registers runs and the receive output is
unchanged.

The model equations, validated ranges and limits of the effects are on
[physics/receiver-hardware.md](../../../explanation/simulation/physics/receiver-hardware.md). This page
covers registration, binding, parameters, enabling and tests. The shared
effect checks and prepare lifecycle used by these effects are in the
`radio` library ([radio](../radio-library.md)). The other receiver
effects (thermal noise, gate, phase error, gain, IQ imbalance, DC offset,
correction, blank) belong to the [simulation](simulation.md) plug-in.

The plug-in file is
`<install-prefix>/lib/curf/plugins/libcurf_receiver_hw_plugin.so`. It is
built by default; `-DCURF_BUILD_RECEIVER_HW=OFF` leaves it out. A
configuration that names one of its types while the plug-in is not loaded fails
at composition with `registered type was not found; load the receiver hardware
plug-in curf_receiver_hw_plugin`.

## What it registers

| Type name | Kind | Interface | Reuse policy |
| --- | --- | --- | --- |
| `curf.receiver_hw.stc` | model | `IReceiverEffect` 1.0 | `immutable_model` |
| `curf.receiver_hw.filter` | model | `IReceiverEffect` 1.0 | `gpu_complete` |
| `curf.receiver_hw.adc` | model | `IReceiverEffect` 1.0 | `immutable_model` |

Each effect advertises every receive domain from `domains()`, so an input an
effect cannot take is refused by that effect's own `describe()` with a message
that names the effect.

## Inputs and outputs

The models have no ports. They are bound to the `effects` slot of
`curf.simulation.stage.receive` (interface `IReceiverEffect`, version 1.0, repeated),
which applies them in list order to the `c64` signal `[channel, window, sample]`
in sqrt(W) units. At composition the receive stage chains the effects'
`describe()` calls over the signal description of its input (sample rate, noise
power, noise bandwidth, quantization step, domain) and publishes the result on
its output port.

Order rules enforced by the effects' `describe()` (the position in the list is
the order of application):

| Effect | Refuses | Message prefix |
| --- | --- | --- |
| `stc` | input with receiver noise (`noise_power > 0`), already quantized input, stepped-frequency samples, dechirped samples, bistatic geometry | `stc:` |
| `filter` | already quantized input, stepped-frequency samples, input with noise whose bandwidth is not the sample rate, a missing sample rate, two streams with different sample rates | `filter:` |
| `adc` | already quantized input (one ADC per chain), stepped-frequency samples, `noise_lsb` or `headroom_db` ranging without receiver noise at its input, two streams that resolve different steps | `adc:` |

So STC goes before the noise effect, the filter after noise and before the ADC,
and the ADC last among the effects that act on the sampled signal. The
scenario generator uses the order gate, STC, noise, phase error, filter, gain,
IQ imbalance, DC offset, ADC, correction, blank.

Output description changes: `filter` sets `noise_power` to the input noise
power times the applied kernel's power gain and `noise_bandwidth_hz` to the
sample rate times that gain; `adc` sets `quantization_step` and adds
`step^2 / 6` to `noise_power`; `stc` leaves the description unchanged. The
signal writer records these fields ([signal_io](signal_io.md)).

## Parameters

From `curf-run --describe` of each type. Ranges the schema does not state
come from the constructors and design code named below
(`src/simulator/plugins/receiver_hw/src/`). No other keys are accepted. Every
type accepts `params: {}` (all defaults) except STC, which needs `range_m`.

### `curf.receiver_hw.stc`

| Name | Type | Unit | Default | Valid range | Effect |
| --- | --- | --- | --- | --- | --- |
| `range_m` | number | m | required | finite, greater than 0 (`Stc::Stc` in `stc.cu`) | Range at which the gain reaches one (no attenuation). |
| `exponent` | number | none | 4 | finite, greater than 0 | Power-gain exponent: $G = (R/\text{range\_m})^{\text{exponent}}$ below `range_m`. |
| `max_attenuation_db` | number | dB | 60 | finite, at least 0, and $10^{-A/20}$ a normal `f32` (about 758 dB at most) | Largest attenuation: $G \ge 10^{-A/10}$. |

The gain is $G = \max\big(\min(1, (R/\text{range\_m})^{\text{exponent}}),\, 10^{-A/10}\big)$
at $R = c_0 (t - t_{tx})/2$, applied to the amplitude as $\sqrt{G}$.

### `curf.receiver_hw.filter`

| Name | Type | Unit | Default | Valid range | Effect |
| --- | --- | --- | --- | --- | --- |
| `family` | string | none | `butterworth` | `butterworth`, `chebyshev1`, `bessel` | Analog low-pass prototype. |
| `order` | integer | none | 5 | 1 to 10 | Filter order. |
| `cutoff_hz` | number | Hz | $0.45\,f_s$ | finite, $0 < f_c < f_s/2$ (`design_filter` in `filter_design.cpp`) | Cutoff; for `chebyshev1` the ripple-band edge, for `bessel` the $-3$ dB point. |
| `ripple_db` | number | dB | 0.5 for `chebyshev1` | finite, greater than 0; allowed only with `chebyshev1` | Passband ripple. |
| `compensate_delay` | boolean | none | true | true, false | Advance the output by the filter's group delay at DC. |

A design whose response needs a kernel grid above $2^{18}+1$ samples is refused
(`filter: the response is longer than 2^18 samples; raise cutoff_hz`).

### `curf.receiver_hw.adc`

| Name | Type | Unit | Default | Valid range | Effect |
| --- | --- | --- | --- | --- | --- |
| `bits` | integer | bits | 14 | 2 to 24 | Bits per quadrature. |
| `noise_lsb` | number | LSB | 4 when none of the three range keys is given | finite, greater than 0 | Step $\Delta = s_q / \text{noise\_lsb}$, with $s_q = \sqrt{\text{noise\_power}/2}$ the per-quadrature noise deviation at the ADC input. |
| `headroom_db` | number | dB | absent | finite, greater than 0 | $\Delta = s_q\,10^{h/20}/2^{\text{bits}-1}$. |
| `full_scale_sqrt_w` | number | sqrt(W) | absent | finite, greater than 0 | $\Delta = \text{full\_scale}/2^{\text{bits}-1}$; the only key usable when the signal has no receiver noise. |

At most one of `noise_lsb`, `headroom_db`, `full_scale_sqrt_w` may be given. The
step must be a normal `f32` and $2^{\text{bits}-1}\Delta$ at most 1/16 of the
largest `f32`. Each quadrature is quantized as
$q = \text{clamp}(\text{rint}(x/\Delta),\,-2^{\text{bits}-1},\,2^{\text{bits}-1}-1)$ (in FP64,
`rint` rounding half to even) and written as $q\,\Delta$ in `f32`. A NaN
input takes the lowest code $-2^{\text{bits}-1}$. `noise_lsb` and `headroom_db` need `noise_power > 0` at
the ADC input, otherwise composition fails with `adc: automatic ranging needs
receiver noise; set full_scale_sqrt_w`.

## How to enable

Load the plug-in and list the effects in the receive stage in the order above.
In a scenario file the `radar.receiver` section takes the keys `stc`, `filter`,
`adc` (and the other receiver keys). The scenario
`examples/simulation/scenarios/pulse-doppler/receiver-hardware/hardware.yaml` has:

```yaml
radar:
  receiver:
    stc: {range_m: 1500}
    noise: {temperature_k: 290, noise_factor: 2}
    filter: {}
    adc: {}
```

It expands (`curf-run <scenario> --expand OUT.yaml`) to a pipeline whose
models and receive stage are:

```yaml
models:
  receiver_stc: {type: curf.receiver_hw.stc, params: {range_m: 1500}}
  receiver_noise:
    type: curf.simulation.receiver.thermal_noise
    params: {noise: {mode: hardware, temperature_k: 290, noise_factor: 2}}
  receiver_filter: {type: curf.receiver_hw.filter, params: {}}
  receiver_adc: {type: curf.receiver_hw.adc, params: {}}
stages:
  receive:
    type: curf.simulation.stage.receive
    models:
      effects: [receiver_stc, receiver_noise, receiver_filter, receiver_adc]
```

Validate the scenario with the plug-in loaded:

```bash
<install-prefix>/bin/curf-run <repo>/examples/simulation/scenarios/pulse-doppler/receiver-hardware/hardware.yaml --validate \
  --plugin <install-prefix>/lib/curf/plugins/libcurf_simulation_plugin.so \
  --plugin <install-prefix>/lib/curf/plugins/libcurf_dsp_pc_rd_plugin.so \
  --plugin <install-prefix>/lib/curf/plugins/libcurf_dsp_cfar_plugin.so \
  --plugin <install-prefix>/lib/curf/plugins/libcurf_signal_io_plugin.so \
  --plugin <install-prefix>/lib/curf/plugins/libcurf_receiver_hw_plugin.so
```

The output is `{"valid":true}`. The same command without the last `--plugin`
line fails with `$.models.receiver_stc.type: registered type was not found; load
the receiver hardware plug-in curf_receiver_hw_plugin`.

## Cost and memory

- `stc` and `adc`: one elementwise kernel launch per block; no private storage.
  The STC gain is evaluated in FP64 per sample from the pulse block's device
  caches.
- `filter`: at prepare it creates two cuFFT plans (one for rows of at most
  $M-1$ samples, one for longer rows, with $M = 2^k + 1 \ge 1025$ the kernel
  grid) and their kernel tables, sized by the design. Each block is filtered in
  chunks of whole rows whose segment scratch stays within 256 MiB and within the
  call's `max_bytes` work limit. The scratch buffer is allocated on first use
  and grown when a larger block needs it, with `cudaMallocAsync` on the caller's
  stream, and is reused by later blocks. A work limit below one batch of
  transforms (2 MiB, or one transform when the transform length exceeds
  $2^{18}$) is refused.
- None of the effects waits for the GPU in `apply`.

## Limits

- Only the fast-time and dechirped domains are processed, and only `c64`
  sqrt(W) signals. STC takes fast time only; filter and ADC take fast time and
  dechirped; none takes stepped frequency.
- STC is monostatic only (it uses $c_0(t-t_{tx})/2$) and acts on the incident
  signal, before receiver noise. A receive-only window (no nominal transmission)
  passes with unit gain.
- One ADC per chain. The filter sets the receiver noise bandwidth, so noise
  before it must be white at the sample rate; noise that a real receiver would
  alias in from above half the sample rate is not modeled.
- The filter's response matches the analog prototype only up to the band edge
  region; the exact accuracy and its derivation are on the physics page.
- Effects are bound to one stream description: a filter or ADC applied to two
  streams that resolve different sample rates or steps is refused.
- The set of effects is fixed at these three. A different effect, for example
  an IF mixer or an AGC loop, is a new `IReceiverEffect` model; see
  [Write a model](../../../how-to/simulation/plugins/write-a-model.md).

## Tests

Listed from `ctest -N`.

| Test | What it covers |
| --- | --- |
| `receiver_hw.thermal_noise_bandwidth` | Noise bandwidth of the thermal-noise effect when `noise_bandwidth_hz` is absent. |
| `receiver_hw.stc_gain`, `receiver_hw.stc_order`, `receiver_hw.stc_receive_only` | STC gain against an FP64 reference, order refusals, receive-only windows. |
| `receiver_hw.filter_scipy`, `receiver_hw.filter_response` | Prototypes against `scipy.signal`; the effect's response on a dense off-grid frequency set. |
| `receiver_hw.filter_convolution`, `receiver_hw.filter_chunks`, `receiver_hw.filter_delay`, `receiver_hw.filter_noise` | Output against an FP64 linear convolution (both transform lengths, chunked rows), group-delay compensation, output noise variance. |
| `receiver_hw.filter_bandwidth_check`, `receiver_hw.filter_refusals`, `receiver_hw.filter_dc` | Refusal of non-white noise, refusals of family, order, cutoff, ripple, quantized input and domain, constant input passing unchanged. |
| `receiver_hw.adc_codes`, `receiver_hw.adc_error`, `receiver_hw.adc_sqnr`, `receiver_hw.adc_clipping` | Output codes against a reference, quantization error variance, SQNR of a full-scale tone, clipping fraction and rail counts. |
| `receiver_hw.adc_ranging`, `receiver_hw.adc_refusals` | Step resolution from the noise at the ADC input through gain and filter, refusals. |
| `receiver_hw.order_rules`, `receiver_hw.call_checks` | Order rules in a chain, refusals of a malformed call. |
| `receiver_hw.determinism`, `receiver_hw.no_host_sync` | Bitwise-identical output for repeated runs and different block splits; `apply` makes no host synchronization (it can be captured into a CUDA graph). |
| `physics.pipeline.receiver_hw` | PD scenarios with the receiver hardware keys through the installed SDK: the writer records the stream description; identical IQ across runs and block sizes; composition without the plug-in names `curf_receiver_hw_plugin`; STC on a dechirped scenario is refused by its own message. |
| `scenario.expansion` | The scenario keys `radar.receiver.stc`, `.filter`, `.adc` expand to these model types and only the keys given appear. |
