<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Receiver hardware

This page states the receive chain that turns the summed echo at the receiver input into
the samples the processing stages read. The chain is one stage, `curf.simulation.stage.receive`,
that applies an ordered list of `IReceiverEffect` models. Two plug-ins supply effects:

- The simulation plug-in (`libcurf_simulation_plugin.so`) registers the built-in effects
  `curf.simulation.receiver.gate`, `.thermal_noise`, `.phase_error`, `.gain`, `.iq_imbalance`,
  `.dc_offset`, `.correction` and `.blank`.
- The opt-in receiver hardware plug-in (`libcurf_receiver_hw_plugin.so`) registers
  `curf.receiver_hw.stc` (sensitivity time control), `curf.receiver_hw.filter` (the
  analog receiver filter) and `curf.receiver_hw.adc` (two baseband ADCs). With none of
  them in a chain, nothing it registers runs.

System loss and thermal noise are stated on
[antennas, propagation, target RCS and receiver noise](antenna-and-propagation.md).
Registration, slots and configuration are on [receiver_hw](../../../reference/simulation/plugins/receiver_hw.md) and
[simulation](../../../reference/simulation/plugins/simulation.md). The shared effect checks and lifecycle live in the
`cuRF::radio` library ([radio](../../../reference/simulation/radio-library.md)).

## What is modeled

**Signal and unit.** Every effect reads and writes `c64` samples in $\sqrt{\mathrm{W}}$ at
the receiver input, laid out `[channel, window, sample]`. The ADC writes quantized values
$q\Delta$ in the same unit, not integer counts. Each effect also transforms the stream's
signal description at composition: noise power, noise bandwidth, sample rate,
quantization step, noise circularity, IQ balance, DC, gate and blanks. The writers record
that description (`noise_power`, `noise_bandwidth_hz`, `sample_rate_hz`,
`quantization_step`) with every frame.

**Chain order.** A scenario builds the chain in this fixed order
(`parse_receiver` in `src/simulator/scenario/src/parse.cpp`):

```mermaid
flowchart LR
  in[synthesized signal] --> gate --> stc[STC] --> noise[system loss + noise] --> phase[phase error]
  phase --> filter --> gain --> iq[IQ imbalance] --> dc[DC offset] --> adc[ADC] --> corr[correction] --> blank[blanking] --> out[receive.signal]
```

A pipeline config lists effects in any order; each effect refuses, at composition, an
input that breaks its rule (see Limits).

**Built-in effects.**

- Gate: zeroes the incident signal outside one receive interval. It comes before any
  noise, so noise outside the gate stays.
- Phase error: multiplies each window by a residual phase of its nominal transmission,
  either a quadratic-plus-cubic polynomial across the whole collection or one authored
  phase per transmission ID.
- Gain: a real voltage gain on signal, noise and DC.
- IQ imbalance: separate I and Q rail gains and a quadrature skew that leaks I into Q.
- DC offset: a constant complex offset.
- Correction: a final complex coefficient on every sample.
- Blanking: samples inside sorted intervals become exactly zero (signal, noise and DC).

**Sensitivity time control (STC).** Each fast-time sample is attenuated by a power law in
the monostatic range $c(t - t_{tx})/2$ of its window's nominal transmission, capped at a
maximum attenuation, before receiver noise. An echo of an earlier transmission takes the
gain of its window time, as hardware STC does. A receive-only window (no nominal
transmission) passes with unit gain.

**Receiver filter.** An analog all-pole low-pass prototype (Butterworth, Chebyshev type I
or Bessel, order 1 to 10) defines the complex-baseband response. Its DC group delay is
compensated by default. The effect applies a finite real kernel, the same on I and Q, as
the linear convolution of each zero-extended window: the filter starts at rest at the
first sample of every window. It sets the receiver's noise bandwidth: the output noise
power is the input's times the kernel's white-noise power gain $\sum g^2$, and the recorded
noise bandwidth becomes $f_s \sum g^2$.

**ADC.** Each quadrature is quantized by a two's-complement mid-tread quantizer with
clipping at the rail codes. The step comes from the noise at the ADC input (so gains and
the filter before it count) or from an authored full scale. The output description gains
the quantization step and the quantization noise of both quadratures.

## What is not modeled

- LNA or mixer compression, intermodulation and AGC.
- ADC aperture jitter, ENOB, DNL, INL and spurs; ADC output as integer counts.
- IF sampling with digital down-conversion and an FMCW high-pass IF filter.
- An analog anti-alias filter before the ADC. Synthesis samples each echo exactly, so an
  FMCW beat above $f_s/2$ folds into the band at full strength, a false target at the wrong
  range, where a real receiver's IF low-pass would suppress it. The `filter` effect acts on
  the sampled signal and cannot remove it. A scenario warns of such targets
  ([plausibility checks](../../../reference/simulation/scenario.md#plausibility-checks)).
- Noise that a real receiver aliases into the band from above $f_s/2$: the filter acts on
  noise that is already white at the sample rate.
- Filter state across windows: each window is filtered as if the input were zero outside
  it.
- STC on dechirped (FMCW) samples, on stepped FD and on bistatic streams.
- Phase noise, channel-to-channel mismatch and clock jitter.

## Equations

### Gate and blanking

```math
t_n = a_0 + n\,\Delta t,\qquad
y_n = \begin{cases} x_n & t_n \in [t_0, t_1) \\ 0 & \text{otherwise}\end{cases}\ \ (\text{gate}),\qquad
y_n = \begin{cases} 0 & t_n \in \bigcup_i [b_i, e_i) \\ x_n & \text{otherwise}\end{cases}\ \ (\text{blank})
```

- $t_n$: time of sample $n$ from the receive-window reference (PD receive time or FMCW LO
  start), s; formed as a separate binary64 multiply and add on host and device.
- $a_0$, $\Delta t$: the window's first-sample time and sample spacing, s.
- $[t_0, t_1)$: `receive_gate_s`, s; $[b_i, e_i)$: `blank_intervals_s`, s.
- $x_n$, $y_n$: input and output samples, $\sqrt{\mathrm{W}}$.

Implemented by `radio::receive_sample_time`, `radio::receive_gate_open` and
`radio::receive_hard_blanked` in
`include/curf/simulation/radio/receive_control.hpp`, and `gate_kernel`
and `blank_kernel` in `src/simulator/plugins/simulation/receiver/effect_kernels.cu`.

### Phase error

```math
y = x\,e^{j\varphi_w},\qquad
\varphi_i = a_2 u_i^2 + a_3 u_i^3,\quad u_i = -1 + \frac{2i}{N-1}\ (N > 1;\ \varphi = 0 \text{ for } N = 1)
```

- $\varphi_w$: phase of the window's nominal transmission, rad; in `table` mode the
  authored `phase_rad` entry for that transmission ID.
- $i$: position of the nominal transmission ID in the collection's ID list (0 to $N-1$).
- $N$: number of transmission IDs of the collection.
- $a_2$, $a_3$: `quadratic_rad`, `cubic_rad`, rad.

The phasor is rounded to binary32. Implemented by `PhaseError::PhaseError` in
`src/simulator/plugins/simulation/receiver/effects.cpp` and `phase_kernel` in
`src/simulator/plugins/simulation/receiver/effect_kernels.cu`.

### Gain, IQ imbalance, DC offset and correction

```math
y = g\,x\ \ (\text{gain}),\qquad
I' = g_I\,I,\quad Q' = g_Q(\sin\epsilon\;I + \cos\epsilon\;Q)\ \ (\text{IQ}),\qquad
y = x + d_I + j d_Q\ \ (\text{DC}),\qquad
y = c\,x\ \ (\text{correction})
```

- $g$: `gain`, linear voltage ratio.
- $I, Q$ and $I', Q'$: input and output quadratures, $\sqrt{\mathrm{W}}$.
- $g_I$, $g_Q$: `gain_i`, `gain_q`, linear voltage ratios; $\epsilon$:
  `quadrature_error_rad`, rad.
- $d_I$, $d_Q$: `dc_sqrt_w`, $\sqrt{\mathrm{W}}$.
- $c$: `coefficient`, complex, dimensionless.

Every coefficient is rounded to binary32 and must stay normal and within $2^{-23}$
relative of its binary64 value. The described noise power becomes $g^2 P$,
$\tfrac12(g_I^2 + g_Q^2\sin^2\epsilon + g_Q^2\cos^2\epsilon)P$ and $|c|^2 P$; DC does not
change it. Implemented by `GainError`, `IqImbalance`, `DcOffset` and `Correction` in
`src/simulator/plugins/simulation/receiver/effects.cpp` and their kernels in
`src/simulator/plugins/simulation/receiver/effect_kernels.cu`.

### STC

```math
R_n = \frac{c}{2}\left(t^{rx}_w - t^{tx}_{k(w)} + a_0 + n\,\Delta t\right),\qquad
G_n = \max\!\left(\min\!\left(1, (R_n/R_0)^{\alpha}\right),\ 10^{-A/10}\right),\qquad
y_n = \operatorname{f32}\!\left(\sqrt{G_n}\right) x_n
```

- $R_n$: monostatic range of sample $n$, m; $R_n \le 0$ gives the cap $10^{-A/10}$.
- $c = 299\,792\,458$ m/s.
- $t^{rx}_w$: receive reference time of window $w$, s; $t^{tx}_{k(w)}$: transmit time of
  the window's nominal transmission, s; both from the pulse block's device caches.
- $G_n$: power gain, linear.
- $R_0$: `range_m`, m; $\alpha$: `exponent`, dimensionless; $A$: `max_attenuation_db`, dB.

The gain is evaluated in binary64 per sample. Implemented by `stc_kernel` in
`src/simulator/plugins/receiver_hw/src/stc.cu`.

### Filter: analog prototype

```math
\frac{H_a(s)}{H_a(0)} = \prod_{k=1}^{N}\frac{1}{1 - s/p_k},\qquad
H(f) = \frac{H_a(j2\pi f)}{H_a(0)}\,e^{+j2\pi f\tau_0},\qquad
\tau_0 = -\sum_{k=1}^{N}\operatorname{Re}\frac{1}{p_k}\ \ (\text{0 without delay compensation})
```

```math
\text{Butterworth: } p_m = -\omega_c\,e^{j\pi m/(2N)},\qquad
\text{Chebyshev I: } p_m = -\omega_c\sinh\!\left(\mu + j\frac{\pi m}{2N}\right),\
\mu = \frac{\operatorname{asinh}(1/\varepsilon)}{N},\ \varepsilon = \sqrt{10^{r/10} - 1},
\qquad m = -N+1, -N+3, \dots, N-1
```

```math
\text{Bessel: } p_k = \omega_c\,\frac{z_k}{\omega_3},\quad
\theta_N(z_k) = 0,\quad
\theta_N(s) = \sum_{i=0}^{N}\frac{(2N-i)!}{2^{N-i}\,i!\,(N-i)!}\,s^i,\quad
\left|\frac{\theta_N(0)}{\theta_N(j\omega_3)}\right| = \frac{1}{\sqrt 2}
```

- $H_a$: analog prototype transfer function; $s$: Laplace variable, rad/s.
- $p_k$: prototype poles, rad/s; $N$: `order`.
- $\omega_c = 2\pi f_c$, $f_c$: `cutoff_hz` (default $0.45 f_s$), Hz. For Chebyshev I it
  is the ripple-band edge, for Bessel the −3 dB point.
- $r$: `ripple_db`, dB; $\varepsilon$, $\mu$: dimensionless.
- $\theta_N$: reverse Bessel polynomial; $z_k$: its roots; $\omega_3$: its −3 dB
  frequency, rad/s (bisection).
- $H(f)$: complex-baseband response, dimensionless; $f$: baseband frequency, Hz.
- $\tau_0$: analog group delay at DC, s, applied as an advance when `compensate_delay` is
  true.

Implemented by `analog_poles`, `bessel_poles` and `analog_response` in
`src/simulation/receiver_hw/src/filter_design.cpp`.

### Filter: applied kernel and convolution

```math
M = 2^{\kappa} + 1,\ \ \kappa = \min\{\kappa \ge 10 : 2^{\kappa} \ge 2S\} \le 18,\qquad
S = \lceil t_s f_s\rceil + \lceil \tau_0 f_s\rceil + 1
```

```math
\tilde g[d] = \frac{1}{M}\sum_{k=-(M-1)/2}^{(M-1)/2} H\!\left(\frac{k f_s}{M}\right) e^{\,j2\pi kd/M},\quad
d = -\ell, \dots, M - \ell - 1,\qquad
g = \frac{w\,\tilde g}{\sum w\,\tilde g},\qquad
y[n] = \sum_{d} g[d]\,x[n-d]
```

```math
P_{out} = P_{in}\sum_d g[d]^2,\qquad B_{out} = f_s \sum_d g[d]^2
```

- $M$: odd design grid, frequencies; $\kappa$: grid exponent, 10 to 18.
- $S$: response span, samples; $t_s$: time after which the impulse-response envelope
  $\sum_k |r_k| e^{\operatorname{Re}(p_k) t}$ stays below $10^{-9}$ of the response peak,
  s ($r_k$: residues).
- $f_s$: the stream's sample rate, Hz.
- $\ell$: kernel lead, samples, $\lceil \tau_0 f_s\rceil + \lfloor (M - S)/2\rfloor$.
- $\tilde g$, $g$: untapered and applied kernels, real, dimensionless; $\sum_d g[d] = 1$.
- $w$: Tukey taper, the rising half of a $(2E+1)$-point Hann window over the outer
  $E = \lfloor M/4\rfloor$ taps at each end, 1 elsewhere.
- $x$, $y$: input and output samples of one `[channel, window]` row, $\sqrt{\mathrm{W}}$;
  $x = 0$ outside the window.
- $P_{in}$, $P_{out}$: described noise power, W; $B_{out}$: recorded noise bandwidth
  (the kernel's equivalent noise bandwidth), Hz.

The convolution runs by overlap-add with cuFFT: transforms of length $L = 2(M-1)$ for rows
of at most $M - 1$ samples, otherwise $L = 4(M-1)$, with $L - M + 1$ input samples per
segment. Each output sample sums at most two segments in segment order, so the result does
not depend on how rows are split into blocks. The kernel table is computed in binary64 and
stored as `c64`. Implemented by `design_filter` and `convolution_table` in
`src/simulation/receiver_hw/src/filter_design.cpp` and `fill_kernel`, `multiply_kernel`,
`gather_kernel` and `Filter::describe` in `src/simulator/plugins/receiver_hw/src/filter.cu`.

### ADC

```math
s_q = \sqrt{P_{in}/2},\qquad
\Delta = \begin{cases}
s_q/\nu & \texttt{noise\_lsb}\\
s_q\,10^{h/20}/2^{b-1} & \texttt{headroom\_db}\\
V_{fs}/2^{b-1} & \texttt{full\_scale\_sqrt\_w}
\end{cases}
```

```math
q = \operatorname{clamp}\!\left(\operatorname{rint}(x/\Delta),\ -2^{b-1},\ 2^{b-1}-1\right),\qquad
y = \operatorname{f32}(q\Delta),\qquad
P_{out} = P_{in} + \Delta^2/6
```

- $s_q$: per-quadrature noise deviation at the ADC input, $\sqrt{\mathrm{W}}$.
- $P_{in}$, $P_{out}$: described noise power before and after, W.
- $\Delta$: quantization step (LSB), $\sqrt{\mathrm{W}}$; resolved in binary64 at
  composition.
- $\nu$: `noise_lsb` (default 4), LSB; $h$: `headroom_db`, dB; $V_{fs}$:
  `full_scale_sqrt_w`, per-quadrature full scale, $\sqrt{\mathrm{W}}$.
- $b$: `bits`, 2 to 24.
- $x$: one quadrature (I or Q) of the input, $\sqrt{\mathrm{W}}$; $q$: integer code;
  $y$: output quadrature, $\sqrt{\mathrm{W}}$.

$x/\Delta$ is the binary64 quotient rounded to nearest; $\operatorname{rint}$ rounds ties
to even. A NaN input takes the lowest code. A clipped component sits exactly on a rail
code, so overrange is counted from the output. $\Delta^2/6$ is the uniform quantization
noise $\Delta^2/12$ of each quadrature. The defaults (14 bits, $\nu = 4$) put full scale
at $2^{13} \Delta = 2048\,s_q$. Implemented by `adc_step`, `Adc::describe` and
`adc_kernel` in `src/simulator/plugins/receiver_hw/src/adc.cu`.

## Sources

1. P. Virtanen et al., "SciPy 1.0: Fundamental Algorithms for Scientific Computing in
   Python," Nature Methods, 2020: the analog prototypes of `scipy.signal.buttap`,
   `cheb1ap` and `besselap(norm='mag')` with `analog=True`, which `analog_poles` and
   `bessel_poles` follow and `receiver_hw.filter_scipy` checks to $10^{-9}$.
2. L. I. Bluestein, "A Linear Filtering Approach to the Computation of Discrete Fourier
   Transform," IEEE Trans. Audio and Electroacoustics, 1970: the chirp identity
   $nk = (n^2 + k^2 - (k-n)^2)/2$ that turns an arbitrary-length DFT into a convolution,
   used by the FP64 host FFT (`src/signal/fft/fft.cpp`) for non-power-of-two lengths
   such as the odd design grid $M$.

## Parameters

Tables match `curf-run --describe TYPE`. Ranges the schema does not state come from the
named constructor.

### `curf.receiver_hw.stc` (fast time)

| Name | Type | Unit | Default | Valid range | Effect |
|---|---|---|---|---|---|
| `range_m` | number | m | required | $> 0$ (`Stc::Stc`) | Range where the gain reaches 1 |
| `exponent` | number | | 4 | $> 0$ (`Stc::Stc`) | Power-law exponent of $G$ |
| `max_attenuation_db` | number | dB | 60 | $\ge 0$; $10^{-A/20}$ a normal binary32 | Cap on the attenuation |

### `curf.receiver_hw.filter` (fast time, dechirped)

| Name | Type | Unit | Default | Valid range | Effect |
|---|---|---|---|---|---|
| `family` | string | | `butterworth` | `butterworth`, `chebyshev1`, `bessel` | Prototype |
| `order` | integer | | 5 | 1 to 10 | Number of poles |
| `cutoff_hz` | number | Hz | $0.45 f_s$ | $0 < f_c < f_s/2$ (`design_filter`) | Cutoff |
| `ripple_db` | number | dB | 0.5 (chebyshev1) | $> 0$; only with `chebyshev1` | Passband ripple |
| `compensate_delay` | boolean | | true | | Advance by $\tau_0$ |

A response whose span needs a grid above $2^{18} + 1$ is refused
(`filter: the response is longer than 2^18 samples; raise cutoff_hz`).

### `curf.receiver_hw.adc` (fast time, dechirped)

| Name | Type | Unit | Default | Valid range | Effect |
|---|---|---|---|---|---|
| `bits` | integer | | 14 | 2 to 24 | Bits per quadrature |
| `noise_lsb` | number | LSB | 4 when no range option is given (`Adc::Adc`) | $> 0$ | $\Delta = s_q/\nu$ |
| `headroom_db` | number | dB | | $> 0$ | Full scale $10^{h/20} s_q$ |
| `full_scale_sqrt_w` | number | $\sqrt{\mathrm{W}}$ | | $> 0$ | Per-quadrature full scale; the only option without receiver noise |

At most one of `noise_lsb`, `headroom_db`, `full_scale_sqrt_w`. $\Delta$ must be a normal
binary32 and $2^{b-1}\Delta$ at most 1/16 of the binary32 maximum (`adc_step`).

### Built-in effects

| Type | Name | Type | Unit | Default | Valid range | Effect |
|---|---|---|---|---|---|---|
| `curf.simulation.receiver.gate` | `receive_gate_s` | number[2] | s | required | finite, begin < end | Open interval $[t_0, t_1)$ |
| `curf.simulation.receiver.phase_error` | `mode` | string | | required | `polynomial`, `table` | Phase law |
| | `transmission_ids` | integer[] | | required (table); in polynomial mode this or `first_transmission_id` with `transmission_count`, exactly one (`PhaseError::PhaseError`) | distinct, $\ge 0$; 0 only for dechirped ramp indices | Collection's transmission IDs in order |
| | `first_transmission_id`, `transmission_count` | integer | | (polynomial) | $\ge 0$; count 1 to $2^{31}-1$; together, instead of `transmission_ids` | IDs $F$ to $F+N-1$ |
| | `quadratic_rad`, `cubic_rad` | number | rad | 0 | finite | $a_2$, $a_3$ |
| | `phase_rad` | number[] | rad | required (table) | one per ID | Per-ID phase |
| | `source_id` | string | | required (table) | 1 to 63 bytes | Label |
| `curf.simulation.receiver.gain` | `gain` | number | linear | required | $> 0$ (`GainError::GainError`) | Voltage gain |
| `curf.simulation.receiver.iq_imbalance` | `gain_i`, `gain_q` | number | linear | 1 | $> 0$ (`IqImbalance::IqImbalance`) | Rail gains |
| | `quadrature_error_rad` | number | rad | 0 | finite | Skew $\epsilon$ |
| `curf.simulation.receiver.dc_offset` | `dc_sqrt_w` | number[2] | $\sqrt{\mathrm{W}}$ | required | finite | $[d_I, d_Q]$ |
| `curf.simulation.receiver.correction` | `coefficient` | number[2] | | required | nonzero | $c$ as [re, im] |
| | `id` | string | | required | 1 to 63 bytes | Label |
| `curf.simulation.receiver.blank` | `blank_intervals_s` | number[][2] | s | required | sorted, disjoint (touching allowed), each begin < end | Blank intervals |
| | `maximum_setup_bytes` | integer | bytes | no limit | $\ge 0$ | Budget for 16 bytes per interval |

Domains: gate, IQ imbalance, DC offset and blanking act in fast time and dechirped only;
phase error, gain and correction also in stepped FD.

### Scenario keys

Under `radar.receiver` (`parse_receiver` in `src/simulator/scenario/src/parse.cpp`): `gate_s`,
`stc`, `system_loss` and `noise` (see
[antennas, propagation, target RCS and receiver noise](antenna-and-propagation.md#scenario-keys)),
`phase_error` (`{quadratic_rad, cubic_rad}` or `{phase_rad, source_id}`; the IDs come
from the radar), `filter`, `gain`, `iq`, `dc_sqrt_w`, `adc`, `correction`, `blanks_s`.
`stc`, `filter` and `adc` pass their maps through and need the receiver hardware plug-in;
an empty map gives the defaults (`stc` needs `range_m`). Without the plug-in, composition
fails with `load the receiver hardware plug-in curf_receiver_hw_plugin`.

`examples/simulation/scenarios/pulse-doppler/receiver-hardware/hardware.yaml` uses STC, noise, filter and
ADC. This full chain, set in place of its `radar.receiver`, validates and expands to the
eleven effects in the order above:

```yaml
radar:
  receiver:
    gate_s: [0.0, 5.0e-5]
    stc: {range_m: 1500}
    system_loss: 2.0
    noise: {temperature_k: 290, noise_factor: 2}
    phase_error: {quadratic_rad: 0.1, cubic_rad: -0.05}
    filter: {family: chebyshev1, order: 4, ripple_db: 0.5}
    gain: 2.0
    iq: {gain_i: 1.0, gain_q: 1.01, quadrature_error_rad: 0.01}
    dc_sqrt_w: [1.0e-7, 0.0]
    adc: {bits: 12, headroom_db: 20}
    correction: {coefficient: [1.0, 0.0], id: cal-1}
    blanks_s: [[0.0, 1.0e-6]]
```

```bash
<install-prefix>/bin/curf-run <repo>/examples/simulation/scenarios/pulse-doppler/receiver-hardware/hardware.yaml --validate \
  --plugin <install-prefix>/lib/curf/plugins/libcurf_simulation_plugin.so \
  --plugin <install-prefix>/lib/curf/plugins/libcurf_receiver_hw_plugin.so \
  --plugin <install-prefix>/lib/curf/plugins/libcurf_signal_io_plugin.so \
  --plugin <install-prefix>/lib/curf/plugins/libcurf_dsp_pc_rd_plugin.so \
  --plugin <install-prefix>/lib/curf/plugins/libcurf_dsp_cfar_plugin.so
```

## Validated range and results

Each test below asserts the listed tolerance. The third column is the tolerance the test
asserts in its source against FP64 host references (`tests/receiver_hw/reference.hpp`)
or closed forms, not a measured error. The one measured figure, the filter response error,
is the worst value `receiver_hw.filter_response` prints, and is marked as measured.

| What | Conditions | Asserted tolerance (test source) | Test |
|---|---|---|---|
| STC gain per sample | $R_0 = 3$ km, $\alpha = 3.5$, $A = 40$ dB; samples before the transmission, on the law, at the cap and at unit gain; a window hearing an older transmission | within $2\times10^{-6}$ relative of the FP64 law; description unchanged | `receiver_hw.stc_gain` |
| STC order and domain rules | noise, quantized, stepped FD, dechirped, bistatic input; gate before it | refused with the effect's message; gate passes through | `receiver_hw.stc_order` |
| STC receive-only window | one window without a nominal transmission | unit gain on that window, others attenuated | `receiver_hw.stc_receive_only` |
| Prototypes | tabulated `scipy.signal` responses and DC group delays, cutoff 0.3 Hz | analog response within $10^{-9}\max(\lvert H\rvert, 10^{-3})$ and $\tau_0$ within $10^{-9}$ relative | `receiver_hw.filter_scipy` |
| Filter response | every family at orders 1, 5, 10, default cutoff, $M = 1025$, 62 977 off-grid frequencies up to $0.48 f_s$ where $\lvert H\rvert > 10^{-3}$ | magnitude within $10^{-4}$ relative and phase within $10^{-4}$ rad. Measured worst: magnitude $6.3\times10^{-5}$ (Butterworth order 10), phase $6.4\times10^{-5}$ rad (Chebyshev I order 5) | `receiver_hw.filter_response` |
| Linear convolution | several segments, both transform lengths, chunked rows | within $10^{-6}$ of the window peak of the FP64 convolution with the applied kernel; a work limit below one transform batch is refused | `receiver_hw.filter_convolution`, `receiver_hw.filter_chunks` |
| Delay compensation | band-limited pulse, every family and order 1, 5, 10 | centroid moves less than 0.02 samples with compensation and by $\tau_0 f_s$ within 0.02 samples without | `receiver_hw.filter_delay` |
| Filter noise | white noise, $10^6$ samples away from window edges | output variance within 1 % of $P\sum g^2$; described power and ENBW within $10^{-12}$ | `receiver_hw.filter_noise` |
| Filter input rules and DC | noise not white at $f_s$; bad family, order, cutoff, ripple, quantized or FD input; constant unit-magnitude input, every family and order 1, 5, 10 | refused; constant passes within $10^{-5}$ absolute, one grid length $M$ away from the window edges | `receiver_hw.filter_bandwidth_check`, `receiver_hw.filter_refusals`, `receiver_hw.filter_dc` |
| ADC codes | 2, 8, 14 and 24 bits; dyadic and non-dyadic steps; exact ties at $\pm0.5$, $\pm1.5$, $\pm2.5$ LSB; clipping | $\operatorname{rint}(y/\Delta)$ equals the reference code for every output component (ties to even) | `receiver_hw.adc_codes` |
| ADC error statistics | Gaussian input, $s_q = 4\Delta$, $10^6$ samples per quadrature | error variance within 1 % of $\Delta^2/12$; mean within $0.01\Delta$ | `receiver_hw.adc_error` |
| ADC SQNR | full-scale tone, 10, 12 and 14 bits | within 0.3 dB of $6.02\,b + 1.76$ dB | `receiver_hw.adc_sqnr` |
| ADC clipping | Gaussian input, `headroom_db: 6` | clipped fraction per quadrature within 5 binomial standard deviations of the Gaussian tail; rail counts equal a host recount | `receiver_hw.adc_clipping` |
| ADC ranging and refusals | gain 2 or the filter before the ADC; bad options | $\Delta$ within $10^{-12}$ of the formulas; description $+\Delta^2/6$; refusals as listed | `receiver_hw.adc_ranging`, `receiver_hw.adc_refusals` |
| Chain rules, determinism, graphs, call checks | STC after noise, filter after the ADC, two ADCs; the scenario order STC, noise, filter, gain, ADC; two runs and block splits of 1, 3 and 2 windows; capture of `apply` in a CUDA graph; another run's block, an overlapping output, the legacy stream, an unprepared ADC | the three misorders refused and the scenario order composes; output bitwise identical; the captured graph reproduces the direct output; bad calls refused | `receiver_hw.order_rules`, `receiver_hw.determinism`, `receiver_hw.no_host_sync`, `receiver_hw.call_checks` |
| End to end | PD scenario with noise, filter and default ADC; STC, noise, filter and ADC in one block and in 8-pulse blocks; plug-in missing; STC on FMCW | recorded noise power minus $\Delta^2/6$ equals $kT$ times the recorded ENBW within $10^{-6}$ relative, and step $= s_q/4$ of that filtered noise within $10^{-12}$; every output component a code in $[-8192, 8191]$; bitwise identical across runs and splits; missing plug-in named; STC refused on dechirped | `physics.pipeline.receiver_hw` |
| ADC from another plug-in after thermal noise | PD and SAR TD, 8 bits, full scale $2\times10^{-5}\,\sqrt{\mathrm{W}}$ | output power $\sigma^2 + \Delta^2/6$ and error power $\Delta^2/6$ within 5 standard deviations. A polynomial phase error over `first_transmission_id`/`transmission_count` writes the same bytes as over the listed 32 IDs and differs from zero phase | `physics.pipeline.receiver` |

## Limits

- **Order rules** (each effect's `describe()`): the gate must come before noise, DC,
  blanking and other gates; STC before noise and the ADC, fast time only, monostatic only;
  thermal noise and DC before blanking; IQ imbalance with circular input noise, and not after a non-identity IQ imbalance (an
  identity one, with equal gains and no quadrature error, may precede it);
  the filter before the ADC, in the time domains, and only on noise that is white at the
  sample rate (`noise_bandwidth_hz` equal to `sample_rate_hz` within $10^{-9}$ relative);
  one ADC per chain; one blanking effect.
- The ADC's automatic ranging (`noise_lsb`, `headroom_db`) needs receiver noise before it;
  without noise only `full_scale_sqrt_w` is accepted.
- The filter's response is checked only up to $0.48 f_s$; the band next to Nyquist is not
  exact, since $H(f)$ jumps at $\pm f_s/2$ and the kernel is finite and tapered.
- The first samples of each window carry less filtered noise while the filter settles.
- A filter or ADC applied to two streams needs the same sample rate (filter) or the same
  resolved step (ADC).
- The filter grows its segment scratch on the caller's stream with `cudaMallocAsync`,
  outside the runtime pools, up to 256 MiB or the call's `max_bytes` work limit; a limit
  below one transform batch is a work-limit error. Its cuFFT plans and kernel tables are
  made at prepare.
- Phase error follows a re-arm or restage through the collection start's transmission-ID
  shift, which a timeline must report (`curf.simulation.timeline` does); with another
  timeline the re-arm is refused. Outside dechirped FMCW every ID must be positive.
- The built-in effects pass at most 512 windows per call to their kernels; the three
  receiver hardware effects accept any window count.
- Thermal noise and phase error refuse a block that contains a receive-only window (no
  nominal transmission): `receiver requires an explicit nominal TX per window`. STC passes
  such a window with unit gain.
- Every effect requires round-to-nearest floating-point mode at setup.

## Tests

`receiver_hw.thermal_noise_bandwidth`, `receiver_hw.stc_gain`, `receiver_hw.stc_order`,
`receiver_hw.stc_receive_only`, `receiver_hw.filter_scipy`, `receiver_hw.filter_response`,
`receiver_hw.filter_convolution`, `receiver_hw.filter_chunks`, `receiver_hw.filter_delay`,
`receiver_hw.filter_noise`, `receiver_hw.filter_bandwidth_check`,
`receiver_hw.filter_refusals`, `receiver_hw.filter_dc`, `receiver_hw.adc_codes`,
`receiver_hw.adc_error`, `receiver_hw.adc_sqnr`, `receiver_hw.adc_clipping`,
`receiver_hw.adc_ranging`, `receiver_hw.adc_refusals`, `receiver_hw.order_rules`,
`receiver_hw.determinism`, `receiver_hw.no_host_sync`, `receiver_hw.call_checks`,
`physics.pipeline.receiver_hw`, `physics.pipeline.receiver`, `physics.pipeline.pd`.
