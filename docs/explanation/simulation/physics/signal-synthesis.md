<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Signal synthesis

Signal synthesis turns the scattering carriers of one block into complex receiver-input
samples in sqrt(W). It is one closed stage, `curf.simulation.stage.synthesize` in
`libcurf_simulation_plugin.so`. Its engine (`Synthesizer`, in
`src/simulator/plugins/simulation/synthesis/synthesizer.hpp`) is private to the stage: no other stage
binds it, and it is not a model slot. Registration, ports and the stage table are on
[the simulation plug-in page](../../../reference/simulation/plugins/simulation.md). Waveform families and the
processing chain are on [waveforms and processing](waveforms-and-processing.md); antenna
fields and propagation loss, which reach synthesis already applied to each carrier, are on
[antenna and propagation](antenna-and-propagation.md).

```mermaid
flowchart LR
  schedule["curf.simulation.stage.schedule<br/>PulseBlock: poses, times, carriers"] --> scatter
  scatter["curf.simulation.stage.scatter<br/>mechanisms, antennas, propagation"] -->|projected CarrierBatch| synth
  schedule --> synth["curf.simulation.stage.synthesize<br/>spreading, sqrt(Pt/Ltx), delay, Doppler, waveform, sum"]
  synth -->|"SignalBlock c64[channel, window, sample], noise-free"| receive["curf.simulation.stage.receive<br/>noise and receiver effects"]
```

## What is modeled

**Scatterer and leg model.** Every scatterer reaches synthesis as one carrier: a scene
position, a velocity and a complex amplitude per source transmission. The scatter stage
forms the amplitude: the mechanism's scattering coefficient (for a point,
$\gamma\sqrt{\sigma}$), the TX and RX antenna fields, the receive aperture $\lambda/\sqrt{4\pi}$
and the propagation factor. Synthesis refuses a carrier batch that is not
`AmpForm::projected` with `kAppliedTxGain`, `kAppliedRxGain` and `kAppliedAtmosphere` set.
Each echo has two legs:

- The transmit leg runs from the transmitter phase center at the source transmission time
  to the scatterer at that same time.
- The receive leg runs from the scatterer to the receive phase center of the window that
  records the sample. With an array, each element has its own phase center and its own leg.

Positions are fixed for the whole transmission (stop-and-hop geometry). Platform and target
motion between transmissions enters through each transmission's own geometry.

**Delay.** The two-way delay is the sum of both leg lengths over $c$, evaluated per carrier,
per source transmission and per receive phase center. The envelope is evaluated at the
analytic fractional delay, or at a whole-sample delay with `delay_sampling:
integer_sample_hold`.

**Doppler.** Pulse-to-pulse Doppler comes from the change of the carrier phase
$-2\pi f_c\tau$ between transmissions. With `motion: intra_pulse_velocity`, synthesis also
adds the two-way range rate inside each transmission: a phase ramp at $f_D$ in fast
time (the envelope delay stays fixed), or a two-way delay that grows over the ramp in
dechirped FMCW. Each leg's rate is that of the scatterer relative to the leg's endpoint, so
the carrier's own velocity, the transmitter's velocity (transmit leg) and the receiver's
velocity (receive leg) all enter, as they do in the truth `doppler_hz`.

**Amplitude.** Synthesis multiplies each carrier by $\sqrt{P_t/L_{tx}}$ and by the two-leg
spreading $1/(4\pi R_t R_r)$. $P_t$ is the transmission's peak power and $L_{tx}$ the
timeline's `tx_loss`. A mechanism that already applied spreading sets `kAppliedSpreading`,
and synthesis then skips the spreading factor. The squared magnitude of one point-target
sample is the two-leg radar equation (see [Equations](#equations)).

**Oscillator phase.** Each sample carries the phase of the TX and RX phase references named
by the timeline (`tx_phase_ref_id`, `rx_phase_ref_id`), whose origins and phases come from
the run context. A block must use one TX and one RX reference.

**Three sample domains.** The bound timeline's domain (`ITimeline::describe().domain`)
selects the response; the stage has no domain parameter.

| Domain | Timeline `domain` | Sample axis | Response per path |
|---|---|---|---|
| Fast time (pulse-Doppler, SAR TD) | `fast_time` | seconds after each window's receive time | delayed baseband envelope times $e^{-i2\pi f_c\tau}$ |
| Physical stepped frequency (SAR FD) | `fd_stepped` | RF frequency in Hz | normalized waveform spectrum $W(f-f_c)/T_{ref}$ times $e^{-i2\pi f\Delta\tau}$, with $\Delta\tau$ relative to the window's scene reference point (SRP) |
| Dechirped FMCW | `dechirped` | seconds after each ramp start (ADC times) | $\mathrm{LO}\cdot\overline{\mathrm{RX}}$ of the window's ramp against each source ramp |

**Echo history.** Without look-back, a window hears only its nominal transmission. With
look-back (a fast-time timeline with positive `timing.lookback_s`, or a dechirped timeline
with positive `fmcw.history_ramps`), every sample sums every source transmission of the
block that lies within the look-back of the window's receive time and whose waveform has
started by that sample. Each source keeps its own time, geometry, ID and carrier. In fast
time the stage queues a device check, before it writes any output, that the look-back
covers every heard echo's two-way delay plus the full pulse; a violation fails the run at a
later block or when the run drains, with "PD look-back must cover propagation delay and full
pulse duration". Dechirped ramps need no such check: each source ramp is gated to its own
support $[0, L)$.

**Inputs that are summed.** One output sums, in this order:

1. up to four carrier inputs (`carrier`, `carrier_1`, `carrier_2`, `carrier_3`);
2. up to two already synthesized signals (`signal_0`, `signal_1`), which must be noise-free
   sqrt(W) streams of the same domain with no gate, blanking or DC; physical FD with a
   non-ideal waveform refuses them;
3. the optional direct path (`direct_path: true`): the free-space transmitter-to-receiver
   signal with no scatterer, from the bound `tx_pattern` and `rx_pattern` (scalar antennas
   only), fast time or dechirped only.

An empty scene gives a cleared (all-zero) signal.

**Noise.** Synthesis output is noise-free: its `SignalDescription.noise_power` is 0. Thermal
noise is added later by the `curf.simulation.receiver.thermal_noise` effect of
`curf.simulation.stage.receive` (see [Equations](#equations) and
[receiver hardware](receiver-hardware.md)).

**What is fixed and what plugs in.**

| Part | Replaceable? | How |
|---|---|---|
| Scattering mechanisms, point scene, RCS model | yes | models bound to `curf.simulation.stage.scatter` and its mechanisms ([model author guide](../../../how-to/simulation/plugins/write-a-model.md)) |
| Antenna patterns, propagation | yes | `tx_antenna`, `rx_antenna`, `propagation` slots of `curf.simulation.stage.scatter` |
| Timeline (schedule, carrier, power, sampling, domain) | yes, through `ITimeline` | `timeline` slot |
| Waveform | partly: the engine evaluates only the closed `WaveformFamily` list; a new pulse shape is delivered as the `sampled` form | `waveform` slot ([waveforms and processing](waveforms-and-processing.md#what-is-modeled)) |
| Direct-path antennas | yes, scalar only | `tx_pattern`, `rx_pattern` slots, bound only with `direct_path: true` |
| Delay, Doppler, spreading, $\sqrt{P_t/L_{tx}}$, oscillator phase, the three domain responses, summation order and precision | no | fixed inside the engine; the five stage parameters are the only controls |
| Receiver noise and effects | yes | `effects` list of `curf.simulation.stage.receive` |

## What is not modeled

- Block-independent look-back gains: a source's antenna gains and RCS are evaluated once per
  block at the receive pose of one window paired with its row (its own window, or, when that
  window is in an earlier block, the block's first later window), so a pulse heard across a
  block boundary can get a different gain with another block size. With
  `intra_pulse_velocity` the direct path's paired receiver position is moved back to the
  transmit instant; the attitude, array offset and beam are not.
- Target motion inside a transmission beyond the first-order term of `intra_pulse_velocity`:
  positions, legs, amplitude and envelope delay stay fixed within each pulse or ramp; there
  is no per-sample geometry and no range migration inside a pulse.
- Intra-pulse motion in physical stepped FD: `motion: intra_pulse_velocity` is refused there.
- Atmospheric dispersion, multipath and any propagation effect beyond what the bound
  `IPropagation` applies per carrier.
- Propagation loss on the direct path: it is free space with only the antenna voltages and
  $\sqrt{P_t/L_{tx}}$.
- Frequency-dependent scattering: a carrier has one amplitude per transmission, applied at
  every sample or RF frequency of that window.
- Mixed waveforms within a pulsed run: pulsed synthesis evaluates waveform ID 0 only.
  Dechirped synthesis evaluates one or two ramp laws (sawtooth or triangle).
- Arrays in physical stepped FD: refused.
- Noise, quantization, gating and other receiver effects: none inside synthesis.

## Equations

**Fast time.** For receive channel $c$, window $w$ and sample $n$:

```math
y_c[w,n] = \sum_{s \in S(w,n)} \sum_{j} a_{j,s}\,\frac{\sqrt{P_s/L_{tx}}}{4\pi R_{t,js} R_{r,jsc}}\;
  u\!\left(t_{s,n} - \tau_{jsc}\right)\;
  e^{\,i 2\pi\left[\Phi(f_s) - f_s \tau_{jsc} - f_{D,js}\, t_{s,n}\right]}
```

```math
t_{s,n} = t_w - t_s + a_0 + n\,\Delta t,\qquad
\tau_{jsc} = \frac{R_{t,js} + R_{r,jsc}}{c},\qquad
R_{t,js} = \lVert \mathbf p_{js} - \mathbf x_{tx,s}\rVert,\quad
R_{r,jsc} = \lVert \mathbf p_{js} - \mathbf x_{rx,wc}\rVert
```

- $y_c[w,n]$: receiver-input sample, sqrt(W).
- $a_{j,s}$: projected carrier amplitude of scatterer $j$ for source $s$ (scattering
  coefficient, antenna fields, receive aperture and propagation already applied), m (field
  per sqrt(W) of radiated power at unit range, as the scatter stage defines it).
- $P_s$: peak power of source transmission $s$, W. $L_{tx}$: timeline `tx_loss`,
  dimensionless, at least 1.
- $R_{t}$, $R_{r}$: transmit and receive leg lengths, m. $\mathbf p_{js}$: scatterer
  position at the source time, m. $\mathbf x_{tx,s}$: transmitter phase center at $t_s$, m.
  $\mathbf x_{rx,wc}$: receive phase center of channel $c$ at window $w$, m.
- $u(t)$: baseband waveform envelope at transmit-local time $t$ (zero outside its support),
  dimensionless.
- $t_w$: receive time of window $w$, s. $t_s$: time of source transmission $s$, s. $a_0$:
  timeline `axis0`, s. $\Delta t$: timeline `axis_step`, s.
- $f_s$: carrier of source $s$, Hz. $\tau$: two-way delay, s. $c$: 299 792 458 m/s.
- $S(w,n)$: the window's nominal transmission without look-back; with look-back, every
  source with $t_s \ge t_w - L_{lb}$ ($L_{lb}$ = `lookback_s`, s) whose waveform has
  started by sample $n$.
- $\Phi(f)$: oscillator phase in cycles (below).
- $f_{D,js}$: in-pulse Doppler, Hz; zero with `motion: stop_and_hop`.

Implemented by `sum_kernel` with the `FastTime` response in
`src/simulator/plugins/simulation/synthesis/synthesis_kernels.cu`; the scale is `receive_scale` in
`src/simulation/builtin/radio/device_math.cuh`.

**In-pulse Doppler** (`motion: intra_pulse_velocity`), `motion_rates` in
`synthesis_kernels.cu`:

```math
f_{D,js} = \frac{f_s}{c}\left[(\mathbf v_j-\mathbf v_{tx,s})\cdot\hat{\mathbf u}_{t}
  + (\mathbf v_j-\mathbf v_{rx,w})\cdot\hat{\mathbf u}_{r}\right],\qquad
\hat{\mathbf u}_{t} = \frac{\mathbf p_{js}-\mathbf x_{tx,s}}{R_{t,js}},\quad
\hat{\mathbf u}_{r} = \frac{\mathbf p_{js}-\mathbf x_{rx,wc}}{R_{r,jsc}},\qquad
\dot\tau_{js} = \frac{f_{D,js}}{f_s}
```

- $\mathbf v_j$: carrier velocity, m/s. $\mathbf v_{tx,s}$: the transmitter's velocity at
  source transmission $s$ (`TxVel`), m/s. $\mathbf v_{rx,w}$: the receiver's velocity of window
  $w$ (`RcvVel`), m/s; every receive element of an array shares it. $\hat{\mathbf u}$: unit
  leg directions, dimensionless. $\dot\tau$: two-way delay rate, s/s (dechirped only). Here $f_D$ is positive for
  an opening range; the sample gets the phase $-2\pi f_D t$, so a receding target's received
  frequency is $-f_D < 0$, the sign that truth `doppler_hz` and the PD Doppler axis report.
- With `intra_pulse_velocity` every position starts at the source's transmit instant $t_s$
  and the ramp runs from it. For an echo of an earlier source (look-back), the window's
  receive phase center, posed at the receive time $t_w$, is moved back to
  $\mathbf x_{rx,wc} - \mathbf v_{rx,w}(t_w - t_s)$ for that path's legs, delay and
  directions, so the receiver's motion is not counted twice. Without look-back $t_w = t_s$.
  `receiver_at_source` in `synthesis_kernels.cuh`.

**Delay sampling.** With `delay_sampling: integer_sample_hold` the envelope argument is
replaced by whole samples, `delayed_envelope` in `device_math.cuh`:

```math
u\!\left(\frac{\operatorname{rint}(t_{s,n}/\Delta t) - \lfloor \tau/\Delta t \rfloor}{1/\Delta t}\right)
```

- $\operatorname{rint}$: round to nearest, ties to even. The carrier phase still uses the
  exact $\tau$.
- A stepped-FM pulse whose receive step equals $1/f_s$ of its authoring rate is instead read
  by integer sample index on its authoring grid, with the same rounding.

**Oscillator phase**, `reference_cycles` in `device_math.cuh` and `phase_clock` in
`synthesis_kernels.cu`:

```math
\Phi(f) = f\,(T_{rx} - T_{tx}) + \phi_{tx} - \phi_{rx}
```

- $T_{tx}$, $T_{rx}$: GPS origins of the TX and RX phase references from the run context,
  s, split into whole seconds, nanoseconds and residual cycles before use.
- $\phi_{tx}$, $\phi_{rx}$: their phases, cycles.

**Physical stepped frequency** (`SteppedFd` response). For window $w$ and RF sample $k$:

```math
Z[w,k] = \sum_j a_{j,w}\,\frac{\sqrt{P_w/L_{tx}}}{4\pi R_{t,j} R_{r,j}}\;
  \frac{W(f_k - f_c)}{T_{ref}}\;
  e^{\,i2\pi\left[\Phi(f_k) - f_k\,\Delta\tau_{j}\right]},\qquad f_k = a_0 + k\,\Delta f
```

```math
\Delta\tau_j = \frac{\left(\lVert\mathbf p_j-\mathbf x_{tx}\rVert - \lVert\mathbf s_w-\mathbf x_{tx}\rVert\right)
 + \left(\lVert\mathbf p_j-\mathbf x_{rx}\rVert - \lVert\mathbf s_w-\mathbf x_{rx}\rVert\right)}{c},\qquad
T_{ref} = \sqrt{\frac{E}{N\,\Delta f}}
```

- $Z[w,k]$: FD sample, sqrt(W) (normalized so that $T_{ref}Z$ is in sqrt(W)·s).
- $f_k$: RF frequency of sample $k$, Hz; $a_0$ = `axis0`, Hz; $\Delta f$ = `axis_step`, Hz;
  $N$ = `sample_count`. $f_c$: timeline `carrier_hz`, Hz.
- $W(\nu) = \int u(t)\,e^{-i2\pi\nu t}\,dt$: waveform spectrum at baseband $\nu$, s;
  closed form for rectangular, phase-code and stepped-FM pulses, 16-node Gauss-Legendre
  panels for LFM (`continuous_spectrum` in
  `src/simulation/builtin/radio/waveform_spectrum.cuh`), the waveform's own `spectrum()`
  for a sampled form. Ideal FD uses $W/T_{ref} = 1$.
- $E$: waveform energy `energy_s`, s. $T_{ref}$: Fourier scale, s.
- $\mathbf s_w$: scene reference point of window $w$ (`srp_scene_m`), m. $\Delta\tau$:
  two-way path difference to the SRP, s, formed as a difference of squares
  (`length_difference` in `include/curf/simulation/radio/propagation_math.cuh`).

The stage records $T_{ref}$ as `fd_fourier_scale_s`, $1/\Delta f$ as `fd_noise_interval_s`
and the FD noise bandwidth $N/E$ (Hz) as `noise_bandwidth_hz` in its output
`SignalDescription`; `fd_scales` in `src/simulator/plugins/simulation/radio/radio_models.hpp`.

**Dechirped FMCW** (`Dechirped` response). For window $w$ (LO ramp $\ell$) and ADC sample
$n$:

```math
x[w,n] = \sum_{s}\sum_j \overline{a_{j,s}}\,\frac{\sqrt{P_s/L_{tx}}}{4\pi R_t R_r}\;
  e^{\,i2\pi\left[f_0\tau' - \Phi(f_0) + \varphi_\ell(u_n) - \varphi_s(t_{s,n} - \tau')\right]},
  \qquad 0 \le t_{s,n}-\tau' < L
```

```math
u_n = a_0 + n\,\Delta t,\qquad \tau' = \tau + \dot\tau\, t_{s,n},\qquad
\varphi(t) = \phi_0 + f_i\,t + \tfrac12 S\,t^2
```

- $f_0$: RF start frequency (timeline `carrier_hz`), Hz. $u_n$: LO-local ADC time, s.
- $\varphi_\ell$, $\varphi_s$: ramp laws of the window's nominal ramp and of the source
  ramp, cycles (`fmcw_modulation_phase_fraction` in
  `include/curf/simulation/radio/fmcw_phase.cuh`); $f_i$: initial
  frequency, Hz; $S$: slope, Hz/s; $\phi_0$: anchor phase, cycles. A triangle up ramp
  continues on its bridge segment after `bridge_start_s`.
- $L$: ramp support, s. $\dot\tau = 0$ with `stop_and_hop`.
- For a sawtooth ramp heard by its own LO this reduces to
  $2\pi(f_0\tau + S\tau u - S\tau^2/2)$: a beat at $S\tau$.

**Direct path** (`direct_kernel`), with $D = \lVert\mathbf x_{rx,wc}-\mathbf x_{tx,s}\rVert$:

```math
y^{dir}_c[w,n] = \sum_{s} \sqrt{\frac{P_s}{L_{tx}}}\,\frac{\lambda_s}{4\pi D}\,g_{tx}g_{rx}\;
  u\!\left(t_{s,n} - D/c\right)\,e^{\,i2\pi[\Phi(f_s) - f_s D/c - f_D t_{s,n}]}
```

```math
f_D = \frac{f_s}{c}\,(\mathbf v_{rx,w}-\mathbf v_{tx,s})\cdot
  \frac{\mathbf x_{rx,wc}-\mathbf x_{tx,s}}{D},\qquad \dot\tau = \frac{f_D}{f_s}
```

- $\lambda_s = c/f_s$, m. $g_{tx}$, $g_{rx}$: TX and RX antenna field voltages along the
  baseline (sqrt of power gain), dimensionless. `field_voltage` in
  `include/curf/simulation/radio/direct_path_math.cuh`. The dechirped
  domain uses the dechirped response with the same scale, and its delay grows over the ramp
  as $D/c + \dot\tau\,t$.
- $f_D$: the baseline's in-pulse Doppler, Hz, only with `motion: intra_pulse_velocity` (zero
  with `stop_and_hop`): the target-echo law of [in-pulse Doppler](#equations) with the
  receiver as the scatterer. A look-back source's receiver is moved back to the source's
  transmit instant as for a target echo, and so is the position at the receive end of the
  baseline that sets $g_{tx}$ and $g_{rx}$. The receive attitude, array offset and beam of
  $g_{rx}$ are still those of the window the source row is paired with (the next limit).

**Radar equation.** For one point target with scalar antennas, the squared magnitude of
$a\sqrt{P/L_{tx}}/(4\pi R_tR_r)$ is

```math
|y|^2 = \frac{P_t\,G_t\,G_r\,\lambda^2\,\sigma\,|\gamma|^2}{(4\pi)^3 R_t^2 R_r^2\,L_{tx}\,L_{p}}
```

- $G_t$, $G_r$: antenna power gains, dimensionless. $\lambda$: carrier wavelength (for
  dechirped FMCW, at the ramp's frequency at the middle ADC sample), m. $\sigma$: realized
  RCS, m². $\gamma$: complex target coefficient. $L_p$: propagation power loss.
  `with_aperture` in `propagation_math.cuh` applies $\lambda/\sqrt{4\pi}$.

**Thermal noise** (applied by `curf.simulation.receiver.thermal_noise` in the receive stage with
`noise.mode: hardware`, `ThermalNoise::variance` in
`src/simulator/plugins/simulation/receiver/effects.cpp`; `noise.mode: rms` sets
$\sigma_n^2$ = `complex_rms_sqrt_w`² directly):

```math
\sigma_n^2 = k_B\,T\,F\,B,\qquad y' = \frac{y}{\sqrt{L_{sys}}} + n,\quad n \sim \mathcal{CN}(0, \sigma_n^2)
```

- $k_B$: Boltzmann constant, J/K. $T$: `temperature_k`, K (default 290). $F$:
  `noise_factor`, dimensionless (default 1). $B$: `noise_bandwidth_hz` in the time domains
  (default the signal's sample rate), or the signal's FD noise bandwidth $N/E$ in stepped FD,
  Hz. $L_{sys}$: `system_loss`, dimensionless. $\sigma_n^2$: noise power, W. Draws are keyed
  by nominal transmission ID, channel and sample.

**Numerical precision.** `include/curf/coordinates/math.hpp` states the policy, and the
engine follows it:

| Quantity | Representation |
|---|---|
| Positions in the pulse cache and carriers, transmit and receive times, carriers | f64 (binary64); positions stored relative to the block anchor, times relative to the block epoch |
| Geometry, leg lengths, delays, Doppler | binary64 |
| Carrier-delay phase $f\tau$ | `reduced_product`: the fractional cycles of the binary64 product plus its FMA residual |
| Phase evaluation | `phase_value`: whole cycles removed before `sincos` |
| Oscillator clock | whole seconds, nanoseconds and residual cycles kept apart |
| Carrier amplitudes | c64 (f32 real and imaginary) |
| Carrier velocities | f32 (f64 also accepted) |
| Peak power | f32 |
| Coherent sums | compensated (Kahan) binary64 per sample; thread-block partial sums combined in a fixed tree order, so results are deterministic run to run |
| Output | c64, rounded once per carrier input added |

The stage parameter `sum: compensated_f64` names the coherent-sum choice; it has one allowed
value.

**Fast paths and how one is selected.** All paths compute the equations above. The engine
picks one per carrier input and per block in `Synthesizer::accumulate`
(`synthesis_kernels.cu`):

| Condition | Path |
|---|---|
| fewer than 1024 carriers in the batch, except the fast-time recurrence row below | `sum_kernel`: one thread per (window, sample) |
| 1024 or more carriers, no scratch | `sum_kernel` split: one 128-thread block per (window, sample), fixed-order reduction |
| 1024 or more carriers, scratch, stepped FD | carrier terms formed once (`prepare_carriers`), then a frequency recurrence (`fd_recurrence`, `fd_finish`) |
| 64 or more carriers, scratch, fast time with an `lfm`, `rectangular` or phase-code pulse and analytic delay | carrier terms formed once, carriers binned and radix-sorted by first 16-sample tile, then a sample recurrence (`td_recurrence`, `td_finish`) over the ⌈carriers / 128⌉ carrier groups the batch can fill |
| 1024 or more carriers, scratch, any other form (Gaussian, stepped FM, sampled, integer hold, dechirped) | carrier terms formed once, then `sum_rows` |

The stage plans the scratch in `configure` when the largest carrier input's capacity is at
least 1024 carriers, or at least 64 for a fast-time recurrence pulse (`kTdRecurrenceCarriers`:
below that the binning and sort cost more than the direct sum saves), and allocates it in `prepare` (`synthesize_stage.cpp`) only in one of
two cases:

- Without look-back: the runtime's memory planner has selected a block shape for the stage
  (`select_shape`), and the scratch is sized for that shape. The planner runs only when the
  pipeline is prepared with planning options: `curf-run` and the scenario composer pass
  them exactly when the pipeline has `execution.memory_plan`; a C++ host passes
  `PlanningOptions` to the executor's `prepare`.
- With look-back: the run qualifies for the history recurrence (fast time, a recurrence
  family with analytic delay, `uniform_pri`, and at most 32 sources heard per window,
  $\lfloor (L_{lb} + t_{after})/T_{PRI}\cdot(1+10^{-9})\rfloor + 1$, with $t_{after}$ =
  `axis0` + (`sample_count` − 1)·`axis_step` − `sample_origin_s`). No planner is involved;
  the scratch holds a chunk of windows that fits in one eighth of the device memory budget,
  and the engine runs one recurrence pass per heard source. A block whose windows hear more
  sources than that count keeps the direct sum.

A memory plan for 64 to 1023 carriers of a fast-time recurrence pulse now includes the
recurrence scratch, so a pipeline with a tight `execution.device_budget_bytes` may need a
larger budget.

In every other case (no look-back and no planner, or look-back that does not qualify) a
batch of 1024 or more carriers takes the split direct sum and a smaller batch the direct sum;
nothing is logged. A window longer than the recurrence's launch grid holds (more than
65,535 tiles: about 1.05M fast-time samples or 524k stepped-FD frequencies) also keeps the
direct sum, and the stage plans no recurrence scratch for it. With look-back, the engine
sums a chunk of windows that fits in every scratch buffer (rows, bins, partial sums and
sort storage), each sized for the largest batch. Keep
`execution.memory_plan` in pipelines with many scatterers.

## Sources

1. W. Kahan, "Further remarks on reducing truncation errors", Communications of the ACM
   8(1), 1965: the compensated summation update (`compensated` in
   `include/curf/coordinates/math.hpp`).
2. T. Ogita, S. M. Rump and S. Oishi, "Accurate sum and dot product", SIAM Journal on
   Scientific Computing 26(6), 2005: the FMA error-free product used for the residual in
   `reduced_product` (`math.hpp`).
3. M. Abramowitz and I. A. Stegun, *Handbook of Mathematical Functions*, 1964: tabulated
   Gauss-Legendre nodes and weights; `continuous_spectrum` in `waveform_spectrum.cuh` uses
   the 16-point rule.

## Parameters

Stage parameters of `curf.simulation.stage.synthesize`, from `curf-run --describe
curf.simulation.stage.synthesize`. Domain checks come from the `Synthesizer` constructor in
`src/simulator/plugins/simulation/synthesis/synthesizer.cpp`.

| Name | Type | Unit | Default | Valid range | Effect |
|---|---|---|---|---|---|
| `sum` | string | none | `compensated_f64` | `compensated_f64` | Compensated binary64 coherent sums. |
| `motion` | string | none | `stop_and_hop` | `stop_and_hop`, `intra_pulse_velocity`; `intra_pulse_velocity` is refused in stepped FD | Adds the in-pulse Doppler phase (fast time) or the growing in-ramp delay (dechirped). Needs carrier velocities. |
| `delay_sampling` | string | none | none in the schema; when absent the envelope uses the analytic fractional delay | `analytic_fractional`, `integer_sample_hold`; accepted only with a fast-time timeline (the constructor refuses the key in the other domains) | `integer_sample_hold` holds the envelope at whole samples. |
| `direct_path` | boolean | none | `false` | refused in stepped FD | Adds the free-space TX-to-RX signal; requires scalar `tx_pattern` and `rx_pattern` bound, and refuses them when false. |

Other quantities that set the synthesized signal come from bound models:

| Quantity | Source |
|---|---|
| $P_t$, $L_{tx}$, carrier, sample axis, domain, look-back, phase-reference IDs | `curf.simulation.timeline` (`peak_power_w`, `tx_loss`, `carrier_hz`, `axis0`, `axis_step`, `sample_count`, `domain`, `timing.lookback_s`) |
| Phase-reference origins and phases | the run context ([built by `curf-run`](../../../reference/simulation/cli.md#run-context) or given in C++), at most eight references |
| Envelope, spectrum, ramp law | the bound `IWaveform` |
| Carrier amplitude, position, velocity | the scatter stage and its mechanisms |

## Validated range and results

Each test below asserts the listed tolerance. Tolerances are the test's own asserted bounds.

| Check | Test | Result |
|---|---|---|
| Raw PD echo magnitude equals the radar-equation voltage times the Barker chip, per pulse | `physics.pipeline.pd` (`test_raw_echo_matches_radar_equation`) | within relative 1e-5 |
| In-pulse Doppler phase ramp equals $2\pi(-2v/\lambda)\Delta t$ per sample | `physics.pipeline.pd` (`test_intra_pulse_doppler_phase_ramp`) | within relative 2e-3, absolute 1e-6 rad |
| In-pulse Doppler of two moving sites: every echo sample is the stop-and-hop sample times $e^{-i2\pi f_D t}$, $f_D$ from each leg's rate relative to its endpoint | `physics.pipeline.bistatic` (`test_two_leg_intra_pulse_doppler`) | magnitude within relative 1e-5, phase within 1e-4 rad; the target-only rate misses by more than 1e-2 rad |
| Receiver noise variance equals $k_BTFB$ | `physics.pipeline.pd` (`test_receiver_noise_variance_is_ktfb`) | mean power within relative $5/\sqrt n$, I and Q variances within relative $5\sqrt{2/n}$ ($n$ = 4096 samples) |
| System loss divides echo power by $L_{sys}$ once | `physics.pipeline.pd` (`test_system_loss_scales_echo_once`) | pass |
| Dechirped phase equals $2\pi(f_0\tau + S\tau u - S\tau^2/2)$ at every sample | `physics.pipeline.fmcw` (`test_dechirped_phase_follows_lo_times_conj_rx`) | within 3e-7 rad |
| Dechirped amplitude equals the radar equation with $\lambda$ at the middle ADC sample | `physics.pipeline.fmcw` (`test_amplitude_matches_radar_equation`) | within relative 3e-7 |
| Beat frequency equals $S\tau$ | `physics.pipeline.fmcw` (`test_beat_frequency_is_slope_times_delay`) | within 0.01 Hz |
| 1100-carrier split sum equals the sum of two 550-carrier direct sums | `physics.pipeline.fmcw` (`test_split_carrier_sum_matches_sum_of_unsplit_batches`) | pass |
| 1100-carrier stepped-FD recurrence equals the sum of two direct batches | `physics.pipeline.sar` (`test_large_fd_batch_matches_sum_of_direct_batches`) | max error 0.4755 of the bound (three c64 roundings plus $10^{-12}\sum_j A_j$) |
| 1100-carrier fast-time recurrence (LFM, Barker-13, 101-chip P4; at rest and moving) equals the sum of two direct batches | `physics.pipeline.sar` (`test_large_td_batch_matches_sum_of_direct_batches`) | max error 0.4751 to 0.6832 of the same bound |
| 200-carrier fast-time recurrence (LFM, Barker-13, 101-chip P4) equals the direct sum of the same batch run without a memory plan | `physics.pipeline.sar` (`test_small_td_batch_recurrence_matches_direct`) | within one c64 rounding plus $10^{-12}\sum_j A_j$ |
| Staggered-PRI echoes start at $\lceil 2R(t_p)/c/\Delta t\rceil$ with the radar-equation voltage, and their phase follows the actual pulse times | `physics.pipeline.timeline` | pass |
| Two-leg echo samples under linear and turning platforms, and the direct path at delay $D/c$ | `physics.pipeline.bistatic` | magnitude within relative 1e-5, phase within 1e-4 rad |
| A sampled Barker-13 form gives the exact form's raw IQ | `physics.pipeline.waveform` (`test_pd_sampled_barker_matches_exact_code`) | relative L2 0.000e+00 |

The two recurrence ratios are printed by `tests/physics_pipeline/test_sar.py`; the ctest
`physics.pipeline.sar` runs that file with pytest's output capture on, so run it with
`python -m pytest -s` and `CURF_SDK=<install-prefix>` in the environment to see them.

## Limits

- The engine is closed: a new delay law, Doppler law, domain or summation scheme cannot be
  added from a plug-in. Pulse shapes outside the closed family list must be delivered as a
  `sampled` form (cubic interpolation; see
  [waveforms and processing](waveforms-and-processing.md#what-is-modeled)).
- Domain and waveform pairs that are refused at composition: `ideal_fd` in fast time;
  `gaussian` in stepped FD; any non-`fmcw` form when dechirped; an `fmcw` form in the other
  domains. A `sampled` form in stepped FD fails at the first block if the waveform has no
  `spectrum()`.
- Pulsed synthesis evaluates waveform ID 0 only; dechirped synthesis accepts one or two ramp
  laws with one support.
- A stepped-FD timeline has no look-back parameter, so stepped FD hears only each window's
  nominal transmission. Look-back needs one receive channel or an array, a causal waveform
  (`sample_origin_s` ≥ 0), and history rows that match the timeline's transmit history
  exactly.
- Channels: up to 64 array elements or up to 4 polarization channels per block.
- One TX and one RX phase reference per block; at most eight phase references in the run
  context.
- Every window of a block must share one sample axis (`axis0`, `axis_step`).
- Blocks with blanking or `AmpSF` presence are refused.
- Without look-back, the large-batch scratch and its recurrence paths need a planner-selected
  block shape (`execution.memory_plan`, or `PlanningOptions` from a C++ host); with
  look-back they need the history conditions above. The scratch is planned from 64 carriers
  for a fast-time `lfm`, `rectangular` or phase-code pulse and from 1024 for every other form.
  Otherwise a batch of 1024 or more carriers takes the slower split direct sum and a smaller
  batch the direct sum, without a warning.
- The direct path ignores the bound propagation model and works with scalar antennas only.

## Tests

`physics.pipeline.pd`, `physics.pipeline.fmcw`, `physics.pipeline.sar`,
`physics.pipeline.waveform`, `physics.pipeline.timeline`, `physics.pipeline.bistatic`,
`physics.pipeline.scatter`, `physics.pipeline.receiver`, `point_legs.far_targets_clear`,
`point_legs.never_accepts_a_rejected_target`.
