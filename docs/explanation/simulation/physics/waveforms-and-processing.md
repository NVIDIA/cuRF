<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Waveforms and processing

This page gives the transmitted waveform models, the received-signal models of
pulse-Doppler (PD) and FMCW, how pulses are grouped into dwells, CPIs and blocks, and the
math of the shipped processing stages at the level needed to read their outputs. The
synthesis of the received samples is on [signal synthesis](signal-synthesis.md). Each
processing stage's parameters, ports and costs are on its plug-in page:
[dsp_pc_rd](../../../reference/simulation/plugins/dsp_pc_rd.md), [dsp_mti](../../../reference/simulation/plugins/dsp_mti.md),
[dsp_cfar](../../../reference/simulation/plugins/dsp_cfar.md), [dsp_cluster](../../../reference/simulation/plugins/dsp_cluster.md),
[dsp_fmcw_fft](../../../reference/simulation/plugins/dsp_fmcw_fft.md) and
[dsp_beamforming](../../../reference/simulation/plugins/dsp_beamforming.md). Array layouts and sign conventions are
collected in [conventions](../../../reference/simulation/conventions.md).

```mermaid
flowchart LR
  subgraph PD
    rx1[receive] --> pc[curf.dsp_pc_rd.pulse_compression] --> bf1[curf.dsp_beamforming.beamforming<br/>optional] --> mti[curf.dsp_mti.mti<br/>optional] --> rd[curf.dsp_pc_rd.range_doppler] --> cfar1[curf.dsp_cfar.cfar] --> cl[curf.dsp_cluster.detection_cluster<br/>optional]
  end
  subgraph FMCW
    rx2[receive] --> rf[curf.dsp_fmcw_fft.range_fft] --> bf2[curf.dsp_beamforming.beamforming<br/>optional] --> df[curf.dsp_fmcw_fft.doppler_fft] --> rc[curf.dsp_fmcw_fft.rx_combine<br/>optional] --> cfar2[curf.dsp_cfar.cfar]
  end
```

## What is modeled

**Waveform families.** <a id="waveform-families"></a> Synthesis and processing read a
waveform only through `IWaveform`. `IWaveform::form()` returns a `WaveformForm` whose
`family` is one of a closed list (`WaveformFamily` in
`include/curf/simulation/interfaces.hpp`): `lfm`, `gaussian`,
`rectangular`, `ideal_fd`, `phase_code`, `stepped_fm`, `sampled` and `fmcw`. The synthesis
engine evaluates the first six and `fmcw` exactly from their parameters. A waveform model
from another plug-in can deliver any other pulse as `sampled`: a table of complex samples at
a stated rate, which synthesis interpolates with a cubic Catmull-Rom kernel. No other form
can be added without changing the engine.

The shipped models map their `family` parameter onto those forms:

| Model, `family` | Form | Pulse $u(t)$ on its support | Duration and energy |
|---|---|---|---|
| `curf.simulation.waveform.pulsed`, `lfm` | `lfm` | $e^{\,i2\pi(\frac12 S t^2 - \frac12 B t)}$ on $[0,T)$, $S = B/T$ | $T$ = `duration`; $E = T$ |
| `gaussian` | `gaussian` | $e^{-\frac12 (t/\sigma)^2}$ on $\lvert t\rvert \le K\sigma$ (closed) | $E = \sqrt\pi\,\sigma\,\mathrm{erf}(K)$, $K$ = `support_sigma` ≤ 8 |
| `rectangular` | `rectangular` | 1 on $[t_0, t_0+T)$ | $E = T$ |
| `ideal_fd` | `ideal_fd` | flat spectrum $W = 1$ (stepped FD only) | $E$ = `pulse_energy` |
| `barker13`, `barker`, `polyphase`, `phase_code` | `phase_code` | chip $c_m$ on $[t_0 + m\tau_c,\ t_0 + (m+1)\tau_c)$ | $T = E = M\tau_c$ |
| `stepped_fm` | `stepped_fm` | step $j$: $e^{\,i2\pi f_j (t - t_j)}$, phase restarted at each step edge $t_j$ | $T = E = N_s \cdot n_{step}/f_s$ |
| `curf.simulation.waveform.fmcw`, `up`, `down`, `triangle` | `fmcw` | ramp phase $\phi_0 + f_i t + \frac12 S t^2$ on $[0,L)$; a triangle has an up law (ID 0) and a down law (ID 1) | $E = L$ |

Phase codes:

| `family` / `code` | Chip phase (radians) | Count |
|---|---|---|
| `barker13` | signs `+++++--++-+-+` | 13 |
| `barker` | Barker signs | `chip_count` in {2, 3, 4, 5, 7, 11, 13} |
| `polyphase`, `frank` | $2\pi i j / n$, chip $k = in + j$ | $n^2$ |
| `polyphase`, `p1` | $-(\pi/n)(n-1-2i)(in+j)$ | $n^2$ |
| `polyphase`, `p2` | $(\pi/2n)(n-1-2i)(n-1-2j)$ | $n^2$, $n$ even |
| `polyphase`, `p3` | $\pi k^2/M$ | $M$ |
| `polyphase`, `p4` | $\pi k(k-M)/M$ | $M$ |
| `polyphase`, `zadoff_chu` | $-\pi q k^2/M$ ($M$ even), $-\pi q k(k+1)/M$ ($M$ odd), root $q$ = `sequence_index` coprime with $M$ | $M$ |
| `phase_code` | authored unit-magnitude complex chips, normalized | any $M \ge 1$ |

The named generators keep their raw `cos`/`sin` values; `phase_code` chips are checked to
unit magnitude within 1e-12 and normalized. A phase code of waveform ID 0 can be replaced
between dwells (`replace_chips`, used by `Session::rearm`).

**Which form each domain accepts** (checked by `curf.simulation.stage.synthesize` at composition):

| Domain | Accepted forms | Waveform data used |
|---|---|---|
| fast time (PD, SAR TD) | every form except `ideal_fd` and `fmcw` | the form, evaluated at each sample |
| physical stepped FD (SAR FD) | every form except `gaussian` and `fmcw` | closed-form spectra of the exact forms; `spectrum()` for `sampled` |
| dechirped (FMCW) | `fmcw` only | each waveform ID's ramp law |

**Pulse-Doppler signal model.** A fast-time timeline schedules transmissions and receive
windows. Window $w$ starts at its nominal transmission time $t_w$ and records
$N$ = `sample_count` samples at $t_w + a_0 + n\Delta t$. The received echo of a point target
is the delayed pulse $u(t-\tau)$ with carrier phase $e^{-i2\pi f_c\tau}$ (see
[signal synthesis](signal-synthesis.md#equations)). A receding target therefore has negative
Doppler in PD.

**Dwell, CPI and block timing.**

- *Collection (dwell).* One timeline is one collection with an ID (`collection_id`), an epoch
  and a fixed count of receive windows. `Session::rearm` starts the next collection: its ID
  is one higher and every transmission ID is offset by the dwell number times the largest
  configured ID; stepped-FD and dechirped timelines refuse a restart.
- *Pulse schedule (fast time).* Either explicit `pulse_times_s` with `transmission_ids`, or
  generated `timing`: `fixed_prf` (`prf_hz`) or `staggered_pri` (a repeating
  `pri_pattern_s`), optional uniform jitter in $[-b, b]$ (`jitter_bound_s`, $2b$ below every
  PRI) drawn from the seed, collection and transmission ID, optional `fill_count` earlier
  transmissions without a window, and `lookback_s`. A window's samples hear its own pulse,
  plus, with look-back, every earlier transmission within `lookback_s`.
- *Pulse schedule (stepped FD).* Strict `fixed_prf` timing or explicit times; one SRP row and
  aFDOP, TOA1 and TOA2 values per pulse (see [SAR imaging](sar-imaging.md)).
- *Ramp schedule (dechirped).* The `fmcw` object: `first_ramp_id`, `ramp_count`, `origin_s`,
  `interval_s` (sawtooth ramp start to start), `sweep_interval_s` (triangle pair; the
  scenario sets it to 2 / `prf_hz`) and `history_ramps`. Ramp $k$ uses waveform ID $(k - \text{first\_ramp\_id}) \bmod$ (law
  count). Its carrier is `carrier_hz` plus the ramp law's frequency at the middle ADC sample.
  With `tx_sequence` (time-division transmit antennas) ramp $k$ transmits from antenna
  `tx_sequence[`$(k - \text{first\_ramp\_id}) \bmod$ length`]` of the array, which only moves
  its transmit position; timing, law and carrier are those of a single-antenna ramp.
- *Block.* The runtime moves the collection in blocks (`execution.blocks`, each with
  `window_begin` and `window_count`), at most 512 windows each. A block's header also carries
  `tx_count`: without look-back it equals `window_count`; with look-back it is the number of transmissions the
  block's windows hear, which the runtime takes from the timeline. `execution.memory_plan`
  lets the runtime re-partition a collection into blocks of `pulses_per_block` windows (with
  look-back, only an explicit `pulses_per_block`).
- *CPI.* `curf.dsp_pc_rd.range_doppler` treats the whole timeline as one CPI of any length. It
  copies each block's compressed pulses into a CPI buffer in order and runs the Doppler FFT
  on the block that completes the CPI; earlier blocks publish no map. A run that ends early
  fails with "PD range-Doppler CPI ended after N of P windows". The FMCW Doppler FFT
  transforms the chirps of each input block.

**Pulse compression** (`curf.dsp_pc_rd.pulse_compression`). The stage samples the waveform at
the receive rate once (`IWaveform::samples`), builds the conjugate-reversed, optionally
tapered reference, and filters every pulse by FFT. Its output keeps only the
$N - L + 1$ fully overlapped lags.

**MTI** (`curf.dsp_mti.mti`). A three-pulse canceller along the pulse axis of each input
pulse array; the end pulses take one-sided first differences.

**Range-Doppler** (`curf.dsp_pc_rd.range_doppler`). A windowed, zero-padded FFT over the CPI's
pulses, fftshifted and cropped back to $P$ rows.

**FMCW FFTs** (`curf.dsp_fmcw_fft.range_fft`, `curf.dsp_fmcw_fft.doppler_fft`). A windowed FFT over
each chirp's ADC samples, divided by $\sqrt{F_r}$; then a windowed FFT over a regular subset
of chirps, divided by $\sqrt{F_d}$ and fftshifted. Both windows (Hamming by default) come
from the same shared taper code and family set as the PD range taper and Doppler window and
are applied unnormalized, so the map amplitude includes each window's coherent gain. `curf.dsp_fmcw_fft.rx_combine` forms the noncoherent
$\sqrt{\sum_c |X_c|^2}$ over receive channels.

**CFAR** (`curf.dsp_cfar.cfar`). Cell-averaging CFAR on each [Doppler, range] map with a guard
rectangle and a training rectangle; edge cells use only the training cells inside the map.

**Clustering** (`curf.dsp_cluster.detection_cluster`). GPU DBSCAN over the detected cells, with
each axis scaled by its `cluster_extents`, and physical coordinates of each cluster from the
map axes.

**Beamforming** (`curf.dsp_beamforming.beamforming`). One fixed narrowband steering vector over the
receive elements of an `IArrayGeometry`.

## What is not modeled

- Waveform forms outside the closed list, except through `sampled`.
- Mixed pulsed waveforms in one run: pulsed synthesis and compression use waveform ID 0.
- Doppler-tolerant or mismatched filtering other than the optional range taper; the
  compression output is a circular FFT filter cropped to the valid lags, not a full linear
  convolution.
- Range-ambiguity resolution: PD range coordinates are apparent ranges within the receive
  window.
- PD Doppler processing on a timeline without `uniform_pri` and `constant_carrier`
  (composition refuses it, naming the missing capability).
- Wideband or true-time-delay beamforming, multiple beams per stage and near-field focusing.
- CFAR variants other than cell averaging (no OS-CFAR or GO/SO-CFAR).
- Tracking.

## Equations

**LFM pulse** (`envelope` in `src/simulation/builtin/radio/device_math.cuh`):

```math
u(t) = e^{\,i2\pi\left(\frac12 S t^2 - \frac12 B t\right)},\quad 0 \le t < T,\qquad S = \frac{B}{T}
```

- $B$: signed `bandwidth`, Hz (the sign sets the sweep direction). $T$: `duration`, s.
  $S$: slope, Hz/s. The instantaneous baseband frequency runs from $-B/2$ to $+B/2$.

**Stepped FM** (`stepped_fm_value`, `device_math.cuh`; `prepare_stepped_fm` in
`src/simulation/radio/src/stepped_fm.cpp`):

```math
f_j = f_{start} + j\,\Delta f_{step} + f_{offset},\qquad
n_{step} = \operatorname{rint}(T_{step} f_s),\qquad T = N_s\,n_{step}/f_s
```

- $f_j$: baseband frequency of step $j$, within $\pm f_s/2$, Hz. $f_s$: `sample_rate_hz`,
  Hz. $T_{step}$: `step_duration_s`, s. $N_s$: `num_steps`. $\operatorname{rint}$ rounds
  to nearest, ties to even.

**Sampled form** (`sampled_value`, `device_math.cuh`). With $x = (t - t_0) f_r = m + \mu$,
$0 \le \mu < 1$:

```math
u(t) = w_0 s_{m-1} + w_1 s_m + w_2 s_{m+1} + w_3 s_{m+2}
```

```math
w_0 = \mu\left(-\tfrac12 + \mu\left(1 - \tfrac{\mu}{2}\right)\right),\;
w_1 = 1 + \mu^2\left(-\tfrac52 + \tfrac{3\mu}{2}\right),\;
w_2 = \mu\left(\tfrac12 + \mu\left(2 - \tfrac{3\mu}{2}\right)\right),\;
w_3 = \mu^2\left(-\tfrac12 + \tfrac{\mu}{2}\right)
```

- $s_m$: table sample $m$ (zero outside the table), dimensionless. $f_r$: table rate, Hz.
  $t_0$: table origin, s. The leading error of a smooth pulse is
  $h^3 u'''(t)\,\mu(1-\mu)(1-2\mu)/6$ with $h = 1/f_r$; use several table samples per
  receive sample.

**Pulse compression** (`src/signal/pulse_doppler/pc.cu`):

```math
y_p[m] = 0.8739 \sum_{l=0}^{L-1} \overline{w_l\, s_l}\; x_p[m + l],\qquad m = 0,\dots,N-L
```

- $x_p[n]$: received sample $n$ of pulse $p$, sqrt(W). $s_l$: waveform sampled at the
  receive rate, $L$ samples. $w_l$: optional `range_taper` weight (1 by default). $y_p[m]$:
  compressed output. 0.8739 is a fixed scale with no physical meaning; it is not derived from
  the waveform or filter energy. The FFT length is the next power of two at or above
  $\max(N, L)$.

**PD axes** (`pd_processing_axes` in `src/simulation/radio/src/processing.cpp`):

```math
r_0 = (a_0 - t_{u,0})\,\kappa,\quad \Delta r = \Delta t\,\kappa,\qquad
\kappa = \begin{cases} c/2 & \text{monostatic} \\ c & \text{bistatic (range sum)} \end{cases}
```

```math
F_D = 2^{\lceil \log_2 P\rceil},\quad \Delta f_D = \frac{\mathrm{PRF}}{F_D},\quad
k_0 = \frac{F_D}{2} - \left\lfloor \frac{F_D - P}{2} \right\rfloor,\quad
\Delta v = -\frac{c}{\eta f_c}\,\Delta f_D
```

- $r_0$: range of compressed bin 0, m. $t_{u,0}$: waveform `sample_origin_s`, s.
  $\Delta r$: range bin spacing, m. $P$: CPI pulse count. $F_D$: Doppler FFT length.
  $k_0$: zero-Doppler row. $\Delta v$: velocity per Doppler row, m/s, with $\eta = 2$
  monostatic and $\eta = 1$ bistatic (range-rate sum). A receding target has negative
  Doppler and falls below $k_0$; the negative sign of $\Delta v$ gives it a positive
  velocity.

**MTI** uses the checked length-preserving double-delay filter.

```math
y[p] = x[p-1] - 2x[p] + x[p+1],\quad 0 < p < P-1;\qquad
y[0] = x[1] - x[0],\quad y[P-1] = x[P-1] - x[P-2]
```

**Range-Doppler** (`src/signal/pulse_doppler/rd.cu`):

```math
X[k, m] = \sum_{p=0}^{P-1} v_p\, y_p[m]\, e^{-i2\pi p k'/F_D},\qquad k' = (k + \lceil F_D/2 \rceil) \bmod F_D
```

- $v_p$: `doppler_window` weight (Hamming by default), unnormalized; any family of
  `radio::taper_weights` (`src/signal/window/taper.cpp`) except `none`, or `custom`
  coefficients. Rows
  $\lfloor (F_D-P)/2\rfloor$ to that plus $P-1$ of the shifted spectrum are kept. The FFT is
  unnormalized.

**FMCW range and Doppler** (`range_axis` and `add_doppler_axis` in
`src/simulator/plugins/dsp_fmcw_fft/src/stage_fmcw.cpp`):

```math
f_b = S\,\tau = \frac{2RS}{c},\qquad \Delta r = \frac{c}{2\,\lvert S\rvert F_r \Delta t},\qquad
\Delta f_D = \frac{1}{F_d\, k_s\, T_{PRI}},\qquad
\Delta v = \frac{c}{2 f_{eff}}\,\Delta f_D
```

- $f_b$: beat frequency, Hz. $F_r$: range FFT size. $\Delta t$: ADC interval, s.
  $F_d$: Doppler FFT size. $k_s$: `chirp_stride`. $T_{PRI}$: chirp repetition interval, s.
  $f_{eff}$: `carrier_hz` plus the ramp law's frequency at the center of the capture window,
  Hz. Zero Doppler is bin $F_d/2$. Because the dechirped signal is
  $\mathrm{LO}\cdot\overline{\mathrm{RX}}$ (phase $+2\pi f_0\tau$), an opening range has
  positive Doppler and falls above bin $F_d/2$; in PD (phase $-2\pi f_c\tau$) it has negative
  Doppler. $\Delta v$ is positive here and negative in PD, so both map axes report a
  positive velocity (range rate) for an opening range.
- For a triangle, the up and down beats are $f_{up} = f_r + f_d$ and $f_{down} = -f_r + f_d$,
  so $(f_{up} - f_{down})/2$ gives range and the mean gives Doppler.

**FMCW windows and map amplitude** (`FftStage::configure` in
`src/simulator/plugins/dsp_fmcw_fft/src/stage_fmcw.cpp`, weights from `radio::taper_weights`):

```math
X[k] = \frac{1}{\sqrt{F_r}}\sum_{n} w_n\, x[n]\, e^{-i2\pi kn/F_r},\qquad
g = \frac{1}{L}\sum_{n=0}^{L-1} w_n,\qquad
\lvert X_{peak}\rvert = a\sqrt{F_r}\, g_r \;\;(F_r = L)
```

- $w_n$: window weight, unnormalized (Hamming by default:
  $0.54 - 0.46\cos(2\pi n/(L-1))$). $L$: window length (ADC samples for the range FFT,
  selected chirps for the Doppler FFT). $g$: coherent gain, dimensionless; $0.54 - 0.46/L$ for
  Hamming. $a$: amplitude of an on-bin tone, $\sqrt{\mathrm{W}}$. $g_r$: the range window's
  coherent gain. The Doppler FFT multiplies the peak by $\sqrt{F_d}\,g_d$ in the same way.
  The range window's record is the map's `range_taper` and the Doppler window's its
  `doppler_window`.

**CA-CFAR** (`src/signal/detection/cfar.cu`):

```math
\alpha = P_{fa}^{-1/N_t} - 1,\qquad \rho = \frac{\lvert x\rvert^2}{\alpha\, S_t},\qquad \text{detection if } \rho > 1
```

- $N_t$: number of training cells inside the map for that cell, $S_t$: their power sum, W.
  $P_{fa}$: `fa_prob`. $\rho$: detection ratio (no extra division by $N_t$).

**Beamforming** (`src/simulator/plugins/dsp_beamforming/src/stage_beamforming.cu`):

```math
b[p, m] = \sum_{e} w_e\, x_e[p, m],\qquad
w_e = g\, e^{\,\mp i 2\pi (f_c/c)\,\hat{\mathbf u}\cdot\mathbf r_e},\qquad
g = \begin{cases} 1/\sqrt{E} & \texttt{unit\_noise} \\ 1 & \texttt{none}\end{cases}
```

- $\mathbf r_e$: body-frame offset of element $e$, m. $\hat{\mathbf u}$: body-frame look
  direction from `azimuth_rad` and `elevation_rad`. $E$: element count. The sign is $-$ for
  pulsed signals and $+$ for dechirped signals. $f_c$: the timeline carrier (for dechirped,
  the ramp's RF frequency at the middle ADC sample). A matched far-field target gains
  $\sqrt E$ in amplitude with `unit_noise`.

**DBSCAN distance** (`src/signal/detection/grouping.cu`): two detections are
neighbors when their distance, with each axis divided by its `cluster_extents` value, is at
most 1 (Euclidean or Manhattan by `metric`).

## Sources

1. R. H. Barker, "Group synchronizing of binary digital systems", in *Communication
   Theory*, 1953: the Barker sign sequences (`generate_phase_code_chips` in
   `src/simulation/radio/src/phase_codes.cpp`).
2. R. L. Frank, "Polyphase codes with good nonperiodic correlation properties", IEEE
   Transactions on Information Theory 9(1), 1963: the Frank code phase law
   (`phase_codes.cpp`).
3. B. L. Lewis and F. F. Kretschmer, "A new class of polyphase pulse compression codes and
   techniques", IEEE Transactions on Aerospace and Electronic Systems 17(3), 1981: the P1
   and P2 phase laws (`phase_codes.cpp`).
4. B. L. Lewis and F. F. Kretschmer, "Linear frequency modulation derived polyphase pulse
   compression codes", IEEE Transactions on Aerospace and Electronic Systems 18(5), 1982:
   the P3 and P4 phase laws (`phase_codes.cpp`).
5. D. C. Chu, "Polyphase codes with good periodic correlation properties", IEEE
   Transactions on Information Theory 18(4), 1972: the Zadoff-Chu phase law
   (`phase_codes.cpp`).
6. E. Catmull and R. Rom, "A class of local interpolating splines", in *Computer Aided
   Geometric Design*, 1974: the cubic interpolation weights of the sampled form
   (`sampled_value` in `device_math.cuh`).

## Parameters

Waveform parameters, from `curf-run --describe curf.simulation.waveform.pulsed` and
`--describe curf.simulation.waveform.fmcw`. Checks the schema does not state come from
`src/simulator/plugins/simulation/radio/waveform.cpp`, `fmcw_waveform.cpp` and
`src/simulation/radio/src/stepped_fm.cpp`. Every pulsed family also takes `phase_policy`
(string, only `reset`, default `reset`: the baseband phase restarts at each pulse). The
"Family" column gives the pulsed model's `family` value; `curf.simulation.waveform.fmcw` has
no `family` key and selects its ramp with `sweep`.

| Family | Name | Type | Unit | Default | Valid range | Effect |
|---|---|---|---|---|---|---|
| `lfm` | `duration` | number | s | required | > 0 | Pulse length $T$. |
| `lfm` | `bandwidth` | number | Hz | required | finite, signed | Swept bandwidth $B$; sign sets direction. |
| `gaussian` | `sigma` | number | s | required | > 0 | Width $\sigma$. |
| `gaussian` | `support_sigma` | number | none | required | > 0 and ≤ 8 | Half-support in units of $\sigma$. |
| `rectangular` | `duration` | number | s | required | > 0 | Pulse length. |
| `rectangular` | `support_origin` | number | s | required | finite | Start $t_0$ of the support. |
| `ideal_fd` | `pulse_energy` | number | s | required | > 0 | Declared energy $E$. |
| `barker13` | `chip_duration` | number | s | required | > 0 | Chip length $\tau_c$. |
| `barker13` | `support_origin` | number | s | required | finite | Start of the code. |
| `phase_code` | `chips` | array of [re, im] | none | required | 1 to 2147483647 chips, each of magnitude 1 within 1e-12 | Chip values. |
| `phase_code` | `chip_duration`, `support_origin` | number | s | required | as `barker13` | As `barker13`. |
| `barker` | `chip_count` | integer | none | required | 2, 3, 4, 5, 7, 11 or 13 | Barker length. |
| `barker` | `chip_duration`, `support_origin` | number | s | required | as `barker13` | As `barker13`. |
| `barker`, `polyphase`, `stepped_fm` | `maximum_setup_bytes` | integer | bytes | 9223372036854775807 | ≥ 0 | Host setup storage budget for the generated tables. |
| `polyphase` | `code` | string | none | required | `frank`, `p1`, `p2`, `p3`, `p4`, `zadoff_chu` | Phase law. |
| `polyphase` | `chip_count` | integer | none | required | ≥ 1; a square for `frank`, `p1`, `p2` (even side for `p2`) | Chip count $M$. |
| `polyphase` | `sequence_index` | integer | none | 1 | int64; coprime with $M$ for `zadoff_chu` | Zadoff-Chu root $q$. |
| `polyphase` | `chip_duration`, `support_origin` | number | s | required | as `barker13` | As `barker13`. |
| `stepped_fm` | `sample_rate_hz` | number | Hz | required | > 0 | Authoring rate $f_s$. |
| `stepped_fm` | `num_steps` | integer | none | required | ≥ 1 | Step count $N_s$. |
| `stepped_fm` | `step_duration_s` | number | s | required | > 0; rounds to at least one sample | Step length before rounding. |
| `stepped_fm` | `frequency_step_hz` | number | Hz | required | finite | Frequency increment. |
| `stepped_fm` | `start_frequency_hz` | number | Hz | 0 | every step within $\pm f_s/2$ | First step frequency. |
| `stepped_fm` | `frequency_offset_hz` | number | Hz | 0 | as above | Offset added to every step. |
| (fmcw model) | `sweep` | string | none | required | `up` (slope > 0), `down` (slope < 0), `triangle` (slope > 0) | Ramp shape. |
| (fmcw model) | `slope_hz_per_s` | number | Hz/s | required | finite, sign as `sweep` | Slope $S$. |
| (fmcw model) | `ramp_duration_s` | number | s | required | > 0 | Nominal ramp duration; bandwidth is $\lvert S\rvert T$. |
| (fmcw model) | `author_sample_rate_hz` | number | Hz | none in the schema; 0 when absent (`src/simulator/plugins/simulation/radio/fmcw_waveform.cpp`) | > 0 for a triangle; must be 0 or absent for `up` and `down` | Triangle authoring grid; the ramp length is rounded to whole samples on it. |

Timeline timing keys (`curf.simulation.timeline`) are listed on
[the simulation plug-in page](../../../reference/simulation/plugins/simulation.md) and in the
[scenario reference](../../../reference/simulation/scenario.md). Processing-stage parameters are on the
`dsp_*` plug-in pages.

## Validated range and results

Each test below asserts the listed tolerance. Tolerances are the test's own asserted bounds.

| Check | Test | Result |
|---|---|---|
| PD map peak at the range bin of $2R/c$; axis origin and spacing as above | `physics.pipeline.pd` (`test_range_peak_at_round_trip_delay`) | axis start within 1e-12 m, step within relative 1e-12 |
| PD map peak at $f_D = -2v_r/\lambda$ on the shifted, cropped axis | `physics.pipeline.pd` (`test_doppler_peak_at_two_v_over_lambda`) | velocity within relative 1e-9 |
| PD map peak $= 0.8739\sum\lvert c_m\rvert^2 \sum_p v_p A_p$ | `physics.pipeline.pd` (`test_processed_peak_matches_processing_gains`) | within relative 1e-5 |
| Four-element beam peaks at the target azimuth; coherent gain $\sqrt E$; every steered peak matches the array factor | `physics.pipeline.pd` (`test_array_*`) | gain within relative 2e-4 |
| FMCW range FFT peak at $f_b N \Delta t$; chirp-to-chirp phase $2\pi\cdot 2vT/\lambda$; Doppler bin $M/2 + f_d M T$ | `physics.pipeline.fmcw` | axis within relative 1e-12; phase rate within relative 1e-7; velocity within relative 2e-5 |
| FMCW triangle: range from $(f_{up}-f_{down})/2$, Doppler from the beat mean and from the pair-period phase | `physics.pipeline.fmcw` (`test_triangle_*`) | beat half-difference and mean within 0.01 Hz of the exact phase model; beat mean within relative 1e-3 of $2vf_0/c$; pair-period Doppler within relative 1e-7 |
| FMCW beam peak equals the array response; matched gain $\sqrt{ENM}\,g_N g_M$ with the Hamming coherent gains | `physics.pipeline.fmcw` | within relative 1e-4 |
| FMCW `rx_combine` under `execution.memory_plan` writes the same maps and axes as without it | `physics.pipeline.fmcw` (`test_rx_combine_under_memory_plan_matches_unplanned`) | arrays equal |
| Range-Doppler refuses a staggered timeline, naming `uniform_pri` | `physics.pipeline.timeline` | pass |
| A CPI split into blocks gives byte-identical maps and CFAR outputs to one block (64 to 512 pulses, array and look-back cases) | `cpi_blocks.equivalence` | pass |
| CPIs of 1000 to 4096 pulses match an FP64 reference built from the raw IQ | `cpi_blocks.reference` | relative L2 ≤ 1e-5 |
| Out-of-order, skipped, repeated and incomplete CPIs and an oversize CPI are refused | `cpi_blocks.errors` | pass |
| Doppler windows and range tapers match SciPy's FP64 windows | `cpi_windows.weights` | within 1e-6 absolute |
| Taylor Doppler window, Hann range taper, and Blackman and custom windows on each axis end to end against an FP64 reference | `cpi_windows.endtoend` | relative L2 ≤ 1e-5 |
| FMCW range and Doppler windows of every family except `none` against an FP64 FFT with the PD cores' weights; records equal the PD cores' | `cpi_windows.fmcw` | relative L2 ≤ 1e-5; record gains within relative 1e-9 of SciPy |
| Blackman weights against the closed form; custom weights applied as given | `cpi_windows.records` | within 1e-15 absolute |
| Window parameter refusals | `cpi_windows.errors` | pass |
| A tangent-FM pulse from a plug-in as a `sampled` form: PD peak and radar equation | `physics.pipeline.waveform` (`test_pd_nlfm_peak_and_radar_equation`) | measured 1.1467007e-02 against 1.1467004e-02 (relative 2.72e-07, tolerance 2.07e-04) |
| A sampled Barker-13 matches the exact form's raw IQ | `physics.pipeline.waveform` | relative L2 0.000e+00 |
| Map axes of bistatic maps (range sum, range-rate sum) through clustering | `map_axes.cluster_bistatic` | pass |

The `physics.pipeline.waveform` values are printed by
`tests/physics_pipeline/test_waveform.py`; the ctest runs it with pytest's output capture
on, so run that file with `python -m pytest -s`, with `CURF_SDK=<install-prefix>` and
`CURF_EXAMPLE_PLUGINS` set to the directory of the built `libradar_effects_plugin.so`
(the example plug-in under `examples/simulation/plugins/radar-effects`), to see them.

## Limits

- The waveform form list is closed. A new analytic pulse must be delivered as `sampled` and
  is interpolated, not evaluated exactly.
- Pulse compression and PD synthesis use waveform ID 0; a phase code can be replaced only
  between dwells.
- The compression scale 0.8739 is a fixed constant; divide it out to obtain the
  matched-filter output.
- PD Doppler needs `uniform_pri` and `constant_carrier`; staggered PRI timelines can be
  compressed but not Doppler-processed.
- Blocks hold at most 512 windows.
- PD and FMCW Doppler frequencies have opposite signs for the same motion: an opening range
  is negative Doppler (below the zero-Doppler row) in PD and positive Doppler (above it) in
  FMCW. Their velocity axes agree: positive means opening range in both (see
  [conventions](../../../reference/simulation/conventions.md)).
- Two shipped stages do not implement stage planning (`IStagePlanning`): `curf.dsp_mti.mti`
  and `curf.ocean_surface.probe`. A pipeline with `execution.memory_plan` cannot contain
  them: composition refuses it with `stage <name> (<type>) has no memory planning contract
  and cannot be used with execution.memory_plan`, so `--validate` reports it (see
  [dsp_mti](../../../reference/simulation/plugins/dsp_mti.md)). The other processing stages on this page, including
  `curf.dsp_cluster.detection_cluster` and `curf.dsp_fmcw_fft.rx_combine`, implement it.
- Beamforming is one narrowband beam per stage at one carrier.

## Tests

`physics.pipeline.pd`, `physics.pipeline.fmcw`, `physics.pipeline.timeline`,
`physics.pipeline.waveform`, `cpi_blocks.equivalence`, `cpi_blocks.reference`,
`cpi_blocks.errors`, `cpi_windows.weights`, `cpi_windows.endtoend`, `cpi_windows.errors`,
`cpi_windows.fmcw`, `cpi_windows.records`,
`map_axes.forward`, `map_axes.compose`, `map_axes.cluster_bistatic`.
