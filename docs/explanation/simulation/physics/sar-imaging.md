<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# SAR imaging

SAR in the SDK is a pulse collection from a moving platform, synthesized by the closed
synthesis stage ([signal synthesis](signal-synthesis.md)) and focused onto a scene grid by
one of two image stages in `libcurf_simulation_plugin.so`:

| Stage | Input signal | Reference model (slot `reference`) |
|---|---|---|
| `curf.simulation.sar.image` | physical stepped frequency (FD): timeline `domain: fd_stepped` | `curf.simulation.sar.matched_fd` |
| `curf.simulation.sar.image_td` | received fast-time IQ (TD): timeline `domain: fast_time` | `curf.simulation.sar.matched_td` |

Both stages share one focusing kernel and one normalization. The TD stage first maps each
pulse's IQ onto an RF frequency history with a sampled zero-order-hold (ZOH) transform.
Stage registration and ports are on [the simulation plug-in page](../../../reference/simulation/plugins/simulation.md);
the image product's fields are in [contracts](../../../reference/simulation/contracts.md). Scene-specific SAR
(sea, wake, terrain, complex scenes) uses the same stages; see [sea clutter](sea-clutter.md),
[wake](wake.md), [terrain](terrain.md) and
[complex-scene scattering](complex-scene-scattering.md).

```mermaid
flowchart LR
  syn["synthesize<br/>FD: Z[p,k]  or  TD: y[p,n]"] --> rcv[receive]
  rcv --> td{"TD?"}
  td -->|yes| zoh["sampled ZOH transform<br/>FFT, K bins, SRP shift"]
  td -->|no| hist
  zoh --> hist["RF history Z[p,k]"]
  ref["matched reference w[k]<br/>(sealed at setup)"] --> focus
  hist --> focus["focus: exact sum or back-projection<br/>per-pixel compensated sums"]
  focus --> img["image c64[1, ny, nx], sqrt(W)"]
```

## What is modeled

**Collection geometry.** One transmitter and one receive phase center on platforms given by
`IKinematics` models (`curf.simulation.platform.*`). For each pulse $p$ the schedule stage records
the transmit position at the transmit time and the receive position at the window's
receive time; synthesis uses stop-and-hop geometry within each pulse. The platform can
move on any shipped trajectory (linear, sampled, track, oscillation, seakeeping). The image
needs a bounded timeline with one carrier for all pulses (`bounded`, `constant_carrier`); it
does not need a uniform PRI.

**Scene reference point (SRP).** A stepped-FD timeline gives one SRP per pulse
(`srp_scene_m`) and per-pulse `sar_afdop`, `sar_toa1_s` and `sar_toa2_s`. Synthesis
references every FD delay to the SRP, so the FD history holds the differential delay. The
TD reference gives its own processing SRP (`processing_srp_scene_m`, one row or one per
pulse). `sar_afdop` is carried into the pulse block's SAR group and the writer; neither
synthesis nor the image stages use it.

**Phase history.** The image stages build a history $Z[p,k]$ of $P$ pulses by $K$ RF
frequencies:

- FD: $Z$ is the synthesized and received FD signal itself, $K$ = timeline `sample_count`,
  $f_k$ = `axis0` + $k$ `axis_step`.
- TD: $Z$ is the sampled ZOH transform of each pulse's $N_s$ received samples, zero padded to
  `fft_length` $F$ and cut to `frequency_count` $K$ signed bins from `first_bin`, at RF
  frequencies $f_c + q/(F\Delta t)$. The transform also moves each pulse's delay reference to
  the processing SRP. Earlier echoes that land in a window stay mixed in its IQ.

**Matched reference.** The reference model holds $w[k]$, the waveform's spectrum at each
history frequency divided by the Fourier scale $T_{ref}$. FD uses the same closed-form or
`spectrum()` values synthesis used; TD samples the waveform once on the receive grid and
applies the same ZOH transform. The model is sealed at setup, after every source model is
prepared, and does not change afterward.

**Image formation.** Two methods compute the same image law:

- `method: exact` sums every pulse and frequency at every pixel, with per-pixel
  compensated binary64 sums continued across blocks.
- `method: backprojection` range-compresses each pulse with one zero-padded inverse FFT
  ($F_{bp}$ = `range_oversample` times the next power of two at or above $K$), referenced to
  the band center, and interpolates that profile linearly at each pixel's delay. Pixels are
  grouped in 16 × 16 blocks that share an anchor pixel; each pixel expands its two leg
  ranges about the anchor to third order.

Each block adds its own pulses to the running sums and publishes the image of the collection
so far, scaled for the full aperture; until the last pulse arrives the product is marked
incomplete (`complete: false`, `contributing_windows` below `collection_windows`).

**Normalization.** Pixels are coherent amplitudes in sqrt(W), not calibrated RCS. The
normalization makes a focused point target's pixel equal to the weighted mean of its
received amplitude over the aperture. Frequency and pulse windows enter the normalization
by their sums.

**Noise.** The product records the image noise variance from the input's noise power, the
reference and the windows. FD with noise requires every echo's support to fit in the
observation interval $1/\Delta f$. TD with noise requires circular, unblanked input and
$F = N_s$.

**What can be replaced.** The `reference` slot is typed `ISarImageReference`, but both image
stages accept only this plug-in's own reference classes: `bind_sar_reference` in
`src/simulator/plugins/simulation/sar/matched_reference.cpp` casts the bound model to its private
`SarReference` and refuses any other model with "SAR reference needs the installed reference
model". A reference binds one image only. The focusing law, the TD transform and the
normalization are fixed. Timeline, platforms, waveform (closed family list plus `sampled`),
antennas, propagation, scene and RCS are the replaceable models.

## What is not modeled

- Autofocus, motion compensation beyond the recorded per-pulse poses, and moving-target
  refocusing: moving targets produce their changing returns, but the image focuses only the
  static scene.
- Polar-format, range-Doppler, omega-k or chirp-scaling image formation.
- Dechirped (FMCW) SAR.
- Arrays and multiple receive channels in SAR: the image stages take one channel; arrays are
  refused in stepped FD synthesis.
- Polarimetric imaging.
- Intra-pulse motion in stepped FD (refused by synthesis).
- RCS calibration of pixel values.

## Equations

**FD history** (synthesis, `SteppedFd` response in
`src/simulator/plugins/simulation/synthesis/synthesis_kernels.cu`):

```math
Z[p,k] = \sum_j A_{j,p}\, w_k\, e^{\,i2\pi\left[\Phi(f_k) - f_k\,d_p(\mathbf p_j)\right]},\qquad
w_k = \frac{W(f_k - f_c)}{T_{ref}},\qquad T_{ref} = \sqrt{\frac{E}{K\,\Delta f}}
```

```math
d_p(\mathbf x) = \frac{\lVert\mathbf x-\mathbf x_{tx,p}\rVert - \lVert\mathbf s_p-\mathbf x_{tx,p}\rVert
 + \lVert\mathbf x-\mathbf x_{rx,p}\rVert - \lVert\mathbf s_p-\mathbf x_{rx,p}\rVert}{c}
```

- $A_{j,p}$: received amplitude of scatterer $j$ at pulse $p$ (two-leg radar equation),
  sqrt(W). $w_k$: matched reference, dimensionless. $W$: waveform spectrum, s. $E$:
  waveform energy, s. $\Delta f$: `axis_step`, Hz. $f_c$: `carrier_hz`, Hz. $\Phi$:
  oscillator phase, cycles ([signal synthesis](signal-synthesis.md#equations)).
  $\mathbf s_p$: SRP, m. $d_p$: differential two-way delay, s.

**TD history** (sampled ZOH, `map_zoh` in `src/simulator/plugins/simulation/sar/td_transform.cu`):

```math
Z[p,k] = \frac{\Delta t\,\mathrm{sinc}(\pi\nu_k\Delta t)}{T_{ref}}\,
 e^{-i\pi\nu_k\Delta t}\,e^{-i2\pi\nu_k t_{0,p}}\,
 \sum_{n=0}^{N_s-1} y_p[n]\,e^{-i2\pi q_k n/F}\;
 e^{\,i2\pi\left[f_k \tau_{SRP,p} + \Phi(f_k) - \Phi(f_c)\right]}
```

```math
\nu_k = \frac{q_k}{F\Delta t},\qquad f_k = f_c + \nu_k,\qquad q_k = q_0 + k,\qquad
T_{ref} = \sqrt{\frac{E_s}{K\,\Delta f_{TD}}},\quad \Delta f_{TD} = \frac{1}{F\Delta t}
```

- $y_p[n]$: received IQ of pulse $p$, sqrt(W). $\Delta t$: receive sample interval, s.
  $F$: `fft_length` ($\ge \max(N_s, M)$, $M$ the sampled reference length). $q_0$:
  `first_bin`. $K$: `frequency_count`. $t_{0,p}$: time of the first sample after the
  nominal transmission, s. $\tau_{SRP,p}$: two-way delay to the processing SRP, s. $E_s$:
  energy of the waveform sampled on the receive grid, $\Delta t\sum|u(m\Delta t)|^2$, s.
  $\mathrm{sinc}(x) = \sin x/x$. The reference $w_k$ is the same map applied to the sampled
  pulse without the last factor.

**Image** (`refocus` in `src/simulator/plugins/simulation/sar/image_stage.cu`; normalization in
`seal_sar_reference`, `matched_reference.cpp`):

```math
I(\mathbf x) = \frac{1}{D}\sum_{p}\sum_{k} a_p\, b_k\,\overline{w_k}\,Z[p,k]\,
 e^{-i2\pi\Phi(f_k)}\,e^{\,i2\pi f_k d_p(\mathbf x)},\qquad
D = \Big(\sum_p a_p\Big)\Big(\sum_k b_k\lvert w_k\rvert^2\Big)
```

- $I$: image pixel, sqrt(W). $a_p$: pulse weight (`pulse_window` or `pulse_weights`).
  $b_k$: frequency weight (`frequency_window` or `frequency_weights`). Windows are not
  normalized; $D$ absorbs their sums.
- At a point target's pixel $Z[p,k] = A_p w_k e^{i2\pi[\Phi(f_k) - f_k d_p]}$, so
  $I = \sum_p a_p A_p / \sum_p a_p$.

**Image noise variance** (`image_stage.cu`):

```math
\sigma_I^2 = \frac{\Big(\sum_p a_p^2\Big)\,\sum_k b_k^2\,\lvert w_k\rvert^2\,v_k}{D^2}
```

- $v_k$: input noise power per history bin, W: the FD signal's noise power, or, for TD,
  $\sigma_n^2 N_s (\Delta t/T_{ref})^2\,\mathrm{sinc}^2(\pi\nu_k\Delta t)$ with $\sigma_n^2$
  the per-sample noise power.
- The sum over $p$ runs over the pulses received so far; $D$ is always the full-aperture
  value, as for the image itself.

**FD noise support** (`fd_noise_support`, `matched_reference.cpp`): with noise on and a
non-ideal waveform, every pulse needs

```math
L_u + \mathrm{TOA2}_p - \mathrm{TOA1}_p \le \frac{1}{\Delta f}
```

- $L_u$: waveform support width, s. TOA1, TOA2: `sar_toa1_s`, `sar_toa2_s`, s.

**Back-projection bound** (`src/signal/sar/two_leg/backprojection.cuh`). With the
profile referenced to stored frequency $\lfloor K/2\rfloor$, its content is at most
$\lfloor K/2\rfloor/F_{bp}$ cycles per
sample, so linear interpolation errs per pixel by at most

```math
\epsilon \le \left[1 - \cos\!\left(\frac{\pi\lfloor K/2\rfloor}{F_{bp}}\right)\right]\sum_{p,k}\lvert c_{p,k}\rvert,
\qquad c_{p,k} = a_p b_k \overline{w_k} Z[p,k] e^{-i2\pi\Phi(f_k)}
```

The carrier, spectral packing and output centring follow the imported
[processing convention](../../../reference/core/sar.md#scientific-meaning). Generated windows
retain their floating-point endpoints, including tiny negative Blackman residuals;
authored weights remain nonnegative.

**Resolution and sampling.** With $s_3(\mathbf a)$ the full −3 dB width, in cycles per
step, of $\lvert\sum_n a_n e^{i2\pi n s}\rvert$:

```math
\delta_r = s_3(b)\,\frac{c}{2\Delta f},\qquad
\delta_x = s_3(a)\,\frac{\lambda R}{2 d}
```

- $\delta_r$: range −3 dB width, m. $\delta_x$: cross-range −3 dB width, m. $d$: pulse
  spacing along track, m. $R$: range to the target, m. $\lambda$: carrier wavelength, m.
  For a rectangular window and many samples $s_3 \to 0.886/N$, giving $0.886\,c/(2B)$ with
  $B = K\Delta f$ and $0.886\,\lambda R/(2L)$ with $L = Pd$.
- The FD history repeats in delay every $1/\Delta f$ (range extent $c/(2\Delta f)$
  monostatic); pulse spacing $d$ puts the first cross-range grating lobe at
  $\lambda R/(2d)$ from a target.

## Sources

None. The image law, the ZOH transform and the normalization are the SDK's own and are
stated here from the code.

## Parameters

`curf.simulation.sar.image` and `curf.simulation.sar.image_td` have the same schema (`curf-run
--describe curf.simulation.sar.image`); checks the schema does not give are in `configure` of
`image_stage.cu` and `weights` in `src/simulator/plugins/simulation/sar/collection.hpp`.

| Name | Type | Unit | Default | Valid range | Effect |
|---|---|---|---|---|---|
| `nx`, `ny` | integer | pixels | required | 1 to 2147483647; storage limits apply | Grid size. |
| `dx`, `dy` | number | m | required | > 0 | Pixel spacing. |
| `grid_origin_m` | array of 3 numbers | m | required | finite | Scene position of pixel (0, 0). |
| `grid_x_direction`, `grid_y_direction` | array of 3 numbers | none | required | orthonormal within 1e-12 | Image axes in the scene frame. |
| `frequency_window` | object `{family, ...}` | none | rectangular when neither window nor weights is given | `rectangular`, `hann`, `hamming`, `blackman`, `blackman_harris`, `taylor` (`nbar` 1 to 1000, default 4; `sidelobe_db` > 0, default 35), `chebyshev` (`sidelobe_db` > 0, default 60), `kaiser` (`beta` 0 to 700, default 6), `custom` (`coefficients`: one value per frequency, $K$, or per pulse, $P$, each ≥ 0, applied as given) | Frequency weights $b_k$. |
| `pulse_window` | object | none | as above | as above | Pulse weights $a_p$. |
| `frequency_weights` | array of numbers | none | none | exactly $K$ values, each ≥ 0, positive sum | Explicit $b_k$ in place of a window. |
| `pulse_weights` | array of numbers | none | none | exactly $P$ values, each ≥ 0, positive sum | Explicit $a_p$. |
| `normalization_id` | string | none | required | 1 to 63 bytes of letters, digits, `.`, `_`, `-`, `+` (`identifier` in `collection.hpp`) | Label recorded in the product. |
| `method` | string | none | required | `exact`, `backprojection` | Image formation method. |
| `backprojection.range_oversample` | integer | none | required with `backprojection`, refused otherwise | power of two, 4 to 64 | $F_{bp}$ = this times the next power of two at or above $K$. |

`curf.simulation.sar.matched_fd` (`--describe curf.simulation.sar.matched_fd`):

| Name | Type | Unit | Default | Valid range | Effect |
|---|---|---|---|---|---|
| `setup_work_limits.max_carriers` | integer | count | required | ≥ 0 | Setup work allowance (zero forbids that work). |
| `setup_work_limits.max_paths` | integer | count | required | ≥ 0 | Spectrum nodes or intervals allowed at setup. |
| `setup_work_limits.max_bytes` | integer | bytes | required | ≥ 0 | Reference storage allowed at setup. |

`curf.simulation.sar.matched_td` (`--describe curf.simulation.sar.matched_td`; bin
checks in the `SarReference` constructor):

| Name | Type | Unit | Default | Valid range | Effect |
|---|---|---|---|---|---|
| `setup_work_limits` | object | as above | required | as above | As above. |
| `fft_length` | integer | samples | required | 1 to 2147483647; ≥ $\max(N_s, M)$ | $F$. |
| `first_bin` | integer | bins | required | $-\lfloor F/2\rfloor$ to $\lfloor (F-1)/2\rfloor - (K-1)$ | $q_0$. |
| `frequency_count` | integer | bins | required | 1 to $F$ | $K$. |
| `processing_srp_scene_m` | array of [x, y, z] | m | required | one row, or one per pulse | Processing SRP. |

The stepped-FD timeline keys (`srp_scene_m`, `sar_afdop`, `sar_toa1_s`, `sar_toa2_s`, fixed
PRF timing) are in the [scenario reference](../../../reference/simulation/scenario.md).

## Validated range and results

The tolerances in the table are the bounds `physics.pipeline.sar` asserts. The
measured values are printed by `tests/physics_pipeline/test_sar.py`; the ctest runs it
with pytest's output capture on, so run that file with `python -m pytest -s` and
`CURF_SDK=<install-prefix>` in the environment to see them. The scene is the spotlight
example (`examples/simulation/scenarios/sar/spotlight/config/sar-fd.yaml`,
`sar-td.yaml`: 8 pulses at 3 kHz, 10 GHz carrier) with the test's overrides: the platform
at 5000 m/s along +x, one target at (7, 1003, 0) m and a 61 × 61 grid of 0.05 m pixels. FD
uses 33 steps of 5 MHz.

| Check | Measured | Expected | Tolerance |
|---|---|---|---|
| Peak pixel at the target (FD and TD) | pixel (25, 25) | (25, 25) | exact |
| Range −3 dB width, rectangular | 0.8088 m | 0.8051 m | relative 0.01 |
| Range −3 dB width, Hamming | 1.2094 m | 1.2076 m | relative 0.01 |
| Range −3 dB width, Taylor | 1.0783 m | 1.0759 m | relative 0.01 |
| Range −3 dB width, Kaiser | 1.3110 m | 1.3111 m | relative 0.01 |
| Cross-range −3 dB width, rectangular | 1.0058 m | 1.0057 m | relative 0.003 |
| Cross-range −3 dB width, Hamming | 1.5980 m | 1.5980 m | relative 0.003 |
| Cross-range −3 dB width, Taylor | 1.3383 m | 1.3381 m | relative 0.003 |
| Cross-range −3 dB width, Kaiser | 1.8033 m | 1.8033 m | relative 0.003 |
| FD peak, RCS 1 m² (mean radar-equation amplitude) | 6.6895539e-10 sqrt(W) | 6.6895539e-10 sqrt(W) | relative 1e-6 |
| FD peak, RCS 4 m² | 1.3379108e-09 sqrt(W) | 1.3379108e-09 sqrt(W) | relative 1e-6 |
| TD peak (radar equation times the finite sampling gain 0.997578) | 6.6733530e-10 sqrt(W) | 6.6733531e-10 sqrt(W) | relative 1e-6 |
| TD / FD peak ratio | 0.9975782 | 0.9975782 | relative 1e-6 |
| Back-projection against exact, FD, oversample 4 | error 5.335e-03 of the peak | bound 1.941e-02 (interpolation bound plus 6e-6, times 1.01) | bound |
| Back-projection against exact, FD, oversample 16 | 2.943e-04 | bound 1.223e-03 | bound |
| Back-projection against exact, TD, oversample 4 | 3.706e-03 | bound 1.941e-02 | bound |
| Back-projection against exact, TD, oversample 16 | 2.144e-04 | bound 1.223e-03 | bound |

Also checked by `physics.pipeline.sar`: back-projected range widths match the exact
discrete window responses (rectangular and Hamming); blocks of one pulse give the same image
as blocks of two (exact and back-projection); method settings are refused when missing,
present without `backprojection` or not a power of two. `physics.pipeline.waveform` checks
that a TD image of a plug-in `sampled` tangent-FM pulse peaks at the target pixel, and
`physics.pipeline.timeline` that a staggered-PRI TD collection focuses with the
radar-equation peak times the TD sampling gain.

## Limits

- The `reference` slot accepts only `curf.simulation.sar.matched_fd` (FD) and
  `curf.simulation.sar.matched_td` (TD); a reference model from another plug-in is refused
  at configuration, even though the slot is typed by interface.
- One receive channel; no arrays or polarimetry.
- `constant_carrier` and `bounded` timelines only.
- Physical FD with a waveform other than `ideal_fd` refuses summed signal inputs to synthesis
  (`signal_0`, `signal_1`). Physical FD also refuses arrays,
  `intra_pulse_velocity`, the direct path, time-domain gates and blanking.
- FD with noise needs complete echo support within $1/\Delta f$; TD with noise needs
  $F = N_s$ and unblanked circular noise.
- A SAR pipeline cannot be re-armed between dwells (`Session::rearm`): the image stages and
  the matched references do not implement `ICollectionStart`, and a stepped-FD timeline does
  not restart (see [architecture](../architecture.md#limits)).
- The image focuses a static scene only.
- Pixel values are sqrt(W) amplitudes, not RCS.
- `physics.pipeline.sar` forms images with the `rectangular`, `hamming`, `taylor` and
  `kaiser` windows only; no ctest forms an image with `hann`, `blackman`, `blackman_harris`,
  `chebyshev` or `custom`.

## Tests

`physics.pipeline.sar`, `physics.pipeline.waveform`, `physics.pipeline.timeline`,
`physics.pipeline.antenna_loss`, `physics.pipeline.scatter`.
