<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Land clutter

The land-clutter plug-in (`libcurf_land_clutter_plugin.so`) registers one scattering
mechanism, `curf.land_clutter.clutter` (`IScatteringMechanism` 1.1). It puts statistical ground
clutter on a flat plane for pulse-Doppler and FMCW runs: a fixed grid of patches, each with a
mean reflectivity $\sigma^0$ that depends on grazing angle, a keyed random amplitude, and
optional wind-driven internal motion. This page states the physics. Slots, ports and
configuration are on [the plug-in page](../../../reference/simulation/plugins/land_clutter.md). The reflectivity and
internal-motion code lives in the static library under `land_physics`, which is
linked into this plug-in and into the terrain plug-in; it registers nothing of its own
and is private to the source build. For SAR scenes with relief, canopy and
shadow, use [terrain](terrain.md). How carriers become signal is on
[signal synthesis](signal-synthesis.md).

## What is modeled

**Geometry.**

- The ground is the plane $z = 0$ of the scene frame. Patches are square, with spacing $d$,
  on a lattice that is global to the scene frame: patch $(i, j)$ has its center at
  $((i + \tfrac12)d, (j + \tfrac12)d, 0)$.
- A region is an annular sector or a simple polygon. A patch belongs to a region when its
  center lies inside the shape. Up to 256 regions per mechanism, each with its own
  reflectivity, statistics, wind, spacing and seed.
- Each patch is one scalar carrier per transmit row, at zero velocity, with labels
  `instance_id = -1`, `class_id = 0`, `bounce_order = 1`.
- Patch area is $A = d^2$, assigned to the whole patch whether or not the region edge cuts
  it.
- The grazing angle is flat-earth: the transmitter height above $z = 0$ over the ground range
  (`clutter_carriers_kernel`, `src/simulation/land_clutter/clutter/field.cu`).
- With `patch_spacing_m` absent, $d = c/(2B_\max)$, where $B_\max$ is the largest finite
  bandwidth over all waveform IDs of the bound waveform (`bind_checked`,
  `src/simulator/plugins/land_clutter/stage/mechanism.cpp`). One patch then fills one range cell.

**Mean reflectivity.** Each region gives exactly one of:

- a terrain **preset** (eight classes): Billingsley's low-angle median clutter strength below
  2°, joined to a constant-$\gamma$ model above;
- a constant **$\gamma$** in dB: $\sigma^0 = \gamma\sin\psi$ at every grazing angle and
  frequency;
- a user **table** of $\sigma^0$ (dB) against grazing angle (2 to 64 points), linear in dB
  between points.

**Amplitude statistics.** Per region, at unit mean power: K (the default for every preset,
shape $\nu = 1$), Weibull, log-normal or Rayleigh. Each patch's random draw is fixed in time.

**Internal motion.** With wind on, each patch's amplitude carries Billingsley's
windblown-vegetation spectrum: a fixed (DC) part plus a fluctuating (AC) part with an
exponential Doppler spectrum. Patch positions never move; motion is a modulation of the
amplitude.

**Receive-span culling.** For each transmit row, a patch whose two-way delay falls outside
the row's receive span (including PD look-back) is written with amplitude 0 in its fixed
carrier slot. No patch is dropped from the carrier layout, and no patch is ever thinned.

**Determinism.** Every random draw is Philox4x32-10 keyed by (seed, region index, patch
lattice index, draw group). It does not depend on block size, row, or carrier slot. The
`land_clutter.determinism` test checks that single-row and row-subset launches are bitwise
equal to the full launch.

## What is not modeled

- No terrain elevation, no shadowing, no Earth curvature and no radar horizon. Use
  [terrain](terrain.md) for relief and shadow.
- No quasi-specular or near-nadir term: $\gamma\sin\psi$ holds up to 90°, so the altitude
  line in airborne look-down is underestimated. A user `sigma0_table` can supply a near-nadir
  rise.
- No polarization: carriers are scalar (`AmpForm::scalar_identity`).
- No spatial correlation of texture: each patch's draw is independent of its neighbors.
- No antenna-gain culling: sidelobe clutter is included; antenna gain, $\lambda^2$ and $R^4$
  are applied by synthesis, not by this mechanism.
- No patch velocity: Doppler from platform motion comes from the geometry in synthesis;
  internal motion is an amplitude modulation.
- The tabled Billingsley values are $\sigma^0F^4$ (they include the propagation factor $F$)
  and are used as $\sigma^0$.
- No truth: the mechanism publishes no truth rows.
- SAR (stepped-FD) blocks and the `fd_stepped` timeline are refused.

## Equations

**Carrier amplitude.** For patch $p$ and transmit row at time $t$, with $\psi$ the grazing
angle and $d$ the spacing:

```math
a_p(t) =
\begin{cases}
\sqrt{\sigma^0(\psi)}\, d\, \sqrt{T_p}\,\bigl(\mathrm{dc}\, c_p + \mathrm{ac}\, g_p(t)\bigr) & \text{K, Rayleigh} \\
\sqrt{\sigma^0(\psi)}\, d\, s_p\,\bigl(\mathrm{dc} + \mathrm{ac}\, g_p(t)\bigr) & \text{Weibull, log-normal}
\end{cases}
```

- $a_p$: carrier amplitude, m (so $|a_p|^2$ is a cross section in m²).
- $\sigma^0(\psi)$: mean reflectivity, m²/m², at grazing angle $\psi$, rad.
- $d$: patch spacing, m; $d^2$ is the patch area.
- $T_p$: texture, dimensionless, unit mean; $T_p = 1$ for Rayleigh.
- $c_p$: unit complex Gaussian speckle, dimensionless.
- $s_p$: Weibull or log-normal amplitude with uniform phase, dimensionless, $E|s_p|^2 = 1$.
- $\mathrm{dc}, \mathrm{ac}$: internal-motion weights, dimensionless (below); with wind off,
  $\mathrm{dc} = 1$ and $\mathrm{ac} = 0$.
- $g_p(t)$: unit-power motion process, dimensionless (below).

Implemented in `clutter_carriers_kernel`, `src/simulation/land_clutter/clutter/field.cu`. For K and
Rayleigh the statistics hold at every instant. For Weibull and log-normal, wind modulates the
patch's own static amplitude, so the time-averaged power follows the family but a
fixed-time snapshot does not; use K or Rayleigh when fixed-time statistics must be exact.

**Grazing angle and delay.** With $\mathbf{d} = \mathbf{x}_p - \mathbf{x}_{tx}$ in the scene
frame:

```math
\psi = \operatorname{atan2}\bigl(-d_z,\ \sqrt{d_x^2 + d_y^2}\bigr), \qquad
\tau = \frac{2\,|\mathbf{d}|}{c}
```

- $\psi$: grazing angle, rad; $d_x, d_y, d_z$: patch minus transmitter, m.
- $\tau$: two-way delay used for culling, s; $c$: speed of light, m/s.

Implemented in `clutter_carriers_kernel`, `src/simulation/land_clutter/clutter/field.cu`.

**Reflectivity lookup.** A table holds anchors $(\psi_i, D_i)$ in (rad, dB), a linear
$\gamma$ and a flag `gamma_above`. With $\psi$ clamped to $[0, \pi/2]$:

```math
\sigma^0(\psi) =
\begin{cases}
\gamma \sin\psi & \text{no anchors, or } \texttt{gamma\_above} \text{ and } \psi \ge \psi_{n-1} \\
10^{D_0/10} & \psi < \psi_0 \\
10^{D_{n-1}/10} & \psi > \psi_{n-1} \\
10^{\left[D_i + \frac{\psi - \psi_i}{\psi_{i+1} - \psi_i}(D_{i+1} - D_i)\right]/10} & \psi_i \le \psi \le \psi_{i+1}
\end{cases}
```

- $\gamma$: constant-gamma level, linear, dimensionless; $D_i$: anchor value, dB.
- A NaN grazing angle returns NaN.

Implemented in `sigma0`, `include/curf/simulation/land/reflectivity.hpp`
(the same function on host and device).

**Preset curve.** For a preset, `build_preset` in
`src/simulation/land/src/reflectivity.cpp` builds the anchors as follows:

1. Select the band from the carrier (band table below).
2. One anchor per Billingsley depression-angle class at the class midpoint, with that band's
   $\sigma^0F^4$ value. If the last anchor is below 2°, add one at 2° with the last value
   $D_{top}$.
3. Compute the band's $\gamma$ (below) and the constant-gamma value at 5°,
   $D_5 = \gamma_{dB} + 10\log_{10}\sin 5°$.
4. If $D_5 \ge D_{top}$: add an anchor at (5°, $D_5$). The curve runs linear in dB from 2° to
   5° and is $\gamma\sin\psi$ above 5°.
5. Otherwise the curve holds $D_{top}$ until $\gamma\sin\psi$ reaches it, at
   $\psi^* = \arcsin(10^{(D_{top} - \gamma_{dB})/10})$, and follows $\gamma\sin\psi$ above. If
   $\gamma \le 10^{D_{top}/10}$, it holds $D_{top}$ to 90°.

The result is continuous and never decreases above 2°. The `land_clutter.monotone_curves` run
reported that 23 of the 40 preset and band curves hold the 2° value above 2°.

**Band-dependent gamma.**

```math
\gamma_{dB}(\text{band}) = \gamma_{10\,\mathrm{GHz},dB} + 5\log_{10}\!\left(\frac{f_{nom}}{10\ \mathrm{GHz}}\right)
```

- $\gamma_{10\,\mathrm{GHz},dB}$: the preset's gamma at 10 GHz, dB (table below).
- $f_{nom}$: the selected band's nominal frequency, Hz.

Implemented in `preset_gamma_db`, `src/simulation/land/src/terrain_presets.cpp`. The
nominal frequency of the band is used, not the actual carrier.

**Band selection** (`select_band`, `src/simulation/land/src/bands.cpp`):

| Band | Edges | Nominal frequency used for $\gamma$ |
|---|---|---|
| VHF | 30 to 300 MHz | 167 MHz |
| UHF | 0.3 to 1 GHz | 435 MHz |
| L | 1 to 2 GHz | 1230 MHz |
| S | 2 to 4 GHz | 3240 MHz |
| X | 8 to 12 GHz | 9200 MHz |

- Only the L-band nominal frequency (1230 MHz) is checked against a cited source (source 2);
  the code marks the VHF, UHF, S and X values as unverified. They scale a preset's $\gamma$
  only.
- A carrier on a shared edge goes to the upper band.
- In the 4 to 8 GHz gap the nearer edge in log frequency wins: S up to
  $\sqrt{32}$ GHz ≈ 5.657 GHz inclusive, X above.
- A carrier outside 30 MHz to 12 GHz is refused for presets (`not_supported`); `gamma_db` and
  `sigma0_table` regions accept any carrier.

**Preset tables** (`kPresets`, `src/simulation/land/src/terrain_presets.cpp`). Values
are median $\sigma^0F^4$ in dB at the anchor angle; the last column is $\gamma$ at 10 GHz.

| Preset | Anchor (°) | VHF | UHF | L | S | X | $\gamma_{10\,\mathrm{GHz}}$ (dB) |
|---|---|---|---|---|---|---|---|
| `urban` | 2.0 | −20.9 | −16.0 | −12.6 | −10.1 | −10.8 | −5 |
| `mountains` | 2.0 | −7.6 | −10.6 | −17.5 | −21.4 | −21.6 | −5 |
| `forest_high_relief` | 0.1 | −19.5 | −16.8 | −22.6 | −24.6 | −25.0 | −10 |
| | 1.5 | −10.5 | −16.1 | −18.2 | −23.6 | −19.9 | |
| `forest_low_relief` | 0.15 | −43.6 | −44.1 | −41.4 | −38.9 | −35.4 | −10 |
| | 0.7 | −26.2 | −29.2 | −28.6 | −32.1 | −29.7 | |
| | 1.5 | −14.2 | −15.7 | −20.8 | −29.3 | −26.5 | |
| `agricultural_high_relief` | 2.0 | −32.4 | −27.3 | −26.9 | −34.8 | −28.8 | −15 |
| `agricultural_moderate_relief` | 2.0 | −27.5 | −30.9 | −28.1 | −32.5 | −28.4 | −15 |
| `agricultural_low_relief` | 2.0 | −56.0 | −41.1 | −31.6 | −30.9 | −31.5 | −15 |
| `desert_marsh_grassland` | 0.15 | −66.8 | −74.0 | −68.6 | −54.4 | −42.0 | −20 |
| | 1.5 | −38.2 | −39.4 | −39.6 | −37.9 | −25.6 | |

Anchor angles are the midpoints of the source's depression-angle classes: a low class
"≤ a" sits at a/2, the 0.4 to 1° class at 0.7°, the "> 1°" class at 1.5°, and a row with no
angle class at 2°. The source classes are depression angles; the code applies them to the
flat-earth grazing angle.

**Amplitude draws** (`statistic_kernel`, `src/simulation/land_clutter/clutter/field.cu`), with
$u_0, u_1$ open uniforms on (0, 1):

```math
\text{Rayleigh, K: } |c_p| = \sqrt{-\ln u_0} \qquad
\text{Weibull: } |s_p| = \lambda(-\ln u_0)^{1/k},\ \lambda = \Gamma(1 + 2/k)^{-1/2}
```

```math
\text{log-normal: } |s_p| = \exp\!\bigl(\tfrac12(\sigma z - \sigma^2/2)\bigr) \qquad
\arg c_p = \arg s_p = 2\pi u_1
```

```math
\text{K texture: } T_p = \tau_p/\nu,\quad \tau_p \sim \mathrm{Gamma}(\nu, 1)
```

- $k$: Weibull amplitude shape, dimensionless; $\lambda$: Weibull scale for unit mean power.
- $\sigma$: standard deviation of ln power, dimensionless; $z$: standard normal (Box–Muller).
- $\nu$: K texture shape, dimensionless. $\tau_p$ is drawn by Marsaglia–Tsang with shape
  $\nu$ (or $\nu + 1$ times $U^{1/\nu}$ when $\nu < 1$), up to 64 attempts.

**Internal motion** (`billingsley_internal_motion`, `billingsley_dc_to_ac_ratio`,
`billingsley_beta`, `src/simulation/land/src/internal_motion.cpp`). With $w$ the wind
in mph and $f$ the carrier in GHz:

```math
r = 489.8\, w^{-1.55} f^{-1.21}, \qquad
\frac{1}{\beta} = 0.1048\,\bigl(\log_{10} w + 0.4147\bigr), \qquad
\mathrm{dc} = \sqrt{\frac{r}{1+r}}, \quad \mathrm{ac} = \sqrt{\frac{1}{1+r}}
```

- $r$: DC-to-AC power ratio, dimensionless; $w$: wind speed, mph ($w = $ `wind_mps` /
  0.44704); $f$: the actual carrier, GHz.
- $\beta$: exponential shape parameter, s/m.

The mean velocity spectrum is

```math
P(v) = \frac{r}{r+1}\,\delta(v) + \frac{1}{r+1}\,\frac{\beta}{2}\,e^{-\beta |v|}
```

- $v$: line-of-sight scatterer velocity, m/s; $P$: power density, s/m.

**Motion process** (`motion_phasors`, `src/simulation/land_clutter/clutter/field.cu`):

```math
g_p(t) = \frac{1}{\sqrt{M}}\sum_{m=1}^{M} \exp\!\Bigl(j2\pi\bigl(\tfrac{2 f_c}{c} v_m t + \phi_m\bigr)\Bigr),
\qquad
v_m = \begin{cases} \ln(2u)/\beta & u < \tfrac12 \\ -\ln(2(1-u))/\beta & u \ge \tfrac12 \end{cases}
```

- $M$: `motion_phasors`, dimensionless; $f_c$: each row's carrier, Hz.
- $v_m$: Laplace draw (inverse CDF, `billingsley_ac_velocity` in
  `include/curf/simulation/land/internal_motion.hpp`), m/s; $u$, $\phi_m$:
  keyed uniforms on $[2^{-24}, 1 - 2^{-24}]$, so $|v_m| \le \ln(2^{23})/\beta$.
- $t$: transmit time measured from the motion reference epoch, s. The epoch is `motion_reference_epoch_gps_ns`, or by default the
  timeline's collection epoch when the model binds its timeline (at composition); a re-armed
  Session keeps it.

The process has unit mean power, and its mean spectrum is the AC part of $P(v)$ mapped to
Doppler by $f_D = 2 f_c v / c$. The autocorrelation checked by the
`land_clutter.motion_autocorrelation` test (`tests/land_clutter/mechanism_test.cpp`) is

```math
R(\tau) = \frac{r}{1+r} + \frac{1}{1+r}\,\frac{\beta^2}{\beta^2 + (4\pi\tau/\lambda)^2}
```

- $\tau$: lag, s; $\lambda$: carrier wavelength, m.

**Culling margin** (`bind_checked`, `src/simulator/plugins/land_clutter/stage/mechanism.cpp`, and
`clutter_carriers_kernel`). A patch is kept for a row when
$\tau \in [\tau_{lo} - m,\ \tau_{hi} \pm m]$, with

```math
m = 2\,\Delta t + \frac{|\mathbf{v}_{tx}|\, t_{motion} + 10\ \mathrm{m}}{c}
```

- $\Delta t$: receive sample step, s; $\mathbf{v}_{tx}$: transmitter velocity, m/s;
  $t_{motion}$: look-back plus gate end plus one step, s.
- $\tau_{lo}$ is the first receive sample minus the waveform support; $\tau_{hi}$ is the
  look-back plus the gate end (without PD look-back) or the look-back plus the first sample
  minus the support end (with PD look-back, where the margin is subtracted so every heard
  echo ends inside the look-back).

## Sources

1. J. B. Billingsley, "Low-Angle Radar Land Clutter", 2002. Median $\sigma^0F^4$ by terrain class, band and depression-angle class, as
   reproduced in source 2 (preset tables); the internal-motion model as reproduced in
   source 4.
2. Radar Systems Course, Lecture 10 Part 1, "Radar Clutter", IEEE New Hampshire Section,
   2009: slide 28, "Median Value of sigma0 F^4 (dB)", rows 1 to 12 (the preset table); slide
   31 (L-band nominal frequency 1230 MHz). Used in `kPresets` and `kBands`.
3. D. K. Barton, *Modern Radar System Analysis*, 1988, as reproduced in source 4, Table 1,
   p. 10: constant $\gamma$ of −5 dB (urban, mountainous), −10 to −15 dB (crops, bushes,
   trees), −20 dB (desert, grassland, marsh). Forest takes −10 dB and agriculture −15 dB.
   Used in `kPresets`.
4. J. J. Strydom, M.Eng. thesis, University of Cape Town, 2012: Table 1, p. 10 ($\gamma$);
   p. 20, eqs. (25) and (26) (spectrum), eq. (27) ($\beta$), eq. (28) ($r$); Table 2 (wind
   span 1 to 60 mph). Used in `internal_motion.cpp` and `terrain_presets.cpp`.
5. MathWorks, `landreflectivity` reference page: the band edges. Used in `kBands`.
6. NIST Special Publication 811, Appendix B: 1 mph = 0.44704 m/s exactly. Used in
   `internal_motion.hpp`.
7. The Marsaglia–Tsang method for gamma variates (named in `field.cu`; the code gives no
   bibliographic reference): the gamma draw for the K texture. Used in `gamma_draw`,
   `field.cu`.

## Parameters

The physics parameters of `curf.land_clutter.clutter`, from `curf-run --describe
curf.land_clutter.clutter` and the parsing code in
`src/simulation/land_clutter/clutter/regions.cpp`. The full key list, including `max_patches`
and `receive_span`, is on [the plug-in page](../../../reference/simulation/plugins/land_clutter.md).

| Name | Type | Unit | Default | Valid range | Effect |
|---|---|---|---|---|---|
| `regions[].shape.annulus.center_m` | 2 numbers | m | required | finite, within 1e9 m | Sector center on $z = 0$ |
| `regions[].shape.annulus.range_m` | 2 numbers | m | required | $0 \le$ min $<$ max $\le 10^9$ | Ground-range span |
| `regions[].shape.annulus.azimuth_deg` | 2 numbers | deg | full circle | $0 <$ max − min $\le 360$, may wrap | Sector, counterclockwise from +x |
| `regions[].shape.polygon` | list of [x, y] | m | (one shape required) | 3 to 1024 vertices, each finite and within $10^9$ m of the origin; simple, nonzero area | Polygon region |
| `regions[].terrain.preset` | string | none | (one kind required) | the 8 preset names | Billingsley below 2°, constant $\gamma$ above |
| `regions[].terrain.gamma_db` | number | dB | (one kind required) | finite | $\sigma^0 = \gamma\sin\psi$ |
| `regions[].terrain.sigma0_table` | object | deg, dB | (one kind required) | 2 to 64 points, grazing strictly increasing in [0, 90] | User curve, linear in dB; a block whose grazing span leaves the table is refused |
| `regions[].distribution` | tagged object | none | `{family: k, shape: 1}` | `k` $\nu \in [0.05, 1000]$; `weibull` $k \in [0.1, 50]$; `lognormal` $\sigma \in [0.01, 8]$; `rayleigh` (no shape) | Amplitude statistics at unit mean power |
| `regions[].wind_mps` | number | m/s | 0 (off) | 0, or 0.44704 to 26.8224 (1 to 60 mph) | Billingsley internal motion |
| `regions[].patch_spacing_m` | number | m | auto, $c/(2B_\max)$ | (0, 1e5] | Patch spacing $d$ and area $d^2$ |
| `regions[].seed` | integer | none | 0 | ≥ 0 | Key of the region's draws |
| `motion_phasors` | integer | none | 32 | 1 to 1024 | $M$, phasors per patch |
| `motion_reference_epoch_gps_ns` | integer | ns (GPS) | timeline collection epoch | any | Origin of the motion clock |

## Validated range and results

The results below are values the named ctest tests measure or bounds they assert.

**Reflectivity tables.**

- `land_clutter.preset_curves`: host $\sigma^0$ against an independent FP64 reference over
  every preset and band, largest relative error 4.1e-15 (limit 1e-12).
- `land_clutter.worked_example` (`agricultural_low_relief` at X band): $\gamma$ against
  −15.181061 dB, error 1.4e-7 dB; $\sigma^0(5°)$ against −25.778101 dB, error 2.2e-7 dB
  (limit 1e-6 dB each).
- `land_clutter.band_selection`: 30 MHz and 299.999999 MHz select VHF; 300 MHz UHF; 1 GHz L;
  2 GHz and 4 GHz S; 5.6568 GHz S; 5.6569 GHz X; 8 GHz and 12 GHz X.
- `land_clutter.device_reflectivity`: device $\sigma^0$ against the FP64 reference over 42
  tables at 10,001 grazing angles, largest relative error 4.1e-15 (limit 1e-13).

**Internal motion.**

- `land_clutter.internal_motion_formulas`: $\beta$(10 mph) against 6.744882 s/m, error
  1.2e-7; $r$(10 mph, 1.23 GHz) against 10.745672, error 3.9e-7 (limit 5e-7 each).
- `land_clutter.internal_motion_published`: the typical $\beta$ of each wind class of source
  4, Table 2 (12, 8, 5.7 and 4.3 s/m) lies within the eq. (27) range of that class with at
  most 5.3 % margin (limit 6 %); $r$(10 mph, 0.17 GHz) against 118, relative error 1.6e-3
  (limit 5e-3).
- `land_clutter.motion_autocorrelation`: at 10 mph and 9.2 GHz ($r$ = 0.941533), Re $R$ at
  lags 1 to 200 matched $R(\tau)$ within 5 standard errors plus 1e-4 (largest deviation 4.0e-3
  at lag 32, limit 1.1e-2); a second case at 5 mph and 1.23 GHz ($r$ = 31.465170) also passed.
- `land_clutter.motion_spectrum` (periodogram against the windowed Laplace spectrum) and
  `land_clutter.motion_off` (rows bitwise constant without wind) passed.

**Mechanism.**

- `land_clutter.sigma0_per_terrain`: 65,536 patches at 300 m platform height, every preset
  and band, plus $\gamma$ = −12 dB and a table: $|a_T|^2/|a_0|^2$ against
  $\sigma^0_T/\sin\psi$, largest relative error 2.3e-7 (limit 2e-6).
- `land_clutter.mean_power`: 2²² Rayleigh patches, mean $|a|^2/(\sigma^0 A)$ = 1.000174
  (limit $|q - 1| \le$ 2.4e-3).
- `land_clutter.distribution_fit`: 1,048,576 patches per case; Kolmogorov–Smirnov distance of
  power and of phase below 2.2e-3 for Rayleigh, K ($\nu$ = 0.5, 1, 4), Weibull ($k$ = 0.8, 2,
  3.5) and log-normal ($\sigma$ = 0.5, 2); largest power distance 1.4e-3 (log-normal 0.5).
- `land_clutter.grid_counts`: eight shapes (ring, sectors including a wrapping one, a sector
  from range 0, rectangle, triangle, concave L, star) match a brute-force lattice count
  exactly.
- `land_clutter.receive_span`, `land_clutter.block_bounds`, `land_clutter.determinism`:
  culling never removes an echo that is heard; block distance bounds hold; results do not
  depend on how rows are grouped.

**End to end** (`physics.pipeline.ground_clutter_examples`, which runs
`examples/simulation/scenarios/land-clutter/pulse-doppler/surveillance-pd.yaml` and `airborne-pd.yaml`):

- Surveillance PD at 9.5 GHz, platform 20 m high, K clutter ($\nu$ = 1), $\gamma$ = −20 dB,
  wind 10 m/s, auto spacing: 27,892 patches; the received clutter power over 779 lit samples
  × 128 pulses divided by the radar-equation integral over the patches is 0.9776 (−0.098 dB;
  limit ±0.5 dB).
- Same scenario: two-pulse MTI attenuation 14.559 dB against 14.725 dB, three-pulse
  20.947 dB against 20.933 dB, both predicted from the Billingsley spectrum (limit 0.5 dB).
- Airborne look-down PD at 9.5 GHz, 3000 m altitude, 150 m/s, `agricultural_low_relief`,
  Weibull: the clutter ridge slope is 9612.8 Hz against $2v/\lambda$ = 9506.6 Hz (ratio
  1.0112, limit 3 %), the mainlobe peak is at 0 Hz, and clutter beyond the ridge edge is
  39.2 dB below the sidelobe clutter (limit 25 dB).

`physics.pipeline.land_clutter` (20 test cases, all passed) asserts, with these tolerances
from `tests/land_clutter/test_land_clutter_pipeline.py`: points plus clutter equal the
sum of the separate runs; pulse 0's clutter power within 5 standard deviations of the
radar-equation expectation (the test prints no ratio); an 8-window block bitwise equal to two
4-window blocks; culling removes nothing that is heard under PD look-back with a moving
platform; receive history by recurrence equals the direct sum; and the composition refusals
(self-intersecting polygon, preset at 77 GHz, patch limit, truth without a provider).

Shipped scenarios with land clutter (validate each with `curf-run FILE --validate`):
`examples/simulation/scenarios/land-clutter/pulse-doppler/surveillance-pd.yaml`,
`examples/simulation/scenarios/land-clutter/pulse-doppler/airborne-pd.yaml` and
`examples/simulation/scenarios/land-clutter/fmcw/fmcw-ground-clutter.yaml`.

## Limits

- Carrier 30 MHz to 12 GHz for presets and for wind; outside it, give `gamma_db` or a
  `sigma0_table` and set `wind_mps` to 0.
- Preset $\gamma$ uses the band's nominal frequency; inside a band $\sigma^0$ does not change
  with the carrier.
- Wind 0, or 1 to 60 mph (0.44704 to 26.8224 m/s).
- Grazing angle from a flat earth; no shadow, no horizon. The ground is $z = 0$ of the scene
  frame regardless of the scene anchor height.
- No near-nadir rise in presets or `gamma_db`.
- Weibull and log-normal hold their family only in time-averaged power when wind is on.
- Texture is independent between patches.
- A transmitter within half a patch spacing (horizontally and vertically combined) of a
  patch center is refused per block.
- Up to 256 regions; `max_patches` caps the total over all regions (default 100,000) and an
  excess is refused, never thinned.
- Stepped-FD (SAR) blocks and the `fd_stepped` timeline are refused. Each window's nominal
  transmission must start at the window's receive time.
- The run must use round-to-nearest floating-point mode.

## Tests

Host and device unit tests in `tests/land_clutter/`:

- Tables: `land_clutter.billingsley_table`, `land_clutter.gamma_table`,
  `land_clutter.preset_names`, `land_clutter.band_selection`, `land_clutter.band_refusals`,
  `land_clutter.preset_curves`, `land_clutter.transition_continuity`,
  `land_clutter.monotone_curves`, `land_clutter.worked_example`,
  `land_clutter.constant_gamma`, `land_clutter.user_table`, `land_clutter.grazing_span`,
  `land_clutter.nan_grazing`, `land_clutter.lookup_bounds`,
  `land_clutter.preset_default_distribution`.
- Internal motion: `land_clutter.internal_motion_formulas`,
  `land_clutter.internal_motion_published`, `land_clutter.internal_motion_refusals`,
  `land_clutter.ac_velocity_host`, `land_clutter.ac_velocity_guards`.
- Device: `land_clutter.device_reflectivity`, `land_clutter.device_ac_velocity`,
  `land_clutter.device_upload_refusals`, `land_clutter.device_nan_and_guards`.
- Mechanism: `land_clutter.grid_counts`, `land_clutter.auto_spacing`,
  `land_clutter.refusals`, `land_clutter.contract_info`, `land_clutter.carrier_layout`,
  `land_clutter.determinism`, `land_clutter.default_distribution`,
  `land_clutter.sigma0_per_terrain`, `land_clutter.mean_power`,
  `land_clutter.distribution_fit`, `land_clutter.motion_autocorrelation`,
  `land_clutter.motion_spectrum`, `land_clutter.motion_off`, `land_clutter.receive_span`,
  `land_clutter.distribution_with_wind`, `land_clutter.block_bounds`.
- Pipeline (`tests/land_clutter/test_land_clutter_pipeline.py` and
  `test_ground_clutter_examples.py`): `physics.pipeline.land_clutter`,
  `physics.pipeline.ground_clutter_examples`.
- `terrain.scenario.sar` checks that SAR scenarios still refuse `curf.land_clutter.clutter`.
