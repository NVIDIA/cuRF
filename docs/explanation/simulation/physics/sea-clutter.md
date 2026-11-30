<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Sea clutter

The sea-clutter plug-in (`libcurf_sea_clutter_plugin.so`) registers one scattering
mechanism, `curf.sea_clutter.ocean` (`IScatteringMechanism` 1.1). It turns a bound sea
model into radar carriers: a grid of patches that ride the moving surface, each with Bragg,
specular and breaking returns in HH and VV. Registration, slots, ports and configuration are on
[the plug-in page](../../../reference/simulation/plugins/sea_clutter.md). The sea itself is on
[ocean surface](ocean-surface.md); wake fields (film, bubbles, foam) and the clutter they
change on [wake](wake.md); ship hulls that hide patches on
[ship motion and ship-sea](ship-motion-and-ship-sea.md). How carriers become signal is on
[signal synthesis](signal-synthesis.md).

## What is modeled

**Three wavenumber bands, counted once.** With patch spacing $\Delta$ and radar wavenumber
$k_r = 2\pi f/c$:

| Band | Wavenumbers (rad/m) | Source | Role |
|---|---|---|---|
| Resolved | $[0, \pi/\Delta)$ | the bound sea, sampled band-limited at every patch | Each patch's position, height, tilt, orbital velocity, stretching and divergence |
| Intermediate | $[\pi/\Delta, 2\pi)$ | the sea's `spectral_moments` | Gaussian tilt statistics inside a patch; unresolved orbital velocity |
| Short wave | $[2\pi, k_r/4)$ | the Kudryavtsev short-wave saturation spectrum $B_K$ | Gaussian tilt statistics; unresolved orbital velocity |
| Bragg | $k_B = 2k_r\sin\theta_l \ge k_r/4$ | $B_K$ | Bragg scattering |

The join at $2\pi$ rad/m (wavelength 1 m) is fixed. `patch_spacing_m` must be at least
0.5 m, so $\pi/\Delta \le 2\pi$.

**Scattering mechanisms.**

- **Two-scale Bragg**, toward and away from the radar, in the full local frame of each tilted
  facet: local incidence from both tilt components, the Bragg wave's direction shifted onto
  the facet, and the HH/VV polarization rotation. It is averaged over the bivariate Gaussian
  slope distribution of the unresolved tilt band.
- **Quasi-specular** reflection from the same tilt band (bivariate Gaussian, Fresnel
  reflectivity of sea water at normal incidence).
- **Breaking**: breaker zones covering a fraction $q$ of the surface, with their own
  polarization-independent cross section and an up/downwind asymmetry.

**$\sigma^0$ model.** A physics engine supplies each component and its dependence on
incidence, azimuth and wind; its mean level is calibrated to empirical geophysical model
functions:

- C band (4 to 8 GHz): VV from CMOD5.N, HH = VV / PR with the Mouche (2005) polarization ratio.
- X band (8 to 12 GHz): VV from XMOD2. HH is a prediction of the physics engine; there is no
  empirical X-band HH model in the calibration.
- The breaking level comes from a dual co-polarized decomposition of the C-band empirical
  mean. At X band the C-band breaking level and per-node breaking factor are carried over at
  the same wind and look ("clean-sea X-band handling" below).
- Below the empirical models' lowest incidence the calibration ratio blends smoothly to 1, so
  the physics engine is used alone at and below 10° incidence. Above the highest incidence,
  and outside the wind range, the ratio formed at the box edge is applied to the physics
  engine.

**Per-patch behavior.**

- Each patch is a Lagrangian surface particle: its position is the patch center plus the
  sea's horizontal displacement and height at that pulse, and it moves with the orbital
  velocity.
- The patch's resolved slope tilts the radar look into the facet frame, so tilt modulation
  comes from the actual sea at each pulse.
- Received power scales with the current patch area $\Delta^2\max(J, 0.05)$, $J$ the sea's
  Jacobian. Folding ($J \le 0$) is counted and clamped, not used as a breaking signal.
- Hydrodynamic modulation: each Bragg component carries a relaxation state driven by the
  resolved sea's velocity divergence.
- Breakers are placed in 1 s slots, preferentially on the forward faces of the resolved
  waves, and drift along the wind.

**Doppler.** The resolved sea moves each carrier between pulses. Bragg carriers add the
Bragg wave's phase speed toward or away from the radar. Unresolved motion decorrelates each
patch's speckle with a coherence time set by the unresolved orbital-velocity spread.
The root sea's uniform current adds a common phase to the Bragg, specular and breaker
returns. The correction uses the change in two-way path length due to drift at the
current in the monostatic geometry. The patch footprint stays in place.
In the time domain the drift is measured from the sea epoch, so a later dwell of the
same sea continues its phase; the correction uses the carrier frequency and keeps the
echo delay fixed. In stepped-frequency SAR, synthesis adds the change to the path
relative to the scene reference point, and the phase then uses each sample's radio
frequency. There the drift is measured from the start of the collection, so the clutter
starts each collection on its footprint and moves at the current during the aperture,
however long ago the sea epoch was.

**Amplitude statistics.** Each carrier gets its own complex Gaussian speckle draw per pulse,
evolved as a first-order autoregressive process. The texture (non-Rayleigh statistics) is not
imposed by a distribution; it comes from tilt, area, modulation and sparse breakers.

**Polarization.** Carriers are diagonal $[S_{hh}, S_{vv}]$ in the backscatter alignment
convention. A run that binds this mechanism needs polarized antennas.

**Wind.** Speed and direction come from the bound sea's wind field, sampled once at prepare.
`curf.ocean_surface.sea` provides $U_{10}$ of its sea-state preset (or override) blowing
toward the waves' travel direction.

```mermaid
flowchart LR
  SEA[bound sea model] -->|"spectral_moments, wind at prepare"| TAB[sigma0 tables: KHCC engine + calibration]
  SEA -->|"band-limited sample per pulse or knot"| PATCH[patch kernel]
  TAB --> PATCH
  PATCH --> C1["3 carriers per patch: Bragg toward, away, specular"]
  PATCH --> C2[breaker pool]
  C1 --> SINK[carrier sink -> scatter stage -> synthesis]
  C2 --> SINK
```

## What is not modeled

- Cross-polarization (HV, VH). Carriers are diagonal.
- Bands other than C and X. `frequency_hz` outside 4 to 12 GHz is refused. Inside a band the
  empirical models have no frequency dependence.
- Bistatic geometry. The mechanism models monostatic backscatter (the look at each patch is
  taken from the transmitter position), and `curf.simulation.stage.scatter` refuses it on a bistatic
  timeline: its antenna check refuses the polarized antennas the clutter needs ("bistatic geometry
  does not support a polarized tx_antenna or rx_antenna yet"), and with scalar antennas the clutter's
  diagonal carriers are refused first
  ([bistatic](bistatic.md)).
- Shadowing of waves by waves and low-grazing propagation effects. The tables run from 0° to
  89° incidence and hold their last node above it.
- Rain, natural slicks, current gradients and shallow water.
- Wind drift of the surface and the tilt-velocity correlation of the unresolved band in the
  Doppler centroid. In the reference Doppler model the centroid is smaller in magnitude than
  the empirical CDOP model's ("Validated range and results").
- A mean-preserving modulation. $\max(0, 1 + b)$ with $\langle b\rangle \ne 0$ shifts the mean
  slightly where modulation is on.
- Look-back transmissions. A block with a TX row that is no window's nominal transmission is
  refused with `not_supported`.
- Ground-truth outputs; the mechanism publishes no truth.
- A separate suppression of breaking by a surface film. With wake fields, breaking changes
  only through the film-damped short-wave spectrum, $q(E) = K q_T(E)$ ([wake](wake.md)).

## Equations

Angles: $\theta$ is the nominal incidence at the patch from the transmitter (rad);
$\phi_h$ is the horizontal direction from radar to patch measured from the direction the
wind blows toward (rad; 0 looks downwind, $\pi$ upwind). Wavenumbers in rad/m.

### Short-wave spectrum $B_K$

The saturation spectrum $B_K(k, \phi)$ is the root of the KHCC energy balance:

```math
\beta_\nu B - B\left(\frac{B}{\alpha}\right)^{n} + I_{pc} + I_{sw} = 0,\qquad
\beta_\nu(k, \phi) = \left[C_\beta\frac{u_*^2}{c^2} - \frac{4\nu k^2}{\omega}\right]e^{-\phi^2}
```

```math
C_\beta = 1.5\,\frac{\rho_a}{\rho_w}\left(\frac{1}{\kappa}\ln\frac{\pi}{k z_0} - \frac{c}{u_*}\right),\qquad
\frac1n = \frac1{n_g} + \Big(1 - \frac1{n_g}\Big)f\!\left(\frac{k}{k_\gamma}\right),\qquad
\ln\alpha = \ln a - \frac1n\ln\bar C_\beta
```

```math
U_{10} = \frac{u_*}{\kappa}\ln\frac{10\ \mathrm m}{z_0},\qquad
z_0 = 0.018\frac{u_*^2}{g} + 0.1\frac{\nu_a}{u_*},\qquad
\omega^2 = g k + \frac{\sigma_s}{\rho_w}k^3
```

- $B$: saturation spectrum, dimensionless. $\beta_\nu$: effective growth rate, dimensionless.
- $u_*$: friction velocity, m/s; $z_0$: roughness length, m; $U_{10}$: wind at 10 m, m/s.
- $c = \omega/k$: phase speed, m/s. $\nu = 10^{-6}$ m²/s (sea water), $\nu_a = 1.5\times10^{-5}$ m²/s (air).
- $\rho_a/\rho_w = 1.225/1025$; $\kappa = 0.4$; $n_g = 5$; $a = 2.5\times10^{-3}$;
  $\bar C_\beta = 0.024$; $\sigma_s/\rho_w = 7.4\times10^{-5}$ m³/s²;
  $k_\gamma = \sqrt{g\rho_w/\sigma_s}$, rad/m.
- $f$: the KHCC transition function (eqs. 23-25), tabulated on 16384 panels.
- $\phi$: wave direction from the wind, wrapped to $[-\pi, \pi]$.
- $I_{pc} = \beta_\nu^+(k_g)B_r(k_g)\,\varphi(k/k_\gamma)$: parasitic-capillary source from the
  generating wave $k_g = k_\gamma^2/k$.
- $I_{sw} = N e^{-\phi^2}c_b\,\omega^{-1}J(\min(k/10, k_{wb,s}))$: breaking source of short
  waves, $N = 2\sqrt\pi/\operatorname{erf}(\pi)$, $c_b = 4.5\times10^{-3}$; $k_{wb,s} = 2\pi/0.15$
  rad/m, the radar-independent spectral breaking wavenumber (not the $k_{wb}$ of the breaking
  section);
  $J(K) = \int_{k_{wb,s}/100}^{K}\omega\int\tfrac12(B_r/\alpha)^{n+1}d\phi\,d\ln k'$, with $B_r$ the
  root with the breaking source alone.

Implemented in `include/curf/simulation/environment/sea_surface/short_wave_spectrum.hpp`,
`KhccSpectrum::saturation`, `KhccSpectrum::growth`, `khcc_wind`, `khcc_balance_root`. The same
spectrum drives the wake's fade horizon.

### Bragg scattering in the local frame

For a facet with look-frame slopes $(z_x, z_y)$ ($x$ along the horizontal look, radar to
cell), $N^2 = 1 + z_x^2 + z_y^2$:

```math
N\cos\theta_l = \cos\theta + z_x\sin\theta,\qquad
N^2\sin^2\theta_l = (\sin\theta - z_x\cos\theta)^2 + z_y^2,\qquad
\sin^2\psi = \frac{z_y^2}{N^2\sin^2\theta_l}
```

```math
S_{hh} = \cos^2\psi\,\sqrt{G_h} + \sin^2\psi\,\sqrt{G_v},\qquad
S_{vv} = \cos^2\psi\,\sqrt{G_v} + \sin^2\psi\,\sqrt{G_h}
```

```math
G_v = \left(\frac{\cos\theta_l}{\cos\theta_l + 0.111}\right)^4(1 + \sin^2\theta_l)^2,\qquad
G_h = \left(\frac{\cos\theta_l}{0.111\cos\theta_l + 1}\right)^4
```

```math
\sigma_{br,d,p} = \Big\langle \frac{\pi}{2}\,\frac{S_p^2\,B_K(2k_r\sin\theta_l,\ \phi_d)}{\sin^4\theta_l}\Big\rangle_{z_x, z_y},\qquad
\phi_{toward} = \phi_h + \delta + \pi,\quad \phi_{away} = \phi_h + \delta
```

- $\theta_l$: local incidence, rad; $\psi$: polarization rotation, rad; $\delta$: azimuth shift
  of the Bragg wave projected on the facet, rad.
- $G_v$, $G_h$: Bragg coefficients for $\varepsilon = 81$, dimensionless.
- $\langle\cdot\rangle$: average over the zero-mean Gaussian of $(z_x, z_y)$ with the tilt
  band's slope covariance rotated into the look frame.
- A facet contributes zero when it faces away ($\cos\theta_l \le 0$) or when
  $\sin\theta_l < 1/8$ (the Bragg wave would fall inside the tilt band, $k_B < k_r/4$).

Implemented in `src/simulation/sea_clutter/physics/local_bragg.cuh` (`LocalBragg::add_facet` and
the Gaussian quadrature), `vv_coefficient` and `hh_coefficient` in `physics/sigma0_tables.hpp`.

### Tilt band

```math
s_{up}^2 = m_{slope,along}[\pi/\Delta, 2\pi) + \int_{2\pi}^{k_r/4}\!\!\int B_K\cos^2\phi\,d\phi\,d\ln k,\qquad
s_{cr}^2 = m_{slope,across}[\pi/\Delta, 2\pi) + \int_{2\pi}^{k_r/4}\!\!\int B_K\sin^2\phi\,d\phi\,d\ln k
```

- $s_{up}^2$, $s_{cr}^2$: slope variances along and across the wind, dimensionless.
- $m_{slope}$: the bound sea's `spectral_moments` over the band.

The calibration's mean model uses the full tilt band $[0, k_r/4)$ (the resolved band's moments
added). Implemented in `src/simulation/sea_clutter/physics/sigma0_tables.cu` (statistics and
surface-parameter kernels).

### Quasi-specular

```math
\sigma_{sp} = \frac{|R(0)|^2}{\cos^4\theta}\,\frac{1}{2\sqrt{\det}}\exp\!\left(-\frac{\tan^2\theta\,s_{yy}}{2\det}\right),\qquad
\det = s_{up}^2 s_{cr}^2,\qquad s_{yy} = s_{up}^2\sin^2\phi_h + s_{cr}^2\cos^2\phi_h
```

- $|R(0)|^2 = 0.64$: Fresnel reflectivity for $\varepsilon = 81$. $s_{yy}$: cross-look slope
  variance. On the wind axes this is KHCC eq. (8).

Implemented in `table_detail::specular` (`physics/sigma0_tables.hpp`) and `specular_term`
(`physics/sigma0_tables.cu`).

### Breaking

```math
\sigma_{wb} = \sigma_{0wb}(\theta)\big(1 + M_{wb}\,\theta_{wb}\,\langle\cos\phi\rangle_\Lambda\cos\phi_h\big),\qquad
\sigma_{0wb} = \frac{\sec^4\theta\,e^{-\tan^2\theta/s_{wb}^2} + \varepsilon_{wb}}{s_{wb}^2},\qquad
M_{wb} = \frac{d\ln\sigma_{0wb}}{d\theta}
```

```math
q_T = c_q\int_{k_{wb}/100}^{k_{wb}}\!\!\int \tfrac12\Big(\frac{B_K}{\alpha}\Big)^{n+1}d\phi\,d\ln k,\qquad
k_{wb} = \min(0.1k_r,\ 2\pi/0.15),\qquad q = K\,q_T
```

- $\sigma_{wb}$: breaker-zone cross section, dimensionless. $s_{wb}^2 = 0.19$,
  $\varepsilon_{wb} = 0.005$, $\theta_{wb} = 0.05$ rad, $c_q = 10.5$.
- $\langle\cos\phi\rangle_\Lambda$: first moment of the breaking-crest length distribution.
- $q_T$: KHCC breaking fraction (eq. 56); $K$: breaking level of the sea state (below);
  $q$: fraction of the surface covered by breaker zones.

Implemented in `table_detail::breaker` and the breaking-level kernel of `sigma0_tables.cu`.

### Physics mean

```math
M_p = \big(\sigma_{br,toward,p} + \sigma_{br,away,p} + \sigma_{sp}\big)(1 - q) + \sigma_{wb}\,q = X_p + W
```

- $M_p$: physics-engine $\sigma^0$ for polarization $p$, linear. $X_p$: its polarized part;
  $W$: its breaking part.

### Calibration to the empirical mean

The empirical mean $E_p(\theta, \phi_h, U_{10})$ is evaluated at the incidence and wind
clamped into its validity box:

| Model | Incidence (°) | Wind (m/s) |
|---|---|---|
| CMOD5.N (C VV) | 18 to 65 | 2 to 35 |
| Mouche (2005) ratio (C HH = VV/PR) | 10 to 43 | 4 to 16 |
| C HH (intersection) | 18 to 43 | 4 to 16 |
| XMOD2 (X VV, and X HH through VV) | 20 to 45 | 2 to 20 |

```math
G_p = \exp\!\big(w\,\ln[E_p/M_p](\theta_c)\big),\qquad
w = t^2(3 - 2t),\quad t = \operatorname{clamp}\!\left(\frac{\theta - 10°}{\theta_{lo} - 10°}, 0, 1\right),\qquad
T_p = G_p M_p
```

- $G_p$: uniform ratio; $T_p$: calibrated mean. $\theta_c$: incidence clamped to the box;
  $\theta_{lo}$: the box's lower incidence edge. At and below 10° the calibration is 1.
- $E_p$ and the $M_p$ inside the logarithm are both evaluated at $U_{10}$ clamped to the
  polarization's wind box, $M_p$ with the full tilt band $[0, k_r/4)$. The ratio then
  multiplies the patch tables' physics at the actual $U_{10}$.

The breaking level $K$ of a sea state at C band matches the modeled breaking share of VV to
the share derived from the empirical mean by the dual co-polarized decomposition, averaged
uniformly over the C-band HH box at $U_{10}$ clamped to the HH wind box:

```math
NP = E_{VV} - \frac{E_{VV} - E_{HH}}{1 - p_r},\quad p_r = \frac{X_{HH}}{X_{VV}},\qquad
K = \max\!\left(\frac{\langle NP/E_{VV}\rangle}{\langle\sigma_{wb}q_T/E_{VV}\rangle}, 0\right)
```

At each table node the calibrated means are split again (C band):

```math
NP = T_{VV} - \frac{T_{VV} - T_{HH}}{1 - p_r},\qquad
P_p = \frac{T_p - NP}{X_p}\ (\text{equal for HH and VV}),\qquad b_p = \frac{NP}{W}
```

The node is decomposed where $p_r < 1$, $NP \ge 0$ and, for both polarizations, $W > 0$,
$X_p \ge 0.1M_p$ and $T_p - NP \ge 0.1T_p$. Otherwise both polarizations fall back to
$P_p = b_p = G_p$. Either way $P_pX_p + b_pW = T_p$. The calibrated breaking equals the
decomposed $NP$ where the node is decomposed.

**Clean-sea X-band handling.** X band has no empirical HH. An X-band build first runs the
C-band models at 5.405 GHz with $U_{10}$ held to the C HH wind box, takes C's $K$ (so
$q = K_C\,q_{T,X}$ with X's own $q_T$), and carries C's VV breaking factor:

```math
b_X = b_C(\theta_C, \phi_h)^{w_C},\quad \theta_C = \operatorname{clamp}(\theta, 18°, 43°),\qquad
NP = b_X W_{VV},\qquad P = \frac{T_{VV} - NP}{X_{VV}}\ (\text{both polarizations})
```

- $w_C$: C band's blend weight at $\theta$ (1 from 18°, 0 at and below 10°).

One polarized factor calibrates VV to XMOD2 and keeps the engine's Bragg HH/VV ratio, so X HH
is a prediction. The node falls back to $P = b = G_{VV}$ where $W_{VV} \le 0$,
$X_{VV} < 0.1M_{VV}$ or $T_{VV} - NP < 0.1T_{VV}$; there HH/VV is the physics ratio.

Implemented in `table_detail::split_calibration`, `table_detail::split_carried_calibration`,
`table_detail::blend_weight` and `calibration()` in `physics/sigma0_tables.hpp`, and the
calibration and breaking-level kernels of `physics/sigma0_tables.cu`. The empirical models are
in `physics/empirical_mean.cuh` (`empirical_sigma0`), which calls `cmod5n`, `xmod2` and
`mouche_ratio` from the SDK's internal water-model header, shared with the terrain plug-in.

### Tables and lookup

Each build (at prepare, on the GPU, FP64) fills tables on $\theta_i = i\cdot89°/890$ (0.1°
steps) by $\phi_j = j\cdot2°$:

- Bragg $\sigma_{br}$ per direction and polarization, before $(1-q)$: cubic Lagrange in
  incidence, periodic cubic in azimuth with the stencil kept on one side of the
  against-the-wind node.
- Relaxation rate and forcing per Bragg direction: linear.
- Calibration inputs $G_{HH}$, $G_{VV}$, $X_p/M_p$, $M_{HH}/M_{VV}$: linear, split into
  factors at the look.
- Specular and breaking are closed forms of the stored surface parameters.

Incidence above 89° is held at 89°; a nonfinite look gives NaN. Implemented in
`Sigma0Tables::create` (`physics/sigma0_tables.cu`) and the lookups `sigma0`, `calibration`
and `modulation` in `physics/sigma0_tables.hpp`.

### Patch geometry and look

Patch $(i, j)$ has label $\mathbf a = \mathbf o + ((i + \tfrac12)\Delta, (j + \tfrac12)\Delta)$,
$\mathbf o$ = `region.origin_m`, $n_x = \lceil E_x/\Delta\rceil$, $n_y = \lceil E_y/\Delta\rceil$. At
TX row time $t$:

```math
\mathbf r = \big(\mathbf a + \mathbf d(\mathbf a, t),\ \eta(\mathbf a, t)\big),\qquad
\boldsymbol\ell = \mathbf r - \mathbf r_{tx},\qquad
\theta = \operatorname{atan2}(|\boldsymbol\ell_h|, -\ell_z),\qquad
\phi_h = \operatorname{atan2}(\hat\ell_y, \hat\ell_x) - \phi_{wind}
```

- $\mathbf d$, $\eta$: the sea's displacement and elevation sampled at the label (m), band-limited
  at $\pi/\Delta$. $\mathbf r_{tx}$: TX position, m.
- The sea's slope at the label, rotated into the look frame, gives $(z_x, z_y)$ and from them
  $\theta_l$, $\delta$, $\psi$ as in the Bragg section.

Implemented in `src/simulation/sea_clutter/mechanism/patch_kernels.cu`, `look_at` and `facet_of`.

### Carrier amplitudes

```math
A_{d,p} = \sqrt{P_p}\,\Big[(1 - \sin^2\psi)\sqrt{\sigma_{d,p}} + \sin^2\psi\sqrt{\sigma_{d,\bar p}}\Big]\sqrt{\Delta^2\max(J, 0.05)}\,\sqrt{\max(0, 1 + b_d)}\;z_d\,e^{i\varphi_d}
```

```math
A_{sp,p} = \sqrt{P_p\,\sigma_{sp}}\,\sqrt{\Delta^2\max(J, 0.05)}\;z_{sp},\qquad
A_{wb,p} = \sqrt{b_p\,\sigma_{wb}}\,\sqrt{\Delta^2\max(J, 0.05)}\;z_{wb}
```

- $A$: carrier amplitude, $\sqrt{\mathrm m^2}$; $d$ = toward or away; $\bar p$ the other
  polarization.
- $\sigma_{d,p}$, $\sigma_{sp}$: table values at the facet's local look $(\theta_l, \phi_h + \delta)$,
  times $(1-q)$, each clamped at 0. $P_p$, $b_p$: calibration factors at the nominal look.
  $\sigma_{wb}$: breaker section at the nominal look (the breaking component over $q$).
- $J$: the sea's Jacobian at the label. $b_d$: modulation state. $z$: speckle (below).
  $\varphi_d$: Bragg phase (below).
- A carrier of a facet that faces away, or of a component switched off, has amplitude 0.

The mean power of a patch is $P_p[(\sigma_{toward} + \sigma_{away})(1 + b) + \sigma_{sp}] + b_p\sigma_{wb}q$
times the area, which reproduces the calibrated mean when the resolved tilts are averaged.
Implemented in `write_patch_carriers` and `write_breaker` (`mechanism/patch_kernels.cu`).

### Doppler and carrier motion

```math
\mathbf v_{sp} = \mathbf u,\qquad
\mathbf v_{toward} = \mathbf u - c_B\hat{\boldsymbol\ell}_h,\qquad
\mathbf v_{away} = \mathbf u + c_B\hat{\boldsymbol\ell}_h,\qquad
c_B = \frac{\omega(k_B)}{k_B},\quad k_B = \max(2k_r\sin\theta_l,\ k_r/4)
```

```math
\varphi_{toward}(t + \Delta t) = \varphi_{toward}(t) + 2k_r c_B\sin\theta\,\Delta t,\qquad
\varphi_{away}(t + \Delta t) = \varphi_{away}(t) - 2k_r c_B\sin\theta\,\Delta t
```

- $\mathbf u$: the sea's orbital velocity at the label, current included, m/s.
- $\hat{\boldsymbol\ell}_h$: horizontal unit look vector, radar to cell.
- $c_B$: Bragg phase speed, m/s, with capillary-gravity dispersion.
- $\varphi$: Bragg phase per patch and direction, rad, reduced to $[-\pi, \pi]$; $\Delta t$:
  time since the previous pulse, s.

Between pulses the Doppler comes from the change of each carrier's position (the resolved
orbital motion) and, for Bragg carriers, from $\varphi$. The carrier velocity is published for
intra-pulse motion in synthesis. Implemented in `advance_bragg_phase` and
`write_patch_carriers`.

### Hydrodynamic modulation

```math
\frac{db}{dt} = -r\,b + S\,D,\qquad
r = \omega\Big[(n + 1)\Big(\frac{B}{\alpha}\Big)^n - \beta_\nu\Big],\qquad
S = \frac{d\ln N}{d\ln k},\quad N = \omega k^{-5}B
```

```math
b(t + \Delta t) = e^{-r\Delta t}b(t) + S\big[w_0D(t) + w_1D(t + \Delta t)\big],\quad
w_1 = \frac{r\Delta t + e^{-r\Delta t} - 1}{r^2\Delta t},\quad
w_0 = \frac{1 - e^{-r\Delta t}}{r} - w_1
```

```math
b(t_0) = \frac{S\,r\,D(t_0)}{r^2 + \bar\Omega^2},\qquad
\bar\Omega^2 = g^2\frac{m_{slope,along} + m_{slope,across}}{m_{w}}\Big|_{[0,\pi/\Delta)}
```

- $b$: relative Bragg power modulation, dimensionless, per patch and Bragg direction.
- $r$: relaxation rate, 1/s; $S$: forcing, dimensionless; $D$: the sea's velocity divergence
  at the label, 1/s, linear between pulses.
- $\bar\Omega$: mean frequency of the resolved band, rad/s; $m_w$: its vertical-velocity
  moment, m²/s².
- $b \equiv 0$ where $r \le 0$ or $r < \bar\Omega/10$ (components that relax over much longer
  than a wave period).

$r$ and $S$ are evaluated at $k_B = 2k_r\sin\theta_l$ without tilt averaging. Implemented in
`advance_modulation` (`patch_kernels.cu`) and the relaxation kernel of `sigma0_tables.cu`.

### Speckle

```math
z_{n+1} = \rho\,z_n + \sqrt{1 - \rho^2}\,\epsilon_{n+1},\qquad
\rho = e^{-\Delta t/\tau_c},\qquad
\tau_c = \frac{\lambda}{2\sqrt2\,\pi\,\sigma_v}
```

```math
\sigma_v^2 = \sin^2\theta\big(\sigma_{along}^2\cos^2\phi_h + \sigma_{across}^2\sin^2\phi_h\big) + \cos^2\theta\,\sigma_{vert}^2
```

- $z$: complex speckle factor, $\mathcal{CN}(0, 1)$ at every pulse, one per patch and component
  (toward, away, specular, breaker).
- $\epsilon$: fresh $\mathcal{CN}(0, 1)$ draw from Philox keyed by (clutter `seed`, patch,
  component, transmission id). The first pulse draws $z$ fresh.
- $\lambda$: radar wavelength, m. $\tau_c$: coherence time, s (the 1/e time of a Gaussian cell
  spectrum). $\sigma_v$: line-of-sight orbital-velocity spread of the unresolved bands, m/s:
  the sea's moments over $[\pi/\Delta, 2\pi)$ plus $B_K$'s over $[2\pi, k_r/4)$.

Implemented in `advance_speckle` (`patch_kernels.cu`) and `launch_short_wave_statistics`.

### Breakers

```math
p = \min\!\left(1,\ q\,\frac{f}{\langle f\rangle}\right),\qquad
f = \max(0, -\nabla\eta\cdot\hat{\mathbf w}),\qquad
\langle f\rangle = \sqrt{\frac{\sigma_w^2}{2\pi}}
```

```math
\mathbf r_{wb}(t) = \mathbf r(t) + u_b(t - t_s)\hat{\mathbf w},\qquad
\mathbf v_{wb} = \mathbf u + u_b\hat{\mathbf w},\qquad
u_b = \frac14\,\frac{\iint\beta_\nu^+ B_K\,c\cos\phi\,d\phi\,d\ln k}{\iint\beta_\nu^+ B_K\,d\phi\,d\ln k}\Big|_{k_{wb}/100}^{k_{wb}}
```

- $p$: probability that a patch holds a breaker in a 1 s GPS slot, decided by one Philox
  uniform keyed by (clutter `seed`, patch, slot number). $\nabla\eta$ at the slot start
  (the ambient sea's slope when the sea provides it); $\hat{\mathbf w}$: wind unit vector.
- $\sigma_w^2$: resolved slope variance along the wind; below $10^{-12}$ the placement is
  uniform ($p = q$).
- $t_s$: slot start, s. $u_b$: breaker drift speed, m/s; $c = \sqrt{g/k}$.
- Breakers take pool entries in ascending patch order; those beyond the pool are dropped and
  counted.

With wake fields, $q$ is the film-dependent $q(E)$ and foam adds coverage:
$p \to 1 - (1 - p)(1 - f_{foam})$. Implemented in `breaker_slots_kernel` and `write_breaker`
(`patch_kernels.cu`).

The default pool size is the smallest $c$ with $P(\mathrm{Bin}(N_p, 0.3) > c) \le 10^{-9}$,
$N_p$ the patch count (`binomial_capacity` in `mechanism/ocean_mechanism.cpp`).

### Sea sampling in time

With `sea_time_step_s` $= \Delta t_s > 0$ the sea is sampled at global knots
$t_k = k\Delta t_s$ (GPS time) and each column interpolated to the pulse time:

```math
f(t) = \sum_{j=-1}^{2} w_j(s)\,f(t_{k+j}),\quad s = \frac{t - t_k}{\Delta t_s},\qquad
w_{-1} = -\frac{s(s-1)(s-2)}6,\ w_0 = \frac{(s+1)(s-1)(s-2)}2,\ w_1 = -\frac{(s+1)s(s-2)}2,\ w_2 = \frac{(s+1)s(s-1)}6
```

```math
\Delta t_{bound} = \left(\frac{4\lambda}{225\,g^2\,k_c\,\sigma_s}\right)^{1/4},\qquad
\Delta t_s = \max\{d \mid d\ \text{divides 1 s in ns},\ d \le \min(\Delta t_{bound}, 50\ \mathrm{ms})\}
```

- $k_c = \pi/\Delta$, rad/m; $\sigma_s^2$: resolved slope variance (along + across).
- The bound keeps the line-of-sight position error of the 4-knot cubic below $\lambda/100$.
- A time on a knot (every breaker slot start) takes the knot exactly. $\Delta t_s = 0$ samples
  the sea at every pulse.

Implemented in `default_sea_time_step_ns`, `sea_time_step_bound_s`
(`mechanism/ocean_mechanism.cpp`) and `interpolate_knots_kernel` (`patch_kernels.cu`). Prepare
logs the step in use and its bound.

## Sources

1. Kudryavtsev, Hauser, Caudal and Chapron, 2003 ("KHCC"), J. Geophys. Res. 108(C3), 8054:
   Bragg coefficients eqs. (3)-(4); quasi-specular eq. (8); energy balance and $B_K$
   eqs. (12)-(26); tilt variances eqs. (36)-(37); modulation eqs. (38)-(39); breaking
   eqs. (55)-(60).
2. Kudryavtsev, Akimov, Johannessen and Chapron, 2005 ("K05"), J. Geophys. Res. 110, C07016:
   the tilt band $k < k_r/4$; the breaking source of short waves, eq. (5).
3. Yurovskaya et al., 2013: the breaking-source constant $c_b$, eq. (A4).
4. Kudryavtsev et al., 2013, and Hansen, Kudryavtsev, Chapron, Brekke and Johannessen, 2016,
   IEEE J. Sel. Topics Appl. Earth Observ. Remote Sens. 9(11), 4929-4940: the dual
   co-polarized (non-polarized) decomposition, Hansen et al. eq. (8); the breaking-source
   form, Hansen et al. eq. (14); the seven clean-sea cases of Hansen et al. Table I used in
   validation.
5. Valenzuela, 1968: the local-frame Bragg geometry and polarization rotation (no equation
   number is cited in the code).
6. Plant, 1986: the Bragg coefficients as used by KHCC eqs. (3)-(4) (no equation number is
   cited in the code).
7. Hersbach, 2008, ECMWF Technical Memorandum 554 (CMOD5.N): Table 1 coefficients; validity
   p. 7 (wind) and p. 9 (incidence).
8. Li and Lehner, 2014, IEEE Trans. Geosci. Remote Sens. 52(5), 2928-2939 (XMOD2), accepted
   manuscript eqs. (A1)-(A13) and Table A; validity p. 11.
9. Mouche et al., 2005, IEEE Trans. Geosci. Remote Sens. 43(4), 753, as given in NWP SAF
   report NWPSAF-KN-VS-009, eqs. (4)-(6) and Table 1; validity p. 8.
10. Yurovsky, Kudryavtsev, Grodsky and Chapron, 2019, Remote Sens. 11, 839: the breaker
    velocity, eq. (5) scaled by 1/4. In eq. (5) the phase speed is averaged with the
    breaking-crest length distribution as weight; the code uses its equilibrium form
    $\beta_\nu^+ B_K$ (the weight of KHCC eqs. (56)-(57)) over $[k_{wb}/100, k_{wb}]$. The
    production kernel `short_wave_statistics_kernel` (`mechanism/patch_kernels.cu`) and the
    host reference `breaker_speed` (`tests/sea_clutter/mechanism_reference.hpp`) compute
    the same formula.

The validation also uses, for comparison only: Mouche et al., 2012, IEEE Trans. Geosci.
Remote Sens. 50(7), 2901-2909 (CDOP, Fig. 1(a, c)); and Madsen, 1989, IEEE Trans. Aerosp.
Electron. Syst. 25(2), 134 (circular Doppler-centroid estimator).

## Parameters

From `curf-run --describe curf.sea_clutter.ocean`. Checks the schema does not express
are in `read_ocean_settings` (`mechanism/ocean_schema.cpp`) and `plan_layout`
(`mechanism/ocean_mechanism.cpp`).

| Name | Type | Unit | Default | Valid range | Effect |
|---|---|---|---|---|---|
| `seed` | integer | none | required | ≥ 0 | Speckle and breaker draws; separate from the sea's seed |
| `region.origin_m` | [real, real] | m | required | finite | Lower corner of the patch region, scene frame |
| `region.extent_m` | [real, real] | m | required | > 0, finite | Region size; $n_x = \lceil E_x/\Delta\rceil$, $n_y = \lceil E_y/\Delta\rceil$ |
| `patch_spacing_m` | real | m | required | ≥ 0.5 | $\Delta$; the sea is sampled below $\pi/\Delta$ |
| `frequency_hz` | real | Hz | required | [4e9, 8e9) C or [8e9, 12e9) X | Radar band and $k_r$; each TX carrier must be within 1 % |
| `components.bragg` | boolean | none | true | | Bragg toward and away carriers |
| `components.specular` | boolean | none | true | | Specular carrier |
| `components.breaking` | boolean | none | true | | Breakers |
| `components.modulation` | boolean | none | true | | Hydrodynamic modulation; off gives $b = 0$ |
| `components.speckle` | boolean | none | true | | Speckle; off gives every factor 1 |
| `breaker_pool_capacity` | integer | none | $10^{-9}$ binomial tail at $q = 0.3$ | 0 to patch count | Breaker carriers per TX row |
| `max_block_rows` | integer | none | 16 | 1 to 1048576 | Most TX rows per block; prepare sizes scratch for it, a larger block fails with `work_limit` |
| `sea_time_step_s` | real | s | derived (≤ 50 ms) | 0, or whole ns dividing 1 s, ≤ 1 s | Knot step of the sea sampling; 0 samples every pulse |
| `diagnostics` | boolean | none | false | | One log record per block |

The patch count times 3, plus the pool, must fit one carrier header ($< 2^{31}$).

## Validated range and results

**Valid range.** C band 4 to 8 GHz and X band 8 to 12 GHz, HH and VV, incidence 0° to 89°
(tables), wind from the sea's preset or override. The calibrated mean equals the empirical
models inside their validity boxes (the calibration table above); outside them it is a
continuation. Patch spacing ≥ 0.5 m.

**Physics engine against the published KHCC curves** (`sea_clutter.sigma0_reference.khcc_published_report`,
host FP64 reference):

| Quantity | Engine | Published |
|---|---|---|
| Total mean-square slope at 5 / 10 / 15 m/s | 0.0279 / 0.0599 / 0.0913 | 0.0285 / 0.0599 / 0.0886 (Fig. 2, ± 0.003) |
| VV $\sigma^0$ at 45°, 5 / 10 / 15 m/s | −21.4 / −16.9 / −14.5 dB | −22.5 / −16.6 / −13.4 dB (Fig. 12) |
| HH $\sigma^0$ at 45°, 5 / 10 / 15 m/s | −28.5 / −22.8 / −19.4 dB | −28.2 / −21.7 / −18.2 dB (Fig. 12) |
| Pure Bragg VV/HH at 20 / 30 / 40 / 50° | 1.83 / 3.94 / 6.70 / 10.12 | 1.87 / 3.96 / 6.61 / 10.18 (Fig. 14) |

**Engine components** (host reference): the specular term equals KHCC eq. (8) on the wind
axes to rounding (`sea_clutter.sigma0_reference.specular_term`); the local-frame Bragg
sections differ from eq. (7) plus the derived higher-order term by at most 0.22 % of the
tilt effect at slope variance $10^{-4}$ and 0.88 % at $4\times10^{-4}$, for the directions
checked along and across the wind (tolerance 1000 s², 10 % at s² = 1e-4); the Bragg component looking at waves
against the wind is reported only (`sea_clutter.sigma0_reference.local_frame`).

**Calibration** (`sea_clutter.sigma0_reference.empirical_mean`, `..._clean_polarization`,
`..._breaking_level`, `..._calibration_fallback_report`):

- Inside each validity box the calibrated mean equals CMOD5.N (C VV), CMOD5.N/PR (C HH) and
  XMOD2 (X VV) to ≤ 4.4e-16 relative, and the calibrated C-band VV/HH equals the Mouche ratio
  to the same precision.
- Mean non-polarized share of seven Hansen et al. (2016) C-band cases: 0.378 of VV against
  0.338 derived from the measured polarization ratio (bound 0.132); 0.578 of HH against 0.581.
- Breaking level $K$ (C band, carried to X): 18.35 at ≤ 4 m/s, 10.89 at 5 m/s, 3.68 at
  8 m/s, 1.92 at 12 m/s, 0.768 at ≥ 16 m/s. Resulting $q$: C 0.014 / 0.021 / 0.036 at 5 /
  8 / 12 m/s; X 0.030 / 0.055 / 0.055 at 5 / 10 / 15 m/s, 0.109 at 20 m/s
  (`sea_clutter.sigma0_reference.breaking_level`); C 0.028 / 0.029 at 10 / 15 m/s
  (reference values of `sea_clutter.sigma0_tables.match_reference`).
- Fallback nodes out of the 1080 reference nodes per case: C 278 at 5 m/s, 224 at 10 m/s, 948 at
  1.5 m/s; X 208 at 5 m/s, 0 at ≥ 15 m/s.

**Clean-sea X band** (`sea_clutter.clean_sea_x.*`):

- X VV equals XMOD2 at every node of its box to ≤ 5.6e-16 relative, and the Bragg HH/VV
  ratio is kept at decomposed nodes to ≤ 1.8e-14 in its logarithm
  (`sea_clutter.clean_sea_x.carried_split`).
- $K_X = K_C(U_C)$ exactly with $U_C$ = $U_{10}$ clamped to 4 to 16 m/s
  (`sea_clutter.clean_sea_x.carried_level`).
- Predicted X HH − VV against two TerraSAR-X clean-sea readings: −2.31 dB against −2.00 dB
  and −0.29 dB against −1.50 dB; two-case mean −1.30 dB against −1.75 dB (tolerance 1.09 dB)
  (`sea_clutter.clean_sea_x.tsx_polarization`). The host reference test
  `sea_clutter.sigma0_reference.clean_polarization` also checks both readings, including the
  2014-08-31 one: −2.31 dB against −2.00 dB (tolerance 1.41 dB).
- Table resolution at X: calibrated VV and predicted HH within 0.0025 relative (bound
  0.0035, 0.015 dB) at the 0.1° and 3° offsets (`sea_clutter.clean_sea_x.x_resolution`).

**GPU tables against the FP64 reference** (`sea_clutter.sigma0_tables.match_reference`,
C 1.5 to 15 m/s and X 5 to 22 m/s, spacings 0.5 to 4 m): worst calibrated $\sigma^0$ error
1.05e-3 relative (C VV, 1.5 m/s; 4.6e-4 at X) and calibrated mean against CMOD5.N, XMOD2 and
VV/PR at most 3.2e-4 (bound 3.5e-3, 0.015 dB); $q$ within 2.6e-5 relative; relaxation rate,
forcing and modulation transfer function errors at most 2.9 % of their bounds.

**Mechanism** (C band 5.405 GHz, 35°, 2 m patches, sea state 3 modal sea unless stated):

| Check | Result | Test |
|---|---|---|
| Mean patch power over 4 seeds, modulation off, against the calibrated mean $T$ | HH 0.994, VV 0.996 upwind; HH 0.993, VV 0.996 crosswind (nested-mean prediction 1.001) | `sea_clutter.mechanism.mean_power` |
| Component shares of $T$, upwind VV | Bragg toward 0.575, away 0.013, specular ≈ 0, breaking 0.408 (predicted 0.575, 0.013, 0.413) | `sea_clutter.mechanism.mean_power` |
| Nested resolved-tilt mean against $T$ (host) | within 0.08 to 0.42 % (C SS3, X SS4; tolerance 4.7 %) | `sea_clutter.mechanism_reference.nested_mean` |
| Calm sea: per-component mean powers against the tables; breaking fraction | relative errors ≤ 0.30 % for Bragg and specular and 1.02 % for breaking (speckle on), ≤ 0.0014 % and 1.79 % (speckle off); $q$ 0.03007 against 0.02954 | `sea_clutter.mechanism.calm_sea_power` |
| Co-polarized coherence (calm sea) | 0.968, phase ≤ 1e-7 rad | `sea_clutter.mechanism.calm_sea_power` |
| Speckle autocorrelation against $e^{-\Delta t/\tau_c}$ ($\tau_c$ 25.5 ms); Bragg line phase (X band 9.65 GHz, calm test sea, crosswind) | within 0.29 of the allowed error; within 0.14 | `sea_clutter.mechanism.speckle_decorrelation` |
| One-wave sea: particle position and velocity, carrier Doppler from the phase history | within tolerance; velocity transfer residual ≤ 2.8e-4 m/s | `sea_clutter.mechanism.single_wave_kinematics` |
| One-wave sea: tilt modulation transfer (VV toward, downwind) | 9.10i against linear theory 9.25i | `sea_clutter.mechanism.single_wave_tilt` |
| One-wave sea: relaxation state against the exact recursion | ≤ 3.7e-4 of the 2 % bound | `sea_clutter.mechanism.single_wave_hydrodynamic` |
| Breakers: none on back faces; set fixed within a 1 s slot; overflow count exact | 0, 0, 968 = 968 | `sea_clutter.mechanism.breaker_slots` |
| Doppler RMS width of the footprint against the host reference model | 28.76 against 28.47 Hz upwind, 28.93 against 28.79 Hz crosswind (tolerance 10 %); L1 0.031 and 0.014 (≤ 0.092) | `sea_clutter.mechanism.doppler_spectrum` |
| Cell coherence time against the host reference model | 52.8 against 53.2 ms upwind, 24.9 against 25.0 ms crosswind | `sea_clutter.mechanism.doppler_spectrum` |
| Time-decimated sampling (50 ms) against exact sampling, X sea states 3 and 5 | line-of-sight error 59 µm (bound $\lambda/100$ = 311 µm); block power within 2.6e-6; carrier phase ≤ 0.017 rad | `sea_clutter.mechanism.sea_time_step` |

**Doppler centroid against CDOP** (report only). The numbers below are not measured on the
mechanism. They come from `sea_clutter.mechanism_reference.doppler_model`, a host FP64 test
that evaluates the reference Doppler model the mechanism implements (resolved band
explicit, unresolved band as AR(1) speckle; C band 5.405 GHz VV, sea state 3, $U_{10}$
7 m/s) and prints it beside CDOP (Mouche et al. 2012, Fig. 1, converted to line-of-sight
velocity):

| Incidence | Look | Reference model (m/s) | CDOP (m/s) |
|---|---|---|---|
| 20° | upwind | 0.384 | 0.745 |
| 20° | downwind | 0.042 | −0.567 |
| 40° | upwind | 0.307 | 0.587 |
| 40° | downwind | −0.147 | −0.334 |

The mechanism's own C VV centroid is checked against this reference model, over 8 seeds of 32 pulse pairs,
by `sea_clutter.mechanism.doppler_centroid_cdop`; that test prints the CDOP comparison
without checking it. No measured mechanism centroid is quoted here.

`sea_clutter.mechanism.doppler_spectrum` also reports, without checking it, the footprint
RMS width of the semi-analytic Doppler model the mechanism was designed from: 18.4 Hz,
against the mechanism's 28.76 Hz upwind and 28.93 Hz crosswind.

## Limits

- **Calibration range.** The calibrated mean equals the empirical models only inside their
  validity boxes (table above). Outside them the value is carried from the box edge or
  blended to the physics engine; at and below 10° incidence the engine alone sets
  $\sigma^0$. X-band HH is a prediction everywhere.
- **Wind outside the boxes.** The calibration ratio and the breaking level are formed at the
  box-edge wind; the physics engine and $q_T$ they multiply follow the actual wind, so the
  calibrated mean there is the engine's wind dependence scaled by the edge ratio. At the
  lowest winds most nodes fall back to the uniform ratio (948 of 1080 reference nodes at C
  band, 1.5 m/s).
- **Fallback contour.** Where a node falls back, both factors switch to $G_p$; the
  calibrated $\sigma^0$ stays continuous but the Bragg/breaking split jumps there.
- **Patch spacing.** At least 0.5 m. Waves between $\pi/\Delta$ and $2\pi$ rad/m enter only
  statistically; a coarse spacing moves resolved tilt and velocity into the Gaussian tilt
  band and the speckle decorrelation.
- **Doppler centroid** lacks wind drift and the tilt-velocity correlation of the unresolved
  band; the reference model it is checked against gives about half of CDOP's upwind
  centroid and the wrong sign downwind at 20° (table above).
- **Modulation** is evaluated without tilt averaging, at the facet's Bragg wavenumber, and
  is not mean-preserving.
- **Speckle** is AR(1) with the 1/e time of a Gaussian cell spectrum; the decorrelation
  shape is exponential, not Gaussian.
- **Breakers** live exactly one 1 s GPS slot and all appear or disappear at slot edges.
  The default pool assumes $q \le 0.3$; at higher $q$ breakers are dropped from the
  highest-numbered patches and counted in the diagnostics.
- **Block order.** Per-patch state advances in pulse order; blocks must run in order on one
  stream. Look-back rows are refused. A block may have at most `max_block_rows` rows.
- **Carrier frequency.** Every TX carrier must be within 1 % of `frequency_hz`; the tables
  are built for that one frequency.
- **Wind source.** The bound sea must provide a positive, finite wind field and all of
  elevation, slope, orbital velocity, displacement, Jacobian and velocity divergence.
  `curf.ocean_surface.components` has no wind field and cannot be bound.
- **Memory and cost** scale with the patch count: three carriers per patch plus the pool,
  per TX row. The sea is sampled once per knot (or per pulse with `sea_time_step_s: 0`).

## Tests

All in `tests/sea_clutter` unless noted. Run one with
`ctest --test-dir <build-dir> -R '^name$'`.

- Projection of diagonal carriers: `sea_clutter.projection.closed_form`,
  `sea_clutter.projection.bsa_sign`.
- Host FP64 reference of the $\sigma^0$ model: `sea_clutter.sigma0_reference.*`
  (identities, local_frame, specular_term, sea_moments, breaker_zone, breaking_fraction,
  modulation_coefficients, breaking_source, low_wind_bragg, breaking_level,
  clean_polarization, xmod2_transcription, empirical_mean, calibration_resolution,
  khcc_published_report, calibration_report, calibration_fallback_report).
- GPU tables: `sea_clutter.sigma0_tables.*` (match_reference, azimuth_wrap, error_paths,
  download_layout).
- Host references of the mechanism: `sea_clutter.mechanism_reference.nested_mean`,
  `sea_clutter.mechanism_reference.linear_theory`,
  `sea_clutter.mechanism_reference.doppler_model`.
- Mechanism on the GPU: `sea_clutter.mechanism.*` (layout, single_wave_kinematics,
  single_wave_tilt, single_wave_hydrodynamic, calm_sea_power, speckle_decorrelation,
  breaker_slots, mean_power, doppler_centroid_cdop, doppler_spectrum, determinism,
  graph_capture, error_paths, sea_time_step).
- Clean-sea X band: `sea_clutter.clean_sea_x.*` (carried_level, carried_split,
  tsx_polarization, x_resolution, dark_wake_report, factor_condition, x_nodes).
- Wake fields (film, bubbles, foam, ambient slope), documented on [wake](wake.md):
  `sea_clutter.wake_film.*`, `sea_clutter.wake_film.mechanism.*`, `sea_clutter.ambient_slope.mechanism.*`.
- Pipelines: `physics.pipeline.sea_clutter` and
  `physics.pipeline.sea_clutter_carriers_plugin` (in `tests/physics_pipeline`); with wakes
  `wake.one_sea.sea_clutter` and `wake.kelvin_consumers.sea_clutter` (registered in
  `tests/ship_sea/wake_seakeeping.cmake` and `tests/ship_sea/wake_kelvin_consumers.cmake`).
