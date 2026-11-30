<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Ocean surface

The ocean-surface plug-in (`libcurf_ocean_surface_plugin.so`) provides two sea models
and one probe stage. Registration, slots and configuration are on
[the plug-in page](../../../reference/simulation/plugins/ocean_surface.md). The radar return of the sea is on
[sea clutter](sea-clutter.md); wakes and ship motion on [wake](wake.md) and
[ship motion and ship-sea](ship-motion-and-ship-sea.md).

| Type | Kind | What it is |
|---|---|---|
| `curf.ocean_surface.sea` | model, `IEnvironmentModel` (also `IWaveComponents`, `ISeaCurrent`) | Random deep-water sea from a sea-state preset: JONSWAP spectrum, cos-2s spreading, choppy geometry, second-order bound waves, uniform current |
| `curf.ocean_surface.components` | model, `IEnvironmentModel` (also `IWaveComponents`, `ISeaCurrent`) | Explicit list of linear deep-water waves, summed exactly |
| `curf.ocean_surface.probe` | stage | Evaluates one field of a bound sea on a fixed grid per block and logs its finite count and RMS |

## What is modeled

**Spectrum (`curf.ocean_surface.sea`).**

- A JONSWAP frequency spectrum with peak widths 0.07 below and 0.09 above the peak,
  normalized by quadrature so its integral is exactly $H_s^2/16$. A peak enhancement
  $\gamma = 1$ gives Pierson-Moskowitz.
- Cos-2s directional spreading with a frequency-dependent exponent: narrowest at the peak,
  $s \propto (\omega/\omega_p)^5$ below it and $(\omega/\omega_p)^{-2.5}$ above.
- Deep-water dispersion $\omega^2 = g k$ for every wave.
- A sea-state preset 0 to 9 selects $U_{10}$, $H_s$ and $T_p$; $\gamma = 3.3$ and
  $s_{max} = 10$ for every preset. Each of the five values can be overridden.

**Realization.**

- The sea is a sum of linear waves on a cascade of 1 to 4 periodic square FFT tiles. Each
  tile owns a disjoint annulus of wavenumber magnitude; together the annuli cover the band
  $[k_{min}, k_{max}]$ with $k_{max} = \pi / \Delta$ for the configured finest raster spacing
  $\Delta$ and $k_{min}$ set so the spectrum below it holds $2\times10^{-9}$ of the variance.
- Each wavenumber bin gets a complex Gaussian amplitude (Tessendorf's initial spectrum)
  drawn from a counter-based Philox generator keyed by the seed, the tile index and the bin.
  A bin's draw does not depend on the tile size, the other bins or the sea parameters.
- The coarsest tile is at least as large as the region and at least four of the longest
  waves; finer tiles repeat inside it with size ratios held away from integers.

**Time evolution and current.**

- Each bin evolves at the Doppler-shifted frequency $\Omega(\mathbf k) = \sqrt{g|\mathbf k|}
  + \mathbf k\cdot\mathbf U$ for the uniform current $\mathbf U$. Phases are formed in FP64
  and reduced exactly to $[-\pi, \pi]$, so a time far from the sea's epoch keeps full phase
  accuracy.
- The orbital velocities are the linear (Airy) velocities from the intrinsic frequency
  $\sqrt{g|\mathbf k|}$; the horizontal velocity includes the current once.

**Wave shape.**

- Choppy (Lagrangian) geometry: a surface label $\mathbf a$ moves horizontally by
  $c\,\mathbf D(\mathbf a)$, with choppiness $c \in [0, 1]$. Crests sharpen and troughs
  flatten. A query at a fixed horizontal point inverts the displacement with six Newton
  steps.
- Second-order bound waves over every pair of free waves of every tile, from a rank-limited
  expansion of the deep-water second-order kernels. Crests rise higher than troughs fall,
  and a constant offset keeps the Eulerian mean level at `mean_level_m`.
- Fold-over is detected (Jacobian $J \le 0$) and reported; it is not removed.

**Fields.** `sample()` and `grid()` return elevation, slope, orbital velocity, wind,
displacement, Jacobian and velocity divergence at any absolute time:

| Field | Value at query point $\mathbf x$ | Includes second order |
|---|---|---|
| elevation | $z$ of the displaced surface, `mean_level_m` included | yes |
| slope | $\partial z/\partial x$, $\partial z/\partial y$ of the displaced surface | yes |
| orbital velocity | $(u, v, w)$ at the label $\mathbf a^*$ that lands on $\mathbf x$, current included in $u, v$ | no |
| wind | $U_{10}$ along the wave direction, uniform | not a wave field |
| displacement | $c\,\mathbf D(\mathbf a^*)$ | no |
| Jacobian | $\det(I + c\,\partial\mathbf D/\partial\mathbf a)$ at $\mathbf a^*$ | no |
| velocity divergence | $\partial u/\partial a_x + \partial v/\partial a_y$ at $\mathbf a^*$ (1/s) | no |

- Point queries take a band limit $k_{max}$: only modes with $|\mathbf k| < k_{max}$
  contribute, including the second-order terms and the mean offset. The sea-clutter
  mechanism uses this to sample the sea below $\pi$ / patch spacing.
- `spectral_moments()` integrates the expected spectrum (not the realization) over a
  wavenumber band: slope variance along and across the wave direction, horizontal orbital
  velocity variance along and across it, vertical orbital velocity variance and elevation
  variance. It uses deep water and no current.
- `wave_components()` lists every nonzero first-order bin in a band as a free wave
  (complex amplitude and frequency). Ship motion reads it.

**Explicit components (`curf.ocean_surface.components`).** A list of waves, each with amplitude,
direction, angular frequency and phase, summed exactly in FP64 at every point. The surface
is linear: displacement 0, Jacobian 1, no second order, no current, no wind field. An empty
list is a flat sea at `mean_level_m`.

```mermaid
flowchart LR
  P[sea_state preset + overrides] --> S[JONSWAP S and cos-2s D]
  S --> C[cascade plan: 1-4 tiles, disjoint k annuli]
  C --> H[h0 per tile: Philox normals x sqrt Phi dk^2]
  H --> T[tile fields at time t: cuFFT FP32, phases FP64]
  H --> L[low-rank second-order terms per tile]
  T --> Q[spline read + Newton inversion at query points]
  L --> Q
  Q --> F[elevation, slope, velocity, displacement, J, divergence]
```

## What is not modeled

- Finite depth. Dispersion is deep water everywhere; there is no bathymetry or shoaling.
- More than one wave system. There is one JONSWAP partition per sea; no separate swell, no
  fetch- or duration-limited growth.
- Coupling of the wind to the surface. `wind_speed_mps` sets only the wind field that
  radar models read; the geometry depends on $H_s$, $T_p$, $\gamma$ and $s_{max}$ alone.
  Setting the override logs a warning that says so.
- A short-wave spectral tail. The sea holds only waves up to $\pi/\Delta$; it has no
  capillary range. Radar models that need shorter waves supply their own spectrum (see
  [sea clutter](sea-clutter.md)).
- Second-order orbital velocity, displacement, Jacobian and divergence. Only the elevation
  and its slopes and normals carry the second-order correction.
- Non-uniform currents, wave-current refraction and current gradients.
- Breaking, foam and whitecaps in the geometry. Breaking enters only through the radar model.
- Choppiness above 1. The schema range is $[0, 1]$ and a larger value is refused.
- Wakes, harbors, shorelines and ships. Wake fields come from the wake plug-in
  ([wake](wake.md)).

## Equations

### Frequency spectrum

```math
S(\omega) = A_\gamma \frac{H_s^2}{16} \frac{1}{\omega_p}\, p(x)\, \gamma^{r(x)},\qquad
p(x) = 5x^{-5} e^{-1.25 x^{-4}},\qquad
r(x) = \exp\!\left(-\frac{(x-1)^2}{2\sigma^2}\right),\qquad x = \frac{\omega}{\omega_p}
```

- $S$: frequency spectrum, m²·s.
- $\omega$: angular frequency, rad/s; $\omega_p = 2\pi/T_p$, rad/s; $T_p$ peak period, s.
- $H_s$: significant wave height, m.
- $\gamma$: peak enhancement, dimensionless, in $[1, 10]$.
- $\sigma$: peak width, dimensionless: 0.07 for $x \le 1$, 0.09 for $x > 1$.
- $A_\gamma$: normalization, dimensionless, $1 / \int_0^\infty p(x)\gamma^{r(x)}dx$; exactly 1
  for $\gamma = 1$.

Implemented in `src/simulation/ocean_surface/spectrum/spectrum.cpp`, `frequency_spectrum` and
`jonswap_normalization`. The integral of $p$ is taken in closed form and the peak excess
$p(\gamma^r - 1)$ by adaptive Gauss-Kronrod (G7-K15, absolute tolerance $10^{-13}$) within 12
peak widths of the peak, so $\int S\,d\omega = H_s^2/16$ holds to rounding.

### Directional spreading

```math
D(\theta;\omega) = G(s)\left|\cos\frac{\theta - \theta_0}{2}\right|^{2s},\qquad
G(s) = \frac{2^{2s-1}\,\Gamma(s+1)^2}{\pi\,\Gamma(2s+1)},\qquad
s(\omega) = \begin{cases} s_{max}\,x^{5} & x \le 1\\ s_{max}\,x^{-2.5} & x > 1\end{cases}
```

- $D$: directional distribution, 1/rad; it integrates to 1 over any $2\pi$ interval.
- $\theta$: wave travel direction, rad, counterclockwise from +x; $\theta_0$ = `direction_deg`
  in radians, wrapped to $(-\pi, \pi]$.
- $s$: spreading exponent, dimensionless; $s_{max}$ in $[1, 100]$.
- $\Gamma$: gamma function.

Implemented in `spectrum.cpp`, `spreading` and `spreading_exponent`. $G(s)$ is formed in
logarithms, so large $s$ stays finite.

### Wavenumber density

```math
\Phi(k_x, k_y) = \frac{S(\omega)\,D(\theta;\omega)}{k}\,\frac{d\omega}{dk},\qquad
\omega = \sqrt{g k},\qquad \frac{d\omega}{dk} = \frac{g}{2\omega}
```

- $\Phi$: wavenumber spectral density, m⁴; $\int\Phi\,d^2k = H_s^2/16$.
- $k = |\mathbf k|$, rad/m; $\theta = \operatorname{atan2}(k_y, k_x)$, rad.
- $g$: standard gravity, 9.80665 m/s².

Implemented in `spectrum.cpp`, `wavenumber_density`.

### Band limits

```math
k_{max} = \frac{\pi}{\Delta},\qquad
\int_0^{\sqrt{g k_{min}}} S(\omega)\,d\omega = 2\times10^{-9}\,\frac{H_s^2}{16}
```

- $\Delta$: `region.spacing_m`, the finest raster spacing, m.
- $k_{min}$, $k_{max}$: band edges, rad/m. $k_{min}$ is found by bisection on
  $\omega/\omega_p$.

Implemented in `spectrum.cpp`, `band_limits`. A spacing with $k_{max} \le k_{min}$ is
refused.

### Cascade

Each tile $i$ has period $L_i$ (m), $N_i \times N_i$ points and owns
$k_{lo,i} \le |\mathbf k| < k_{hi,i}$. Every plan, automatic or explicit, must satisfy:

```math
k_{lo,0} = k_{min},\quad k_{hi,last} = k_{max},\quad k_{hi,i} = k_{lo,i+1},\quad
L_0 \ge \max(E_x, E_y),\quad L_0 \ge 4\cdot\frac{2\pi}{k_{min}},\quad
k_{lo,i} \ge 8\,\frac{2\pi}{L_i}\ (i>0),\quad k_{hi,i} \le 0.6\,\frac{\pi N_i}{L_i}
```

- $E_x$, $E_y$: `region.extent_m`, m.
- $2\pi/L_i$: the tile's wavenumber step, rad/m; $\pi N_i/L_i$ its Nyquist wavenumber, rad/m.
- Tile sizes decrease; consecutive size ratios must not be within $10^{-3}$ of an integer;
  1 to 4 tiles; $N$ even in 16 to 4096; every band holds at least one bin of its tile's grid.

Each interior band edge is $\min(0.6\,\pi N_i/L_i,\,k_{max})$ of the coarser tile. The
automatic plan uses power-of-two $N$ (up to 4096 for the finest tile, up to 2048 for the
others, 4096 for the coarsest only when 2048 cannot reach $k_{min}$) and prefers, in order,
the largest finest tile, the fewest tiles, the largest coarsest $N$ and the fewest points.
Implemented in `src/simulation/ocean_surface/cascade/cascade_plan.cpp`, `plan_cascade`.

### Initial spectrum

```math
h_0(\mathbf k) = \tfrac12\,(\xi_1 + i\,\xi_2)\,\sqrt{\Phi(\mathbf k)\,\Delta k^2},\qquad
\mathbf k = \frac{2\pi}{L}(i, j),\qquad \Delta k = \frac{2\pi}{L}
```

- $h_0$: complex bin amplitude, m.
- $\xi_1, \xi_2$: independent standard normals from Box-Muller on two 52-bit open uniforms
  of one Philox-4x32-10 block keyed by (`seed`, namespace ID `0xe463c68d9c12d323`,
  tile index) and the bin index $(i, j)$.
- $i, j \in [-N/2+1, N/2-1]$; $h_0 = 0$ at $\mathbf k = 0$, on the Nyquist row and column
  and outside the tile's annulus.

Implemented in `src/simulation/ocean_surface/cascade/initial_spectrum.cpp`, `initial_spectrum`.

### Time evolution and linear fields

```math
h(\mathbf k, t) = h_0(\mathbf k)\,e^{-i\Omega(\mathbf k)t} + \overline{h_0(-\mathbf k)}\,e^{+i\Omega(-\mathbf k)t},\qquad
\Omega(\mathbf k) = \sqrt{g|\mathbf k|} + \mathbf k\cdot\mathbf U,\qquad
\eta_1(\mathbf a, t) = \sum_{\mathbf k} h(\mathbf k, t)\,e^{i\mathbf k\cdot\mathbf a}
```

- $t$: seconds since `epoch_gps_ns`, s. $\mathbf U$: `current_mps`, m/s.
- $\eta_1$: first-order elevation at label $\mathbf a$, m, before `mean_level_m`.

The other fields apply a spectral multiplier to $h$, or to
$h_+ - h_-$ with $h_+ = h_0(\mathbf k)e^{-i\Omega(\mathbf k)t}$, $h_- = \overline{h_0(-\mathbf k)}e^{i\Omega(-\mathbf k)t}$
and $\omega = \sqrt{g|\mathbf k|}$:

| Field | Multiplier |
|---|---|
| $\partial\eta/\partial x$, $\partial\eta/\partial y$ | $i k_x$, $i k_y$ on $h$ |
| $D_x$, $D_y$ (m) | $+i k_x/k$, $+i k_y/k$ on $h$ |
| $\partial D_x/\partial x$, $\partial D_y/\partial y$, $\partial D_x/\partial y$ | $-k_x^2/k$, $-k_y^2/k$, $-k_x k_y/k$ on $h$ |
| $u$, $v$ (m/s) | $\omega k_x/k$, $\omega k_y/k$ on $h_+ - h_-$, plus $U_x$, $U_y$ |
| $w$ (m/s) | $-i\omega$ on $h_+ - h_-$ |
| velocity divergence (1/s) | $i\omega|\mathbf k|$ on $h_+ - h_-$ |

For a single wave $\eta = A\cos kx$ the displacement is $D_x = -A\sin kx$, so labels crowd
toward the crests. Implemented in `src/simulation/ocean_surface/evolution/tile_fields.hpp`
(`TileField`) and `evolution/tile_evaluator.cu` (`TileEvaluator::evaluate`, FP32 cuFFT).
Phases come from `bin_phases` in `evolution/bin_wavenumber.hpp`. The tests' FP64 reference is
`evaluate_tile_host` in `tests/ocean_surface/tile_fields_reference.cpp`.

### Choppy surface

```math
\mathbf r(\mathbf a) = \big(\mathbf a + c\,\mathbf D(\mathbf a),\; z(\mathbf a)\big),\qquad
z = z_0 + \eta_1(\mathbf a) + \eta_c(\mathbf a) + o
```

```math
\mathbf a_{n+1} = \mathbf a_n - \big(I + c\,\partial\mathbf D/\partial\mathbf a\big)^{-1}\big(\mathbf a_n + c\,\mathbf D(\mathbf a_n) - \mathbf x\big),\qquad \mathbf a_0 = \mathbf x,\quad n = 0..5
```

```math
J = \det\big(I + c\,\partial\mathbf D/\partial\mathbf a\big),\qquad
\mathbf n \propto \frac{\partial\mathbf r}{\partial a_1}\times\frac{\partial\mathbf r}{\partial a_2},\qquad
\nabla_{\mathbf x} z = \nabla_{\mathbf a} z\,\big(I + c\,\partial\mathbf D/\partial\mathbf a\big)^{-1}
```

- $\mathbf a$: surface label, m; $\mathbf x$: query point, m; $\mathbf a^* = \mathbf a_6$.
- $c$: `choppiness`, dimensionless, in $[0, 1]$.
- $z_0$: `mean_level_m`, m. $\eta_c$: second-order correction, m; $o$: its mean offset, m.
- $J$: Jacobian, dimensionless; $J \le 0$ where the surface folds. The normal is flipped
  upward where $J < 0$; the slope is infinite where $J = 0$.

A Newton step where $|J| < 10^{-12}$ is skipped. With $c = 0$ the slope is
$\nabla\eta$ exactly and $J = 1$. Implemented in
`src/simulation/ocean_surface/choppy/surface_geometry.hpp`, `surface_orientation`, and
`src/simulation/ocean_surface/sampling/sea_surface.cu` (`SeaSurface::evaluate_grid`,
`SeaSurface::evaluate_points`, `SeaSurface::kInversionIterations` = 6).

### Spline sampling

Every tile field is stored as periodic uniform cubic B-spline coefficients and read with
$4\times4$ taps. The coefficients come from prefiltering $h_0$:

```math
h_0^{spline}(\mathbf k) = \frac{h_0(\mathbf k)}{\beta(k_x\delta)\,\beta(k_y\delta)},\qquad
\beta(u) = \tfrac23 + \tfrac13\cos u,\qquad
H(u) = \frac{\operatorname{sinc}^4(u/2\pi)}{\beta(u)}
```

- $\delta = L/N$: tile grid spacing, m. $H$: frequency response of the spline read along one
  axis, dimensionless; the spline passes through the field at every grid node.

Implemented in `src/simulation/ocean_surface/sampling/periodic_spline.hpp`
(`periodic_axis_taps`). At a tile's band edge, $u = 0.6\pi$, the formula gives $H \approx 0.96$.

### Second-order bound waves

The exact deep-water second-order elevation of a pair of free waves $(m, n)$ uses the
kernels of Sharma and Dean in the deep-water form of Forristall, with
$s = \sqrt{|\mathbf k_m|}$, $r = \sqrt{|\mathbf k_n|}$:

```math
B^\pm = \tfrac14 K^\pm,\qquad
K^\pm = \frac{D^\pm - (\mathbf k_m\cdot\mathbf k_n \mp |\mathbf k_m||\mathbf k_n|)}{\sqrt{|\mathbf k_m||\mathbf k_n|}} + |\mathbf k_m| + |\mathbf k_n|,\qquad
D^\pm = \frac{2(s\pm r)^2(\mathbf k_m\cdot\mathbf k_n \mp |\mathbf k_m||\mathbf k_n|)}{(s\pm r)^2 - |\mathbf k_m \pm \mathbf k_n|}
```

- $B^\pm$: sum and difference kernels, rad/m. One wave of amplitude $a$ gives
  $\eta_2 = \tfrac12 k a^2\cos 2\psi$; $B^-(\mathbf k, \mathbf k) = 0$ (no deep-water set-down).

Implemented in `src/simulation/ocean_surface/second_order/bound_kernels.hpp`, `sum_kernel_of` and
`difference_kernel_of`, rearranged so the near-(anti)parallel cancellation is formed from
the cross product.

The choppy geometry already gives each ordered pair the kernel $c\,C^\pm$. The correction adds
the difference, expanded to rank $R$:

```math
\Delta^\pm = B^\pm - \big[c + (1-c)\,w\big]C^\pm,\qquad
C^+ = \frac{\mathbf k_m\cdot\mathbf k_n}{4}\left(\frac{1}{|\mathbf k_m|} + \frac{1}{|\mathbf k_n|}\right),\quad C^- = -C^+
```

```math
w = \begin{cases}0 & \rho \le 2\\ \sigma^2(3 - 2\sigma),\ \sigma = \log_2(\rho/2) & 2 < \rho < 4\\ 1 & \rho \ge 4\end{cases},\qquad
\rho = \frac{\max(|\mathbf k_m|, |\mathbf k_n|)}{\min(|\mathbf k_m|, |\mathbf k_n|)}
```

```math
\Delta(\mathbf k, \mathbf k') \approx \sum_{r=1}^{R}\lambda_r\,\psi_r(\mathbf k)\,\psi_r(\mathbf k'),\qquad
\eta_c = \operatorname{Re}\sum_{r}\lambda_r^+ Z_r^2 + \sum_r \lambda_r^-|Y_r|^2,\qquad
Z_r = \sum_{\mathbf k} \psi_r^+(\mathbf k)\,A_{\mathbf k}\,e^{i\mathbf k\cdot\mathbf a},\quad A_{\mathbf k} = 2h_+(\mathbf k, t)
```

- $w$: scale-separation weight, dimensionless. Comparable pairs get the exact second order
  at any $c$; widely separated pairs keep $B - C$ only at $c = 1$.
- $\lambda_r$, $\psi_r$: the top-$R$ eigenpairs by $|\lambda|$ of $W\Delta W$,
  $W = \operatorname{diag}(\sqrt{v})$, on a polar quadrature of the expected spectrum (128
  log-spaced $k$ × 64 angles over the cascade band, nodes below $10^{-12}$ of the largest
  weight dropped), extended to any $\mathbf k$ by Nyström and tabulated (512 × 256, FP32).
- $Y_r$: as $Z_r$ with $\psi_r^-$.
- $R$: `second_order.rank`, 1 to 64.
- $o$: the mean offset, m: the exact $m = n$ terms on the spline-read surface less the
  expansion's, so the Eulerian mean is `mean_level_m`.

Each $Z_r$ or $Y_r$ is one C2C transform per tile per time, in batches of 4 terms
(`kLowRankTermBatch`), so a time costs $\lceil 2R/4\rceil\cdot4$ extra transforms per tile.
The eigen-solver runs at prepare in FP64 (subspace iteration with CholeskyQR2 or
Gram-Schmidt and Jacobi Rayleigh-Ritz); prepare fails with `internal` if the residual ratio
exceeds $10^{-10}$ or the eigenvectors' orthogonality error exceeds $10^{-10}$. Implemented in
`src/simulation/ocean_surface/second_order/low_rank.cu`, `LowRankCorrection::create`,
`LowRankCorrection::evaluate` and `scale_separation_weight` in `low_rank.hpp`. With second
order on, prepare logs the rank, node count and eigenvalue range.

### Spectral moments

```math
m_j = \int_{k_{lo}\le|\mathbf k|<k_{hi}} f_j(\mathbf k)\,\Phi(\mathbf k)\,d^2k,\qquad
f = \big(k^2\cos^2\theta',\ k^2\sin^2\theta',\ \omega^2\cos^2\theta',\ \omega^2\sin^2\theta',\ \omega^2,\ 1\big)
```

- $\theta' = \theta - \theta_0$: angle from the wave direction, rad.
- Units: slopes dimensionless, velocities m²/s², elevation m².

Implemented in `src/simulation/ocean_surface/spectrum/spectral_moments.cu`,
`launch_spectral_moments`. `curf.ocean_surface.components` returns the discrete sums
$\sum a^2/2\cdot f_j$ over its waves, with the angle from its largest wave's direction.

### Explicit components

```math
\eta = z_0 + \sum_j a_j\cos\chi_j,\qquad \chi_j = k_j(\hat{\mathbf u}_j\cdot\mathbf x) - \omega_j t + \phi_j,\qquad k_j = \omega_j^2/g
```

with slope $-\sum a_j k_j\hat{\mathbf u}_j\sin\chi_j$, orbital velocity
$(\sum a_j\omega_j\hat{\mathbf u}_j\cos\chi_j,\ \sum a_j\omega_j\sin\chi_j)$ and divergence
$-\sum a_j\omega_j k_j\sin\chi_j$. Implemented in
`src/simulation/ocean_surface/components/wave_sum.cu`.

## Sources

The code names these sources by author (and, where given, year) only, without equation
numbers; the list gives what each one supplies.

1. Hasselmann et al., 1973 (JONSWAP): the JONSWAP spectral form with peak widths 0.07 and
   0.09 (`frequency_spectrum`).
2. Pierson and Moskowitz, 1964: the $\gamma = 1$ shape $p(x)$ (`pierson_moskowitz_shape`).
3. Mitsuyasu et al., 1975, and Goda: the frequency-dependent cos-2s exponent $s(\omega)$
   (`spreading_exponent`).
4. Tessendorf, 2001: the random initial spectrum $h_0$, its time evolution and the choppy
   displacement (`initial_spectrum`, `TileField`).
5. Longuet-Higgins, 1963: the collinear limits $B^+ = (k_m + k_n)/4$,
   $B^- = -|k_m - k_n|/4$ (`bound_kernels.hpp`).
6. Sharma and Dean, 1981, deep-water limit, as written by Forristall, 2000: the kernels
   $B^\pm$ (`sum_kernel_of`, `difference_kernel_of`).

## Parameters

From `curf-run --describe curf.ocean_surface.sea`. Defaults and ranges the schema
does not hold are enforced in `src/simulation/ocean_surface/spectrum/sea_inputs.cpp`
(`resolve_sea_parameters`) and `cascade/cascade_plan.cpp`; a value out of range is refused
with a message naming the key.

| Name | Type | Unit | Default | Valid range | Effect |
|---|---|---|---|---|---|
| `epoch_gps_ns` | integer | ns | 0 | any | GPS time of $t = 0$ |
| `seed` | integer | none | 0 | ≥ 0 | Realization; same seed, same sea |
| `sea_state` | integer | none | 3 | 0..9 | Selects $U_{10}$, $H_s$, $T_p$ (table below); $\gamma = 3.3$, $s_{max} = 10$ |
| `direction_deg` | real | deg | 0 | finite | Wave travel direction, counterclockwise from +x; also the wind direction |
| `current_mps` | [real, real] | m/s | [0, 0] | magnitude ≤ 5 | Uniform current: Doppler shift and advection |
| `choppiness` | real | none | 1 | [0, 1] | Horizontal displacement factor $c$; 0 is linear |
| `mean_level_m` | real | m | 0 | finite | Mean water level $z_0$ |
| `overrides.hs_m` | real | m | preset | (0, 30] | $H_s$ |
| `overrides.tp_s` | real | s | preset | [1, 30] | $T_p$ |
| `overrides.gamma` | real | none | 3.3 | [1, 10] | JONSWAP $\gamma$ |
| `overrides.spreading_s_max` | real | none | 10 | [1, 100] | $s_{max}$ |
| `overrides.wind_speed_mps` | real | m/s | preset | [0, 60] | $U_{10}$ of the wind field only |
| `region.center_m` | [real, real] | m | [0, 0] | finite | Scene center |
| `region.extent_m` | [real, real] | m | [2000, 2000] | each (0, 100000] | Coarsest tile covers it |
| `region.spacing_m` | real | m | 0.25 | (0, 100] | $\Delta$; $k_{max} = \pi/\Delta$ |
| `cascade` | list of {`size_m`, `n`} | m, none | automatic | 0 to 4 entries; omitted or empty selects the automatic plan; an explicit plan has 1 to 4 tiles; `n` even, 16..4096; rules above | Explicit tiles, coarsest first |
| `second_order.enabled` | boolean | none | true | | Adds the second-order correction |
| `second_order.rank` | integer | none | 8 | 1..64 | Terms $R$ per kernel |
| `max_device_bytes` | integer | bytes | 4294967296 | ≥ 67108864 | Device-memory cap; above it prepare or a call fails with `work_limit` |

Sea-state presets (`kSeaStatePresets` in `sea_inputs.cpp`):

| `sea_state` | $U_{10}$ (m/s) | $H_s$ (m) | $T_p$ (s) |
|---|---|---|---|
| 0 | 0.5 | 0.02 | 2.0 |
| 1 | 2.0 | 0.10 | 2.5 |
| 2 | 4.0 | 0.35 | 3.5 |
| 3 | 6.5 | 0.85 | 5.0 |
| 4 | 9.0 | 1.75 | 6.5 |
| 5 | 12.0 | 3.0 | 8.0 |
| 6 | 15.5 | 5.0 | 10.0 |
| 7 | 19.0 | 7.5 | 12.0 |
| 8 | 23.0 | 11.5 | 14.0 |
| 9 | 28.0 | 16.0 | 16.0 |

The presets are representative values, not a fit to a measured climatology.

`curf.ocean_surface.components` (from `--describe`): `epoch_gps_ns` (integer, ns, required),
`mean_level_m` (real, m, default 0) and `components`, a list of {`amplitude_m` (m, ≥ 0),
`direction_deg` (deg, travel direction counterclockwise from +x), `angular_frequency_rad_s`
(rad/s, > 0), `phase_rad` (rad)}; empty or absent is a flat sea.

## Validated range and results

The numbers below are values the named ctest tests measure or bounds they assert.

**Valid input range.** Everything the schema and `resolve_sea_parameters` accept: sea
states 0 to 9, $H_s$ up to 30 m, $T_p$ 1 to 30 s, $\gamma$ 1 to 10, $s_{max}$ 1 to 100,
current up to 5 m/s, choppiness 0 to 1, regions up to 100 km at spacings up to 100 m, 1 to 4
tiles. The automatic plan was checked for sea states 0, 1, 3, 5, 7 and 9 on 2 km at 0.25 m,
2 km at 0.5 m, 10 km at 0.5 m and 20 km at 1 m (`ocean_surface.cascade.auto_sea_state_*`);
every case there used two tiles, and sea state 0 at 20 km needed the 4096-point coarsest tile.

**Spectrum.**

| Check | Result | Test |
|---|---|---|
| $A_\gamma$ against independent quadrature, $\gamma$ = 1 to 10 | error ≤ 2.5e-16 (tolerance 1e-9); $A_{3.3}$ = 0.65576 | `ocean_surface.spectrum.normalization` |
| $\int S\,d\omega = H_s^2/16$, $H_s$ 0.1 to 16 m, $\gamma$ 1, 3.3, 7 | absolute error ≤ 2.2e-16 m² (relative ≤ 2.8e-13) | `ocean_surface.spectrum.integral_equals_m0` |
| $\int D\,d\theta = 1$ and $E[\cos(\theta-\theta_0)] = s/(s+1)$, $s_{max}$ 10 and 100 | error ≤ 9.3e-14 | `ocean_surface.spectrum.spreading_normalized` |
| $\int\Phi\,d^2k = H_s^2/16$ | absolute error ≤ 5.4e-15 m² (relative ≤ 8.6e-12) | `ocean_surface.spectrum.wavenumber_density_integral` |
| Fraction of $m_0$ below $k_{min}$ | 2.0e-9 | `ocean_surface.spectrum.band_limits` |

**Realization and evolution.**

| Check | Result | Test |
|---|---|---|
| $\langle\lvert h_0\rvert^2\rangle / (\Phi\,\Delta k^2)$ over 130260 bins | 0.500 (expected 0.5); $\chi^2$ p = 0.90 | `ocean_surface.realization.power_normalization` |
| Measured $\Omega$ against $\sqrt{g k} + \mathbf k\cdot\mathbf U$ at t = 100 s, $10^6$ s and $10^9$ s, with and without current | relative error ≤ 2.1e-6 (tolerance 1e-4) | `ocean_surface.evolution.phase_speed`, `ocean_surface.evolution.phase_speed_current` |
| 64-seed ensemble: elevation variance, slope variance against the captured spectrum | 0.18787 against 0.18798 m² (0.06 %); 0.0049739 against 0.0049735 (0.008 %) | `ocean_surface.evolution.ensemble_variance` |
| Ensemble spectrum in 12 radial shells | observed/expected 0.989 to 1.006, $\lvert z\rvert$ ≤ 2.2 | `ocean_surface.evolution.ensemble_spectrum` |
| Single wave: $\nabla\cdot\mathbf D = -kA$ at the crest; realized sea: mean $J$ 0.906 where $\eta >$ RMS, 1.095 where $\eta < -$RMS | crests compressed, troughs stretched | `ocean_surface.evolution.crest_sharpening` |
| FP32 cuFFT against the FP64 host reference, L 200 m, N 1024, every field | max error ≤ 1.6e-6 of the RMS of the field pair sharing one transform | `ocean_surface.evolution.gpu_matches_host_large` |

**Choppy surface and sampling.**

| Check | Result | Test |
|---|---|---|
| Historical Newton residual after 5 steps (before the steep-sea correction), 2 km at 0.25 m: sea state 4 at $c$ = 0.5 and 1; sea state 9 at $c$ = 1 | 1.1e-11 m; 1.2e-9 m; 3.0e-5 m (bound 1 mm) | `ocean_surface.surface.inversion` |
| Sea state 9, $s_{max}$ 100, $c$ = 1, seed 9, 16.8 M points, corrected six-step inversion | folded fraction 0; max residual below the unchanged 1 mm bound | `ocean_surface.surface.fold_over` |
| Historical five-step inversion for the same steep sea | max residual 1.43 mm at the test seed, 0.11 mm to 79 mm over seeds 1 to 32; this historical sweep does not qualify the six-step solver over all seeds | historical diagnostic |
| Spline read against the exact modal sum | relative RMS error 0.17 % (elevation), 0.62 to 0.68 % (slopes), 0.35 % ($u$) and 0.39 % ($w$) | `ocean_surface.surface.interpolation_accuracy` |
| GPU choppy surface ($c$ = 0.5) against the FP64 spline and inversion reference, all 13 fields | max error ≤ 1.3e-6 of scale (tolerance 3e-5) | `ocean_surface.surface.choppy_matches_reference` |
| Mean-level drop from choppiness, $c$ = 1 | 0.02867 m against $\mu_1 = \sum|k|\Phi\Delta k^2$ = 0.02882 m (tolerance 0.0045) | `ocean_surface.surface.moments` |
| Two-tile cascade against the exact sum of both tiles | max error ≤ 9.9e-7 of the tiles' RMS | `ocean_surface.cascade_surface.matches_exact_sum` |
| Continuity across tile period boundaries | jump ≤ 9.9e-7 of scale (tolerance 6e-5) | `ocean_surface.cascade_surface.seams` |
| Repetition, sea state 4, 2 km at 0.25 m: slope correlation at the 614.4 m finest-tile period | 0.381 along x and 0.373 along y at $c$ = 0 (linear predictions 0.380 and 0.373), 0.077 and 0.067 at $c$ = 1 | `ocean_surface.cascade_surface.repetition` |
| Model `sample()` against the exact modal sum, $c$ = 0 and 1 | RMS elevation error 0.17 % and 0.17 % of the elevation RMS (bound 1 %) | `ocean_surface.model.exact_sum`, `ocean_surface.model.exact_sum_choppy` |

**Second order.**

| Check | Result | Test |
|---|---|---|
| Rank-64 expansion against the exact FP64 pair sum | truncation RMS 0.11 to 0.15 % of RMS $\eta_c$ | `ocean_surface.low_rank.oracle` |
| Error at rank 4 and 8 against the predicted truncation (sea state 5) | 0.497 mm against 0.520 mm; 0.234 mm against 0.255 mm | `ocean_surface.low_rank.truncation` |
| 16-seed ensemble skewness, sea state 5 | 0.1174 ($c$ = 0) and 0.1173 ($c$ = 1) against exact second order 0.1165 | `ocean_surface.low_rank.skewness` |
| Same, sampled band-limited at about $3k_p$ | 0.1174 and 0.1173 against 0.1165 | `ocean_surface.sampling.band_limit_skewness` |
| Ensemble period mean of the elevation less its predicted second-order terms, $c$ = 0.5 and 1 | 1.1e-6 m and 3.4e-6 m (tolerances 7.0e-6 m and 1.7e-5 m) | `ocean_surface.low_rank.mean_level` |
| Band-limited mean level, $c$ = 0 | −4.7e-7 m (standard error 6.0e-7 m) | `ocean_surface.sampling.band_limit_mean_level` |

**Cost.** Sea state 4, $c$ = 1, one instant, a 2048² window with all 12 surface fields:
about 1.1 GiB of device memory after create and about 1.4 GiB held after evaluating, for 2 km
at 0.25 m, 10 km at 0.5 m and 20 km at 1 m alike. `ocean_surface.cascade_surface.performance`
prints the create and evaluation times.

## Limits

- **Repetition.** Every tile is periodic. Finer tiles repeat inside the scene at their own
  periods; incommensurate size ratios and the coarse field underneath hide the repeat but do
  not remove it. The finest tile holds nearly all the slope variance, so its period sets how
  visible the repeat is.
- **Band.** Waves shorter than two raster cells ($k > \pi/\Delta$) are absent. A coarse
  spacing removes slope variance; the sea does not substitute a statistical tail.
- **Second order.** Rank-limited: the expansion error falls with `second_order.rank`. Only
  elevation, slope and normal carry it. Orbital velocity, displacement, Jacobian and
  divergence are first order.
- **Fold-over.** At high sea states with choppiness near 1, $J \le 0$ occurs; the inversion
  then has more than one root and returns one of them. The fold count and the inversion
  residual are reported by the surface statistics, not hidden.
- **Spectral moments** describe the expected spectrum, not the realized sea, and ignore the
  current.
- **Precision.** Tile fields are FP32 (cuFFT); phases, times and positions are FP64.
- **`grid()`** may reallocate when a window grows and is not graph-capturable; `sample()` is,
  after `reserve_samples`.
- **Memory** is capped by `max_device_bytes` (default 4 GiB). A large scene at fine spacing
  is evaluated per window or per point; it is never held as one raster.
- **Preset wind.** The sea-clutter mechanism reads its wind from this model. With
  `curf.ocean_surface.components` there is no wind field, so that mechanism cannot bind it.
- **Inputs.** Region extent up to 100 km per axis, spacing up to 100 m, current up to 5 m/s.

## Tests

Run any of them with `ctest --test-dir <build-dir> -R '^name$'`. All are in
`tests/ocean_surface`.

- Inputs and schema: `ocean_surface.inputs.*` (presets, defaults, overrides, direction
  wrap, every rejection), `ocean_surface.plugin.lists_model`,
  `ocean_surface.plugin.describes_model`.
- Spectrum: `ocean_surface.spectrum.*` (normalization, integral, peak, spreading,
  wavenumber density, band limits).
- Cascade: `ocean_surface.cascade.auto_sea_state_{0,1,3,5,7,9}`,
  `ocean_surface.cascade.explicit_valid`, `ocean_surface.cascade.explicit_rejects_*`.
- Realization: `ocean_surface.realization.*`.
- Evolution: `ocean_surface.evolution.*`.
- Surface: `ocean_surface.surface.*`, `ocean_surface.cascade_surface.*`.
- Model: `ocean_surface.model.*` (factory, grid and sample against the surface, exact sum,
  epoch invariance, tensor validation, memory cap, buffer growth, defaults, automatic
  cascade, wind log, `smoke_validate`, `smoke_run`).
- Second order: `ocean_surface.bound_waves.*`, `ocean_surface.low_rank.*`.
- Sampling: `ocean_surface.sampling.*` (new fields at $c$ = 0 and 1, wind, columns, band
  limit, invalid inputs, graph capture, determinism, capacity errors).
- Moments: `ocean_surface.spectral_moments.matches_quadrature`,
  `ocean_surface.spectral_moments.error_paths`.

The steep, nearly long-crested sea-state-9 case needs six inversion steps: the
five-step solver left a 1.429496 mm residual at (-66, 219.5) m. The convergence
regression compares the production result against an independently implemented
FP64 spline solve carried to eight steps. The existing 1 mm acceptance bound and
fold detection remain unchanged.
