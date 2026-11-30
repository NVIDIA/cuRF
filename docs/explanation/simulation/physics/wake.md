<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Ship wakes

The model `curf.wake.vessels` (plug-in `wake`, page [docs/reference/simulation/plugins/wake.md](../../../reference/simulation/plugins/wake.md)) adds
the wakes of moving ships to a base sea. It is an `IEnvironmentModel` layer: it binds a base sea,
the ship meshes and the timeline, and every consumer that binds it in place of the sea sees the
base sea plus the wakes. This page gives the physics of the four wake components, how they change
the sea surface and the radar return, the equations with the code that implements them, the
parameters, what the tests show and the limits.

```mermaid
flowchart LR
  sea[base sea<br/>curf.ocean_surface.sea] --> wake[curf.wake.vessels]
  mesh[ship meshes + tracks<br/>curf.complex_scene.mesh] --> wake
  wake -->|elevation, slope, velocity,<br/>displacement, Jacobian, divergence<br/>+ Kelvin waves| clutter[curf.sea_clutter.ocean]
  wake -->|film modulus, bubbles, foam| clutter
  wake --> sbr[curf.complex_scene.scene_sbr<br/>surface slot]
  sea --> keep[curf.simulation.platform.seakeeping<br/>binds the base sea only]
```

## What is modeled

**The layer.** `curf.wake.vessels` (`src/simulator/plugins/wake/model/wake_model.cpp`) has three slots:
`sea` (the base sea), `vessels` (repeated; slot interface `IComplexSceneMesh` 1.0, and each bound model must
implement `IRigidMesh`, in practice `curf.complex_scene.mesh`) and `timeline` (bounded). Its `fields()` are the base sea's fields,
the three wake fields (film modulus, bubble void fraction, foam coverage) and, when the base has a
slope, the ambient slope `kEnvAmbientSlope`. Each sample call asks the base sea for its rows, lets
each wake component write its values, and composes the result in one kernel
(`src/simulation/wake/model/compose_columns.cu`):

| Output column | Value |
|---|---|
| elevation, slope, orbital velocity, displacement, velocity divergence | base + Kelvin perturbation |
| Jacobian | base Jacobian × det(I + Kelvin strain) |
| wind velocity | base, unchanged |
| ambient slope | the base sea's slope alone, without Kelvin waves |
| film elasticity `kEnvFilmElasticity` | the film's dilational modulus \|E\|, N/m (0 with the film off) |
| bubble fraction `kEnvBubbleFraction` | near-surface void fraction β (0 with bubbles off) |
| foam coverage `kEnvFoamCoverage` | stern foam coverage f (0 with foam off) |

Kelvin waves perturb only fields the base sea provides. A call that requests no wake field and
no Kelvin-changed field goes to the base sea unchanged. `spectral_moments` is the base sea's: the
Kelvin waves add nothing to it.

**Ship tracks.** Each vessel's wake follows its mesh's kinematics. When those kinematics
implement `IBaseKinematics` (as `curf.simulation.platform.seakeeping` does), the wake follows the base
track instead, so heave, roll and pitch do not shed waves
(`src/simulation/wake/model/run_span.cpp`, `wake_track`). The wake sources move with the water: the
speed that drives them is the speed through water, the track velocity minus the root sea's
uniform current from `ISeaCurrent`. Tracks must give a pose over the run span plus the history
the wake needs; a track that does not is refused at prepare or reservation ("does not cover").
A consumer reads the film, bubble and foam fields at times that are not pulse times (the sea
clutter's time knots and breaker slot starts) and declares how far outside the times it simulates
it reads (`EnvSampleCapacity::time_before_s`, `time_after_s`). The fields answer in the run span
widened by the largest reach any consumer declared, each vessel's wake as far as its own track
covers those times (`film_field.cpp`). Outside that
window they are NaN. A reservation that declares a larger reach than the earlier ones rebuilds the
fields' tables for it.

**One sea.** Seakeeping binds the base sea and refuses a layer, so the wake does not feed back
on ship motion. A wake whose base sea differs from the sea a vessel's seakeeping moves on is
refused (`WakeModel::check_vessel_seas`). Sea clutter and `scene_sbr` treat a wake as its root
sea when they apply the same rule (see [ship-motion-and-ship-sea.md](ship-motion-and-ship-sea.md)).

**1. Kelvin waves** (`src/simulation/wake/kelvin/`). Linear thin-ship theory. Each hull's closed
mesh is sliced below its rest waterline z = 0 into the half-breadth Y(x, z); the slope ∂Y/∂x is
a source distribution, panelized on an N_x × N_z grid, and each step in Y (a transom, a bulb
edge) is an exact source sheet (`hull_source.cpp`). Behind an aft-facing sheet (a transom) a
cos² closure of length (π/2)U²/g models the dead-water hollow from two-dimensional linear theory.
The free-surface response is the unsteady linear (Cauchy–Poisson) response to these sources
integrated over the ship's whole path history, so turning, accelerating and stopping ships are
handled; the steady Michell field is its long-straight-run limit. The field is synthesized on
periodic water-frame grids per wavenumber band (`spectral.cu`, `levels.cpp`) and read at the
sample points by a type-2 non-uniform FFT. Ships superpose linearly with each other and with
the sea. Each vessel's source is multiplied by an amplitude scale α, 0.407 by default
(`kKelvinAmplitudeScale`, `hull_source.hpp`), before upload.

**2. Surfactant film** (`src/simulator/plugins/wake/film/`). Each ship deposits a film along its stern
track in the water frame. The film is a chain of age-structured Gaussian elements: each spreads
by diffusion, decays with lifetime τ_f, and gains film from rising bubbles. The surface excess Γ
(mol/m²) summed over elements and ships becomes the film's dilational modulus |E| through the
Langmuir–Szyszkowski equation of state. The film is kept up to its fade age T_D, the age after
which its Bragg contrast stays below `fade_threshold_db`.

**3. Bubbles.** The same element chain carries a near-surface bubble void fraction β that
decays with lifetime τ_b. The source per unit track length `bubble_source_m` has no default; a
vessel whose `vessels` entry does not give it emits no bubbles.

**4. Stern foam.** Each ship emits foam at its stern; coverage decays with age and falls off as
a Gaussian of the distance to the stern path.

**Combining ships.** Film surface excesses add before the equation of state (so |E| saturates
at the coverage cap), void fractions add and are capped at 0.64, and foam combines as
f = 1 − Π(1 − f_i) (`film_kernels.cu`, `evaluate_point`).

**Evaluation.** `per_pulse` (default) evaluates every field at every sample time from the path
history. `frozen` computes the wake once at a reference epoch (default the run center) and moves
each ship's field rigidly with the ship's base pose; it is exact for steady Kelvin waves on a
straight track at constant speed.

**How the radar return changes.** The wake changes only the environment fields; the consumers
turn them into radar return:

- **Sea clutter** (`curf.sea_clutter.ocean` bound to the wake;
  [sea-clutter.md](sea-clutter.md)). Kelvin waves are part of the resolved sea: their slopes
  tilt the patches, their orbital velocity moves the carriers, and their velocity divergence
  drives the hydrodynamic modulation, exactly as the base sea's waves do. The film modulus
  multiplies the viscous damping of the Kudryavtsev short-wave spectrum by the Marangoni ratio;
  the σ⁰ tables gain an elasticity axis (adaptive, at most 64 nodes, 0.05 dB interpolation
  bound) when the sea provides the film field, and the Bragg term is damped in closed form per
  patch. Bubbles scale the Bragg term and the specular and breaking terms by permittivity ratios.
  Foam adds to the breaker coverage, so stern foam uses the breaker σ⁰, speckle and lifetime
  machinery. Breakers are placed by the ambient slope, which excludes the Kelvin waves.
- **`scene_sbr` sea faces** (`surface` slot bound to the wake;
  [complex-scene-scattering.md](complex-scene-scattering.md)). The patch mesh carries the Kelvin
  elevation and displacement. The film lowers each face's sub-grid roughness σ_h through the same
  damped spectrum, bubbles lower the face's permittivity, and a foam-covered fraction of a face
  reflects with a foam permittivity. Foam requires `surface_patch.foam_void_fraction`. Without a
  wind field on the surface, the film does not damp the faces (a warning is logged).

## What is not modeled

- Shallow water, finite depth and harbors: the dispersion relation is deep water,
  ω² = g|k|.
- Currents other than one uniform current from the root sea, and current shear.
- Sinkage and trim: every hull sits at its rest waterline z = 0 of its mesh.
- Feedback of the wake on ship motion, and hydrodynamic interaction between ships.
- Breaking bow waves, spray, near-field whitewater and the bright turbulent near wake.
- Narrow-V wakes, internal-wave wakes and foam on Kelvin crests.
- Nonlinear Kelvin waves; the turning-track field is the linear superposition of the history.
- A separate suppression of breaking by the film: breaking changes only through the damped
  short-wave spectrum (q(E) in the clutter tables).
- The modulation of breaking by the Kelvin waves: breakers use the ambient slope.
- Kelvin waves in `spectral_moments`: consumers that size roughness from moments (the clutter's
  tilt band, `scene_sbr`'s σ_h) see the base sea's moments only.
- Random draws: every wake field is deterministic; the clutter's own breaker draws turn foam into
  breakers.
- Wake labels in the truth contract.

## Equations

### Kelvin source and Kochin function

The body frame has x toward the bow, y to port, z up, and z = 0 the rest waterline.
`HullSlicer::source` (`src/simulation/wake/kelvin/hull_source.cpp`) builds the source and
`DeviceSource::evaluate` and `KochinTable::build` (`src/simulation/wake/kelvin/kochin.cu`) evaluate
the Kochin function per unit speed through water:

```math
H(\kappa, q) = \frac{1}{2\pi}\int_{-T}^{0}\!\!\int \frac{\partial Y_c}{\partial x}(x,z)\,
e^{\kappa z} e^{-i q x}\,dx\,dz
+ \frac{1}{2\pi}\sum_s Z_s(\kappa)\, e^{-i q x_s}\, C_s(q\,l)
```

- $Y_c$: continuous half-breadth of the hull below z = 0, m; integrated over $N_z$ Simpson depth
  bands and $N_x$ panels with a linear slope inside each panel.
- $\kappa$: |k|, rad/m; $q$: wavenumber component along the ship's heading, rad/m.
- $T$: draft (deepest immersed point), m.
- $Z_s(\kappa) = \int \Delta Y_s(z)\,e^{\kappa z}\,dz$: depth integral of the half-breadth jump
  of sheet s at $x_s$, m², in closed form for a piecewise-linear jump profile.
- $C_s(a) = 1$ for a forward-facing jump; $C_s(a) = (\pi^2/2)(1 + e^{ia})/(\pi^2 - a^2)$, the cos²
  closure, behind an aft-facing jump (a transom).
- $l = (\pi/2)U^2/g$: closure length, m (`closure_length`, `kelvin_field.cpp`); $U$ speed through
  water, m/s; $g$ = 9.80665 m/s².

The Kelvin field uses $\alpha_v U H$ with $\alpha_v$ the vessel's amplitude scale (default 0.407,
dimensionless). Fields scale by $\alpha_v$ and the wave resistance by $\alpha_v^2$.

### Unsteady free-surface response

For history step n with center time $\tau_n$, step $\Delta t_n$, ship origin $\boldsymbol\xi_n$ in
the water frame, heading unit vector $\mathbf e_n$ and speed $U_n$
(`src/simulation/wake/kelvin/spectral.cu`, `accumulate_history` and `time_spectrum`):

```math
b_n(\mathbf k) = \Delta t_n\, U_n\, \alpha_v H(|\mathbf k|, \mathbf k\cdot\mathbf e_n; l_n)\, e^{-i\mathbf k\cdot\boldsymbol\xi_n},\qquad
A_c = \sum_n b_n \cos\omega(t-\tau_n),\quad A_s = \sum_n b_n \sin\omega(t-\tau_n),\quad Q = \sum_n b_n
```

```math
\eta(\mathbf x, t) = -\frac{1}{\pi}\sum_{|\mathbf k| < k_\text{lim}} W(|\mathbf k|)\,A_c(\mathbf k,t)\,e^{i\mathbf k\cdot\mathbf x}\,\Delta k_x \Delta k_y,
\qquad \omega = \sqrt{g|\mathbf k|}
```

- $\mathbf x$: water-frame position (scene position minus current × time), m; $t$: time, s.
- $\eta$: elevation, m. Per mode, with the same sum: slope $= i\mathbf k\,\eta$; velocity potential
  $\phi = (\omega/|\mathbf k|) A_s$, m²/s; horizontal orbital velocity $(u,v) = i\mathbf k\,\phi$, m/s;
  vertical velocity $w = \omega A_s - \alpha_v U H e^{-i\mathbf k\cdot\boldsymbol\xi(t)}$, m/s;
  displacement $\mathbf D = (i\mathbf k/|\mathbf k|)(Q - A_c)$, m; strain
  $\partial D_i/\partial x_j = i k_j D_i$; velocity divergence $= -|\mathbf k|\,\omega A_s$, 1/s.
- $W$: the band window of a level (half-octave blends between levels), dimensionless.
- $k_\text{lim} = \min(k_\text{cap}, k_\text{max})$: `kelvin_k_max_rad_m` and the caller's band
  limit, rad/m.
- Each step's sums carry $\operatorname{sinc}((\pm\omega - \mathbf k\cdot\mathbf V)\Delta t/2)$
  ($\operatorname{sinc}(\mathbf k\cdot\mathbf V\Delta t/2)$ for Q), the exact time integral of a
  source moving at its water-frame velocity $\mathbf V$ (m/s) through the step.

The Jacobian composes as $J = J_\text{base}\det(\mathbf I + \partial\mathbf D/\partial\mathbf x)$
(`compose_columns.cu`).

### Wave resistance and dropped band

At prepare, `resistance_and_drop` (`src/simulation/wake/kelvin/kelvin_field.cpp`) reports the
Michell wave resistance and the share of slope variance above each band cut:

```math
R = 16\pi\rho\,k_0^2 \int_0^{v_\text{cap}} \cosh^2 v\;|U\alpha_v H(k_0\cosh^2 v,\,k_0\cosh v)|^2\,dv,
\qquad k_0 = g/U^2
```

```math
f_\text{drop}(k) = \frac{\int_{K \ge k,\,K<K_u}\cosh^6 v\,|H|^2\,dv}{\int_{K<K_u}\cosh^6 v\,|H|^2\,dv},\qquad K = k_0\cosh^2 v
```

- $R$: wave resistance, N; $U$: speed through water at the run center, m/s; $\rho$ = 1025 kg/m³;
  $v_\text{cap}$: $\cosh^2 v_\text{cap} = k_\text{cap}/k_0$.
- $K_u = 2\pi/0.15$ rad/m: upper cut of the slope share; $k$: ladder $\pi 2^{2-n}$, n = 0…6, and
  the cap, rad/m.

### Discretization and history

`rule_counts` (`src/simulation/wake/kelvin/discretization.cpp`) sets the panel counts and the
history step from fitted power laws:

```math
\log_2 N = \left\lceil c_0 + a\log_2(L k_0) + b\log_2(T k_0) + c\log_2(k_\text{cap}/k_0)\right\rceil,\qquad
N_x \le 1024,\; N_z \le 256
```

```math
\Delta t = \max_n\left\{\frac{2\pi}{8\,\omega_\text{ref}\,2^n} \;\le\; 0.9\,\frac{2\pi}{k_\text{cap} U + \sqrt{g k_\text{cap}}}\right\},\qquad
\omega_\text{ref} = \sqrt{g\min(k_\text{cap}, 4k_0)}
```

- $L$: waterline length of the z = 0 slice, m; $T$: draft, m; $U$ in $k_0 = g/U^2$: the largest
  speed through water over the run and the history known at prepare
  (`KelvinField::prepare_vessel`), m/s. Coefficients $[c_0, a, b, c]$ are fixed in the file.
- `kelvin_refinement` multiplies $N_x$ by $2^x$, $N_z$ by $2^z$ and divides $\Delta t$ by $2^t$,
  after the caps.

The history length (`KelvinField::horizon`, `reach`, `measure_horizon`) is measured per
reservation from the queried region: $T_K$ is the age of the oldest track point whose distance
to the region is at most $\tfrac12 U$ times its age at the run's end (half the ship's speed, the
group velocity of the steady wedge); $T_H$ doubles from $T_K$ until the elevation energy added by
a doubling, at the first, center and last run times, is at most 0.5 % of the region's energy or
1 mm rms. `kelvin_history_s` replaces $T_H$, and `max_age_s` caps it (a warning names the
vessel). With the Kelvin component on, an unbounded query region is refused even with
`max_age_s`.

### Validity warnings

`KelvinField::prepare_vessel` logs a warning, and refuses nothing, for:

- $Fn = U/\sqrt{gL} < 0.2$;
- $C_B \ge 0.75$ with $Fn < 0.2$, where $C_B = V/(L B T)$ and $V$ is the exact mesh volume below
  z = 0 (or the section-area volume when the two differ by more than 2 %, with its own warning);
- a transom ($A_T/A_M \ge 0.05$, transom area over largest section area), with its regime from
  $Fn_T = U/\sqrt{g T_T}$: wet below 1, transitional below 2.5, dry above; a wet transom adds
  "dead-water closure longer than modeled; stern wave may be overestimated".

### Film, bubble and foam elements

Per vessel (`src/simulation/wake/film/film_physics.cpp`, `VesselRules`), the element width at age a:

```math
\sigma(a) = \sqrt{\sigma_0^2 + 2Ka} + w_e a,\qquad \sigma_0 = 1.15585\,B,\quad K = 0.0552363\,\frac{U B^2}{L},\quad w_e = 0
```

- $\sigma$: Gaussian width, m; $a$: age, s; $B$: largest waterline breadth, m; $L$: waterline
  length, m; $U$: water-relative speed of the emitting interval, m/s; $K$: diffusivity, m²/s;
  $w_e$: entrainment velocity, m/s. The constants are a fit to the width law
  $2.5B(x/L)^{1/5}$ over $[L, 50L]$ (source 2).

Contents per unit track length (`Contents::film`, `Contents::bubbles`; device copy in
`film_kernels.cu`):

```math
M_b(a) = M_{b0}e^{-a/\tau_b},\qquad
M_f(a) = M_{f0}e^{-a/\tau_f} + Y_s M_{b0}\,\frac{e^{-a/\tau_b} - e^{-a/\tau_f}}{\tau_b/\tau_f - 1}
```

- $M_f$: film content, mol/m; $M_b$: bubble content (void fraction × area), m;
  $M_{f0}$ = `film_source_mol_m`; $Y_s M_{b0}$: bubble-to-film exchange, mol/m; $M_{b0}$ =
  `bubble_source_m`; $\tau_f$ = 1671.04 s and $\tau_b$ = 150 s by default. $M_f$ solves
  $dM_f/da = -M_f/\tau_f + Y_s M_b/\tau_b$.

Film calibration (`calibrated_deposit_mol_m`): by default $M_{f0} = (1-\phi_s)S$ and
$Y_sM_{b0} = \phi_s S$ with $\phi_s = 0.5$, and $S$ is chosen so that the largest straight-track
centerline excess over age is $x_0\Gamma_\infty$:

```math
\max_{a\ge 0}\frac{M_f(a)}{\sqrt{2\pi}\,\sigma(a)} = x_0\Gamma_\infty,\qquad x_0 = 0.5
```

The fields at a water-frame point (`section_weight`, `film_kernels.cu`) sum straight path
sections of the stern track, each at most σ/2 long, with a Gaussian across and its exact integral
along:

```math
\Gamma(\mathbf x) = \sum_s M_f(\bar a_s)\,\ell_s\, w_s(\mathbf x),\qquad
w_s = \frac{e^{-n^2/2\sigma_s^2}}{\sqrt{2\pi}\,\sigma_s}\cdot\frac{\operatorname{erf}\!\big(\tfrac{p}{\sqrt2\sigma_s}\big) - \operatorname{erf}\!\big(\tfrac{p-\ell_s}{\sqrt2\sigma_s}\big)}{2\,\ell_s}
```

- $\Gamma$: surface excess, mol/m²; $\ell_s$: water-relative arc emitted over section s, m;
  $\bar a_s$: its mean age, s; $p$, $n$: position along and across the section, m. The bubble
  void fraction $\beta$ is the same sum with $M_b$, capped at 0.64.

Each group of sections is built on a wake-frame grid and read by Catmull–Rom interpolation;
sections whose 5σ reaches the stern path's radius of curvature are summed per point instead.

Stern foam (`foam_value`, `film_kernels.cu`):

```math
f_i(\mathbf x, t) = \max_{t_e} f_0\, e^{-(t-t_e)/\tau_\text{foam}}\, e^{-d(t_e)^2/2\sigma_\text{foam}^2},\qquad
\sigma_\text{foam} = B/2.355,\quad \tau_\text{foam} = \min\!\left(\frac{2B}{U\ln 10},\,10.4\text{ s}\right)
```

- $f_i$: coverage of vessel i, dimensionless; $t_e$: emission time over the local minima of the
  distance $d$ (m) from $\mathbf x$ to the emitting stern path; $f_0 = 1$ by default. Only track
  intervals where the ship moves through the water emit.

### Equation of state

`film_modulus_n_m` (`include/curf/simulation/environment/sea_surface/film_equation_of_state.hpp`):

```math
|E| = R\,T_f\,\Gamma_\infty\,\frac{x}{1-x},\qquad x = \min(\max(\Gamma/\Gamma_\infty, 0), 0.99)
```

- $|E|$: dilational modulus, N/m; $R$ = 8.314462618 J/(mol K); $T_f$ = 288.15 K;
  $\Gamma_\infty$ = 8.3027 × 10⁻⁶ mol/m² (0.20 nm² per molecule); $RT_f\Gamma_\infty$ ≈ 19.89 mN/m.

### Marangoni damping

`marangoni_damping_ratio` (`include/curf/simulation/environment/sea_surface/marangoni_damping.hpp`):

```math
y(k;E) = \frac{1 - X + XY}{1 - 2X + 2X^2},\qquad
X = \frac{|E|k^2}{\sqrt{2\eta\rho\,\omega^3}},\quad Y = \frac{|E|k}{4\eta\,\omega},\quad
\omega^2 = gk + \frac{\sigma_s}{\rho}k^3
```

- $y$: ratio of film to clean viscous damping, ≥ 1, exactly 1 at E = 0; $k$: wavenumber, rad/m;
  $\eta = \rho\nu$ with $\nu$ = 10⁻⁶ m²/s, $\rho$ = 1025 kg/m³; $\sigma_s/\rho$ = 7.4 × 10⁻⁵ m³/s².

It multiplies the viscous term of the short-wave growth rate
(`KhccSpectrum::growth`, `include/curf/simulation/environment/sea_surface/short_wave_spectrum.hpp`):

```math
\beta_\nu(k) = C_\beta\frac{u_*^2}{c^2} - \frac{4\nu k^2}{\omega}\,y(k;E)
```

- $\beta_\nu$: net growth parameter, dimensionless; $C_\beta$: wind growth parameter;
  $u_*$: friction velocity, m/s; $c = \omega/k$, m/s. The rest of the spectrum is the sea
  clutter's ([sea-clutter.md](sea-clutter.md)).

### Fade age

`fade_age_s` (`src/simulation/wake/film/fade_horizon.cpp`):

```math
T_D = \inf\Big\{a_0 : \max_{b\in\{X,C\}}\Big|10\log_{10}\frac{B_K(k_b;0)}{B_K(k_b;E_c(a))}\Big| < \text{threshold for all } a \ge a_0\Big\},\qquad
E_c(a) = |E|\!\left(\frac{M_f(a)}{\sqrt{2\pi}\sigma(a)}\right)
```

- $B_K$: short-wave saturation spectrum along the wind; $k_b = 2k_r\sin 30°$ at 9.65 GHz (X) and
  5.405 GHz (C), rad/m; the wind is the base sea's U10 at one point; the speed is the vessel's
  mean water-relative speed over the run. Ages are scanned on 241 log nodes in [1, 10⁶] s and
  bisected. U10 = 0 gives T_D = 0 (no film); a base sea without wind, or a threshold of 0, gives
  T_D = ∞, which needs `max_age_s`. Bubbles keep elements to $\tau_b\ln 10^6$; foam keeps
  emissions until its coverage falls below 10⁻⁶.

### Bubbles and foam in the permittivity

`maxwell_garnett_permittivity` and its two uses
(`include/curf/simulation/environment/sea_surface/effective_permittivity.hpp`):

```math
\varepsilon_\text{eff} = \varepsilon_h\frac{1 + 2fc}{1 - fc},\qquad c = \frac{\varepsilon_i - \varepsilon_h}{\varepsilon_i + 2\varepsilon_h}
```

- Bubbly water: host $\varepsilon_h = \varepsilon_\text{MW}$ (Meissner–Wentz sea water),
  inclusions $\varepsilon_i = 1$, $f = \beta$. Foam: host air, inclusions sea water,
  $f = 1 - \beta_\text{foam}$ (`surface_patch.foam_void_fraction` in `scene_sbr`). Permittivities
  follow $e^{+j\omega t}$: $\varepsilon = \varepsilon' - j\varepsilon''$ with
  $\varepsilon'' \ge 0$, so $\operatorname{Im}\varepsilon \le 0$ ([conventions](../../../reference/simulation/conventions.md)).

Sea clutter's bubble factors (`bubble_bragg_factor`, `bubble_reflectivity_factor`,
`include/curf/simulation/environment/sea_surface/sea_reflectivity.hpp`) are
$|G_p(\theta_l;\varepsilon_\text{eff})|^2/|G_p(\theta_l;\varepsilon_\text{MW})|^2$ on the Bragg term, with
$G_p$ the first-order small-perturbation coefficient at local incidence $\theta_l$, and
$|R(0;\varepsilon_\text{eff})|^2/|R(0;\varepsilon_\text{MW})|^2$ on the specular and breaking terms.
Foam enters the clutter's breaker coverage as $q = 1 - (1 - q_a(E))(1 - f)$
(`combined_coverage`, `src/simulation/sea_clutter/physics/sigma0_tables.hpp`).

### Film on `scene_sbr` sea faces

`film_sigma_h_ratio` (`src/simulation/complex_scene/surface/sea_film.hpp`):

```math
\frac{\sigma_h(E)}{\sigma_h(0)} = \sqrt{\frac{\sum_j m_{0,j}\, r(k_j;E)}{\sum_j m_{0,j}}},\qquad
r(k;E) = \frac{\sum_\phi B_K(k,\phi;E)}{\sum_\phi B_K(k,\phi;0)}
```

- $\sigma_h$: sub-grid height deviation of a sea face, m; $m_{0,j}$: base-sea elevation moment of
  band j over $[k_\text{max}, 1000\,k_\text{max})$, 32 bands per decade, m²; $\phi$: 64 directions.
  The ratio is tabulated in |E| and interpolated (relative bound 5 × 10⁻³).

### Frozen evaluation

`interpolate_frozen_pair` (`spectral.cu`) and `frozen_point` (`film_kernels.cu`) map a scene
point at time t to the frozen epoch $t_0$ by the ship's rigid base motion:

```math
\mathbf x_0 = \mathbf p(t_0) + \mathbf R\big(\psi(t_0) - \psi(t)\big)\big(\mathbf x - \mathbf p(t)\big)
```

- $\mathbf p$: base position of the ship, m; $\psi$: heading, rad; vector fields are rotated by the
  same angle. Diagnostics report the total and net turn and the largest relative speed change
  over the run.

## Sources

1. J. H. Michell, "The wave resistance of a ship," *Philosophical Magazine* 45, 106–123, 1898:
   the thin-ship source $\partial Y/\partial x$ and the wave-resistance integral (no equation
   number used) of `resistance_and_drop`, named "Michell's R" in `kelvin_field.cpp`.
2. A. M. Reed and J. H. Milgram, "Ship wakes and their radar images," *Annual Review of Fluid
   Mechanics* 34, 469–502, 2002: eq. (1), the Kelvin cusp angle and transverse wavelength checked
   by `wake.kelvin.geometry`; the turbulent-wake width law $2.5B(x/L)^{1/5}$ fitted by the
   constants of `film_physics.hpp` (cited there as RM02).
3. V. Kudryavtsev, D. Hauser, G. Caudal and B. Chapron, "A semiempirical model of the normalized
   radar cross-section of the sea surface, 1. Background model," *Journal of Geophysical
   Research* 108(C3), 8054, 2003: eqs. (12)–(26), the short-wave spectrum; eq. (20), the viscous
   term that the Marangoni ratio multiplies.
4. S. A. Ermakov, I. A. Sergievskaya, J. C. B. da Silva, I. A. Kapustin, O. V. Shomina,
   A. V. Kupaev and A. A. Molkov, "Remote sensing of organic films on the water surface using
   dual co-polarized ship-based X-/C-/S-band radar and TerraSAR-X," *Remote Sensing* 10, 1097,
   2018: eq. (6), the resonant elastic-film damping ratio of `marangoni_damping.hpp`.
5. T. Meissner and F. J. Wentz, "The complex dielectric constant of pure and sea water from
   microwave satellite observations," *IEEE Transactions on Geoscience and Remote Sensing* 42(9),
   1836–1849, 2004, with the update of $\varepsilon_s$ and $\nu_1$ in Appendix A of T. Meissner
   and F. J. Wentz, "The emissivity of the ocean surface between 6 and 90 GHz over a large range
   of wind speeds and Earth incidence angles," *IEEE Transactions on Geoscience and Remote
   Sensing* 50(8), 3004–3026, 2012: the sea-water permittivity that hosts the bubbles
   (`sea_water_permittivity.hpp`).
6. J. C. Maxwell Garnett, "Colours in metal glasses and in metallic films," *Philosophical
   Transactions of the Royal Society A* 203, 1904: the mixing rule of
   `effective_permittivity.hpp`.

## Parameters

The model's parameters, key for key with `curf-run --describe curf.wake.vessels`. Ranges
not in the schema come from `src/simulator/plugins/wake/model/wake_parameters.cpp`; derived defaults from
`src/simulation/wake/film/film_physics.cpp` and `src/simulator/plugins/wake/model/wake_parameters.hpp`.

| Name | Type | Unit | Default | Valid range | Effect |
|---|---|---|---|---|---|
| `components.kelvin` | boolean | – | true | – | Kelvin waves |
| `components.film` | boolean | – | true | – | film field |
| `components.bubbles` | boolean | – | true | – | bubble field; only vessels with `bubble_source_m` emit bubbles |
| `components.foam` | boolean | – | true | – | stern foam field |
| `max_age_s` | number | s | none | finite, > 0 | caps every component's history |
| `fade_threshold_db` | number | dB | 0.2 | finite, ≥ 0 | sets T_D; 0 needs `max_age_s` when the film is on |
| `evaluation` | string | – | `per_pulse` | `per_pulse`, `frozen` | evaluation mode |
| `frozen_epoch_gps_ns` | integer | ns | run center | `frozen` only; with Kelvin on, at most 0.5 s after the last receive time and not before the start of the known history | frozen reference epoch |
| `vessels[].mesh_id` | integer | – | required | one bound mesh, once | vessel the entry overrides |
| `vessels[].initial_width_m` | number | m | 1.15585 B | > 0 | σ₀ |
| `vessels[].diffusivity_m2_s` | number | m²/s | 0.0552363 U B²/L | ≥ 0 | K |
| `vessels[].entrainment_m_s` | number | m/s | 0 | ≥ 0 | w_e |
| `vessels[].film_source_mol_m` | number | mol/m | (1 − 0.5) S | ≥ 0 | M_f0 |
| `vessels[].film_yield_mol_m2` | number | mol/m² | none (exchange 0.5 S) | ≥ 0 | Y_s; the exchange becomes Y_s M_b0 |
| `vessels[].film_lifetime_s` | number | s | 1671.04 | > 0 | τ_f |
| `vessels[].bubble_source_m` | number | m | none | ≥ 0 | M_b0; without it the vessel emits no bubbles; required when Y_s is set |
| `vessels[].bubble_lifetime_s` | number | s | 150 | > 0 | τ_b |
| `vessels[].foam_coverage` | number | – | 1 | [0, 1] | f₀ |
| `vessels[].foam_width_m` | number | m | B / 2.355 | > 0 | σ_foam |
| `vessels[].foam_lifetime_s` | number | s | min(2B/(U ln 10), 10.4) | > 0 | τ_foam |
| `vessels[].kelvin_amplitude_scale` | number | – | 0.407 | > 0 | α_v; 1 is uncalibrated thin-ship theory |
| `diagnostics` | boolean | – | false | – | logs `prepare`, `reserve_samples`, `kelvin_vessel` and `film_vessel` records |
| `kelvin_k_max_rad_m` | number | rad/m | 2π | finite, > 0 | Kelvin band cap k_cap |
| `kelvin_history_s` | number | s | measured T_H | finite, > 0 | Kelvin history |
| `kelvin_refinement.x`, `.z`, `.t` | integer | – | 0 | [0, 3] | doubles N_x, N_z, halves Δt |

Fixed constants (not configurable): g = 9.80665 m/s², ρ = 1025 kg/m³, ν = 10⁻⁶ m²/s,
σ_s/ρ = 7.4 × 10⁻⁵ m³/s², Γ∞ = 8.3027 × 10⁻⁶ mol/m², T_f = 288.15 K, coverage cap 0.99, void
fraction cap 0.64, φ_s = 0.5, x₀ = 0.5, foam lifetime cap 10.4 s, fade bands 9.65 and 5.405 GHz at
30°, transom closure (π/2)U²/g, and the discretization coefficients.

## Validated range and results

Every number below is a value the named test measures; bounds in parentheses are asserted.

**Kelvin waves against theory** (Wigley hull L = 100 m, B = 10 m, T = 6.25 m, unless stated;
amplitude scale 1):

| Check | Result | Test |
|---|---|---|
| Transverse wavelength against 2πU²/g at U = 9.3947 m/s (Fn 0.3, 100 m hull) | 56.540 m against 56.549 m (relative error 1.5 × 10⁻⁴) | `wake.kelvin.geometry` |
| Envelope-maximum angle at r = 10 L, GPU against FP64 far field | 17.1377° against 17.1369° | `wake.kelvin.geometry` |
| Cusp half-angle fit (band 2k₀) against FP64 far field | 19.380° against 19.379° (closed form 19.471° unbanded) | `wake.kelvin.cusp_point` |
| Michell wave resistance, band 4π, Fn 0.2–0.5 | within 1.2 × 10⁻⁴ relative of the FP64 reference at each Fn | `wake.kelvin.wave_resistance` |
| Wave-resistance coefficient C_w against Kang (1982), report only | Fn 0.2: 0.000887 against 0.00087; Fn 0.3: 0.00214 against 0.0021; Fn 0.4: 0.00273 against 0.00269 | `wake.kelvin.wave_resistance` |
| Unsteady field against the steady Michell field, four cuts | relative L2 0.0015–0.0069 after 960 s of straight run (0.273 after 60 s) | `wake.kelvin.steady` |
| Impulsive start against the FP64 transient, two probes | relative L2 6.6 × 10⁻⁴ and 2.8 × 10⁻³; transient frequency 0.4901 and 0.4891 rad/s against g/(4U) = 0.4903 rad/s | `wake.kelvin.transient` |
| Turning ship: free-wave energy 20 s to 80 s after a stop | conserved to 2.1 × 10⁻⁵ relative | `wake.kelvin.turning` |
| Two ships against the FP64 sum, all ten field columns | relative L2 ≤ 8.0 × 10⁻³ | `wake.kelvin.superposition` |
| Uniform current (−0.5, 1.0) m/s against FP64 | relative L2 ≤ 0.018 | `wake.kelvin.current` |
| `frozen` on a serpentine against the epoch's field moved rigidly | relative L2 ≤ 2.6 × 10⁻⁶ | `wake.kelvin.frozen` |
| Transom (truncated Wigley) resistance with closure, Fn_wl 0.2–0.5 | within 1.2 × 10⁻⁴ relative of the FP64 reference | `wake.kelvin.transom` |
| Band limit: f_drop at k = 4π … π/16 rad/m | 0.231, 0.354, 0.486, 0.628, 0.757, 0.843, 0.919, each within 3.1 × 10⁻⁵ of the reference | `wake.kelvin.band_limit` |
| History horizon, turning truncated Wigley 8.14 m/s | T_K 170.25 s, T_H 340.5 s; truncated tail ≤ 0.0016 of the region energy | `wake.kelvin.horizon_wigley` |
| Amplitude scale: fields at scale 1/2 and 1/4 | exactly 1/2 and 1/4 of scale 1; the default equals an explicit 0.407 | `wake.calibration.linearity` |
| Block coefficient of meshes | box 1, prisms 0.8 and 0.7 exactly; 512 × 64 Wigley mesh 0.44442 against 4/9 | `wake.calibration.block_coefficient` |
| The tug's mesh | C_B 0.62, no transom (A_T/A_M < 0.05), rms slope 0.305, bluff share 0.777; warned Fn < 0.2 at 3 m/s only | `wake.calibration.real_hulls`, `wake.kelvin.real_hulls` |

**Film, bubbles and foam:**

| Check | Result | Test |
|---|---|---|
| Dark-wake FWHM against the width law, x = L to 50 L | relative error ≤ 0.0042; against 2.5B(x/L)^{1/5}, \|ln ratio\| ≤ 0.128 | `wake.film.width_law` |
| Point source and slender wakes against the exact age integral | error metric ≤ 0.0039 (bound 0.01) | `wake.film.point_source`, `wake.film.slender` |
| Film and bubble totals over a box (serpentine with current, a stopped ship) | within 1.6 × 10⁻⁵ relative of the analytic content | `wake.film.conservation` |
| Curved track (radius 151 m) against the emission-time integral | metric 0.0023 | `wake.film.curved_track` |
| Stern foam: cross-track FWHM; coverage one capped lifetime aft at 1 m/s | 18.599 m against B = 18.6 m; 0.36788 against e⁻¹ | `wake.film.foam` |
| Ship combination rules (film, void fraction cap, foam) | errors ≤ 5.5 × 10⁻⁸ | `wake.film.combine` |
| Fade age T_D, a 147.2 m × 18.6 m vessel at 8 m/s (particulars only, no mesh) | 4515 s at U10 3 m/s, 2242 s at 7 m/s, 1421 s at 15 m/s | `wake.film.fade_horizon` |
| Fade age T_D, an 81.2 m × 15.68 m vessel at 4 m/s and a 350 m × 48.2 m vessel at 8 m/s, at U10 7 m/s (particulars only) | 2277 s and 2558 s | `wake.film.fade_horizon` |
| Bubble window | τ_b ln 10⁶ = 2072.3 s | `wake.film.kelvin_horizon`, `wake.film.light_wind` |

**Shared surface physics:** the equation of state, the damping ratio (its limits and peak), the
Maxwell Garnett and reflectivity forms, the damped spectrum at E = 0 and their host and device
builds pass against FP64 references in `wake.shared_physics.reference.*` and `wake.shared_physics.core.*`. With every
component off the wake is byte-identical to its base sea (`wake.model.pass_through_plain`, `pass_through_band_limited`, `pass_through_multi_time`).

The Kelvin amplitude scale α = 0.407 is a fit, not a validation: the inverse geometric mean of
the thin-ship wave-amplitude ratio on three benchmark hulls, at one Froude number each
(0.26–0.32). No hull outside the fit was held out, and no test checks the calibrated amplitude
against measured wave cuts.

## Limits

- **Kelvin amplitude is calibrated, not predicted.** α = 0.407 for every hull. Full hulls at low
  Froude number can be several times too strong (the `C_B >= 0.75` warning); thin mathematical
  hulls are too weak at 0.407 (set `kelvin_amplitude_scale: 1`). Use at Froude numbers outside
  0.26–0.32 extrapolates the fit.
- **Thin-ship validity.** Fn < 0.2 is warned; slender-body assumptions are not checked beyond the
  reported slopes and bluff share.
- **Bluff hulls.** The Kelvin source assumes a slender hull. On a bluff hull it does not converge
  with the number of depth rows, and no warning is logged. The
  tug (bluff share 0.78, length over
  beam 2.0; slender ships have a bluff share of 0.38 to 0.45) has a wave resistance at 6 m/s of
  798, 735, 797 and 754 kN with 16, 32, 64 and 128 depth rows (with `kelvin_amplitude_scale` 1, as
in the convergence test; the default 0.407 scales them to 132, 122, 132 and 125 kN). The largest change measured on
  doubling the depth rows in the convergence tests is 14 % in wave resistance and 20 % in a cut
  slope. `wake.kelvin.convergence.tug_6` and
  `wake.kelvin.convergence_extended.tug_4` therefore bound the depth level by 0.2 (resistance)
  and 0.3 (cut fields).
- **Transom closure** is two-dimensional linear theory; wet transoms may overestimate the stern
  wave (warned).
- **Full-hull warning** uses the deepest immersed point as T, so a sonar dome or drop keel can
  lower C_B and hide a full hull.
- **Dark-wake contrast** depends on the clean clutter model: the film damps the short-wave
  spectrum, so the depth of the dark wake is set by how much of the clean σ⁰ is Bragg scattering
  in [sea-clutter.md](sea-clutter.md); breaking changes only through q(E). No test compares the
  simulated dark-wake depth with measured SAR contrasts.
- **Memory.** The Kelvin grids may use at most 90 % of the free device memory at reservation; a
  larger region or `kelvin_k_max_rad_m` is refused with a message that names both. The
  refusal comes after the Kochin table build, whose time grows with the band (minutes far above
  200 rad/m); the default 2π rad/m resolves the gravity waves that carry the Kelvin pattern.
- **Bubbles need a source.** `bubble_source_m` has no default. A vessel without a `vessels`
  entry that gives it emits no bubbles, also with `components.bubbles: true` (the default). A
  vessel that sets `film_yield_mol_m2` without `bubble_source_m` is refused at prepare.
- **History.** With the Kelvin component on, an unbounded query region is refused even with
  `max_age_s`; with it off, an unbounded region needs `max_age_s`. With the film on and T_D
  infinite (no wind field on the base sea, or `fade_threshold_db: 0`), `max_age_s` is required.
- **Tracks.** Each track must give a finite pose over the run span extended back by the history
  in use; a shorter track is refused ("does not cover"). A track that ends inside the time reach
  the consumers declared cuts the margin in which that vessel's film, bubbles and foam answer (a
  warning names its mesh id); the sea clutter then reads none of that vessel's wake at the knots
  and breaker slot starts outside it. Other vessels keep their margin.
- See [limitations.md](../../../reference/simulation/limitations.md) for the list across the SDK.

## Tests

`wake.contract.*`, `wake.model.*` (pass-through, span, bindings, regions, graph capture),
`wake.seakeeping.*` and `wake.one_sea.*` (one-sea rule), `wake.kelvin.reference`,
`wake.kelvin.*` (geometry, cusp point, upstream, wave resistance, band limit, steady,
transient, turning, FP64, superposition, current, frozen, determinism, capture, transom,
validity, real hulls, horizons, coverage, one sea, schema, with sea), `wake.kelvin.convergence.*`
and `wake.kelvin.convergence_extended.*`, `wake.film.*` (film, bubbles, foam), `wake.shared_physics.reference.*`,
`wake.shared_physics.core.*`, `wake.shared_physics.source_rules`, `wake.kelvin_consumers.sea_clutter`,
`wake.kelvin_consumers.scene_sbr`, `wake.calibration.*` (amplitude scale, C_B, warnings),
`wake.ambient_slope.*` (ambient slope). Consumer checks: `sea_clutter.wake_film.*`, `sea_clutter.ambient_slope.*`,
`complex_scene.sea_face.*`.  How to run a named test is in [the testing guide](../../../../tests/README.md).
