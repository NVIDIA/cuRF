<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Ship motion and ships on the sea

A ship in the SDK is a closed hull mesh (`curf.complex_scene.mesh`) placed by a kinematics
model. This page covers the kinematics that move ships (tracks, prescribed oscillation and
wave-driven seakeeping), and the interaction of ships with the sea: hull–sea and ship–ship
bounces in `curf.complex_scene.scene_sbr`, shadowing, and sea clutter that knows where the
hulls are. The ray-tracing method itself (discovery, PO exit integrals, Fresnel transport) is on
[complex-scene-scattering.md](complex-scene-scattering.md); the sea on
[ocean-surface.md](ocean-surface.md); sea clutter on [sea-clutter.md](sea-clutter.md); ship
wakes on [wake.md](wake.md).

```mermaid
flowchart LR
  sea[sea<br/>curf.ocean_surface.sea or<br/>curf.ocean_surface.components]
  track[curf.simulation.platform.track] --> keep[curf.simulation.platform.seakeeping]
  sea --> keep
  keep --> mesh[curf.complex_scene.mesh]
  mesh --> sbr[curf.complex_scene.scene_sbr]
  sea -->|surface slot| sbr
  mesh -->|hulls slot| clutter[curf.sea_clutter.ocean]
  sea -->|sea slot| clutter
```

## What is modeled

**Rigid six-degree-of-freedom bodies.** Every kinematics model is an `IKinematics` that returns,
per query time, the body position (m), velocity (m/s), body-to-scene attitude (Hamilton
quaternion [w, x, y, z]) and scene-frame angular velocity (rad/s). Body axes: x toward the bow,
y to port, z up. Heading is counterclockwise from scene +x. Roll is about body x (positive raises
port), pitch about body y (positive puts the bow down), Euler order yaw, pitch, roll (Z-Y-X). A
mesh's `body.rotation_center_m` (mesh coordinates) is the body origin. Every carrier a moving
mesh emits carries the rigid velocity v + ω × r of its point.

**Prescribed motion** (`src/simulation/builtin/radio/motion_laws.hpp`):

- `curf.simulation.platform.track`: `stationary`, `constant_velocity`, `constant_turn_rate` (circular
  arc) or `serpentine` (sinusoidal lateral offset) in the horizontal plane at constant z; the
  body yaw follows the course.
- `curf.simulation.platform.oscillation`: sums of sinusoids on surge, sway, heave (m) and roll, pitch,
  yaw (rad), added to a bound base model.
- `curf.simulation.platform.linear` and `curf.simulation.platform.sampled` (pose tables) also serve as ship
  kinematics.

**Wave-driven motion: `curf.simulation.platform.seakeeping`**
(`src/simulator/plugins/simulation/radio/seakeeping.{hpp,cpp}`, `seakeeping_waves.{hpp,cu}`). It wraps a
base model (normally a track, which gives speed and heading) and adds the response of the hull
to the waves of the bound sea. It has two methods:

- `wave_follower` (default): heave, roll and pitch as three damped single-degree-of-freedom
  modes. The forcing of each mode is the waterplane-averaged elevation (heave) or slope (roll,
  pitch) of each linear wave component, reduced with depth by Smith factors, evaluated at the
  waterplane center at the encounter frequency. Surge, sway and yaw come from the base.
- `rao`: six degrees of freedom from a response amplitude operator (RAO) table in a JSON file,
  summed over the wave components at the encounter phase. No mode is integrated.

The forcing comes from the sea's linear wave components (`IWaveComponents`), so the sea must
list them: `curf.ocean_surface.sea` (its first-order waves in label space) or
`curf.ocean_surface.components` (an explicit list). The FFT sea's choppy displacement and its
second-order waves are not in the components; the hull follows the linear Eulerian sea at the
waterplane center. The whole response is computed at prepare: the sea under the hull is summed
on the GPU over the run plus a spin-up, copied to the host once, and integrated in FP64 into a
table of the six degrees of freedom and their rates at `step_s`. `pose()` interpolates the
table and composes it onto the base pose; no per-block device work or copy follows. The pose
is that of the center of gravity; a mesh on a seakeeping model must have
`body.rotation_center_m` equal to `hull.center_of_gravity_m` within 10⁻⁹ m per axis, or it is
refused.

**Ships on the sea** (`curf.complex_scene.scene_sbr` with its `surface` slot bound to the sea;
`src/simulator/plugins/complex_scene/`):

- **One scene per transmit row.** Every mesh is posed at the row's time, and the resolved sea
  is a fixed-topology triangulated patch of its label lattice (`surface_patch.spacing_m`,
  default the surface model's preferred spacing, else 0.5 m), sampled below k_max = π/spacing
  and moved by the sea's displacement and
  elevation. Patches follow the ships: each covers the ships' footprint plus the reach to the
  farthest specular point at the run's lowest grazing angle, plus margins; overlapping patches
  merge. Vertex positions and orbital velocities are sampled every `update_s` (default T_min/50,
  T_min the period of the highest resolved wave present) and interpolated linearly, or at every
  pulse with `sample_every_pulse`.
- **Bounces between objects.** Ray discovery runs over all ships and the sea patch at once, so a
  path may go hull → sea → hull, hull → hull (ship to ship) and so on, up to `max_bounces`.
  Paths are evaluated exactly at every row with every face at its row pose.
- **Occlusion and shadowing.** Every leg is traced through the whole posed scene: a ship can
  shadow its neighbor, wave crests can hide the hull at low grazing, and hull faces below the
  water surface are hidden by the sea faces.
- **Sea reflection.** A sea face reflects with the vector Fresnel coefficients of sea water
  (Meissner–Wentz permittivity at `sea_temperature_c` and `salinity_psu`) times a coherent
  roughness reduction for the waves finer than the patch: Miller–Brown (default) or Ament, with
  σ_h from the sea's spectral moments over [k_max, 1000 k_max). The incoherent (diffuse) part of
  the sea's reflection is not modeled here.
- **Ownership.** Sea faces never emit PO carriers on their own, and discovered sequences made of
  sea faces only are dropped: sea clutter owns those returns. A path that contains a sea face
  before its exit face is evaluated in its reciprocal order when that order puts fewer sea faces
  before the exit.
- **Doppler.** Each path's carrier velocity makes its range rate half the exact rate of change of
  the path length, summed over every bounce point's velocity (rigid v + ω × r on hulls,
  interpolated orbital velocity on sea vertices).

**Sea clutter that knows the hulls** (`curf.sea_clutter.ocean`, optional repeated `hulls`
slot; `src/simulation/sea_clutter/hulls/hull_masks.{hpp,cpp}`): per clutter patch and transmit row,
the segment from the patch's displaced surface point to the row's transmitter position is traced
against the hulls posed at the transmit time. A patch inside a closed hull always meets a hull on
the way out, so one occlusion test covers both masking (patch inside a hull) and shadowing
(patch behind a hull). A hidden patch's carriers and breaker are written with amplitude 0 and
nothing else changes: its per-patch state (speckle, modulation, breakers) advances as without
hulls (`src/simulation/sea_clutter/mechanism/patch_kernels.hpp`). Without the complex-scene tracer (no OptiX
build) a bound hull is refused.

**One sea.** If a hull's seakeeping binds a sea and `scene_sbr` or sea clutter also binds one,
they must be the same model (a wake layer counts as its base sea); otherwise prepare refuses the
run (`src/simulator/plugins/complex_scene/stage/scene_mechanism.cpp`,
`src/simulation/sea_clutter/hulls/hull_masks.cpp`). Seakeeping refuses a layer such as a wake as its
sea, so the wake never moves the hull.

**Closed hulls.** With a sea bound, every hull mesh must be closed (no edge used by exactly one
face); the prepare check reports the open-edge count. The sea patch is not cut at the hull.

**Monte Carlo behavior.** The scene uses one realization of the sea per run, set by the sea's
seed. A single run is one sample of the ensemble; nothing averages over sea realizations inside
a run. The coherent roughness factor (Miller–Brown or Ament) is applied only for the unresolved
sub-patch waves. For the resolved waves, the mean over many seeds and times of the hull–sea
coherent field converges to the Ament factor exp(−2x²), not to Miller–Brown
(`ship_sea.sea.montecarlo`).

## What is not modeled

- Wave-induced surge, sway and yaw in `wave_follower` (they come from the base track).
- Hydrostatics or hydrodynamics from the mesh: natural periods, damping and the heave added-mass
  fraction are inputs or fixed estimates, not computed from the hull.
- Nonlinear response, large-angle stability, slamming, green water.
- Diffraction and radiation of waves by the hull, the ship's own waves (see [wake.md](wake.md)
  for Kelvin waves, which do not feed back on motion), and hydrodynamic interaction between
  ships. Each ship responds to the undisturbed sea.
- The change of the forcing weights with yaw rate (the forcing rates are exact on a straight
  track only).
- The incoherent part of the sea reflection on hull–sea paths, and sea Bragg scattering carried
  by the hull (diffuse-via-sea multipath).
- Spray, and the sea patch cut at the waterline.
- Bistatic hull–sea geometry: `scene_sbr` is monostatic.

## Equations

### Base tracks

`TrackLaw::evaluate` (`src/simulation/builtin/radio/motion_laws.hpp`), with $\mathbf p_0$ the
position and $\psi_0$ the heading at the reference epoch:

```math
\text{constant turn rate:}\quad \mathbf p(t) = \mathbf p_0 + U t\,\operatorname{sinc}\!\left(\tfrac{\dot\psi t}{2}\right)\begin{pmatrix}\cos(\psi_0 + \dot\psi t/2)\\ \sin(\psi_0 + \dot\psi t/2)\end{pmatrix},\qquad \psi(t) = \psi_0 + \dot\psi t
```

```math
\text{serpentine:}\quad s = Ut,\quad \ell(t) = A\big(\sin(\kappa s + \varphi) - \sin\varphi\big),\quad
\psi(t) = \psi_0 + \operatorname{atan2}(A\kappa U\cos(\kappa s + \varphi),\, U)
```

- $U$: speed, m/s; $\dot\psi$: turn rate, rad/s; $A$: lateral amplitude, m; $\kappa = 2\pi/\lambda_s$
  with $\lambda_s$ the wavelength, rad/m; $\varphi$: phase, rad; $\ell$: lateral offset, m, applied
  across the base heading.

### Composition with a base pose

`OscillationLaw::compose` (`motion_laws.hpp`), used by `oscillation` and `seakeeping`, with
$\mathbf d$ = (surge, sway, heave) in m and $(\psi, \theta, \phi)$ = (yaw, pitch, roll) in rad:

```math
\mathbf p = \mathbf p_b + R_b\mathbf d,\quad
\mathbf v = \mathbf v_b + \boldsymbol\omega_b\times R_b\mathbf d + R_b\dot{\mathbf d},\quad
q = q_b\, q_z(\psi)\, q_y(\theta)\, q_x(\phi),\quad
\boldsymbol\omega = \boldsymbol\omega_b + R_b\,\boldsymbol\omega_\text{Euler}(\psi,\theta;\dot\psi,\dot\theta,\dot\phi)
```

- Subscript b: the base pose; $R_b$: base attitude matrix; $q$: Hamilton quaternions.

### Wave forcing (wave follower)

Each sea component j has wave vector $\mathbf k_j$ (rad/m), frequency $\omega_j$ (rad/s) and
complex amplitude $c_j$ (m) under the $e^{-i\omega t}$ convention
(`coefficients`, `src/simulation/builtin/radio/seakeeping_waves.cu`). At a table row with
waterplane center $\mathbf x_c$, base velocity $\mathbf V$ and heading $\psi$:

```math
e_j(t) = c_j\,e^{i(\mathbf k_j\cdot\mathbf x_c - \omega_j t)},\qquad
\omega_{e,j} = \omega_j - \mathbf V\cdot\mathbf k_j,\qquad
a = k_l\frac{L}{2},\quad b = k_t\frac{B}{2}
```

```math
W_\text{heave} = \overline{e^{i(au+bv)}}\;e^{-kT},\qquad
W_\text{roll} = \frac{s_v}{B/2}\,e^{-kT/2},\qquad
W_\text{pitch} = -\frac{s_u}{L/2}\,e^{-kT/2}
```

```math
f_m(t) = \operatorname{Re}\sum_j W_{m,j}\,e_j(t),\qquad \dot f_m(t) = \operatorname{Re}\sum_j(-i\omega_{e,j})W_{m,j}\,e_j(t)
```

- $k_l$, $k_t$: wavenumber components along and across the heading, rad/m; $k = |\mathbf k|$.
- $L$, $B$, $T$: `hull.length_m`, `beam_m`, `draft_m`, m.
- The overline is the waterplane rule's mean over Gauss–Legendre nodes $(u, v)$ on the unit
  rectangle, or on the ellipse mapped as $v \to \sqrt{1-u^2}\,v$ with weights $\sqrt{1-u^2}$;
  $s_u$, $s_v$: the rule's least-squares plane slopes of $e^{i(au+bv)}$ in u and v.
- $e^{-kT}$, $e^{-kT/2}$: Smith depth factors. Components with $k \ge 2\ln(10^9)/T$ are not
  requested; components with $|\omega_e| > \pi/\Delta t$ (the table's Nyquist frequency) are left
  out at that row.
- $f_m$: forcing of mode m (m for heave, rad for roll and pitch).

### Mode response

The modes (`build_table`, `mode_step`, `src/simulator/plugins/simulation/radio/seakeeping.cpp`):

```math
\ddot q_\text{heave} + 2\zeta\omega_n\dot q_\text{heave} + \omega_n^2 q_\text{heave} = \omega_n^2 f + 2\zeta\omega_n\dot f + \alpha\ddot f,\qquad
\ddot q_\text{angle} + 2\zeta\omega_n\dot q_\text{angle} + \omega_n^2 q_\text{angle} = \omega_n^2 f
```

- $q$: heave (m), roll or pitch (rad); $\omega_n = 2\pi/T_n$ with $T_n$ the natural period, rad/s;
  $\zeta$: damping ratio in (0, 1); $\alpha$ = 0.5: heave added-mass fraction (fixed).

Steady state per component, used to start the integration (`coefficients`, steady response):

```math
H_\text{heave} = \frac{\omega_n^2 - \alpha\omega_e^2 - 2i\zeta\omega_n\omega_e}{\omega_n^2 - \omega_e^2 - 2i\zeta\omega_n\omega_e},\qquad
H_\text{angle} = \frac{\omega_n^2}{\omega_n^2 - \omega_e^2 - 2i\zeta\omega_n\omega_e}
```

Between table rows the forcing is the cubic Hermite of $(f, \dot f)$ at both rows, and each row
step is the exact solution for that forcing: the matrix exponential of the 6 × 6 system of the
state and the forcing's Taylor coefficients (scaling and squaring, 24 Taylor terms). The table
starts a spin-up of $\max(5, 1.1/\zeta_\text{min})\,T_\text{max}$ before the first transmission
heard, so the start transient has decayed by at least $e^{-2\pi\cdot 1.1} \approx 10^{-3}$.

Natural periods from metacentric heights (`read_hull`), when `gm_t_m` and `gm_l_m` replace
`natural_periods_s`:

```math
T_\text{heave} = 2\pi\sqrt{\frac{2T}{g}},\qquad
T_\text{roll} = \frac{2\pi\cdot 0.35\,B}{\sqrt{g\,GM_T}},\qquad
T_\text{pitch} = 2\pi\cdot 0.25\,L\sqrt{\frac{2}{g\,GM_L}}
```

- $GM_T$, $GM_L$: transverse and longitudinal metacentric heights, m; $g$ = 9.80665 m/s². These
  are estimates (box-hull heave with added mass equal to the mass, roll gyradius 0.35 B, pitch
  gyradius 0.25 L with added inertia equal to the inertia).

### RAO response

```math
\xi_m(t) = \operatorname{Re}\sum_j \mathrm{RAO}_m(\omega_j, \mu_j, |\mathbf V|)\;c_j\,e^{i(\mathbf k_j\cdot\mathbf x_c - \omega_j t)},\qquad
\mu_j = \operatorname{atan2}(k_t, k_l)\in[0°, 360°)
```

- $\xi_m$: DOF m (surge, sway, heave in m; roll, pitch, yaw in rad); RAO in m/m or rad/m.
- $\omega_j$ is the component's scene-frame frequency. Frequency and speed are interpolated
  linearly (speed held at the ends), heading linearly and periodically; below the lowest table
  frequency the RAO is held and above the highest it is 0. A file in the $e^{+i\omega t}$
  convention has its phases negated on reading (`read_rao_table`).

The response rate includes the derivative of the wave phase and the change in
the complex RAO with relative heading and horizontal speed. At an interpolation
cell boundary, the rate uses the slope in the direction of motion. Speed held
outside the table has zero slope. The base pose supplies the heading rate
through its angular velocity. Differences of the base speeds at adjacent
response-table rows give the speed rate.

### Pose interpolation

`SeakeepingMotion::pose` interpolates each DOF by the cubic Hermite of the tabulated values
$q_i$ and rates $\dot q_i$ on the bracketing rows ($s$ the fraction of the step $h$):

```math
q(s) = h_{00}q_0 + h_{10}h\dot q_0 + h_{01}q_1 + h_{11}h\dot q_1
```

with the standard Hermite basis; the rate is the derivative of the same cubic. The angles are
interpolated and then composed.

### Sea reflection on hull–sea paths

`face_scale` (`src/simulation/complex_scene/sbr/sequence_math.hpp`):

```math
\rho_\text{MB} = e^{-2x^2} I_0(2x^2),\qquad \rho_\text{A} = e^{-2x^2},\qquad x = k\,\sigma_h\cos\theta,\qquad
\sigma_h = \sqrt{m_0[k_\text{max}, 1000\,k_\text{max})}
```

- $k$: radar wavenumber, rad/m; $\theta$: incidence angle from the face normal ($\cos\theta$ is
  the sine of the local grazing angle); $\sigma_h$: sub-patch height deviation, m, from the sea's
  elevation moment $m_0$ over the band (m²); $I_0$: modified Bessel function of order 0. The
  factor multiplies the vector Fresnel reflection of the face (`fresnel_coefficients`, same file)
  with the Meissner–Wentz sea-water permittivity.

### Path Doppler

From `SceneSbrSolver` (`src/simulation/complex_scene/sbr/scene_sbr.hpp`, `evaluate.hpp`):

```math
\dot L = \sum_k \mathbf v_k\cdot(\hat{\mathbf u}_{\text{in},k} - \hat{\mathbf u}_{\text{out},k}),\qquad
\mathbf v_\text{carrier} = \frac{\dot L}{2}\,\widehat{(\mathbf x_\text{exit} - \mathbf x_\text{radar})}
```

- $\dot L$: rate of the two-way path length, m/s; $\mathbf v_k$: velocity of bounce point k, m/s;
  $\hat{\mathbf u}$: unit leg directions into and out of the bounce.

### Clutter masking and shadowing

A clutter patch p is hidden at transmit row r when the segment from its displaced surface point
$\mathbf x_p(t_r)$ to the transmitter position $\mathbf x_\text{tx}(t_r)$ meets any hull posed at
$t_r$ (`HullMasks::classify`, `src/simulation/sea_clutter/hulls/hull_masks.cpp`; the segment rays
in `hull_kernels.cu`). With diagnostics
on, crossings along the same segment are counted per connected closed part: an odd count means
masked, none means shadowed, and an unreliable count is reported as undetermined.

## Sources

1. A. R. Miller, R. M. Brown and E. Vegh, "New derivation for the rough-surface reflection
   coefficient and for the distribution of sea-wave elevations," *IEE Proceedings H* 131(2),
   114–116, 1984: the coherent reduction $e^{-2x^2}I_0(2x^2)$ of `face_scale` (named
   Miller–Brown in `sequence_math.hpp`; no equation number used).
2. W. S. Ament, "Toward a theory of reflection by a rough surface," *Proceedings of the IRE*
   41(1), 142–146, 1953: the coherent reduction $e^{-2x^2}$ of `face_scale` (no equation number
   used).
3. T. Meissner and F. J. Wentz, "The complex dielectric constant of pure and sea water from
   microwave satellite observations," *IEEE Transactions on Geoscience and Remote Sensing* 42(9),
   1836–1849, 2004, with the update of $\varepsilon_s$ and $\nu_1$ in Appendix A of T. Meissner
   and F. J. Wentz, "The emissivity of the ocean surface between 6 and 90 GHz over a large range
   of wind speeds and Earth incidence angles," *IEEE Transactions on Geoscience and Remote
   Sensing* 50(8), 3004–3026, 2012: the double-Debye sea-water permittivity of
   `include/curf/simulation/environment/sea_surface/sea_water_permittivity.hpp`.

## Parameters

`curf.simulation.platform.seakeeping`, key for key with `curf-run --describe
curf.simulation.platform.seakeeping`. Ranges not in the schema come from
`src/simulator/plugins/simulation/radio/seakeeping.cpp` (`read_hull`, the constructor and `read_rao_table`).
Slots: `base` (`IKinematics`), `sea` (`IEnvironmentModel` that also lists its waves; not a layer),
`timeline` (`ITimeline`, bounded).

| Name | Type | Unit | Default | Valid range | Effect |
|---|---|---|---|---|---|
| `entity_id` | integer | – | 1 | ≥ 1 | ID of the moving body |
| `method` | string | – | `wave_follower` | `wave_follower`, `rao` | response method |
| `hull.length_m` | number | m | required | > 0 | waterplane length L |
| `hull.beam_m` | number | m | required | > 0 | waterplane beam B |
| `hull.draft_m` | number | m | required | > 0 | draft T (Smith factors) |
| `hull.center_of_gravity_m` | array of 3 numbers | m | required | – | center of gravity in mesh coordinates; the pose's point and the waterplane center |
| `hull.natural_periods_s.heave`, `.roll`, `.pitch` | number | s | – | > 0 | natural periods; exactly one of this object or the GM pair |
| `hull.gm_t_m` | number | m | – | > 0; with `gm_l_m` | transverse GM; periods from the estimates above |
| `hull.gm_l_m` | number | m | – | > 0; with `gm_t_m` | longitudinal GM |
| `hull.damping_ratio.heave`, `.roll`, `.pitch` | number | – | required | (0, 1) | modal damping ratios |
| `hull.waterplane.shape` | string | – | `rectangle` | `rectangle`, `ellipse` | waterplane outline |
| `hull.waterplane.points` | array of 2 integers | – | [64, 16] | each 2..512 | Gauss–Legendre nodes along the length, across the beam |
| `rao_path` | string | – | – | method `rao` only, then required | `curf.rao` version 1 JSON file |
| `step_s` | number | s | 0.05 | > 0; table ≤ 2²² rows | response table step |
| `diagnostics` | boolean | – | false | – | logs one summary line of the table |

The `damping_ratio` and the waterplane apply to `wave_follower`; `rao` uses the table only. The
RAO file holds `format: curf.rao`, `version: 1`, `reference: rotation_center`,
`time_convention` (`exp(-i omega t)` or `exp(+i omega t)`), `frequency_rad_s` (> 0, strictly
increasing), `heading_deg` (relative heading, 180° head seas, span < 360°), optional `speed_m_s`
(≥ 0), and `dofs` mapping any of surge, sway, heave (`units: m/m`) and roll, pitch, yaw
(`units: rad/m`) to `amplitude` and `phase_deg` arrays [speed][heading][frequency] (or
[heading][frequency]).

The parameters of `curf.simulation.platform.track` and `curf.simulation.platform.oscillation` are on
[docs/reference/simulation/plugins/simulation.md](../../../reference/simulation/plugins/simulation.md); the `surface_patch` block of `scene_sbr` is on
[docs/reference/simulation/plugins/complex_scene.md](../../../reference/simulation/plugins/complex_scene.md); the `hulls` slot of sea clutter on
[docs/reference/simulation/plugins/sea_clutter.md](../../../reference/simulation/plugins/sea_clutter.md).

## Validated range and results

Each test below asserts the listed pass criterion. The pipeline tests compare against closed
forms and references written in the test (not taken from the plug-ins). The pass criterion
column gives the threshold the test asserts, read from the test source
(`tests/ship_sea/test_scene_sbr.py`, `test_sea.py`, `sea_cases.py`, `test_seakeeping.py`); it
is a bound, not a measured value. The tests print no measured error (pytest runs with `-q`),
except the Monte Carlo summary below. "Budget" means a per-time tolerance that the test derives
from the case (FP32 storage, the sea's sample accuracy, the table interpolation bound), with no
single number.

| What | Check | Pass criterion | Test |
|---|---|---|---|
| Track and oscillation laws | stationary, constant velocity, turn, turn limit, serpentine; oscillation identity, roll and pitch signs, heave, combined; slerp angular velocity of pose tables | closed forms | `kinematics.*` |
| Rigid carriers | every carrier moves with v + ω × r; point targets ride their body; a rolling mesh matches equivalent moving points | closed forms | `physics.pipeline.ship_motion` |
| Rolling mast in SAR | a point and a trihedral on a rolling hull shift in azimuth and smear at the roll extreme as predicted in closed form | closed forms | `physics.pipeline.ship_motion` |
| Wave follower against a stored host reference | Wigley hull and the container feeder, sea states 3 and 5, head and beam seas, the moored feeder in swell | budget | `ship_sea.seakeeping.parity` |
| Regular wave | steady response at the encounter frequency at five relative headings with forward speed, moored and under way, against the closed form | budget | `ship_sea.seakeeping.regular` |
| Coarse table | `step_s` 0.2 s against the same closed form | budget including the interpolation bound h²/8 | `ship_sea.seakeeping.interpolation` |
| RAO method | six DOFs, the speed axis and both time conventions give the closed-form sum at table nodes | budget; the RAO sum within 10⁻⁶ of the absolute modal sum, plus storage rounding | `ship_sea.seakeeping.rao` |
| Wigley model, Fn 0.3, head seas | closed form; measured RAOs against the Gerritsma experiment (report only, no pass criterion) | budget | `ship_sea.seakeeping.wigley` |
| Flat sea | no components give the base pose | position 10⁻⁹ m, attitude 10⁻¹² rad, angular velocity exactly 0 | `ship_sea.seakeeping.flat` |
| Ship–ship shadowing | rows where one mesh hides another keep only the visible mesh; visible rows equal the separate runs | raw IQ within 10⁻⁵ of the reference run's peak | `ship_sea.scene_sbr.shadow` |
| Hull–sea on a calm sea | coherent field of a wall, a stepped hull and a vertical-fold corner (a trihedral with the sea) against image theory with Meissner–Wentz Fresnel, H and V, at 30° and 10° grazing | field 10⁻² relative; carrier range 10⁻⁴ m | `ship_sea.sea.calm` |
| Sea water | reported permittivity against Meissner–Wentz; a 5 °C / 30 psu sea against the default | 10⁻¹² relative | `ship_sea.sea.seawater` |
| Sub-patch roughness | rough over calm per carrier equals Miller–Brown (default) or Ament of the configured σ_h | grazing spread of the sea points + 2 × 10⁻⁶; σ_h 10⁻¹² relative | `ship_sea.sea.roughness` |
| Resolved-sea ensemble | mean over 32 seeds × 32 times of the wall–sea dihedral's coherent field against the Ament factor | 4 standard errors + 0.01 | `ship_sea.sea.montecarlo` |
| Ownership | a box under a steep wave gives no lit carrier (its faces are under water, and the sea-only dihedrals belong to sea clutter); the sea adds no PO columns | exact | `ship_sea.sea.ownership` |
| Refusals | an open hull with a sea, specular points beyond `max_extent_m`, and two different seas are refused | refusal | `ship_sea.sea.refusals` |
| Path Doppler | path range rate of two independently moving meshes and of an oscillating dihedral against the exact path-length rate | 2 × 10⁻³ m/s | `ship_sea.scene_sbr.doppler` |
| Rotation center | a mesh whose `body.rotation_center_m` differs from the center of gravity is refused; the matching mesh runs | refusal | `ship_sea.seakeeping.rotation_center` |
| Clutter masking and shadowing | patches inside hulls and behind hulls are zero; clear patches are bitwise unchanged; masks follow a moving hull | exact | `ship_sea.clutter.masking`, `ship_sea.clutter.shadowing`, `ship_sea.clutter.moving` |
| One sea with a wake | seakeeping refuses a wake as its sea | refusal | `wake.seakeeping.refuses_wake` |

The Monte Carlo check (`ship_sea.sea.montecarlo`, from the summary each case writes): the
measured coherent factor ρ over 32 seeds × 32 times of a resolved Gaussian sea, against Ament
and Miller–Brown at the same x = kσ_h sin ψ.

| Case (x, band, polarization) | Measured ρ | Ament | Miller–Brown | Tolerance (4 SE + 0.01) |
|---|---|---|---|---|
| 0.5, X, HH | 0.595 | 0.607 | 0.645 | 0.068 |
| 1.0, C, VV | 0.136 | 0.135 | 0.309 | 0.098 |

## Limits

- **Wave follower is a reduced model.** Three uncoupled modes with input periods and damping;
  α = 0.5 fixed for heave; no coupling between heave and pitch; no surge, sway or yaw response.
- **GM-derived periods are estimates** with fixed gyradii; give `natural_periods_s` when they are
  known.
- **Linear sea under the hull.** Choppy displacement and second-order waves of the FFT sea do not
  force the hull.
- **Straight-track forcing rates.** On a turning base, the forcing rates omit the change of the
  weights with yaw rate; the turning mismatch at the start decays during the spin-up.
- **Open-ended runs are refused**: the response table needs the last receive window. The table is
  limited to 2²² rows (`work_limit` otherwise; increase `step_s`).
- **Seakeeping needs `IWaveComponents`.** A sea without a component list is refused at bind.
- **Closed hulls** are required with a sea in `scene_sbr` and for sea-clutter `hulls`.
- **Coherent sea reflection only.** Hull–sea paths carry the coherent reflection reduced by
  Miller–Brown or Ament; the incoherent part is dropped.
- **One realization per run.** Ensemble statistics need several runs with different sea seeds.
- **Undetermined clutter rows.** Touching closed parts, and grazing, vertex or silhouette hits,
  make a clutter patch-row undetermined in the diagnostics split; it is still hidden.
- See [limitations.md](../../../reference/simulation/limitations.md) for the list across the SDK.

## Tests

`kinematics.*`; `physics.pipeline.kinematics`, `physics.pipeline.ship_motion`;
`ship_sea.scene_sbr.*` (scene_sbr over several meshes: split, parity, shadow, Doppler, determinism,
capacity, anchors, diagnostics); `ship_sea.sea.*` (the sea in scene_sbr: calm, sea water,
roughness, Monte Carlo, motion, anchoring, ownership, refusals, determinism, extent, FFT sea);
`ship_sea.seakeeping.*` (seakeeping: parity, regular, interpolation, RAO, Wigley, flat, determinism,
diagnostics, refusals, rotation center, and the `components_*` checks of
`curf.ocean_surface.components`, `seakeeping_open_ended`); `ship_sea.clutter.*` (clutter with hulls);
`wake.seakeeping.*`, `wake.one_sea.*`. How to run a named test is in
[the testing guide](../../../../tests/README.md).
