<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Antennas, propagation, target RCS and receiver noise

This page states the radio models between the transmitter and the receiver input: the
built-in antenna patterns and their polarization, the propagation models, the point-target
RCS fluctuation model and the receiver thermal noise with system loss. All of them are
registered by the simulation plug-in (`libcurf_simulation_plugin.so`); registration,
slots and ports are on [the simulation plug-in page](../../../reference/simulation/plugins/simulation.md). The shared
math headers they use (rotations, polarization basis, aperture, Friis direct path) are in
the `cuRF::radio` library, which registers no model types; see
[radio](../../../reference/simulation/radio-library.md). How projected carriers become samples (delay,
Doppler, waveform, summation) is on [signal synthesis](signal-synthesis.md). The receive
chain after the noise (gate, gain, IQ imbalance, STC, filter, ADC and the rest) is on
[receiver hardware](receiver-hardware.md). Frames and sign conventions are on
[conventions](../../../reference/simulation/conventions.md).

| Model type | Interface | Kind of model |
|---|---|---|
| `curf.simulation.antenna.isotropic` | `IAntennaPattern` 1.0 | Isotropic, H only |
| `curf.simulation.antenna.analytic` | `IAntennaPattern` 1.0 | Gaussian, sinc or cos^n voltage pattern, H only |
| `curf.simulation.antenna.polarized` | `IAntennaPattern` 1.0 | Isotropic, Gaussian, sinc or cos^n pattern times a Jones vector |
| `curf.simulation.antenna.table` | `IAntennaPattern` 1.0 | Complex H/V azimuth/elevation table |
| `curf.simulation.propagation.vacuum` | `IPropagation` 1.0 | No loss |
| `curf.simulation.propagation.constant_loss` | `IPropagation` 1.0 | One constant power-loss ratio |
| `curf.simulation.rcs.swerling` | `IRcsModel` 1.2 | Swerling 0 to 4 power fluctuation |
| `curf.simulation.rcs.forward_scatter` | `IRcsModel` 1.2 | Forward-scatter lobe on a bound base RCS model ([bistatic](bistatic.md)) |
| `curf.simulation.receiver.thermal_noise` | `IReceiverEffect` 1.0 | System loss, then complex Gaussian receiver noise |

## What is modeled

**Link budget.** A point echo arrives at the receiver input in $\sqrt{\mathrm{W}}$ with the
two-leg radar equation: transmit power and transmitter loss, the complex transmit and
receive antenna fields, the receive aperture $\lambda/\sqrt{4\pi}$, the target's
$\sqrt{\sigma}$ times its complex coefficient, spherical spreading on each leg, the
propagation loss and the receiver system loss. Each factor is applied once by one owner:

| Factor | Applied by |
|---|---|
| $\sqrt{\sigma}$ times the target coefficient | the scattering mechanism (`curf.simulation.scattering.points`) with the bound `IRcsModel` |
| Both antenna fields and $\lambda/\sqrt{4\pi}$ | the per-carrier step of `curf.simulation.stage.scatter` |
| Propagation loss | the bound `IPropagation`, inside the same per-carrier step |
| $\sqrt{P_t/L_{tx}}$ and $1/(4\pi R_t R_r)$ | `curf.simulation.stage.synthesize` |
| $1/\sqrt{L_{sys}}$ and receiver noise | `curf.simulation.receiver.thermal_noise` in `curf.simulation.stage.receive` |

**Antennas.** Every antenna returns the complex far-field voltage (amplitude
$\sqrt{\text{power gain}}$) toward each carrier on the H/V basis of that direction in the
platform body frame. The scatter stage evaluates the transmit antenna toward the scatterer
from the transmitter pose and the receive antenna toward the scatterer from the receive
pose of the window, for every carrier and transmission. Built-in and plug-in antennas take
the same path through `IAntennaPattern::field`.

- Isotropic: constant voltage in every direction, H only.
- Analytic: a separable voltage pattern about the pattern $+x$ axis (Gaussian with full
  one-way half-power beamwidths, signed sinc with first-null half-angles, or cos^n with
  voltage exponents), zero in the back hemisphere, H only. A negative sinc sidelobe is a
  phase reversal and is kept.
- Polarized: the isotropic or analytic voltage times a fixed unit Jones vector (H, V, right
  or left circular, slant linear or an explicit complex pair).
- Table: complex H and V fields on an azimuth/elevation grid of 2 to 4096 nodes per axis,
  interpolated bilinearly in real and imaginary parts, with a constant field outside the
  grid and no hemisphere cut.
- A `pattern_to_body` unit quaternion mounts an analytic, polarized or table pattern on the
  body (the isotropic type has no such parameter). A mount that rolls or
  pitches a scalar pattern gives a cross-polar V component and makes the antenna polarized.

**Polarization.** With two scalar antennas the projected coefficient is
$a\,F^{tx}_H F^{rx}_H$: the HH channel. When either antenna is polarized, both fields are
rotated into the scene and the coefficient is $\mathbf{r}^T S\,\mathbf{t}$ with no complex
conjugate (reciprocal convention). A scalar target coefficient uses the scene-frame dot
product $a\,(\mathbf{r}\cdot\mathbf{t})$. A diagonal, symmetric or full scattering matrix
is projected on the backscatter-alignment (BSA) basis of the transmit look.

**Propagation.** `vacuum` adds nothing. `constant_loss` applies one constant one-way power
loss $L_{prop} \ge 1$ on each leg, so every echo carrier's power is divided by $L_{prop}^2$.

**Direct path.** With `direct_path: true` on `curf.simulation.stage.synthesize`, the transmitter
reaches each receive channel by the one-leg Friis law with the co-polar product
$F^{tx}_H F^{rx}_H$ of two scalar antennas bound to that stage.

**Target RCS fluctuation.** `curf.simulation.rcs.swerling` multiplies each target's nominal
RCS by a unit-mean power factor: 1 (Swerling 0), exponential (Swerling 1 and 2) or
chi-square with four degrees of freedom normalized to unit mean (Swerling 3 and 4).
Swerling 1 and 3 draw once per target and collection; Swerling 2 and 4 draw once per
target and transmission. Draws are counter-based: they depend only on the seed, the target
ID, the collection ID and the transmission ID, never on block splits or query order.

**Receiver noise and system loss.** `curf.simulation.receiver.thermal_noise` scales the incoming
signal by $1/\sqrt{L_{sys}}$ and then adds circular complex Gaussian noise of power
$kTFB$ (mode `hardware`) or a given RMS (mode `rms`). The noise enters after the loss, so
the loss lowers the SNR by $L_{sys}$ once. Noise draws are keyed by the window's nominal
transmission ID, the channel and the sample index under the run's RNG key, so block splits
do not change them. The effect records the noise power and, in the time domains, the
bandwidth used in the stream's signal description.

## What is not modeled

- Frequency-dependent patterns. Every built-in pattern is the same at every carrier
  frequency; beamwidths are fixed angles. The table antenna's `reference_frequency_hz` is
  checked and stored but not used.
- Electronic steering. No built-in antenna reads the beam command ID.
- Phase-center offsets. The table antenna requires `phase_center_body_m: [0, 0, 0]`; the
  other patterns have their phase center at the platform origin.
- Per-element receive patterns. In the scatter stage all receive channels share one
  receive field per carrier, evaluated from the window's receive position; array channel
  phases are added by synthesis.
- Near field, mutual coupling, radome effects and antenna noise temperature.
- Range- or frequency-dependent atmospheric attenuation, rain, refraction, ducting,
  ionospheric effects and Faraday rotation. `constant_loss` is one number for every
  carrier.
- Multipath and ground reflection in the propagation model. An `IPropagation` that
  declares `kAddsCarriers` is refused.
- Propagation loss on the direct path. The direct path uses the Friis law and the
  transmitter loss only; the bound `IPropagation` does not act on it.
- Polarized antennas in bistatic geometry.
- RCS fluctuation models other than Swerling 0 to 4 (for example K-distributed or
  aspect-dependent RCS); the forward-scatter lobe is on [bistatic](bistatic.md).
- Colored receiver noise, phase noise and receiver nonlinearity. Band limiting and
  quantization are on [receiver hardware](receiver-hardware.md).

## Equations

### Received echo of one point target

The sample amplitude of one point echo, before delay, Doppler and the waveform envelope:

```math
s = \sqrt{\frac{P_t}{L_{tx}}}\;
    \frac{\Pi\,\lambda/\sqrt{4\pi}}{4\pi R_t R_r}\;
    \frac{1}{L_{prop}}\;\frac{1}{\sqrt{L_{sys}}},
\qquad \lambda = \frac{c}{f_c}
```

- $s$: receiver-input sample amplitude, $\sqrt{\mathrm{W}}$.
- $P_t$: peak transmit power (timeline `peak_power_w`), W.
- $L_{tx}$: transmitter loss (timeline `tx_loss`), linear power ratio, $\ge 1$.
- $\Pi$: projected coefficient (below), $\sqrt{\mathrm{m}^2}$; contains $\sqrt{\sigma}$, the
  target coefficient and both antenna voltages.
- $\lambda$: carrier wavelength, m; $f_c$: carrier frequency of the transmission, Hz;
  $c = 299\,792\,458$ m/s.
- $R_t$, $R_r$: transmitter-to-scatterer and scatterer-to-receiver ranges, m.
- $L_{prop}$: `constant_loss` `one_way_power_loss` (1 for `vacuum`), the loss on each leg,
  linear power ratio.
- $L_{sys}$: `thermal_noise` `system_loss`, linear power ratio.

For two scalar antennas with power gains $G_t$, $G_r$ on boresight, $|s|^2 = P_t G_t G_r
\lambda^2 \sigma / ((4\pi)^3 R_t^2 R_r^2 L_{tx} L_{prop}^2 L_{sys})$. Implemented by
`projection_kernel` in `src/simulator/plugins/simulation/synthesis/carrier_link.cu` (with
`radio::propagation::with_aperture` in
`include/curf/simulation/radio/propagation_math.cuh`), `loss_kernel` in
`src/simulator/plugins/simulation/radio/propagation.cu`, `receive_scale` in
`src/simulation/builtin/radio/device_math.cuh` and `thermal_kernel` in
`src/simulator/plugins/simulation/receiver/effect_kernels.cu`.

The target's scalar scattering amplitude:

```math
a = (\gamma_r + j\gamma_i)\,\sqrt{\sigma_0\,u}
```

- $a$: scalar scattering amplitude, $\sqrt{\mathrm{m}^2}$.
- $\gamma_r + j\gamma_i$: the target's `coefficient` (default $1 + 0j$), dimensionless.
- $\sigma_0$: the target's nominal `rcs_sqm`, m².
- $u$: the RCS model's unit-mean power factor (Swerling, below), dimensionless.

Implemented by `point_carriers_kernel` in
`src/simulator/plugins/simulation/synthesis/scattering_kernels.cu`.

### Directions and the H/V basis

Each antenna sees the outward unit direction from its phase center to the scatterer in its
platform's body frame:

```math
\hat d_{tx} = q_{tx}^{-1}\,\frac{\mathbf{p} - \mathbf{x}_{tx}}{|\mathbf{p} - \mathbf{x}_{tx}|},
\qquad
\hat d_{rx} = q_{rx}^{-1}\,\frac{\mathbf{p} - \mathbf{x}_{rx}}{|\mathbf{p} - \mathbf{x}_{rx}|}
```

- $\hat d_{tx}$, $\hat d_{rx}$: body-frame unit directions, dimensionless.
- $\mathbf{p}$: scatterer position, m; $\mathbf{x}_{tx}$, $\mathbf{x}_{rx}$: transmit and
  receive positions of the transmission and its window, m (scene frame).
- $q_{tx}$, $q_{rx}$: body-to-scene attitude quaternions; $q^{-1}$ rotates scene vectors
  into the body frame.

Implemented by `direction_kernel` and `body_direction` in
`src/simulator/plugins/simulation/synthesis/carrier_link.cu`.

The H and V unit vectors of a unit direction $\hat d$:

```math
\hat h = \frac{\hat z \times \hat d}{|\hat z \times \hat d|}
       = \frac{(-d_y,\ d_x,\ 0)}{\sqrt{d_x^2 + d_y^2}}
\ \ (\hat h = +\hat y \text{ when } \hat d = \pm\hat z),
\qquad \hat v = \hat d \times \hat h
```

- $\hat h$, $\hat v$: horizontal and vertical unit vectors, dimensionless.
- $d_x, d_y$: components of $\hat d$ in the frame of evaluation.

Implemented by `radio::scalar::polarization_basis` in
`include/curf/simulation/radio/scalar_antenna_math.cuh`.

### Mounting

The pattern is defined in a pattern frame with boresight $+x$, azimuth toward $+y$ and
elevation above the $x$-$y$ plane. `pattern_to_body` is the unit quaternion $m$ that
rotates pattern-frame vectors into the body frame:

```math
\hat d_p = m^{-1}\hat d_b,\qquad
F^b_H = F^p_H\,(m\hat h_p\cdot\hat h_b) + F^p_V\,(m\hat v_p\cdot\hat h_b),\qquad
F^b_V = F^p_H\,(m\hat h_p\cdot\hat v_b) + F^p_V\,(m\hat v_p\cdot\hat v_b)
```

- $\hat d_b$, $\hat d_p$: direction in the body and pattern frames, dimensionless.
- $F^p_H$, $F^p_V$: pattern-frame field components, $\sqrt{\text{gain}}$ (dimensionless).
- $F^b_H$, $F^b_V$: body-frame field components returned by `field()`, dimensionless.
- $\hat h_p, \hat v_p$ and $\hat h_b, \hat v_b$: the H/V bases of $\hat d_p$ and $\hat d_b$.

With the identity mount the body and pattern bases coincide and no rotation is applied.
Implemented by `field_kernel` in `src/simulation/builtin/radio/antenna_field.cu`, with
`radio::scalar::rotate`. The antenna reports `kAntennaPolarized` when it is polarized or
table, or when $m$ has a nonzero $x$ or $y$ component (`Antenna::capabilities` in
`src/simulator/plugins/simulation/radio/antenna.cpp`).

### Scalar voltage patterns

With $\phi = \operatorname{atan2}(d_y, d_x)$ and
$\theta = \operatorname{atan2}(d_z, \sqrt{d_x^2 + d_y^2})$ of the pattern-frame direction:

```math
V(\hat d_p) =
\begin{cases}
\sqrt{G} & \text{isotropic}\\
0 & d_x \le 0 \text{ (analytic families)}\\
\sqrt{G}\,\exp\!\left(-2\ln 2\left[(\phi/\theta_{az})^2 + (\theta/\theta_{el})^2\right]\right) & \text{gaussian}\\
\sqrt{G}\,\operatorname{sinc}_\pi(\phi/\phi_{az})\,\operatorname{sinc}_\pi(\theta/\phi_{el}) & \text{sinc}\\
\sqrt{G}\,\cos^{n_{az}}\phi\,\cos^{n_{el}}\theta & \text{cos\_n}
\end{cases}
\qquad
\operatorname{sinc}_\pi(x) = \frac{\sin \pi x}{\pi x}
```

- $V$: signed voltage pattern, dimensionless ($\sqrt{\text{power gain}}$).
- $G$: `power_gain`, linear power ratio.
- $\phi$, $\theta$: pattern-frame azimuth and elevation, rad.
- $\theta_{az}$, $\theta_{el}$: `az_beamwidth_rad`, `el_beamwidth_rad`, full one-way
  half-power beamwidths, rad. At $\phi = \theta_{az}/2$ the power is half the peak.
- $\phi_{az}$, $\phi_{el}$: `az_null_rad`, `el_null_rad`, first-null half-angles, rad.
  $\operatorname{sinc}_\pi$ is exactly 0 at nonzero integers and 1 at 0.
- $n_{az}$, $n_{el}$: `az_exponent`, `el_exponent`, voltage exponents, dimensionless.

A scalar antenna writes $F_H = V$, $F_V = 0$. Implemented by `radio::scalar::voltage` and
`radio::scalar::sinc_pi` in
`include/curf/simulation/radio/scalar_antenna_math.cuh`.

### Polarized patterns

```math
(F^p_H,\ F^p_V) = V(\hat d_p)\,(j_H,\ j_V),\qquad |j_H|^2 + |j_V|^2 = 1
```

| `polarization.kind` | $(j_H, j_V)$ |
|---|---|
| `H` | $(1, 0)$ |
| `V` | $(0, 1)$ |
| `RHC` | $(1, -j)/\sqrt 2$ |
| `LHC` | $(1, +j)/\sqrt 2$ |
| `slant` | $(\cos\alpha, \sin\alpha)$, $\alpha$ = `angle_rad` |
| `explicit` | the authored pair divided by its norm; the authored global phase is kept |

Under the outgoing pattern basis and the SDK's positive time-phase convention,
the `RHC` and `LHC` configuration labels correspond to the opposite IEEE antenna
handedness. Use the explicit Jones pair when matching a reference antenna's
circular polarization.

- $j_H$, $j_V$: Jones vector components in the $\exp(+j\omega t)$ convention,
  dimensionless, on the pattern basis $\hat H = \operatorname{normalize}(\hat z \times \hat d)$
  ($+\hat y$ at a pole), $\hat V = \hat d \times \hat H$, with $\hat d$ the outgoing direction,
  so $(\hat H, \hat V, \hat d)$ is right-handed (`polarization_basis` in
  `include/curf/simulation/radio/scalar_antenna_math.cuh`).
- `RHC` and `LHC` follow IEEE Std 145: the transmitted field of `RHC` turns from $\hat H$
  toward $+\hat V$, a right-hand rotation about the propagation direction $\hat d$
  (clockwise seen from behind the antenna). The receive pattern vector is the same vector, so an
  `RHC` antenna receives `RHC` waves.
- $\alpha$: slant angle, rad.

`family: isotropic` is allowed only for the polarized type and has no hemisphere cut.
Implemented by `read_polarization` in `src/simulator/plugins/simulation/radio/antenna.cpp` and
`pattern_field` in `src/simulation/builtin/radio/antenna_field.cu`.

### Table patterns

For a pattern-frame direction inside the closed grid
$[\phi_0, \phi_{N-1}] \times [\theta_0, \theta_{M-1}]$, in the cell
$[\phi_i, \phi_{i+1}] \times [\theta_k, \theta_{k+1}]$ (the last cell at an upper end):

```math
w_\phi = \frac{\phi - \phi_i}{\phi_{i+1} - \phi_i},\quad
w_\theta = \frac{\theta - \theta_k}{\theta_{k+1} - \theta_k},\quad
F_P = \sqrt{G}\left[(1-w_\theta)\big((1-w_\phi)T_{k,i} + w_\phi T_{k,i+1}\big)
      + w_\theta\big((1-w_\phi)T_{k+1,i} + w_\phi T_{k+1,i+1}\big)\right]
```

- $F_P$: field component $P \in \{H, V\}$, dimensionless.
- $T_{k,i}$: `field_h` or `field_v` at elevation row $k$ and azimuth column $i$,
  complex $\sqrt{\text{gain}}$, stored as `c64`; real and imaginary parts are interpolated
  separately in binary64.
- $\phi_i$ (`azimuth_rad`), $\theta_k$ (`elevation_rad`): strictly increasing nodes, rad.
  $\phi$ at $d_x = d_y = 0$ is 0. No azimuth wrapping.
- $w_\phi$, $w_\theta$: interpolation weights, dimensionless.
- $G$: `power_gain`, linear power ratio.

Outside the grid $F_P = \sqrt{G}\,O_P$ with $O_P$ the `outside` constant. Implemented by
`table_field` in `src/simulation/builtin/radio/antenna_field.cu`.

### Projection onto the receive channel

Each body-frame field is expressed in the scene:
$\mathbf{t} = F^{tx}_H\,(q_{tx}\hat h_{tx}) + F^{tx}_V\,(q_{tx}\hat v_{tx})$ and likewise
$\mathbf{r}$ for the receive antenna. The projected coefficient is

```math
\Pi =
\begin{cases}
a\,F^{tx}_H F^{rx}_H & \text{no antenna polarized}\\
a\,(\mathbf{r}\cdot\mathbf{t}) & \text{scalar form, a polarized antenna}\\
r_h(S_{hh}t_h + S_{hv}t_v) + r_v(S_{vh}t_h + S_{vv}t_v) & \text{matrix forms}
\end{cases}
\qquad
A = \Pi\,\frac{\lambda}{\sqrt{4\pi}}
```

```math
\hat\ell = \frac{\mathbf{x}_{tx} - \mathbf{p}}{|\mathbf{x}_{tx} - \mathbf{p}|},\quad
\hat h_{BSA} = \frac{(-\ell_y,\ \ell_x,\ 0)}{\sqrt{\ell_x^2 + \ell_y^2}}\ \ (\hat h_{BSA} = +\hat y \text{ when } \hat\ell = \pm\hat z),\quad
\hat v_{BSA} = \hat\ell \times \hat h_{BSA},\quad
t_h = \mathbf{t}\cdot\hat h_{BSA},\ t_v = \mathbf{t}\cdot\hat v_{BSA}\ (\text{same for } r)
```

- $\Pi$: projected coefficient, $\sqrt{\mathrm{m}^2}$.
- $A$: projected carrier amplitude the kernel writes (rounded once to `c64`),
  $\sqrt{\mathrm{m}^2}$ times m (the aperture length).
- $\mathbf{t}$, $\mathbf{r}$: complex scene-frame transmit and receive field vectors,
  dimensionless. The dot products have no complex conjugate.
- $S_{hh}, S_{hv}, S_{vh}, S_{vv}$: scattering matrix from the mechanism, $\sqrt{\mathrm{m}^2}$.
  `diagonal` sets $S_{hv} = S_{vh} = 0$; `symmetric` sets $S_{hv} = S_{vh}$.
- $\hat\ell$: unit look from the scatterer toward the transmitter, dimensionless.

The BSA basis is the H/V basis of the antenna side (`radio::scalar::polarization_basis`,
above) evaluated on $\hat\ell$, so a vertical look uses the same pole convention and gives
finite carriers. Implemented by `projection_kernel` and `scene_field` in
`src/simulator/plugins/simulation/synthesis/carrier_link.cu`, with
`radio::propagation::with_aperture` for $\lambda/\sqrt{4\pi}$. A matrix form with two scalar
antennas is refused at run time; see Limits.

### Propagation

```math
A' = A / L_{prop}
```

- $A'$, $A$: projected carrier amplitude after and before propagation, as above.
- $L_{prop}$: `one_way_power_loss`, the one-way loss as a linear power ratio, $\ge 1$; the
  echo crosses two legs, so its power is divided by $L_{prop}^2$. `vacuum` uses 1 and
  launches no kernel.

The product is formed in binary64 and rounded once to `c64`. Implemented by `loss_kernel`
and `Propagation::apply` in `src/simulator/plugins/simulation/radio/propagation.cu`. Both models set
`kAppliedAtmosphere` on the batch.

### Direct path

```math
s_{dir} = \sqrt{\frac{P_t}{L_{tx}}}\,\frac{\lambda}{4\pi R}\,F^{tx}_H F^{rx}_H
```

- $s_{dir}$: direct-path amplitude at one receive channel, $\sqrt{\mathrm{W}}$.
- $R$: distance from the transmitter to the channel's phase center, m.
- $F^{tx}_H$: transmit field toward the channel; $F^{rx}_H$: receive field back toward the
  transmitter; dimensionless.
- $P_t$, $L_{tx}$, $\lambda$ as above.

Implemented by `radio::direct::field_voltage` in
`include/curf/simulation/radio/direct_path_math.cuh` and
`direct_gain_kernel` in `src/simulator/plugins/simulation/synthesis/carrier_link.cu`.

### Swerling RCS factor

```math
u =
\begin{cases}
1 & \text{Swerling 0, or } \sigma_0 = 0\\
-\ln U_0 & \text{Swerling 1, 2}\\
-\tfrac12\left(\ln U_0 + \ln U_1\right) & \text{Swerling 3, 4}
\end{cases}
\qquad \sigma = \sigma_0\,u
```

- $u$: power factor, dimensionless, mean 1.
- $U_0$, $U_1$: open-interval uniforms in (0, 1) from two lanes of a Philox4x32-10 word,
  dimensionless.
- $\sigma_0$, $\sigma$: nominal and realized RCS, m².

The key mixes the model root (from `seed`), point-set 1 and the target ID; Swerling 1 and 3
also mix the collection ID and use counter 0, so every transmission of a collection shares
one draw. Swerling 2 and 4 use the transmission ID as the counter. Implemented by
`swerling_key`, `swerling_draw` and `swerling_power` in
`include/curf/simulation/scene/swerling.hpp` and `Swerling::sample_one` in
`src/simulator/plugins/simulation/scene/swerling_rcs.cpp`.

### Receiver noise and system loss

```math
N = k\,T\,F\,B \ \ (\texttt{hardware}),\qquad
N = \rho^2 \ \ (\texttt{rms}),\qquad
\sigma_q = \operatorname{f32}\!\left(\sqrt{N/2}\right)
```

```math
y = \operatorname{f32}\!\left(1/\sqrt{L_{sys}}\right) x + \sigma_q\,(n_I + j\,n_Q),\qquad
P_{out} = P_{in}\,\operatorname{f32}\!\left(1/\sqrt{L_{sys}}\right)^2 + 2\sigma_q^2
```

- $N$: requested complex noise power per sample, W.
- $k = 1.380649\times10^{-23}$ J/K; $T$: `temperature_k`, K; $F$: `noise_factor`, linear,
  $\ge 1$.
- $B$: noise bandwidth, Hz: `noise_bandwidth_hz` if given, otherwise the stream's sample
  rate (fast time and dechirped); in stepped FD the stream's own noise bandwidth set by FD
  synthesis.
- $\rho$: `complex_rms_sqrt_w`, $\sqrt{\mathrm{W}}$.
- $\sigma_q$: per-quadrature noise deviation rounded to binary32, $\sqrt{\mathrm{W}}$.
- $x$, $y$: input and output samples, $\sqrt{\mathrm{W}}$.
- $n_I$, $n_Q$: independent standard normals from a binary32 Box-Muller transform of a
  Philox4x32-10 word pair at counter (nominal transmission ID, channel, $2\times$sample),
  dimensionless.
- $P_{in}$, $P_{out}$: noise power recorded in the input and output signal descriptions,
  W.

$T = 0$ in `hardware` mode or $\rho = 0$ in `rms` mode adds no noise. Implemented by
`ThermalNoise::variance` and `ThermalNoise::describe` in
`src/simulator/plugins/simulation/receiver/effects.cpp`, `thermal_kernel` in
`src/simulator/plugins/simulation/receiver/effect_kernels.cu` and `rng::normal_pair` in
`include/curf/core/rng.hpp`.

## Sources

1. H. T. Friis, "A Note on a Simple Transmission Formula," Proc. IRE, 1946: the
   free-space transmission formula $P_r/P_t = A_r A_t/(d^2\lambda^2)$, used in
   `radio::direct::field_voltage`.
2. P. Swerling, "Probability of Detection for Fluctuating Targets," IRE Trans. Information
   Theory, 1960: fluctuation cases I to IV (exponential power for I and II, four-degree
   chi-square for III and IV; scan-to-scan versus pulse-to-pulse), used in
   `swerling_power`.
3. J. K. Salmon, M. A. Moraes, R. O. Dror, D. E. Shaw, "Parallel Random Numbers: As Easy
   as 1, 2, 3," SC11, 2011: the Philox4x32-10 counter-based generator, used in
   `rng::philox4x32_10`.
4. G. E. P. Box, M. E. Muller, "A Note on the Generation of Random Normal Deviates," Ann.
   Math. Statist., 1958: the polar pair $\sqrt{-2\ln U_1}\,(\cos 2\pi U_2, \sin 2\pi U_2)$,
   used in `rng::normal_pair`.

## Parameters

Tables match `curf-run --describe TYPE`. Ranges the schema does not state come from the
named parsing code.

### `curf.simulation.antenna.isotropic`

| Name | Type | Unit | Default | Valid range | Effect |
|---|---|---|---|---|---|
| `power_gain` | number | linear | 1 | $\ge 0$ | Peak voltage $\sqrt{G}$ in every direction |

### `curf.simulation.antenna.analytic`

One of three parameter sets, selected by `family`
(`read_family` in `src/simulator/plugins/simulation/radio/antenna.cpp`):

| Name | Type | Unit | Default | Valid range | Effect |
|---|---|---|---|---|---|
| `family` | string | | required | `gaussian`, `sinc`, `cos_n` | Pattern law |
| `az_beamwidth_rad`, `el_beamwidth_rad` | number | rad | required (gaussian) | $> 0$, $\pi/\text{width}$ finite | Full one-way half-power beamwidths |
| `az_null_rad`, `el_null_rad` | number | rad | required (sinc) | $> 0$, $\pi/\text{angle}$ finite | First-null half-angles |
| `az_exponent`, `el_exponent` | number | | required (cos_n) | $\ge 0$ | Voltage exponents |
| `power_gain` | number | linear | 1 | $\ge 0$; $\sqrt{G}$ finite and nonzero in binary32 unless 0 | Peak power gain |
| `pattern_to_body` | number[4] | | `[1, 0, 0, 0]` | scalar-first quaternion with norm within $10^{-3}$ of 1, scaled to unit norm (a value with $\lvert\sum q_i^2 - 1\rvert \le 10^{-12}$ is used as given; `quaternion` in `include/curf/simulator/config/params.hpp`) | Rotates pattern vectors into the body frame |

### `curf.simulation.antenna.polarized`

The `analytic` parameters, plus `family: isotropic` (no shape parameters) and:

| Name | Type | Unit | Default | Valid range | Effect |
|---|---|---|---|---|---|
| `polarization` | object | | required | `{kind: H}`, `{kind: V}`, `{kind: RHC}`, `{kind: LHC}`, `{kind: slant, angle_rad}`, `{kind: explicit, jones: [[H.re, H.im], [V.re, V.im]]}` | Jones vector; `explicit` must be nonzero and is normalized |

### `curf.simulation.antenna.table`

| Name | Type | Unit | Default | Valid range | Effect |
|---|---|---|---|---|---|
| `coordinate_system` | string | | required | `az_el` | Grid axes |
| `field_unit` | string | | required | `sqrt_gain` | Complex voltage, not power or dB |
| `reference_frequency_hz` | number | Hz | required | 1 to $10^{12}$ | Checked and stored; not used by the field |
| `table_path` | string | | none | a readable `curf.antenna_table` version 1 JSON file | Reads the four grid keys below from the file; refused together with any of them inline |
| `azimuth_count`, `elevation_count` | integer | | none | 2 to 4096, both together | Node counts of a grid the program loads as arrays before prepare (`load_antenna_table`); refused together with `table_path` or any inline grid key |
| `azimuth_rad` | number[2..4096] | rad | required without `table_path` and the counts | strictly increasing in $[-\pi, \pi]$ | Azimuth nodes |
| `elevation_rad` | number[2..4096] | rad | required without `table_path` and the counts | strictly increasing in $[-\pi/2, \pi/2]$ | Elevation nodes |
| `field_h`, `field_v` | number[el][az][2] | $\sqrt{\text{gain}}$ | required without `table_path` and the counts | components in $[-10^6, 10^6]$; sizes equal the axes | H and V fields, [elevation][azimuth][re, im] |
| `outside` | object | $\sqrt{\text{gain}}$ | required | `{kind: constant, h: [re, im], v: [re, im]}` | Field outside the grid |
| `phase_center_body_m` | number[3] | m | required | `[0, 0, 0]` only | Declares the coincident phase center |
| `power_gain` | number | linear | 1 | 0 to $10^{12}$ | Multiplies every field by $\sqrt{G}$ |
| `pattern_to_body` | number[4] | | `[1, 0, 0, 0]` | as for `analytic` | Mounting rotation |

A table file is a JSON object with `format: curf.antenna_table`, `version: 1` and the
keys `azimuth_rad`, `elevation_rad`, `field_h` and `field_v`, with the types, ranges and
units of the inline keys. Other keys are ignored. The path is used as written, so a
relative path resolves against the working directory of the run. The file may be up to
256 MiB and 16,777,216 JSON values (about six per grid point); the remaining parameters,
including `outside` and `power_gain`, stay in the config.

```json
{"format": "curf.antenna_table", "version": 1,
 "azimuth_rad": [-0.5, 0.5], "elevation_rad": [-0.5, 0.5],
 "field_h": [[[1, 0], [1, 0]], [[1, 0], [1, 0]]],
 "field_v": [[[0, 0], [0, 0]], [[0, 0], [0, 0]]]}
```

### `curf.simulation.propagation.vacuum` and `.constant_loss`

| Name | Type | Unit | Default | Valid range | Effect |
|---|---|---|---|---|---|
| `one_way_power_loss` (`constant_loss` only) | number | linear | required | $\ge 1$ | One-way loss on each leg; divides echo power by $L_{prop}^2$ |

`vacuum` has no parameters.

### `curf.simulation.rcs.swerling`

| Name | Type | Unit | Default | Valid range | Effect |
|---|---|---|---|---|---|
| `seed` | integer | | 0 (`swerling_rcs.cpp`) | $\ge 0$ | Root of every target's draw stream |

The model per target comes from the point scene: `fluctuation_model` `swerling_0` to
`swerling_4` (absent: fixed RCS), `rcs_sqm` and `coefficient` (`targets` in
`src/simulator/plugins/simulation/scene/point_scene.cpp`). Swerling 1 and 3 need a nonzero
collection ID. The forward-scatter model's parameters are on [bistatic](bistatic.md).

### `curf.simulation.receiver.thermal_noise`

| Name | Type | Unit | Default | Valid range | Effect |
|---|---|---|---|---|---|
| `system_loss` | number | linear | 1 | $\ge 1$ | Signal scaled by $1/\sqrt{L_{sys}}$ |
| `noise.mode` | string | | required | `off`, `hardware`, `rms` | Noise selection |
| `noise.temperature_k` | number | K | 290 | $\ge 0$ | $T$ (hardware) |
| `noise.noise_factor` | number | linear | 1 | $\ge 1$ | $F$ (hardware) |
| `noise.noise_bandwidth_hz` | number | Hz | the sample rate | $> 0$ (`ThermalNoise::ThermalNoise` in `effects.cpp`); refused in stepped FD | $B$ (hardware, time domains) |
| `noise.complex_rms_sqrt_w` | number | $\sqrt{\mathrm{W}}$ | required (rms) | $\ge 0$ | $\rho$ |

The loss scale $1/\sqrt{L_{sys}}$ and the noise deviation $\sigma_q$ must round to normal
binary32 values within $2^{-23}$ relative (`effect_float` and `ThermalNoise::describe` in
`src/simulator/plugins/simulation/receiver/effects.cpp`).

### Scenario keys

A scenario (`curf: {scenario: 1}`) sets these models under `radar`
(`parse_radar` in `src/simulator/scenario/src/parse.cpp`):

| Key | Model | Default |
|---|---|---|
| `antenna` | both antennas; `type` is a short name (`analytic`) or a full type name; the other keys are the model parameters. A pattern family given as the type (`gaussian`, `sinc`, `cos_n`) is refused at `$.radar.antenna.type` with the message to use `type: analytic` with `family:` | `isotropic` with gain 1 |
| `tx_antenna`, `rx_antenna` | one antenna each; override `antenna` | `antenna` |
| `propagation` | `type` plus parameters | `vacuum` |
| `receiver.system_loss` | `thermal_noise` `system_loss` | none |
| `receiver.noise` | `{temperature_k, noise_factor, bandwidth_hz}` gives mode `hardware` (`bandwidth_hz` becomes `noise_bandwidth_hz`); `{rms_sqrt_w}` gives mode `rms`; only `system_loss` gives mode `off` | no noise effect |

The scatter stage needs an authored `nominal_rx_jones` on the timeline when either antenna
is polarized (type `polarized`, type `table`, or `analytic` rolled or pitched by
`pattern_to_body`), and an H reference or none for two scalar antennas. The scenario writes
it for PD, SAR and FMCW (`nominal_receive_jones` in `src/simulator/scenario/src/radar.cpp`):

- `radar.nominal_rx_jones`, when authored, as written (`[[H.re, H.im], [V.re, V.im]]`; the
  timeline normalizes it).
- Otherwise, with a `polarized` antenna on either side, the receive antenna's polarization,
  or H when the receive antenna is not of type `polarized`.
- Otherwise, with an `analytic` antenna rolled or pitched on either side, H.
- A `table` antenna has no polarization the scenario can read: without
  `radar.nominal_rx_jones` the scenario is refused at the antenna key with
  `a table antenna needs radar.nominal_rx_jones` (exit 2).
- With isotropic or untilted analytic antennas (yaw alone keeps an antenna scalar) no
  reference is written, and `radar.nominal_rx_jones` is refused with
  `$.radar.nominal_rx_jones: applies only with a polarized, table or tilted antenna`.

A table receive antenna with an H reference validates with:

```bash
<install-prefix>/bin/curf-run <repo>/examples/simulation/scenarios/pulse-doppler/point-target/config/pd-scenario.yaml --validate \
  --plugin <install-prefix>/lib/curf/plugins/libcurf_simulation_plugin.so \
  --plugin <install-prefix>/lib/curf/plugins/libcurf_signal_io_plugin.so \
  --plugin <install-prefix>/lib/curf/plugins/libcurf_dsp_pc_rd_plugin.so \
  --plugin <install-prefix>/lib/curf/plugins/libcurf_dsp_cfar_plugin.so \
  --set 'radar.rx_antenna={type: table, reference_frequency_hz: 77.0e9, coordinate_system: az_el, field_unit: sqrt_gain, phase_center_body_m: [0, 0, 0], azimuth_rad: [-0.5, 0.5], elevation_rad: [-0.5, 0.5], field_h: [[[1, 0], [1, 0]], [[1, 0], [1, 0]]], field_v: [[[0, 0], [0, 0]], [[0, 0], [0, 0]]], outside: {kind: constant, h: [0, 0], v: [0, 0]}}' \
  --set 'radar.nominal_rx_jones=[[1, 0], [0, 0]]'
```

This scenario variant of
`examples/simulation/scenarios/pulse-doppler/receiver-hardware/ideal.yaml` validates:

```yaml
radar:
  antenna: {type: polarized, family: gaussian, az_beamwidth_rad: 0.05,
            el_beamwidth_rad: 0.1, power_gain: 1000, polarization: {kind: RHC}}
  propagation: {type: constant_loss, one_way_power_loss: 1.5}
```

```bash
<install-prefix>/bin/curf-run <repo>/examples/simulation/scenarios/pulse-doppler/receiver-hardware/ideal.yaml --validate \
  --plugin <install-prefix>/lib/curf/plugins/libcurf_simulation_plugin.so \
  --plugin <install-prefix>/lib/curf/plugins/libcurf_signal_io_plugin.so \
  --plugin <install-prefix>/lib/curf/plugins/libcurf_dsp_pc_rd_plugin.so \
  --plugin <install-prefix>/lib/curf/plugins/libcurf_dsp_cfar_plugin.so \
  --set 'radar.antenna={type: polarized, family: gaussian, az_beamwidth_rad: 0.05, el_beamwidth_rad: 0.1, power_gain: 1000, polarization: {kind: RHC}}' \
  --set 'radar.propagation={type: constant_loss, one_way_power_loss: 1.5}'
```

A pipeline config with polarized antennas and an authored `nominal_rx_jones` is
`examples/simulation/scenarios/pulse-doppler/point-target/config/pd-polarized.yaml`.

## Validated range and results

Each test below asserts the listed tolerance. The third column is the tolerance the test
asserts in its source, not a measured error: a passing test shows the error is inside that
bound.

| What | Conditions | Asserted tolerance (test source) | Test |
|---|---|---|---|
| Two-leg radar equation per raw sample | PD, isotropic antennas, vacuum, Swerling 0, noise off | every echo sample magnitude within $10^{-5}$ relative of $\sqrt{P_t G_t G_r \lambda^2\sigma/((4\pi)^3R^4L_{tx})}$; outside the echo below $10^{-6}$ of its peak | `physics.pipeline.pd` (`test_raw_echo_matches_radar_equation`) |
| System loss acts once on the signal | $L_{sys} = 3$, noise off | echo amplitude $1/\sqrt 3$ of the radar-equation value within $10^{-5}$ relative | `physics.pipeline.pd` (`test_system_loss_scales_echo_once`) |
| Thermal noise power | no echo; $T = 290$ K, $F = 2$, $B = 73$ MHz, $L_{sys} = 3$; and $T = 400$ K, $F = 4$, $B = 100$ MHz; 4096 complex samples | mean $\lvert n\rvert^2$ within $5/\sqrt{4096}$ relative of $kTFB$; I and Q variances each within $5\sqrt{2/4096}$ relative of $kTFB/2$; mean within 5 standard errors of zero; header `noise_power` within $10^{-6}$ relative | `physics.pipeline.pd` (`test_receiver_noise_variance_is_ktfb`) |
| Noise bandwidth default and record | hardware noise without `noise_bandwidth_hz`, with it, `rms` mode, stepped FD | exact equality: $B$ = sample rate and recorded; authored $B$ used and recorded; `rms` records the sample rate; FD keeps the stream's bandwidth; no sample rate and no $B$ is refused | `receiver_hw.thermal_noise_bandwidth` |
| Gaussian analytic antennas on moving, turning platforms | bistatic PD, $G_t = 100$, $G_r = 50$, 1.6 rad beamwidths, linear, track and sampled motion | every echo sample within $10^{-5}$ relative magnitude and $10^{-4}$ rad phase of an independent FP64 two-leg evaluation | `physics.pipeline.bistatic` |
| Direct path | the same bistatic scenes with `direct_path: true` | every direct-path sample within $10^{-5}$ relative magnitude and $10^{-4}$ rad phase of $\sqrt{P_t/L_{tx}}\,\lambda/(4\pi R)\,F^{tx}_H F^{rx}_H$ | `physics.pipeline.bistatic` (`test_direct_path_between_platforms`) |
| Polarization projection $\mathbf{r}^T S\mathbf{t}$ | polarized isotropic antennas; TX/RX pairs H/H, V/V, H/V, slant 45°/45°, 45°/135°, RHC/RHC (diagonal form) and slant 45°/45°, RHC/RHC, RHC/LHC (scalar form); scalar and diagonal forms mixed in one block | each raw sample equals the closed-form factor times the H/H reference within $2\times10^{-6}\max(1, \lvert S_{hh}\rvert, \lvert S_{vv}\rvert)$ of the echo voltage (same-sense circular scalar: factor 0; opposite sense: 1); matrix forms with scalar antennas refused | `physics.pipeline.diagonal_carriers` |
| Projection at a vertical look | diagonal carrier straight below the radar and 1 mm off that line; TX/RX H/H, slant 45°/135°, RHC/RHC | raw IQ finite; each sample equals the closed-form factor times the H/H reference on $+x$ at the same range, within the bound above | `physics.pipeline.diagonal_carriers` (`test_vertical_look`) |
| Antenna and propagation from another plug-in | out-of-tree cos^n antenna and range-loss propagation in PD and SAR TD | echo amplitudes and ratios within $10^{-5}$ relative of closed form | `physics.pipeline.antenna_loss` |
| Swerling device draws | models 0 to 4, several targets and transmissions | device factor within 2 ulp of the host law; key/draw split bitwise equal to the one-call law | `point_legs.swerling_matches_host`, `point_legs.swerling_split_matches` |
| Nominal receive reference in the timeline | fast-time, stepped-FD and dechirped timelines with `nominal_rx_jones: [[3, 0], [0, -4]]` and without it | authored: reported as $[0.6, -0.8i]$ and marked authored (exact equality); absent: H, not authored; a zero or one-component reference refused | `timeline_ids.nominal_jones` |
| Nominal receive reference from a scenario | PD and FMCW scenarios with pitched, rolled, yaw-only, polarized V and table antennas, with and without `radar.nominal_rx_jones` | expanded `nominal_rx_jones` text: H for a pitch or roll, absent for yaw-only and isotropic, the receive polarization for a polarized antenna, the authored value over either; table without the key and the key with scalar antennas refused at the stated paths | `scenario.expansion` |
| Scenario reference composes | `pd-scenario.yaml` with a pitched antenna, a yaw-only antenna, a table receive antenna with `[[1, 0], [0, 0]]`, a polarized V antenna with `[[1, 0], [0, 1]]` | `--validate` prints `{"valid":true}` for each | `scenario.compose` |
| Polarized H antennas in FMCW | `fmcw-scenario.yaml` with polarized isotropic H antennas (gains 16 and 9) against its scalar antennas | the same detected cells; range-Doppler map and power within $10^{-5}$ of the scalar run's peak | `physics.pipeline.fmcw` (`test_polarized_h_antennas_match_scalar_detections`) |
| Table antennas in FMCW | `fmcw-scenario.yaml` with table antennas on uneven axes that sample a polarized Gaussian H pattern (1.5 rad by 1.0 rad, gains 16 and 9), against that analytic pattern: 48 by 24 nodes inline, and 180 by 90 nodes from `table_path` files | range-Doppler map within $5\times10^{-3}$ (inline) and $10^{-3}$ (files) of the analytic run's peak, the bilinear interpolation bounds | `physics.pipeline.fmcw` (`test_table_antennas_match_sampled_gaussian`) |
| Table file refusals | a table antenna with `table_path` and an inline grid, with neither, with a missing file, and with a file of another `format` | each run fails and names the cause | `physics.pipeline.fmcw` (`test_table_antenna_file_refusals`) |
| Swerling coherence | Swerling 0, 1, 2 over 3 dwells | Swerling 0 constant; Swerling 1 constant within a dwell and different between dwells; Swerling 2 varies pulse to pulse | `session_rearm.ids` |

No ctest checks the `sinc` or `cos_n` built-in families, a non-identity
`pattern_to_body` or `constant_loss` against a closed form, a table antenna's V field or
outside value, and none checks the Swerling factor's distribution.

## Limits

- A scenario with a `table` antenna must author `radar.nominal_rx_jones`; the scenario
  cannot derive a reference from the table's fields.
- Two scalar antennas need the timeline's nominal receive reference to be exactly H
  (`[[1, 0], [0, 0]]`); a scattering mechanism that emits matrix forms needs a polarized
  antenna on at least one leg.
- Bistatic geometry refuses polarized antennas, including a table antenna and a scalar
  antenna mounted with roll or pitch:
  `bistatic geometry does not support a polarized tx_antenna or rx_antenna yet`.
- Stepped-FD synthesis refuses an antenna that declares `kAntennaFrequencyDependent`.
- A propagation model that declares `kAddsCarriers` is refused.
- The direct path needs two scalar antennas bound as `tx_pattern` and `rx_pattern` on the
  synthesize stage, works in fast time and dechirped FMCW only (refused in stepped FD), and
  ignores the propagation model: `constant_loss` does not attenuate the direct path.
- Thermal noise refuses a block that contains a receive-only window (no nominal
  transmission): `receiver requires an explicit nominal TX per window` (`nominal_rows` in
  `src/simulation/radio/src/receiver_effect.cpp`).
- Table grids have 2 to 4096 nodes per axis. A table of $N$ azimuth and $M$ elevation nodes
  uses $8(N + M) + 16NM$ bytes of planned persistent device memory. A table authored in
  the config also counts against the config input limits (1 MiB and 65,536 nodes, about
  six nodes per grid point), which hold an inline table to roughly 100 by 100 nodes; a
  larger table goes in a `table_path` file, up to 256 MiB and about 2.7 million grid
  points. A program that embeds the pipeline can instead author `azimuth_count` and
  `elevation_count` and give the grid as arrays with `Composition::load_antenna_table` or
  `Session::load_antenna_table` after configure and before prepare; that grid passes no
  config limit, and prepare refuses the model while it has no grid. `curf::Simulator`
  gives its table antennas this way.
- Antenna fields are stored as `c64`; products are formed in binary64 and rounded once.
- Thermal noise applied to two streams must resolve the same domain and noise deviation.
- Swerling 1 and 3 draw once per target and collection ID, so dwells that share a
  collection ID share the draw; `Session::rearm` gives a later dwell the next ID. A
  timeline's `collection_id` is at least 1 (the timeline schema refuses 0).

## Tests

`physics.pipeline.pd`, `physics.pipeline.bistatic` (`test_two_leg_constant_loss`), `physics.pipeline.diagonal_carriers`,
`physics.pipeline.antenna_loss` (`test_pd_constant_loss`), `receiver_hw.thermal_noise_bandwidth`,
`physics.pipeline.fmcw`, `point_legs.swerling_matches_host`,
`point_legs.swerling_split_matches`, `session_rearm.ids`, `timeline_ids.nominal_jones`,
`scenario.expansion`, `scenario.compose`.
