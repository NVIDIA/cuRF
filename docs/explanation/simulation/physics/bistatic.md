<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Bistatic

A bistatic pulse-Doppler collection has its transmitter and receiver on separate platforms.
The SDK models it with the same schedule, scatter and synthesis stages as a monostatic one:
the schedule stage takes the transmit poses from `platform` and the receive poses from a
second `IKinematics` model bound to its `receiver_platform` slot, and the timeline declares
`geometry: bistatic`. Every echo is synthesized on its two legs
([signal synthesis](signal-synthesis.md)); processing then measures range sum and range-rate
sum instead of range and radial velocity. A forward-scatter RCS model,
`curf.simulation.rcs.forward_scatter`, adds the forward lobe of a target near a bistatic angle
of 180°. Stage and model registration are on
[the simulation plug-in page](../../../reference/simulation/plugins/simulation.md); the scenario keys (`platforms`,
`radar.transmitter`, `radar.receivers`, a target's `forward_scatter`) are in the
[scenario reference](../../../reference/simulation/scenario.md).

```mermaid
flowchart LR
  tx["platform<br/>(transmitter)"] --> sched["curf.simulation.stage.schedule"]
  rxp["receiver_platform<br/>(receiver)"] --> sched
  tl["curf.simulation.timeline<br/>geometry: bistatic"] --> sched
  sched --> scat["curf.simulation.stage.scatter<br/>points only, scalar antennas"]
  scat --> syn["curf.simulation.stage.synthesize<br/>two-leg delay and amplitude"]
  syn --> proc["PD processing<br/>range sum, range-rate sum"]
```

## What is modeled

**Geometry.** For pulse $p$:

- the transmitter phase center and attitude at the transmit time, from `platform`;
- the receiver phase center and attitude at the window's receive time, from
  `receiver_platform` (with an array, each element offset is rotated by the receiver
  attitude);
- the scatterer at the transmit time.

The transmit leg $R_t$ runs from the transmitter to the scatterer, the receive leg $R_r$
from the scatterer to the receiver. The two-way delay is $(R_t+R_r)/c$; the amplitude is the
two-leg radar equation with $G_t$ evaluated along the transmit leg in the transmitter's
attitude and $G_r$ along the receive leg in the receiver's attitude. The bistatic angle
$\beta$ is the angle at the scatterer between the two legs; $\beta = 0$ is monostatic and
$\beta = 180°$ is forward scatter.

A receiver platform with the transmitter's pose gives raw IQ, maps, noise and detections
bitwise equal to the monostatic run.

**Range sum and Doppler.** Bistatic delay measures the range sum $R_t + R_r$; Doppler
measures the range-rate sum. PD processing on a bistatic timeline records
`geometry: bistatic` in its map axes: range bins are $c\,\Delta t$ wide (the range sum) and
velocity bins are $-\lambda\,\Delta f_D$ wide (the range-rate sum). The detection writer
names those axes `range_sum_m` and `range_rate_sum_m_s`; clustering converts detections on
the same axes.

**Direct path.** With `direct_path: true` on the synthesize stage, the free-space signal
from transmitter to receiver is added at delay $D/c$ ($D$ the baseline length) with amplitude
$\sqrt{P_t/L_{tx}}\,\lambda/(4\pi D)\,g_{tx}g_{rx}$.

**Truth.** With `execution.truth_enabled`, every target and window gets `tx_range_m`,
`rx_range_m`, `range_m` $= (R_t+R_r)/2$, `bistatic_angle_rad`, `doppler_hz` from the target,
transmitter and receiver velocities, the receive-leg azimuth and elevation, the realized
`rcs_sqm` and the received `signal_power_w`.

**Forward-scatter RCS.** `curf.simulation.rcs.forward_scatter` wraps a base `IRcsModel` (slot
`base`, required). For each target it lists by scene `id` with a silhouette area $A$, the
mean RCS becomes the monostatic RCS plus an Airy lobe of a disk of area $A$ about the forward
direction. The realized RCS is that mean times the base model's unit-mean fluctuation for the
same draw keys (the base model's draw for a unit nominal RCS when the monostatic RCS is
zero). Targets it does not list get the base model's value unchanged. The law is evaluated on
the device per transmission, with each echo's own looks and the transmission's carrier
wavelength; host and device use the same FP64 expressions
(`include/curf/simulation/scene/forward_scatter.hpp`).

## What is not modeled

- Bistatic FMCW and bistatic stepped-FD SAR: a bistatic timeline must be `fast_time`.
- Scattering mechanisms other than point targets (`curf.simulation.scattering.points`): clutter,
  sea, wake and mesh mechanisms model monostatic backscatter and are refused on a bistatic
  timeline.
- Polarized antennas on a bistatic link.
- Range-dependent sensitivity time control (`receiver_hw` STC follows the monostatic range
  and refuses bistatic input; see [receiver hardware](receiver-hardware.md)).
- Time and frequency synchronization errors between the sites: both share ideal time and the
  run context's phase references.
- Receiver motion during a window: the receive position is fixed at the window's receive
  time for all of its samples. With `intra_pulse_velocity` the in-pulse Doppler does include
  both sites' velocities (each leg's relative range rate, see
  [signal synthesis](signal-synthesis.md#equations)), and the direct path gets the baseline's
  range rate.
- Forward-scatter shape beyond an equal-area disk: the lobe depends only on $A$, $\lambda$
  and $\beta$, not on the target's orientation or outline, and it adds in power to the
  monostatic RCS (no interference between the two).
- Conversion of range sum and range-rate sum to target position or velocity.

## Equations

**Legs, delay and bistatic angle** (`sum_kernel` in
`src/simulator/plugins/simulation/synthesis/synthesis_kernels.cu`; `truth_kernel` in
`scattering_kernels.cu`; `bistatic_angle` in `forward_scatter.hpp`):

```math
R_t = \lVert\mathbf p - \mathbf x_{tx}\rVert,\quad R_r = \lVert\mathbf p - \mathbf x_{rx}\rVert,\quad
\tau = \frac{R_t + R_r}{c},\quad
\beta = \operatorname{atan2}\!\left(\lVert\mathbf t\times\mathbf r\rVert,\ \mathbf t\cdot\mathbf r\right),\
\mathbf t = \mathbf p - \mathbf x_{tx},\ \mathbf r = \mathbf p - \mathbf x_{rx}
```

- $\mathbf p$: target position at the transmit time, m. $\mathbf x_{tx}$: transmitter phase
  center at the transmit time, m. $\mathbf x_{rx}$: receive phase center at the window's
  receive time, m. $\tau$: two-way delay, s. $\beta$: bistatic angle, rad, in $[0, \pi]$.

**Received amplitude** (as in [signal synthesis](signal-synthesis.md#equations), for a point
target with unit complex coefficient and no propagation loss):

```math
\lvert y\rvert^2 = \frac{P_t\,G_t\,G_r\,\lambda^2\,\sigma}{(4\pi)^3\,R_t^2\,R_r^2\,L_{tx}}
```

- $P_t$: peak power, W. $G_t$, $G_r$: power gains along each leg, dimensionless.
  $\lambda$: wavelength, m. $\sigma$: realized RCS, m². $L_{tx}$: `tx_loss`.

**Doppler** (truth, `truth_kernel` in `scattering_kernels.cu`):

```math
f_D = -\frac{f_c}{c}\left(\frac{\mathbf t\cdot(\mathbf v - \mathbf v_{tx})}{R_t}
 + \frac{\mathbf r\cdot(\mathbf v - \mathbf v_{rx})}{R_r}\right)
 = -\frac{1}{\lambda}\,\frac{d(R_t + R_r)}{dt}
```

- $f_D$: Doppler, Hz (negative for a growing range sum). $\mathbf v$, $\mathbf v_{tx}$,
  $\mathbf v_{rx}$: target, transmitter and receiver velocities, m/s.

**Processing axes** (`pd_processing_axes` in `src/simulation/radio/src/processing.cpp`):

```math
\Delta R_\Sigma = c\,\Delta t,\qquad \Delta\dot R_\Sigma = -\lambda\,\Delta f_D
```

- $\Delta R_\Sigma$: range-sum bin, m. $\Delta t$: sample interval, s.
  $\Delta\dot R_\Sigma$: range-rate-sum bin, m/s. $\Delta f_D$: Doppler bin, Hz.

**Forward-scatter RCS** (`forward_scatter_rcs` in `forward_scatter.hpp`):

```math
\bar\sigma(\beta) = \sigma_{mono} + \sigma_{FS}\left[\frac{2J_1(x)}{x}\right]^2,\qquad
\sigma_{FS} = \frac{4\pi A^2}{\lambda^2},\qquad
x = \frac{2\pi}{\lambda}\sqrt{\frac{A}{\pi}}\,(\pi - \beta)
```

```math
\sigma = \bar\sigma(\beta)\,u,\qquad u = \frac{\sigma_{base}(\sigma_{mono})}{\sigma_{mono}}
```

- $\bar\sigma$: mean RCS, m². $\sigma_{mono}$: the scene target's `rcs_sqm`, m². $A$:
  `silhouette_area_m2`, m². $\lambda$: wavelength of the transmission's carrier, m. $J_1$:
  Bessel function of the first kind, order 1; $[2J_1(x)/x]^2 = 1$ at $x = 0$. $u$: the base
  model's unit-mean factor, dimensionless (`ForwardScatter` in
  `src/simulator/plugins/simulation/scene/forward_scatter_rcs.cpp`).
- The first null of the lobe is at $x \approx 3.8317$, that is
  $\pi - \beta \approx 3.8317\,\lambda / (2\pi\sqrt{A/\pi})$.

$J_1$ is computed in FP64 (`bessel_j1`): the power series for $\lvert x\rvert < 1$, Miller's
backward recurrence normalized by $J_0 + 2\sum_k J_{2k} = 1$ for $1 \le \lvert x\rvert \le 25$,
and Hankel's asymptotic expansion above 25.

## Sources

1. M. Abramowitz and I. A. Stegun, *Handbook of Mathematical Functions*, 1964: the
   ascending series, the identity
   $J_0 + 2\sum_k J_{2k} = 1$ and Hankel's asymptotic expansion used by the three branches
   of `bessel_j1`.

The forward-scatter law (peak $4\pi A^2/\lambda^2$ and the $[2J_1(x)/x]^2$ lobe of an
equal-area disk) is stated here from `forward_scatter.hpp`; the code names no literature
source for it.

## Parameters

Bistatic geometry has no numeric parameters of its own. It is selected by bindings:

| Setting | Where | Effect |
|---|---|---|
| `geometry: bistatic` | `curf.simulation.timeline` params (string; `monostatic` when absent) | Bistatic link; fast time only: the `fd_stepped` and `dechirped` branches of the timeline schema accept only `monostatic`. Requires `receiver_platform` bound. |
| `receiver_platform` | `curf.simulation.stage.schedule` model slot (`IKinematics`, optional) | Receive poses; refused unless the timeline is bistatic. |
| `direct_path` | `curf.simulation.stage.synthesize` params | Adds the baseline signal ([signal synthesis](signal-synthesis.md#parameters)). |

`curf.simulation.rcs.forward_scatter` (`curf-run --describe
curf.simulation.rcs.forward_scatter`; checks in `forward_scatter_rcs.cpp`). It also binds the
model slot `base` (`IRcsModel`, required), which `--describe` does not list.

| Name | Type | Unit | Default | Valid range | Effect |
|---|---|---|---|---|---|
| `targets` | array of objects | none | required | at least one entry; unique `id` values | Targets with a forward lobe. |
| `targets[].id` | integer | none | required | 0 to 9223372036854775807 | Point-scene target `id`. An ID that matches no target is never queried. |
| `targets[].silhouette_area_m2` | number | m² | required | finite and > 0 | Silhouette area $A$. |

The bistatic example scenarios load as they are. From `<repo>`:

```bash
<install-prefix>/bin/curf-run examples/simulation/scenarios/pulse-doppler/bistatic/static-receiver.yaml --validate \
  --plugin <install-prefix>/lib/curf/plugins/libcurf_simulation_plugin.so \
  --plugin <install-prefix>/lib/curf/plugins/libcurf_dsp_pc_rd_plugin.so \
  --plugin <install-prefix>/lib/curf/plugins/libcurf_dsp_cfar_plugin.so \
  --plugin <install-prefix>/lib/curf/plugins/libcurf_signal_io_plugin.so
```

`static-receiver.yaml` expands (`--expand OUT.yaml`) to a `receiver_platform` model, a
timeline with `geometry: "bistatic"` and a schedule stage with
`models: {timeline: timeline, platform: platform, receiver_platform: receiver_platform}`.
`forward-scatter.yaml` (validate it the same way) expands to a
`curf.simulation.rcs.forward_scatter` model with `models: {base: rcs_swerling}`.

## Validated range and results

The checks of `physics.pipeline.bistatic` and the tolerances it asserts:

| Check | Tolerance |
|---|---|
| A receiver platform with the transmitter's pose gives bitwise the monostatic raw IQ, maps, power, noise and detections | bitwise |
| Bistatic map axes are the monostatic ones times two (range sum $c\Delta t$, range-rate sum $-\lambda\Delta f_D$) | relative 1e-15 |
| Monostatic truth has equal legs and a zero bistatic angle | exact |
| Every echo sample of two moving Swerling-0 targets at bistatic angles of 146° and 72°, with Gaussian TX and RX patterns, a turned and moving transmitter and receiver, equals the FP64 two-leg radar equation with $e^{-i2\pi f_c(R_t+R_r)/c}$ | magnitude rtol 1e-5, phase 1e-4 rad |
| The same under non-linear motion (`curf.simulation.platform.track` transmitter at constant turn rate, `curf.simulation.platform.sampled` receiver on a climbing arc) | as above; TX poses to 1e-12, RX poses bitwise |
| Truth leg ranges, bistatic angle, range, Doppler and signal power | ranges rtol 1e-12, angles 1e-12 rad, Doppler rtol 1e-9, power rtol 1e-5 |
| Direct path at delay $D/c$ with $\sqrt{P_t/L}\,\lambda/(4\pi D)\,H_tH_r$ | magnitude rtol 1e-5, phase 1e-4 rad |
| With `intra_pulse_velocity`, the direct path times $e^{-i2\pi f_D t}$, $f_D$ from the baseline's range rate; the stop-and-hop pulse misses by more than 10 times the phase tolerance | as above |
| With look-back, the direct path of a pulse heard across a block boundary in one block of 8 windows and in two of 4 (receiver crossing the baseline): the same with `intra_pulse_velocity`; with `stop_and_hop` the boundary window scales by the ratio of the paired windows' gains | as above |
| A four-element array on a receiver turned 90°: phase centers are the body offsets rotated by the receive attitude, and the beam peaks at the target's body azimuth at its range-sum bin | pass |
| Each example target's map peak at its range-sum and Doppler bins, detection within one bin | pass |
| Forward-scatter truth RCS equals the closed form at each pulse's geometry (β near 179°, 175°, 150°), and every echo sample uses that RCS; a Swerling-2 target near 178° fluctuates | rtol 1e-9 (RCS), 1e-5 (samples and power); the Swerling-2 target is checked for fluctuation only |
| Forward scatter on a monostatic scene equals the closed form at β = 0; other targets unchanged bitwise | rtol 1e-9 |
| Forward scatter with receive history uses each source's TxPos and its window's RcvPos | rtol 1e-9 |
| Refusals: mismatched receiver/geometry, non-point mechanism, non-fast-time bistatic timeline, malformed forward-scatter targets, missing `base` | pass |

The forward-scatter law itself is checked by `point_legs.forward_scatter_law` (against an
independent evaluation), `point_legs.forward_scatter_model_host`,
`point_legs.forward_scatter_model_device` (device draws against the host) and
`point_legs.forward_scatter_params`, all passing; `map_axes.cluster_bistatic` checks that
clustering reports range-sum and range-rate-sum coordinates.

## Limits

- `fast_time` timelines only; FMCW and stepped-FD SAR cannot be bistatic.
- Point targets only; no clutter, sea, wake or mesh scattering on a bistatic link.
- No polarized antennas: a polarized `tx_antenna` or `rx_antenna` is refused on a bistatic
  link. Scalar antennas and receive arrays (`curf.simulation.scene.array`) are accepted.
- STC from `receiver_hw` refuses bistatic input.
- The receive position is held for a whole window (the in-pulse Doppler of
  `intra_pulse_velocity` covers the receiver's motion to first order, the direct path's
  included).
- Forward scatter is an incoherent disk-silhouette lobe; it has no orientation or
  shape dependence.
- Truth `range_m` is half the range sum.

## Tests

`physics.pipeline.bistatic`, `point_legs.forward_scatter_law`,
`point_legs.forward_scatter_model_host`, `point_legs.forward_scatter_model_device`,
`point_legs.forward_scatter_params`, `map_axes.cluster_bistatic`, `map_axes.forward`,
`map_axes.compose`.
