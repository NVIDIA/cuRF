<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Conventions

These conventions hold for every shipped stage and model and for every
contract record. A plug-in that follows them can exchange data with the
shipped plug-ins without conversion. Field-level definitions are in
[contracts.md](contracts.md); the physics behind each convention is on the
[physics pages](#where-the-physics-is).

## Coordinate frames

| Frame | Definition | Where it is used |
| --- | --- | --- |
| Scene frame | Local Cartesian frame, meters. +z is vertical (up). | Every position, velocity and pose in contracts and model interfaces, unless stated otherwise. |
| Body frame | Attached to a platform or target: +x toward the bow (or nose), +y to port, +z up. | `IKinematics` attitude, `IArrayGeometry` element offsets, `ChannelInfo::phase_center_body`, antenna directions, mesh coordinates. |
| Block anchor frame | The scene frame translated to a block anchor point (`PulseBlockDevice::anchor`, `f64 [3]`, scene frame). | Device caches and carriers store positions relative to the anchor so kernels never subtract large absolute coordinates. |
| BSA basis | Backscatter-alignment basis of one propagation leg (see [Polarization](#polarization)). | Scattering amplitudes and Jones vectors. |

- The scene frame has no defined geodetic origin. `SceneSnapshot::frame`
  (from the run-context `frame` mapping) records a projected CRS identifier
  (at most 63 bytes, may be empty), a `reference_anchor` and a
  `recenter_origin` in meters. The SDK performs no CRS conversion.
- +z is up in the scene frame and in every body frame. Nothing checks this;
  the code assumes it in these places, so a plug-in that uses another up axis
  gets wrong polarization, wrong surface geometry and wrong clutter angles:
  - polarization: the scatter stage's BSA basis uses the scene $+\hat z$ as
    its vertical hint, $H = \mathrm{normalize}(\hat z \times \hat\ell)$
    (`projection_kernel` in `src/simulator/plugins/simulation/synthesis/carrier_link.cu`),
    and `IAntennaPattern::field` uses the body $+\hat z$ the same way; both
    call `polarization_basis` in
    `include/curf/simulation/radio/scalar_antenna_math.cuh`;
  - surfaces: `IEnvironmentModel` returns surface height along z at scene
    (x, y) points (`kEnvElevation`) and slopes as $\partial z/\partial x$,
    $\partial z/\partial y$ (`kEnvSlope`); the sea surface normal is the
    upward (+z) normal (`src/simulation/ocean_surface/choppy/surface_geometry.hpp`);
  - clutter angles: land clutter takes the grazing angle as
    $\operatorname{atan2}(-d_z, \sqrt{d_x^2 + d_y^2})$ for the radar-to-patch
    vector $d$ (`src/simulation/land_clutter/clutter/field.cu`); terrain clutter
    takes the local incidence from the normal
    $(-\partial z/\partial x, -\partial z/\partial y, 1)$
    (`local_incidence` in `src/simulation/terrain/mechanism/clutter_kernels.cu`);
  - bodies: `IKinematics` body axes are x bow, y port, z up, and hull and mesh
    frames put the rest waterline at z = 0
    (`src/simulator/plugins/simulation/radio/seakeeping.hpp`,
    `src/simulation/wake/kelvin/hull_source.hpp`).
- Positions on the device are stored as `f64` or `f32` relative to an
  anchor. Host rows use `f64` absolute scene coordinates.

### Attitude

- An attitude is a unit Hamilton quaternion stored scalar first,
  `[w, x, y, z]`. It is the active rotation from body to scene axes on column
  vectors: $p_{scene} = R(q)\,p_{body}$. Rotation matrices are stored row
  major.
- An authored attitude quaternion read with the shared config helper
  (`quaternion` in `include/curf/simulator/config/params.hpp`) must have a
  norm within 1e-3 of 1 ("attitude quaternion norm must be within 1e-3 of 1").
  A value whose squared norm differs from 1 by more than 1e-12 is divided by
  its norm; a value already unit to that tolerance is used as given. An absent
  attitude is the identity.
- Rotating a body offset $p$: $t = 2\,(q_{vec} \times p)$,
  $p' = p + q_w\,t + q_{vec} \times t$ (`rotate_array_offset` in
  `include/curf/simulation/radio/processing.hpp`).
- Angular velocity $\omega$ (rad/s) is expressed in the scene frame, with
  $\dot q = \tfrac12 (0, \omega)\,q$. A body point $r$ from the body origin
  moves at $v + \omega \times R(q)\,r$ (`IKinematics::pose`).
- A receive channel's phase center is `RcvPos + R(RcvAtt) * phase_center_body`.

### Antenna directions

`IAntennaPattern::field` receives outward unit directions $d$ (antenna to
scatterer) in the platform body frame and returns field components on the
body-frame unit vectors $H = \mathrm{normalize}(\hat z \times d)$ (with
$H = +\hat y$ when $d = \pm\hat z$) and $V = d \times H$. The amplitude is
$\sqrt{G}$ (power gain $G$, linear) and the phase is referenced to the phase
center. A scalar pattern writes $V = 0$. The antenna applies its own mounting
and beam steering.

## Units

All values inside the SDK are SI: meters, seconds, hertz, radians, watts,
meters per second. Power gains and amplitude gains are linear ratios. Each
field name in the contracts carries its unit (`_m`, `_s`, `_hz`, `_w`,
`_rad`, `_mps`, `_sqm` for m², `_j` for joules) or the comment beside it gives
the unit.

### Units in configuration files

A parameter whose schema declares a physical dimension accepts a bare number
in SI units, a string `"<number> <unit>"`, or a mapping
`{value: <number>, unit: <unit>}`. The config library converts it to SI
before any plug-in sees it (`convert` in `src/simulator/config/src/schema.cpp`).
`curf-run --describe TYPE` shows the dimension of each parameter as
`x-curf-dimension` and its SI unit as `x-curf-normalized-unit`.

| Dimension | SI unit | Accepted units |
| --- | --- | --- |
| `time` | s | `s`, `ms`, `us`, `ns` |
| `length` | m | `m`, `km`, `cm`, `mm` |
| `frequency` | Hz | `Hz`, `kHz`, `MHz`, `GHz` |
| `speed` | m/s | `m/s`, `km/s`, `km/h` |
| `acceleration` | m/s² | `m/s^2` |
| `angle` | rad | `rad`, `deg` |
| `power` | W | `W`, `mW`, `kW`, `dBW`, `dBm` |
| `power_gain` | 1 (linear) | `1`, `dB` (converted as $10^{x/10}$) |
| `amplitude_gain` | 1 (linear) | `1`, `dB` (converted as $10^{x/20}$) |

`dBW` converts as $10^{x/10}$ W and `dBm` as $10^{x/10} \times 10^{-3}$ W. A
unit of the wrong dimension is an error ("unknown unit or incompatible
dimension"). A parameter with dimension `none` takes only a bare number. Range
limits in a schema apply after conversion. These overrides were checked with
`curf-run <expanded hardware.yaml> --validate`:

```text
--set "models.waveform.params.duration=1 us"            accepted
--set "models.waveform.params.duration={value: 1, unit: us}"  accepted
--set "models.tx_antenna.params.power_gain=30 dB"        accepted
--set "models.waveform.params.duration=1 Hz"             $.models.waveform.params.duration: unknown unit or incompatible dimension
```

In a scenario file, the keys the scenario parser reads itself take bare
numbers in the unit their name gives: `--set "radar.carrier_hz=9.5 GHz"` on
`examples/pulse-doppler-radar/receiver-hardware/hardware.yaml` fails with
"$.radar.carrier_hz: expected a number". Mappings that expansion copies into a
model's `params` follow that model's schema and accept units:
`--set "radar.waveform.duration=1 us"` and
`--set "radar.receiver.stc.range_m=1.5 km"` validate. Scenario keys are listed
in [scenario-reference.md](scenario-reference.md).

## Time bases

| Quantity | Type and unit | Reference |
| --- | --- | --- |
| `Epoch::gps_ns` | `int64`, ns | GPS time. Every absolute instant in the SDK is an `Epoch`. |
| `BlockHeader::epoch` | `Epoch` | Reference time of one block. Every time in a block's host rows (`TxTime`, `RcvTime`, blanking intervals) is seconds after it. |
| Host block times | `f64`, s | Offset from `BlockHeader::epoch`. |
| Device block times | `f64`, s | Offset from `BlockHeader::epoch`. |
| `TimelineDescription::collection_epoch` | `Epoch` | Origin of the timeline's own clock for one collection. |
| Sample axis, `fast_time` and `dechirped` | `f64`, s | Sample $s$ of window $w$ is at $SC0_w + s \cdot SCSS_w$ seconds after the window's receive reference: its receive time `RcvTime`, or for dechirped samples the start of the LO ramp. |
| Sample axis, `fd_stepped` | `f64`, Hz | Sample $s$ is at RF frequency $SC0_w + s \cdot SCSS_w$. |
| `tnow` (detection maps) | `f64`, s | Caller clock value. The Doppler stages set it to `time_origin_s` + (block epoch − `reference_epoch_gps_ns`) from their params; CFAR, `curf.dsp_fmcw_fft.rx_combine` and clustering copy it unchanged. |

- An instant is written as an epoch plus a second offset. A new block epoch
  does not restart any clock: oscillator phase depends only on the absolute
  instant.
- Waveform baseband time is separate from the carrier oscillator. A waveform
  with `WaveformPhasePolicy::reset` measures baseband time from each
  transmission; `continuous` measures it from the waveform's run-level
  origin.
- `ITimeline` queries take an explicit epoch for their offsets, so results do
  not depend on how windows are split into blocks.

### Clocks and phase references

The run context holds 1 to 8 clocks (`ClockReference`: `id`,
`origin_gps_ns`) and 1 to 8 phase references (`PhaseReference`: `id`,
`clock_id`, `origin_gps_ns`, `phase_cycles`). A timeline names its transmit
and receive phase references by ID (`tx_phase_ref_id`, `rx_phase_ref_id`) and
its prepare fails if either ID is missing. The phase of an ideal oscillator of
constant frequency $f$ at instant $t$ is

```math
\phi(t) = \phi_0 + f\,(t - t_0) \pmod 1
```

- $\phi$: oscillator phase, cycles, reduced to $[-0.5, 0.5]$
- $\phi_0$: `phase_cycles` of the reference, cycles
- $f$: frequency, Hz, constant, $0 \le f \le 10^{12}$
- $t$, $t_0$: the instant and the reference's `origin_gps_ns`, s

The host helper `oscillator_fraction` (`src/simulation/contracts/conventions.cpp`)
evaluates it with exact integer nanosecond arithmetic so GPS-scale epochs keep
sub-cycle precision.

`oscillator_fraction` and `mixer_fraction` (`<curf/simulation/conventions.hpp>`)
are host setup helpers for one constant, finite frequency in $[0, 10^{12}]$ Hz;
a frequency outside that range returns `invalid_argument` ("invalid ideal
oscillator input"). For an oscillator whose frequency changes over time, the
phase is the integral of its frequency schedule from the reference origin,
carried continuously across segments; these helpers do not compute it.
`mixer_fraction` accepts a negative delay, as a stepped-FD delay relative to
the SRP can be: with equal references at 1 GHz, a delay of $-1$ ns gives 0
cycles ($+1$ cycle reduced) and $1.25$ ns gives $-0.25$ cycles.

## Sign and phase conventions

- **Time convention.** Complex signals use $e^{+j\omega t}$.
- **Propagation phase.** A received echo carries the phase of the transmit
  oscillator at the emission instant minus the receive oscillator at the
  receive instant. For equal coherent references this is $-f\tau$ cycles for
  delay $\tau$:

  ```math
  \phi_{mix} = \phi_{tx}(t - \tau) - \phi_{rx}(t) = -f\,\tau \quad (\text{equal references})
  ```

  - $\phi_{mix}$: mixer output phase, cycles
  - $f$: carrier frequency, Hz
  - $\tau$: propagation delay, s

  `mixer_fraction` in `src/simulation/contracts/conventions.cpp` implements it.
  `SignalBlockHeader::phase_sgn` is always $-1$ and the contract validation
  refuses any other value.
- **Fast time** uses the full path delay. **Stepped FD** uses the delay
  relative to the scene reference point (SRP), which can be negative.
- **Dechirped FMCW** samples are $TX \cdot \overline{RX}$: the propagation phase
  sign is reversed relative to fast time.
- **Doppler sign.** The Doppler frequency signs are opposite between the two
  time domains; the velocity axes agree. In pulse-Doppler (fast time) data
  the echo phase is $-2\pi f_c \tau$, so an opening range has negative
  Doppler and lands below the zero-Doppler bin:

  ```math
  f_{D,\mathrm{PD}} = -\frac{2\,\dot R}{\lambda}, \qquad v = -\frac{\lambda\,f_D}{2}
  ```

  Dechirped FMCW samples are $\mathrm{LO}\cdot\overline{\mathrm{RX}}$, so the
  same target has positive Doppler and lands above bin $N_D/2$:

  ```math
  f_{D,\mathrm{FMCW}} = +\frac{2\,\dot R}{\lambda_{eff}}, \qquad v = +\frac{\lambda_{eff}\,f_D}{2}
  ```

  - $\dot R$: range rate, m/s, positive for an opening range
  - $\lambda = c/f_c$, m; $\lambda_{eff} = c/f_{eff}$, m (see
    [Doppler bins](#doppler-bins))
  - $v$: radial velocity on the map's velocity axis, m/s

  Positive velocity means an opening range in both: the PD axes use a
  negative velocity step per Doppler bin (`pd_processing_axes` in
  `src/simulation/radio/src/processing.cpp`) and the FMCW axes a positive one
  (`add_doppler_axis` in `src/simulator/plugins/dsp_fmcw_fft/src/stage_fmcw.cpp`).
  `physics.pipeline.pd` (`test_doppler_peak_at_two_v_over_lambda`) checks
  the PD peak bin at $-2v/\lambda$ and the written velocity axis at $+v$;
  `physics.pipeline.fmcw` (`test_doppler_fft_peak_bin_and_sign`) checks the
  FMCW peak at $+2\dot R/\lambda_{eff}$ and the velocity axis at $+\dot R$,
  for receding and approaching targets.
- **Bistatic geometry.** With `LinkGeometry::bistatic`, a delay is the range
  sum $R_t + R_r = c\,\tau$ and the PD velocity axis is the range-rate sum,
  $\dot R_t + \dot R_r = -\lambda f_D$. Only `fast_time` timelines accept
  `geometry: bistatic`; the `dechirped` and `fd_stepped` timeline schemas
  accept only `monostatic`, so composition (and `--validate`) refuses it
  there.
- **Truth Doppler.** `PointTargetTruth::doppler_hz` is
  $-f_c\,(\dot R_t + \dot R_r)/c$ and `range_m` is $(R_t + R_r)/2$.
- **Permittivity.** $\varepsilon = \varepsilon' - j\varepsilon''$ under
  $e^{+j\omega t}$, with the loss term $\varepsilon'' \ge 0$; a passive
  medium has $\operatorname{Im}\varepsilon = -\varepsilon'' \le 0$
  (`ISurfaceReflectivity::reflectivity`).
- **Sample units.** A sample in `SampleUnit::sqrt_w` is a voltage normalized
  so that $|x|^2$ is power in watts at the receive antenna port. Receiver
  gains and output unit changes are separate receiver effects. The contract
  reserves `counts` with dtype `ci16` for ADC codes and `normalized` for
  dimensionless dechirped samples; the shipped stages and effects, including
  the ADC effect, keep `c64` in `sqrt_w`.

## Polarization

- **BSA basis.** On each leg, `look` is the unit vector from the scatterer to
  the sensor. With a vertical hint $\hat v_0$:
  $H = \mathrm{normalize}(\hat v_0 \times \hat\ell)$, $V = \hat\ell \times H$.
  $(H, V, \hat\ell)$ is right-handed. A zero or collinear hint is an error
  (`make_bsa_basis`).
- **Scatter stage projection.** The shipped scatter stage
  (`projection_kernel` in `src/simulator/plugins/simulation/synthesis/carrier_link.cu`)
  accepts only the `scalar_identity` and `diagonal` source forms from
  mechanisms (`kSupportedAmpForms` in
  `src/simulator/plugins/simulation/synthesis/carrier_sink.hpp`) and projects them as
  follows:
  - neither antenna polarized: amplitude $a\,H_{tx} H_{rx}$, the product of
    the two antennas' H components, with no geometric polarization factor;
    `diagonal` is refused, and every receive channel's nominal reference must
    be H;
  - a polarized antenna and `scalar_identity`: $a\,(\mathbf r \cdot \mathbf t)$,
    the dot product of the two scene-frame field vectors. The mesh mechanisms emit
    this form with $a$ already the HH or VV amplitude, so their `polarization` is
    derived from the antennas (H/H or scalar: `hh`, V/V: `vv`), and other antenna
    pairs are refused with meshes;
  - a polarized antenna and `diagonal`: $r^T S\,t$ in a BSA basis built with
    the scene $+\hat z$ as hint and the **transmit** look
    ($\hat\ell$ from the carrier's `entry_pos` toward the transmitter) for
    **both** legs.

  Limits of this projection: the receive leg's own look is not used, so the
  basis is exact only when the receive and transmit looks coincide;
  bistatic timelines refuse polarized antennas
  (`check_bistatic_antennas` in
  `src/simulator/plugins/simulation/synthesis/scatter_stage.cu`), so the difference
  arises only from monostatic platform motion between emission and receive.
  At a vertical look ($\ell = \pm\hat z$, the transmitter directly above or
  below the scatterer) the basis takes $H = +\hat y$ and $V = \hat\ell \times
  H$, the same pole convention as the antenna side (`polarization_basis`), so
  the carrier amplitude stays finite (`physics.pipeline.diagonal_carriers`,
  `test_vertical_look`).
- **Jones vectors** are `[H, V]` components. Right circular is
  $(H + jV)/\sqrt2$ and left circular $(H - jV)/\sqrt2$ (`circular_jones`).
  Antenna patterns are reciprocal antenna vectors: the receive pattern vector
  is not the field of an incoming wave.
- **Projection.** The received amplitude is $r^T S\, t$ for transmit vector
  $t$, receive vector $r$ and scattering matrix $S$, with no complex
  conjugation (`project`).
- **Roll.** A roll $\alpha$ rotates a Jones vector by
  $R(\alpha) = \begin{bmatrix}\cos\alpha & -\sin\alpha \\ \sin\alpha & \cos\alpha\end{bmatrix}$
  and a scattering matrix as $R S R^T$.
- **Compact forms** (`AmpForm`), coefficients in $\sqrt{\mathrm{m}^2}$:

  | Form | Coefficients | Matrix |
  | --- | --- | --- |
  | `scalar_identity` | `[a]` | $a I$ (sphere, trihedral) |
  | `diagonal` | `[S_hh, S_vv]` | $\mathrm{diag}(S_{hh}, S_{vv})$ |
  | `symmetric` | `[S_hh, S_hv, S_vv]` | $S_{vh} = S_{hv}$ |
  | `full` | `[S_hh, S_hv, S_vh, S_vv]` | full |
  | `projected` | `n_pol` values | already projected onto the receive polarization channels |

  The shipped scatter stage refuses `symmetric` and `full` from its
  mechanisms; those forms are defined for the contract and the host helpers
  (`expand_matrix`, `project` in `src/simulation/contracts/conventions.cpp`).

- A timeline's `nominal_rx_jones` is the unit receive polarization reference;
  when not authored it is H.
- **Reference objects.** A sphere or trihedral is $S = I$ and a horizontal
  dihedral $S = \mathrm{diag}(1, -1)$. Rolled by $+45°$ with `rotate_scattering`,
  the dihedral becomes $\begin{bmatrix}0 & 1 \\ 1 & 0\end{bmatrix}$ (positive
  off-diagonal entries). With the same circular sense on transmit and receive
  (`circular_jones(CircularSense::right)` for both), `project` gives 0 for the
  sphere and 1 for the dihedral; right circular transmit with left circular
  receive gives 1 for the sphere. These values come from the host helpers
  `circular_jones`, `rotate_scattering` and `project` in
  `src/simulation/contracts/conventions.cpp`, run against the installed SDK.
- **Monostatic legs.** `make_bsa_basis` depends only on the look and the
  hint, so when the transmit and receive positions coincide (a monostatic
  geometry with no platform motion between emission and receive) the two legs
  have the same look and the same basis.

## Array layouts and axis order

Every tensor is dense and row major: the last axis varies fastest. Ranks are
0 to 5. Extents must fit a signed 32-bit integer (the contract validation
refuses larger ones; MatX itself uses 64-bit indices). In the tables, $Ch$ is receive channels, $W$ receive windows in the
block, $T$ source transmissions in the block (look-back included), $S$
samples per window, $C$ carriers, $P$ pulses, $D$ Doppler bins, $R$ range bins.

| Contract field | Shape | Dtype |
| --- | --- | --- |
| `SignalBlock::data` | `[Ch, W, S]` | `c64` (`ci16` reserved for ADC counts) |
| `PulseArrayBlock::data` | `[channel, pulse, range]` | `c64` in the shipped stages (`f32`, `f64`, `c128` also valid) |
| `DetectionMapBlock::rdmap` | `[batch, Doppler, range]` | `c64` in the shipped stages |
| `DetectionMapBlock::power`, `noise_estimate`, `rdmap_detects` | same as `rdmap` | real type matching `rdmap` (`f32` for `c64`) |
| `CarrierArrays` fields | `[C, ...]`, `[T, C, ...]` or `[T, Ch, C, ...]` by `CarrierLayout` | see [contracts.md](contracts.md#carrierbatch-id-2) |
| `CarrierArrays::amplitude` | `[..., C, K]` source form; `[..., C, n_pol]` projected; `[..., C, Q, n_pol]` with component curves | `c64` |
| `ComplexRasterBlock::data` | `[Ch, Y, X]` | `c64` |
| `TransmitSlice` rows | `[T]`, `[T, 3]`, `[T, 4]` | see contracts |
| `Windows` rows | `[W]`, `[W, 3]`, `[W, 4]`, blanking `[W, B]` | see contracts |
| `DetectionClustersBlock::samples` | `[rows, 3]`, each row a `[batch, Doppler, range]` index | `i64` |
| `DetectionClustersBlock::physical_coordinates` | `[rows, 3]`, each row `[range_m, doppler_hz, radial_velocity_mps]` | `f64` |
| `PointTargetTruth` fields | `[M]`, one row per (target, window) | `i64`, `f64` |
| `InstanceTrack::position` | `[N, K, 3]` | `f64` |
| `ScattererCloud::reflectivity` | `[N, K]` | `c64` |
| Descriptor tables (`ChannelInfo`, `PolChannelInfo`, `ScattererCloud`) | `u8 [count, sizeof(T)]` byte rows | `u8` |

What the leading axis means for each producer:

| Producer | Output | Axes |
| --- | --- | --- |
| `curf.dsp_pc_rd.pulse_compression` | `PulseArrayBlock` | `[channel, pulse of this block, compressed range bin]` |
| `curf.dsp_pc_rd.range_doppler` | `DetectionMapBlock` | `[channel or beam, Doppler bin (P rows), range bin]` |
| `curf.dsp_fmcw_fft.range_fft` | `PulseArrayBlock` | `[RX, chirp, range bin (fft_size)]` |
| `curf.dsp_beamforming.beamforming` | `PulseArrayBlock` | `[beam, pulse, range bin]` |
| `curf.dsp_mti.mti` | `PulseArrayBlock` | same shape and dtype as its input |
| `curf.dsp_fmcw_fft.doppler_fft` | `DetectionMapBlock` | `[RX or beam, Doppler bin (fft_size), range bin]` |
| `curf.dsp_fmcw_fft.rx_combine` | `DetectionMapBlock` | `[1, Doppler bin, range bin]`, `c64` holding the real magnitude $\sqrt{\sum_{RX} \lvert x\rvert^2}$ (phase discarded) |
| `curf.dsp_cfar.cfar` | `DetectionMapBlock` | same as its input |

A run of `examples/fmcw-radar/plugin-point-target/pipeline-rdm.yaml` (8 receive
channels, one beam) writes CFAR maps of shape `[1, 8, 64]` with `rdmap` dtype
`c64`; the beam axis replaces the channel axis. The file with an
`curf.dsp_fmcw_fft.rx_combine` stage added between the Doppler FFT and CFAR passes
`--validate` with its `execution.memory_plan` kept: `rx_combine` implements
stage planning. The ctest `physics.pipeline.fmcw` case
`test_rx_combine_under_memory_plan_matches_unplanned` puts `rx_combine` in
place of the beamformer, with transparent receiver models, runs it with and
without the plan, and requires a real, nonnegative combined map whose peak is
on the target's range bin and identical maps in both runs
([dsp_fmcw_fft](plugins/dsp_fmcw_fft.md#how-to-enable)).

`SignalBlockHeader::window_order` is `physical` (windows in time order) or
`fmcw_loop_major` (dechirped only: `loops` loops of `chirps_per_loop` chirps,
with `chirps_per_loop × loops = W`).

## Range-bin and Doppler-bin sampling

`MapAxes` (`<curf/contracts/data.hpp>`) gives the physical position of
each bin. A producer publishes it with the port capacity, and stages that keep
the bins forward it.

```math
r_i = r_0 + i\,\Delta r, \qquad f_{D,k} = (k - k_0)\,\Delta f_D, \qquad v_k = (k - k_0)\,\Delta v
```

- $r_i$: range of bin $i$, m (`range_origin_m`, `range_bin_spacing_m`)
- $f_{D,k}$: Doppler of bin $k$, Hz (`doppler_bin_spacing_hz`)
- $v_k$: radial velocity of bin $k$, m/s (`velocity_bin_spacing_mps`, signed)
- $k_0$: `doppler_zero_bin`; $-1$ with NaN Doppler steps means the axis has
  no Doppler dimension (`MapAxes::range_only`)

With `LinkGeometry::bistatic` the range axis is the range sum $R_t + R_r$ and
the velocity axis is the range-rate sum.

### Range bins

| Producer | $r_0$ | $\Delta r$ | Bin count |
| --- | --- | --- | --- |
| PD pulse compression | $(SC0 - t_{origin})\,c/2$ | $SCSS\,c/2$ | $S - L + 1$ |
| FMCW range FFT | 0 | $c / (2\,\lvert\kappa\rvert\,N_{fft}/f_s)$ | $N_{fft}$ |

- $SC0$, $SCSS$: the timeline's first sample offset and sample interval, s
- $t_{origin}$: the waveform's `sample_origin_s`, s
- $S$: samples per window; $L$: waveform length in samples (support divided
  by $SCSS$, rounded up; a Gaussian pulse adds one sample for its second
  support endpoint)
- $\lvert\kappa\rvert$: FMCW ramp slope magnitude, Hz/s; $f_s = 1/SCSS$, Hz;
  $N_{fft}$: range FFT size
- $c$: speed of light, m/s; for a bistatic PD timeline the factor $c/2$ is
  $c$ (FMCW timelines cannot be bistatic)

PD: `pd_processing_axes` in `src/simulation/radio/src/processing.cpp`. FMCW:
`range_axis` in `src/simulator/plugins/dsp_fmcw_fft/src/stage_fmcw.cpp`.

### Doppler bins

| Producer | FFT length | $k_0$ | $\Delta f_D$ | $\Delta v$ (monostatic) |
| --- | --- | --- | --- | --- |
| PD range-Doppler | $F$ = next power of two $\ge P$, zero centered, cropped to $P$ rows | $F/2 - \lfloor (F - P)/2 \rfloor$ | $PRF / F$ | $-\dfrac{c}{2 f_c}\,\Delta f_D$ |
| FMCW Doppler FFT | $N_D$ (`fft_size`) | $N_D / 2$ | $\dfrac{1}{N_D\,\cdot \text{stride}/PRF}$ | $+\dfrac{c}{2 f_{eff}}\,\Delta f_D$ |

- $P$: pulses in the CPI; $PRF = 1/$`pri_s`, Hz; $f_c$: timeline carrier, Hz
- stride: the Doppler stage's `chirp_stride`
- $f_{eff}$: the ramp's RF frequency at the center of the capture window,
  Hz

PD Doppler axes exist only when the timeline declares `uniform_pri` and
`constant_carrier`; otherwise the PD axes are range only.

### SAR image axes

`ComplexRasterBlock` has `axis_x` of kind `scene_x`
and `axis_y` of kind `scene_y`, each a strictly increasing `f64` list of pixel
coordinates in meters. The image plane is `grid_origin_scene` plus those
coordinates along the orthonormal `grid_x_direction` and `grid_y_direction`
(scene frame).

## Random numbers, seeds and run identity

- **Generator.** `curf::rng` (`<curf/core/rng.hpp>`) is counter based
  (Philox4x32-10). A draw is a pure function of an `RngKey` (two 64-bit words)
  and a `DrawIndex` (`transmission_id`, `carrier_index`, `draw_index`), so
  results do not depend on block size, launch shape or device. Raw words and
  uniforms are bit-identical on host and device.
- **Keys.** `rng::make_key(seed, namespace_id, entity_id)` derives a key from a
  seed, the FNV-1a-64 hash of a namespace name, and an entity ID.
- **Run key.** `execution.rng` is a list of two words, each a nonnegative
  integer or a string `"0x"` followed by exactly 16 hexadecimal digits. The
  runtime passes it unchanged to every call as `ExecCtx::rng`. The thermal
  noise effect (`curf.simulation.receiver.thermal_noise`) draws from it, indexed by
  each window's nominal transmission ID, the channel and the sample.
- **Model seeds.** Models with their own random state take a `seed` parameter
  and derive their keys from it (for example `curf.simulation.rcs.swerling`).
  Swerling 1 and 3 draw once per `collection_id`; Swerling 2 and 4 once per
  transmission ID. Draws are keyed by stable IDs (target ID, transmission ID),
  never by array positions.
- **Run identity.** `BlockHeader` carries `run_id`, `scenario_id`,
  `scene_version`, `receiver_id`, `block_index` and `provenance_hash`. The
  executor refuses a published record whose header identity differs from the
  current block's. `curf-run` takes the run context's `run_id`,
  `scenario_id` and `scene_version` from the first block and refuses a run
  whose blocks differ; an expanded scenario writes 1 for all three
  ([run context](cli-reference.md#run-context)).
- **Transmission IDs** are stable 64-bit identities, not row indices, and need
  not be contiguous. A window's `NominalTx` names a transmission ID; the device
  cache's `nominal_tx` is a row index into the block's `[T]` rows.
- **Repartition.** When the memory planner splits or merges authored blocks,
  windows, transmission IDs, times, epoch and keyed draws stay the same; only
  block indices and window counts change.

## Device and host memory

- One logical CUDA device, 0, per run. CUDA device IDs in tensors are logical
  IDs in the process's CUDA device mask.
- `TensorView` (`<curf/core/types.hpp>`) borrows a dense row-major tensor:
  data pointer, dtype, memory category (`host`, `host_pinned`, `cuda`,
  `cuda_managed`), rank, device ID and shape. It owns nothing.
- CUDA tensors are 256-byte aligned and have a nonnegative device ID. Host and
  pinned tensors have device ID $-1$.
- An absent optional tensor is exactly `TensorView{}` (all fields zero). A
  present tensor with zero elements has its dtype, memory category and shape
  set. A required field cannot be absent. Presence bits in each header say
  which optional groups are present.
- Shape and descriptor rows that validation reads are host or pinned host
  memory; bulk payloads (signals, carriers, maps, images) are CUDA memory
  inside the pipeline. Structural validation never reads CUDA memory.
- The executor owns output tensors and allocates them from three pools with
  fixed budgets (`device_budget_bytes`, `pinned_budget_bytes`,
  `host_budget_bytes`). A full pool returns `work_limit`; pools never grow.
  Every allocation is rounded to 256 bytes.
- A stage or model allocates its own storage during `prepare`, through the
  run's allocator (`RunContext::alloc`, `prepare_tensor`, `prepare_stream`).
  The runtime seals the allocator when preparation ends: after that,
  `IAllocator::allocate` returns null and `prepare_tensor` fails
  (`PreparedAllocator` in `src/simulator/runtime/executor/pipeline.cpp`). Per-call
  scratch comes from `ExecCtx::workspace`, sized by the declared
  `WorkspaceRequirements`.
- Work is ordered with CUDA events and streams. A call that returns has only
  enqueued its work. A consumer that keeps a payload past its call retains the
  record's owner (`ContractOwner`, `OutputLease`) and registers its stream with
  `record_use`; storage is reused only after every registered stream has
  passed its last use.

## Source code

These rules bind every source file in this repository, shipped plug-ins and tests alike. A plug-in
outside the repository may follow them; nothing checks it.

### Registered type names

A stage or model type is registered as `curf.<plugin>.<name>`, where `<plugin>` is the
plug-in's own name without the `curf.` prefix (the `PLUGIN_NAME` given to
`curf_add_plugin`) and `<name>` is lowercase `snake_case`. A plug-in that registers several
types of one family adds one group level, `curf.<plugin>.<group>.<name>`; the simulation
plug-in uses the groups `scene`, `rcs`, `waveform`, `antenna`, `propagation`, `platform`,
`receiver`, `scattering`, `stage`, `sar` and `io`, and registers `curf.simulation.timeline`
without a group. The type name says which plug-in to load:
`curf.dsp_cfar.cfar` comes from `libcurf_dsp_cfar_plugin.so`.

Random-number namespaces are stable numeric keys of the generator. Keep published stream IDs
fixed when names change so a fixed seed produces the same draws.

### Identifiers

| Kind | Form | Example |
|---|---|---|
| Types, classes, structs, aliases | `PascalCase` | `SignalBlock`, `RunContext` |
| Functions, methods, variables, members | `snake_case`; members of classes with private state end in `_` | `device_view()`, `carrier_hz`, `stream_` |
| Constants (`constexpr` or `const` at namespace or class scope) | `kPascalCase`, with a unit suffix after an underscore | `kSpeedOfLight`, `kMaxTaperNbar`, `kCrossingStep_m` |
| Enumerators of `enum class` | `snake_case` | `StatusCode::invalid_argument` |
| Macros | `CURF_UPPER_CASE` | `CURF_CORE_EXPORT` |
| Files | `snake_case.hpp`, `.cpp`, `.cu`, `.cuh` | `sigma0_tables.cu` |

A physical quantity carries its unit as a suffix: `_m`, `_s`, `_ns`, `_hz`, `_rad`, `_deg`,
`_mps`, `_db`, `_w`, `_m2`. Code lives in namespace `curf` or one of its nested namespaces;
implementation details go in a `detail` namespace or an unnamed namespace.

### Plug-in layout

```text
src/simulator/plugins/<plugin>/
  CMakeLists.txt        curf_add_plugin(... PLUGIN_NAME curf.<plugin> ...)
  README.md             what the plug-in registers and where it is documented
  plugin_entry.cpp      the plug-in entry point and its registrations
  <concern>/            one directory per concern (sources and private headers),
                        or src/ when the plug-in has a single concern
  tools/                developer programs built with the plug-in
  LICENSE*              third-party licenses
```

A plug-in's version is the SDK version. Code shared by several plug-ins goes into a library at the
repository root (for example `src/signal/`, the `dsp` library), not into one plug-in that the others
reach into. The plug-in then holds only its stages and its entry point.

### Errors

No SDK call throws. A fallible call returns `curf::Status` and is `noexcept`; exceptions from
third-party code are caught at the boundary. `Status` is `[[nodiscard]]`. Build a refusal with
the helpers of `<curf/core/status.hpp>` (`invalid`, `unsupported`, ...), not with a private copy,
and read schema values with the helpers of `<curf/simulator/config/params.hpp>`. Constants such as
$\pi$ and $c$ come from `<curf/core/constants.hpp>`.

### Comments and documentation

- Every file starts with the SPDX header (`SPDX-FileCopyrightText: Copyright (c) <year> NVIDIA
  CORPORATION & AFFILIATES. All rights reserved.` and `SPDX-License-Identifier`), then a
  `/** @file @brief ... */` block saying what the file holds.
- Public declarations carry a `/** ... */` comment that states what the call does, its
  preconditions and its refusals; `//` comments inside functions explain why, not what. A
  field's short note follows it as `///<`, and members that share one comment sit between
  `/// @{` and `/// @}`, so the generated API reference ([api-reference.md](api-reference.md))
  shows them.
- A comment describes the code as it is. It cites published sources (author, year, equation) for
  physics and numbers, and the public documentation under `docs` for rules. It does not cite
  planning documents, decision or milestone numbers, reviews, dates or earlier implementations.
- American English.

### Formatting and checks

C++ and CUDA follow the repository's `.clang-format` (Google based, 100 columns) and
`.clang-tidy`; Python follows `ruff` with the settings in `pyproject.toml`. The build defines
`curf-format-check` and `curf-tidy-check` ([build reference](build-reference.md)).

### File size

A file holds one concern a reader can take in whole. As a guide, split a production file that
grows past about 1,500 lines and a test file past about 2,000, at a boundary of concern or of
behavior under test, never into numbered parts. The limit is a review guide, not a check; a
generated table or a single cohesive kernel may stay longer.

### Tests

A test is registered as `<component>.<unit>.<check>` (some have only `<component>.<check>`, such as `rng.host`) and carries the label `host` or `gpu`, plus
`slow` when it takes more than about two minutes. A test never reports success for a case it did
not run: a case that needs a missing input is reported as skipped. The
[testing guide](../tests/README.md) describes the layout, the labels and the GPU resource lock.

## Where the physics is

- Echo synthesis, link budget and noise: [physics/signal-synthesis.md](physics/signal-synthesis.md)
- Waveforms, pulse compression, Doppler, CFAR: [physics/waveforms-and-processing.md](physics/waveforms-and-processing.md)
- SAR image formation: [physics/sar-imaging.md](physics/sar-imaging.md)
- Bistatic geometry: [physics/bistatic.md](physics/bistatic.md)
- Antennas and propagation: [physics/antenna-and-propagation.md](physics/antenna-and-propagation.md)
- Receiver hardware: [physics/receiver-hardware.md](physics/receiver-hardware.md)
