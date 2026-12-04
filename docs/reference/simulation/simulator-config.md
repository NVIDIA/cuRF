<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Configuring `curf::Simulator`: a guide to every input

This guide explains, in plain words, every struct, enum and field you fill in to run
`curf::Simulator` ([`simulator.hpp`](../../../include/curf/simulator/simulator.hpp)): what
each one is, its unit and convention, its default and what that default means, when you must
set it, what values it takes, a typical value, what it interacts with, and what happens when it
is wrong. It is written for a radar engineer who has not seen this code before and is not a
naval architect, oceanographer or electromagnetics-solver specialist; domain terms are explained
where they first appear.

The [embedded dwell contracts](embedded-dwells.md) describe timing, output
lifetime, updates, rebuilds, and failures. The [Simulation model reference](plugins/simulation.md)
and [physics explanation](../../explanation/simulation/physics/signal-synthesis.md) describe
the underlying models.

Typical values are marked as one of two kinds: **(example)** means the value is used by one of
the [example programs](../../../examples/simulation/embedded/README.md) in this repository, named in
the text; **(rule of thumb)** means a general engineering guide that this repository does not
check.

Contents:

- [How the pieces fit](#how-the-pieces-fit)
- [Conventions used everywhere](#conventions-used-everywhere)
- [Which parts you need for which run](#which-parts-you-need-for-which-run)
- [`SimulatorConfig` at a glance](#simulatorconfig-at-a-glance)
- [Targets](#targets): `TrajectoryTimes`, `Fluctuation`, `TargetTrajectory`, `PlainTarget`,
  `TargetUpdate`
- [The first dwell's targets and beam](#the-first-dwells-targets-and-beam):
  `SimulatorConfig::targets`, `SimulatorConfig::beam` (`Beams`)
- [Platform trajectories](#platform-trajectories): `PlatformTrajectory`
- [Motion models](#motion-models): `MotionKind`, `TrackKind`, `Sinusoid`, the seakeeping types
  (`SeakeepingMethod`, `WaterplaneShape`, `HullModes`, `Waterplane`, `SeakeepingHull`,
  `Seakeeping`), `MotionModel`
- [Platforms](#platforms): `PlatformRole`, `Platform`
- [Timing](#timing)
- [Waveform](#waveform): `WaveformFamily`, `PolyphaseCode`, `Waveform`
- [Antennas](#antennas): `AntennaType`, `PatternFamily`, `PolarizationKind`, `Polarization`,
  `AntennaTable`, `AntennaPattern`, `ReceiveArray`, `Antenna`
- [Receiver](#receiver): `Stc`, `NoiseMode`, `Noise`, `PhaseErrorMode`, `PhaseError`,
  `FilterFamily`, `Filter`, `IqImbalance`, `Adc`, `Correction`, `Receiver`
- [Beams](#beams): `Beam`, `AntennaSide`
- [Scene options](#scene-options): `SceneOptions`
- [Advanced](#advanced): `PropagationType`, `Propagation`, `DelaySampling`, `PulseMotion`,
  `Synthesis`, `Advanced`
- [FMCW ramps](#fmcw-ramps): `Sweep`, `Ramp`
- [Mode and domain](#mode-and-domain): `Mode`, `SampleDomain`
- [SAR in the frequency domain](#sar-in-the-frequency-domain): `SarCollection`
- [Land clutter](#land-clutter): `ClutterShapeKind`, `ClutterAnnulus`, `ClutterShape`,
  `ClutterTerrainPreset`, `ClutterTerrainKind`, `Sigma0Table`, `ClutterTerrain`, `ClutterFamily`,
  `ClutterDistribution`, `ClutterRegion`, `LandClutter`
- [Terrain](#terrain): `SurfacePreset`, `ReliefStyle`, `Relief`, `LandCoverFractions`,
  `Hedgerows`, `SurfaceCover`, `Soil`, `FoliageVariation`, `VegetationTemplates`,
  `TerrainSurface`, `TerrainRegion`, `TerrainComponents`, `TerrainClutter`, `ObjectMode`,
  `TerrainObject`, `Terrain`
- [Sea](#sea): `SeaOverrides`, `SeaRegion`, `SeaTile`, `SeaSecondOrder`, `OceanSurface`,
  `SeaComponents`, `SeaPatchRegion`, `SeaClutter`, `Sea`
- [Meshes](#meshes): `MeshShape`, `ProceduralMesh`, `MeshSource`, `MeshBody`, `MeshMethod`,
  `MeshDiffuse`, `MeshGrid`, `MeshFacetSeeds`, `MeshDiscovery`, `MeshScattering`, `Mesh`,
  `MeshSurface`, `SurfaceRoughness`, `MeshSurfacePatch`, `MeshScene`
- [Wakes](#wakes): `WakeComponents`, `WakeEvaluation`, `KelvinRefinement`, `WakeVessel`,
  `Wakes`
- [`SimulatorConfig`](#simulatorconfig)
- [The calls after setup](#the-calls-after-setup): the update calls, `execute()`,
  `set_output_storage` (`OutputStorage`), and what comes back (`NextDwell`, `DwellOutput`,
  `SarDescription`, `PulseInfo`)
- [Common mistakes](#common-mistakes)

## How the pieces fit

You describe the whole radar once, in one `sim::SimulatorConfig`, and hand it to `setup()`.
`setup()` checks every value, copies everything, and prepares the processing pipeline for the
first dwell. A *dwell* is one coherent batch of pulses (or FMCW ramps): `timing.pulses` pulses
whose raw receive samples come back as one buffer shaped `[channels, pulses, samples]`. Then, for
each dwell:

```cpp
#include <curf/simulator/simulator.hpp>
namespace sim = curf::sim;

config.targets = first_targets;          // optional: the first dwell's targets
config.beam = {transmit_beam, receive_beam};  // optional: the first dwell's beams
curf::Simulator simulator;
if (!curf::is_ok(simulator.setup(config))) { /* read simulator.last_error() */ }
for (int dwell = 0; dwell < dwells; ++dwell) {
  sim::NextDwell next;
  simulator.next_dwell(next);             // when the next dwell starts, and what knots must cover
  if (dwell > 0) {                        // the first dwell's world is in the configuration
    simulator.update_targets(targets);      // optional: new targets / knots for this dwell
    simulator.update_platform(trajectory);  // optional: new platform knots
    simulator.update_beam(beam);            // optional: point the antenna
  }
  simulator.execute();                    // run the whole dwell; returns when the IQ is written
  sim::DwellOutput iq;
  simulator.host_output(iq);              // or device_output(iq) for the GPU copy
}
```

- `setup()` holds the radar (timing, waveform, antennas, receiver), the platforms, the motion
  models, the capacities, the start time, every kind of scene content (land clutter, terrain,
  sea, meshes, wakes) and, optionally, the first dwell's point targets and beams. Scene content
  and motion models can be changed only by another `setup()`.
- The `update_*` calls replace one part between dwells: `update_timing`, `update_waveform`,
  `update_receiver`, `update_antenna`, `update_beam`, `update_targets`, `update_platform`. Each
  is checked and copied when you call it and applied by the next `execute()`;
  `last_dwell()` tells whether a dwell took them in place or rebuilt, and why.
- `execute()` runs one whole dwell. It applies the pending updates either to the prepared
  pipeline in place (fast) or by building a new pipeline (slower); the samples are the same
  either way ([in place or rebuilt](embedded-dwells.md#in-place-or-rebuilt)).
- The first dwell's targets and beams go in the configuration (`SimulatorConfig::targets`,
  `SimulatorConfig::beam`): `setup()` then prepares the real first dwell and the first
  `execute()` runs it without building anything. Without them there are no targets after
  `setup()` and the first `update_targets()` gives them; the first dwell then takes them in
  place, by a restage of the pipeline `setup()` built, except where that pipeline cannot run
  another dwell (FMCW, SAR's frequency domain, terrain, the sea, meshes, wakes), which rebuild it
  ([the first dwell's targets and beam](#the-first-dwells-targets-and-beam)).
- Every call returns a `curf::Status`. A refused call changes nothing; `last_error()` names
  the field (`path`, such as `"timing.prf_hz"`) and says why (`message`).
  ([failures](embedded-dwells.md#failures)).

## Conventions used everywhere

**Units.** Every number is an SI `double` (or an integer count) whose unit is in its name:
`_m` meters, `_s` seconds, `_hz` hertz, `_m_s` meters per second, `_rad` radians, `_rad_s`
radians per second, `_w` watts, `_sqrt_w` square root of watts (a complex voltage-like amplitude
whose squared magnitude is watts), `_sqm` and `_m2` square meters, `_k` kelvin. A few fields
are in degrees (`_deg`) or decibels (`_db`) because the model they configure takes them that
way; their names say so. "Linear power ratio" means a plain factor such as 2.0 for 3 dB, never
dB. "Linear voltage" means an amplitude factor (its square is the power factor).

**The scene frame.** One local Cartesian frame in meters with **+z up**; x and y are
horizontal. It has no geodetic origin: you choose what the origin is (the examples put the radar
or the scene center there) and what x and y mean (the examples treat +x as east and +y as
north). Every position and velocity in the configuration is in this frame unless the field says
"body". Every azimuth, heading or direction angle is measured **counterclockwise from +x toward
+y** (not a compass bearing): with +x east and +y north, 0 is east and π/2 (90°) is north.

**Body frames.** Each platform, motion model, mesh and terrain object has a body frame that moves
with it: **+x forward** (the bow, the nose, an antenna's boresight direction when not mounted
otherwise), **+y to the left** (port), **+z up** ([conventions](conventions.md#coordinate-frames)).
Antenna element offsets (`ReceiveArray`) are in the body frame of the platform that carries them.

**Attitude quaternions.** Every attitude and mounting is a unit quaternion stored **scalar first,
`[w, x, y, z]`**. It is the active rotation that takes a vector from the frame named first to the
frame named second: an attitude "body-to-scene" `q` turns a body vector into scene coordinates,
`p_scene = R(q) p_body`. A rotation by angle θ about the unit axis `u` is
`[cos(θ/2), u_x sin(θ/2), u_y sin(θ/2), u_z sin(θ/2)]`; the identity is `[1, 0, 0, 0]`. So a body
turned to face +y (north in the examples' reading), 90° about +z, is
`[cos 45°, 0, 0, sin 45°]` (the [bistatic example](../../../examples/simulation/embedded/bistatic/main.cpp)).
Each quaternion must have a norm within 1e-3 of 1; it is rescaled to exactly 1. Which rotation
each field holds:

| Field | Rotates from | to |
|---|---|---|
| `PlatformTrajectory::attitude`, `MotionModel::attitude`, `Mesh::attitude` | body | scene |
| `AntennaPattern::pattern_to_body` | antenna pattern frame (boresight +x) | platform body |
| `MeshBody::attitude` | mesh file coordinates | mesh body |

Angular rates, where they appear, are about scene axes in rad/s.

**Time.** An absolute time is a `curf::Epoch`, a struct with one member `gps_ns`: integer
nanoseconds on the GPS time scale, which must be 0 or more. The examples use
`curf::Epoch{1400000000000000000}` (example). Everything else is a `double` in seconds
*relative to* some epoch: knot times relative to `TrajectoryTimes::reference`, pulse times
relative to the dwell's start, and so on.

**The motion reference.** Time zero of every built-in motion is the start of the *first dwell
after `setup()`*, called S₀ in the reference: `config.epoch`, or the start you pass to the
first `execute(start)`. A plain target's `position_m` is its position at S₀, not at the start
of the current dwell; a motion model without its own `reference` starts at S₀. Later dwells
continue the same motion ([the motion reference](embedded-dwells.md#the-motion-reference-across-dwells)).

**Absent values.** A `std::optional` field that you leave empty (`std::nullopt`) means "not
given": the model's own default applies, as if a scenario file omitted the key. The guide states
that default for each one. A plain (non-optional) field with a default of 0 is often a
*placeholder*, not a usable value: `setup()` refuses it when the field is needed. The tables
mark these "required".

**Spans and strings.** The configuration holds `std::span` views of your arrays and
`std::string_view` views of your strings. They are read only while the call that receives them
runs (`setup()` or the `update_*` call): the Simulator copies what it needs, so your arrays only
have to live until that call returns. Files named by a path (mesh OBJ and material files, an RAO
file, a terrain layer directory) are different: the Simulator records them at `setup()` and
refuses any later `execute()` if they changed ([common mistakes](#common-mistakes)).

**Designated initializers.** The structs are aggregates; the examples fill them with C++20
designated initializers in declaration order, leaving out whatever keeps its default:

```cpp
const sim::AntennaPattern beam{.type = sim::AntennaType::analytic,
                               .family = sim::PatternFamily::gaussian,
                               .az_beamwidth_rad = 10.0 * kDegree,
                               .el_beamwidth_rad = 10.0 * kDegree,
                               .power_gain = 400.0};
```

## Which parts you need for which run

Every run needs `timing`, `waveform.carrier_hz` and the waveform's family fields, and in practice
`receiver.noise` (the default receiver adds no noise) and an antenna `power_gain`. The table lists
what each kind of run adds.

| Run | Set | Example |
|---|---|---|
| Pulse-Doppler, monostatic | `mode = pulse_doppler` (default); `scene.max_targets`/`max_knots`; targets by `update_targets`; a platform on knots or a motion model, or none (static at the origin) | [closed-loop](../../../examples/simulation/embedded/closed-loop/README.md), [motion-models](../../../examples/simulation/embedded/motion-models/README.md) |
| SAR, fast time | `mode = sar`; no `antenna.array`; no history pulses; a moving platform | [sar](../../../examples/simulation/embedded/sar/README.md) |
| SAR, stepped frequency | `mode = sar`, `domain = frequency`, `sar` (`SarCollection`), `timing.sample_rate_hz` and `sample_delay_s` 0; usually `waveform.family = ideal_fd`; platform on knots or a linear motion model | [sar](../../../examples/simulation/embedded/sar/README.md), [terrain-sar](../../../examples/simulation/embedded/terrain-sar/README.md) |
| FMCW, TDM-MIMO | `mode = fmcw`, `ramp`; for MIMO `antenna.array.tx_offsets_body_m` and `ramp.tx_sequence` | [fmcw-mimo](../../../examples/simulation/embedded/fmcw-mimo/README.md) |
| Bistatic pulse-Doppler | two `platforms`, roles `transmitter` and `receiver`, distinct `entity_id`; scalar antennas | [bistatic](../../../examples/simulation/embedded/bistatic/README.md) |
| Land clutter | `clutter` (`LandClutter`); pulse-Doppler or FMCW; usually a larger `advanced.device_memory_budget_bytes` | [land-clutter](../../../examples/simulation/embedded/land-clutter/README.md) |
| Terrain and vegetation | `terrain` (`Terrain`); SAR; polarized antennas; carrier in C or X band | [terrain-sar](../../../examples/simulation/embedded/terrain-sar/README.md) |
| Sea surface and sea clutter | `sea` (`Sea`) with its `clutter` (`SeaClutter`); pulse-Doppler or SAR; polarized antennas; carrier in C or X band | [sea-clutter](../../../examples/simulation/embedded/sea-clutter/README.md) |
| Meshes (PO, SBR, a traced scene, a scatterer table) | `meshes`, optionally `mesh_scene`; a build with OptiX, except for table meshes; a larger device budget | [meshes](../../../examples/simulation/embedded/meshes/README.md) |
| Vessel wakes | `sea`, a hull in `meshes`, `wakes`; a build with OptiX for a vessel | [vessel-wake](../../../examples/simulation/embedded/vessel-wake/README.md) |
| Ship motion on waves | `sea` (`Sea::clutter` optional), a `MotionKind::seakeeping` model on a base track; pulse-Doppler or SAR in fast time | [ship-motion](../../../examples/simulation/embedded/ship-motion/README.md) |

Where each kind of content is allowed, in one view (from the header; the reference's sections
give the refusals):

| Content | Pulse-Doppler | SAR fast time | SAR stepped frequency | FMCW | Bistatic |
|---|---|---|---|---|---|
| Point targets | yes | yes | yes | yes | yes (pulse-Doppler only) |
| Land clutter | yes | no | no | yes | no |
| Terrain | no | yes | yes | no | no |
| Sea, wakes | yes | yes | yes | no | no |
| Meshes | yes | yes | yes | yes | no |
| Ship motion (seakeeping) | yes | yes | no | no (needs the sea) | no |

A sea cannot be combined with land clutter or terrain.

## `SimulatorConfig` at a glance

The members of `SimulatorConfig`, with the section of this guide that explains each. The full
section on the struct itself is [below](#simulatorconfig).

| Member | Type | Default | Section |
|---|---|---|---|
| `timing` | `Timing` | placeholders: must be set | [Timing](#timing) |
| `waveform` | `Waveform` | `carrier_hz` 0 (must be set), LFM with zero duration | [Waveform](#waveform) |
| `antenna` | `Antenna` | isotropic, gain 1, one channel | [Antennas](#antennas) |
| `receiver` | `Receiver` | empty: no noise, no effects | [Receiver](#receiver) |
| `platforms` | span of `Platform` | empty: one monostatic platform at the origin | [Platforms](#platforms) |
| `scene` | `SceneOptions` | capacities 0, RCS seed 42 | [Scene options](#scene-options) |
| `advanced` | `Advanced` | the scenario file's defaults | [Advanced](#advanced) |
| `epoch` | `curf::Epoch` | GPS 0 | [`SimulatorConfig`](#simulatorconfig) |
| `mode` | `Mode` | `pulse_doppler` | [Mode and domain](#mode-and-domain) |
| `domain` | `SampleDomain` | `time` | [Mode and domain](#mode-and-domain) |
| `ramp` | `Ramp` | FMCW only | [FMCW ramps](#fmcw-ramps) |
| `clutter` | optional `LandClutter` | absent | [Land clutter](#land-clutter) |
| `motions` | span of `MotionModel` | empty | [Motion models](#motion-models) |
| `sar` | `SarCollection` | SAR stepped frequency only | [SAR in the frequency domain](#sar-in-the-frequency-domain) |
| `terrain` | optional `Terrain` | absent | [Terrain](#terrain) |
| `sea` | optional `Sea` | absent | [Sea](#sea) |
| `meshes` | span of `Mesh` | empty | [Meshes](#meshes) |
| `mesh_scene` | optional `MeshScene` | absent | [Meshes](#meshes) |
| `wakes` | optional `Wakes` | absent | [Wakes](#wakes) |
| `targets` | optional `TargetUpdate` | absent: no targets | [The first dwell's targets and beam](#the-first-dwells-targets-and-beam) |
| `beam` | `Beams` | neither side steered | [The first dwell's targets and beam](#the-first-dwells-targets-and-beam) |
| `capacity` | `Capacity` | 0: the configured pulse count and code length | [Capacity](#capacity) |

The sections below follow the order in which the header declares the types, which starts with
the target types that `update_targets` takes.

## Targets

The first dwell's point targets can be given in the configuration (`SimulatorConfig::targets`,
a `TargetUpdate`; see [below](#the-first-dwells-targets-and-beam)); without them there are none
after `setup()`. Each `update_targets(sim::TargetUpdate)` call replaces the whole list, the
configuration's included. A point target is an ideal
scatterer with a radar cross section (RCS). There are two kinds, which you can mix in one update:

- a **trajectory target** (`TargetTrajectory`): you give its position (and optionally its
  velocity) at a list of times, called *knots*, and the Simulator interpolates between them. Use
  this when your program moves the target itself (a flight model, a tracker's truth, recorded
  data).
- a **plain target** (`PlainTarget`): one position and one constant velocity, either in the scene
  frame or riding a built-in motion model (`SimulatorConfig::motions`). Use this when the motion
  has a closed form (a straight line, a turning track, a ship on the waves) and you do not want to
  send knots every dwell.

> **`TargetTrajectory` or `PlainTarget`?** A `TargetTrajectory` carries *sampled positions at
> absolute times* and must be resent (or sent once with knots far enough ahead) to cover every
> dwell; it cannot ride a motion model. A `PlainTarget` carries *one position at the motion
> reference S₀ plus a constant velocity*, needs no knots, and can sit on a moving body (a point on
> a ship's mast, say). A scene with only trajectory targets is applied in place between dwells
> when it fits the capacities; any update of a scene that holds a plain target rebuilds the
> pipeline ([the two scene forms](embedded-dwells.md#motion-models)).

### `TrajectoryTimes`

The knot grid: *when* the knots are. Knot k is at `reference + times_s[k]` seconds. Used by
`TargetUpdate::times` (one grid shared by every trajectory target) and by
`PlatformTrajectory::times` (one grid per platform or sampled motion model).

| Field | Meaning | Units | Default | Required | Range / typical |
|---|---|---|---|---|---|
| `reference` | The absolute time the knot times count from. Any epoch works; the examples use the dwell's start from `next_dwell()` or `config.epoch`. | `Epoch` (GPS ns) | GPS 0 | yes, whenever there are knots | any. Typical: `next.start` (example: closed-loop) |
| `times_s` | The knot times, seconds after `reference`. | s | empty | at least one knot for any trajectory target; for a platform, empty means "no knots" (static at the origin) | finite, strictly increasing, within 2^35 s of `reference`. Typical: `{next.first_query_s, next.duration_s}` for straight-line motion (example: fmcw-mimo), 5 evenly spaced knots for a turning aircraft (example: closed-loop) |

**Coverage.** The knots must span every instant the dwell asks about: the first knot at or before
`next.start + next.first_query_s` and the last at or after `next.start + next.last_query_s`
(values from `next_dwell()`). Nothing is extrapolated. Knots may cover many dwells at once; then
you need not resend them. `execute()` refuses knots that do not cover the dwell
(`invalid_argument`, path `targets.times`, `platform.times` or `platforms[i].trajectory.times`)
([coverage](embedded-dwells.md#trajectories)).

### `Fluctuation`

How a target's RCS varies from look to look. The **Swerling models** are the standard
statistical descriptions of a fluctuating radar target:

| Value | Meaning |
|---|---|
| `swerling_0` (default) | Constant RCS: the target returns exactly `rcs_sqm` every pulse. |
| `swerling_1` | Many comparable scatterers: power exponentially distributed (unit mean times `rcs_sqm`), one draw per target per *collection* (per dwell here: each dwell has its own collection ID). |
| `swerling_2` | As Swerling 1 but a new draw every *pulse* (per transmission ID). |
| `swerling_3` | One dominant scatterer plus small ones: chi-square with four degrees of freedom, unit mean, one draw per collection. |
| `swerling_4` | As Swerling 3, a new draw every pulse. |

The draws are keyed by the target's `id`, the collection or transmission ID and
`SceneOptions::rcs_seed`; they never repeat within one `setup()`
([dwell identity](embedded-dwells.md#dwell-identity),
[antennas and propagation](../../explanation/simulation/physics/antenna-and-propagation.md)).

### `TargetTrajectory`

One point target on its own knots. The knot times are those of the update's `TargetUpdate::times`.

```cpp
const std::vector<double> times{next.first_query_s, next.duration_s};       // two knots
const std::vector<Vec3> where{p0, p1}, speed{v, v};                          // one row per knot
const sim::TargetTrajectory aircraft{.id = 1, .rcs_sqm = 5.0,
                                     .position_m = where, .velocity_m_s = speed};
simulator.update_targets({{next.start, times}, {&aircraft, 1}});
```

| Field | Meaning | Units | Default | Required | Range / typical |
|---|---|---|---|---|---|
| `id` | The target's number. It keys the target's Swerling draws (two targets with one ID share their draws) and, with a silhouette area, its forward-scatter lobe. | – | 0 (refused) | yes | ≥ 1. Distinct among targets that have `silhouette_area_m2`. Typical: 1, 2, 3, … |
| `rcs_sqm` | Mean radar cross section σ. | m² | 1 | no | finite, ≥ 0. Typical: 1 (a person, example: fmcw-mimo), 5 to 20 (aircraft, examples: closed-loop, bistatic), 100 (a corner reflector, example: sar) |
| `fluctuation` | The Swerling model above. | – | `swerling_0` | no | an enumerator |
| `coefficient` | A complex factor `[re, im]` that multiplies the target's return; it does not replace the RCS. `[1, 0]` leaves the return as is; `[-1, 0]` flips its sign; `[0, 1]` adds 90° of phase. | – | `[1, 0]` | no | finite |
| `silhouette_area_m2` | The area of the target's shadow outline seen along the line between transmitter and receiver. When given, the RCS gains a **forward-scatter lobe**: the strong return a body gives when it lies almost on the line between a transmitter and a receiver (bistatic angle near 180°), modeled as the diffraction lobe of a disk of this area ([bistatic physics](../../explanation/simulation/physics/bistatic.md)). It matters only in the [bistatic](#platforms) geometry. | m² | absent: no lobe | no | finite, > 0. Typical: the target's frontal area, e.g. tens of m² for an airliner (rule of thumb) |
| `position_m` | Scene-frame position at each knot. | m | empty | yes: one row per knot | finite; each component at most 1.7e38 m |
| `velocity_m_s` | Scene-frame velocity at each knot. Empty: each knot takes the centered difference of its neighbors' positions (one-sided at the ends; zero with one knot). Give it when you know it: with velocities the motion between knots is exactly a cubic through positions *and* velocities. | m/s | empty | no | empty or one row per knot; each component at most the speed of light |

Between knots the position is the cubic Hermite curve through the two knots' positions and
velocities, and the velocity its derivative; a query exactly on a knot returns that knot's row.
To reproduce constant-velocity motion exactly, give one knot per pulse time with the velocity at
every knot. For a constant-velocity path use `x0 + v*t` with velocity `v` at each pulse time. The sampled motion returns each authored knot exactly.

Changing a target's `silhouette_area_m2` or the set of IDs that have one rebuilds the pipeline;
everything else in a trajectory update within the capacities is applied in place.

### `PlainTarget`

One point target as a scenario file writes it: a position and a constant velocity, in the scene
frame or on a motion model.

```cpp
// A 100 m^2 reflector on the tug's funnel top, 20 m above the tug's center of gravity,
// riding the tug's seakeeping model (motions[3]).
const sim::PlainTarget reflector{.id = 1, .rcs_sqm = 100.0,
                                 .position_m = {0.0, 0.0, 20.0}, .body = 3};
simulator.update_targets({.plain = {&reflector, 1}});   // (example: ship-motion)
```

| Field | Meaning | Units | Default | Required | Range / typical |
|---|---|---|---|---|---|
| `id` | As `TargetTrajectory::id`. | – | 0 (refused) | yes | ≥ 1 |
| `rcs_sqm` | As `TargetTrajectory::rcs_sqm`. | m² | 1 | no | finite, ≥ 0 |
| `fluctuation` | As `TargetTrajectory::fluctuation`. | – | `swerling_0` | no | an enumerator |
| `coefficient` | As `TargetTrajectory::coefficient`. | – | `[1, 0]` | no | finite |
| `silhouette_area_m2` | As `TargetTrajectory::silhouette_area_m2`. | m² | absent | no | > 0 |
| `position_m` | Without `body`: the scene-frame position **at the motion reference S₀** (the start of the first dwell after `setup()`), not at the current dwell. With `body`: the position in that body's frame (x forward, y port, z up, from the body's origin). | m | `[0, 0, 0]` | no | finite |
| `velocity_m_s` | Constant velocity in the same frame as `position_m`. Without `body` the target is at `position_m + velocity_m_s (t − S₀)`. With `body`, the target moves relative to the body and the body's own motion is added. | m/s | `[0, 0, 0]` | no | finite |
| `body` | The motion model the target rides: an index into `SimulatorConfig::motions`. Absent: the scene frame. On a body with pose (p, R, ω) the target is at `p + R x` and moves at `v + ω × (R x) + R velocity_m_s`, x being its own body-frame position at time t. | index | absent | no | < `motions.size()`. Any kind of model, including `sampled` and `seakeeping` |

`execute()` refuses a plain target whose position would leave the bounds over the dwell, or whose
pose is not finite (`targets.plain[i]`).

### `TargetUpdate`

The argument of `update_targets`: the new target list, which replaces every target.

| Field | Meaning | Default | Required | Notes |
|---|---|---|---|---|
| `times` | The shared knot grid of every trajectory target. | empty | when `targets` is not empty | May be empty when there are only plain targets or none. |
| `targets` | The trajectory targets. | empty | no | Empty together with an empty `plain`: a noise-only (or clutter-only) scene. |
| `plain` | The plain targets. They come after the trajectory targets in the scene. | empty | no | Any plain target switches the scene to the plain form, which every later target update rebuilds. |

Capacities: an update with more targets than `scene.max_targets`, or more knots than
`scene.max_knots`, rebuilds the pipeline with the capacity raised to the larger of the need and
twice the old value ([scene options](#scene-options)).

## The first dwell's targets and beam

Two optional members of `SimulatorConfig` carry the first dwell's world, so that `setup()`
prepares the pipeline of the dwell the program will actually run and the first `execute()`
runs it as prepared (no rebuild; with a sea or terrain a rebuild costs seconds).

| Field | What it is | Default | Rules |
|---|---|---|---|
| `targets` | The first dwell's point targets: a `TargetUpdate`, the type `update_targets()` takes. | absent: no targets (a noise-only or clutter-only scene until an `update_targets()`) | the same checks and refusal paths as `update_targets()`: `targets.times...`, `targets.targets[i]...`, `targets.plain[i]...` |
| `beam` | `Beams`: `transmit` and `receive`, a `Beam` each (see [Beams](#beams)). Each steers its side's pattern from the antenna's mounting (`pattern_to_body`), exactly as `update_beam(side, beam)` does. | neither side steered | finite angles (`beam.transmit.azimuth_rad`, `beam.receive.elevation_rad`, ...); the rules that read the steered pattern apply (see below) |

```cpp
const std::array<sim::PlainTarget, 1> buoy{{{.id = 1, .rcs_sqm = 10.0, .position_m = {532, 0, 1}}}};
config.targets = sim::TargetUpdate{.plain = buoy};
config.beam = {{0.1, -0.05}, {0.1, -0.05}};   // transmit, receive: azimuth, elevation in rad
simulator.setup(config);                       // prepares the first dwell with the buoy and beams
simulator.execute();                           // runs that pipeline as prepared
```

What `setup()` does with them:

- It checks and copies them with the update calls' own checks (nothing points into your
  configuration after `setup()` returns), grows `scene.max_targets` and `scene.max_knots` to fit
  the targets (as an update before the first dwell would), and builds the first dwell's pipeline
  with them at `config.epoch`.
- **With targets given** (even an empty list) the first dwell is complete at `setup()`, so
  `setup()` also runs these checks of `execute()` for the dwell at `config.epoch`, at the same
  paths and codes: the combination rules with the targets in them (a target standing still on a
  phase center of a platform standing still: `targets.targets[i]`, `targets.plain[i]`), the
  knot coverage of the targets, the platforms and the sampled motion models (`targets.times`,
  `platform.times`, `platforms[i].trajectory.times`, `motions[i].trajectory.times`), the
  coverage of what the pipeline reads when it is prepared (`motions[i].trajectory.times`), the
  motion poses over the dwell (`motions[i]`, `targets.plain[i]`), the frequency-domain geometry
  (a target outside `sar.delay_support_s`, a pulse on the scene reference point) and the meshes'
  geometry. These are not all of `execute()`'s checks: a first dwell that `setup()` accepted can
  still be refused by `execute()`, for example one whose end leaves the Epoch range (`start`).
- **Without targets** `setup()` behaves as before: it takes platform knots that do not cover the
  first dwell yet (an update may follow), except where the pipeline reads poses when it is
  prepared ([platform trajectories](#platform-trajectories)).
- A configuration beam is checked against every rule that reads the steered pattern, by
  `setup()`: in the bistatic geometry a beam that pitches or rolls an analytic pattern is refused
  with `not_supported` (`beam.transmit.elevation_rad`, `beam.receive.elevation_rad`), and the
  terrain and sea rules see the steered pattern.

Afterwards nothing changes: `update_targets()` replaces the configuration's whole list,
`update_beam()` replaces a side's beam (it steers the configured pattern again; angles do not
add up), and anything pending before the first `execute()`, or a first `execute(start)` at a
start other than `config.epoch`, is applied to the first dwell with the configuration's targets
and beams as the base the updates replace: in place, by a restage of the pipeline `setup()`
built, where the rules of [in place or rebuilt](embedded-dwells.md#in-place-or-rebuilt) allow
it, otherwise by a rebuild (with FMCW, SAR's frequency domain, terrain, the sea, meshes or wakes;
a pending `timing.collection_id`; a start elsewhere than `config.epoch` with land clutter,
motion models or plain targets; a change that rebuilds any dwell). The dwells are the same, byte
for byte, as `setup()` without them followed by the same update calls.

Consequences to expect:

- Targets riding a seakeeping model make `setup()` compute the ship's response table (seconds of
  host work), which the first `execute()` used to do.
- In SAR's frequency domain the first dwell declares the real `sar.delay_support_s`; a
  `setup()` without targets declares `[0, 0]` (no target to certify).
- With targets given there is no placeholder target in the generated pipeline.
- Plain targets in the configuration select the scene's plain form from the start, so every
  later target update rebuilds (as after an `update_targets()` with plain targets).
- The times are those of an update: trajectory knot times relative to
  `TargetUpdate::times.reference`, and a plain target at `position_m` at the motion reference S₀
  (the first dwell's start).

The examples [closed-loop](../../../examples/simulation/embedded/closed-loop/README.md),
[sar](../../../examples/simulation/embedded/sar/README.md),
[bistatic](../../../examples/simulation/embedded/bistatic/README.md) and
[motion-models](../../../examples/simulation/embedded/motion-models/README.md) put their first dwell
in the configuration and update from the second dwell on.

## Platform trajectories

### `PlatformTrajectory`

A platform's sampled trajectory: its position, and optionally its velocity and attitude, at each
knot. It is used three ways: `Platform::trajectory` at `setup()`, the argument of
`update_platform`, and `MotionModel::trajectory` of a `sampled` motion model.

```cpp
// An aircraft flying east (+x) at 100 m/s over the next dwell; identity attitude (nose along +x).
const std::vector<double> times{next.first_query_s, next.duration_s};
const std::vector<Vec3> path{aircraft(t0 + times[0]), aircraft(t0 + times[1])};
const std::vector<Vec3> velocity{{100.0, 0.0, 0.0}, {100.0, 0.0, 0.0}};
simulator.update_platform({{next.start, times}, path, velocity, {}});   // (example: sar)
```

| Field | Meaning | Units | Default | Required | Range / typical |
|---|---|---|---|---|---|
| `times` | The knot grid ([`TrajectoryTimes`](#trajectorytimes)). | – | no knots | no | With **no knots the platform stands still at the scene origin `[0, 0, 0]` with the identity attitude.** |
| `position_m` | Scene-frame position of the platform's body origin at each knot. The antenna phase centers are the body origin plus the `ReceiveArray` offsets turned by the attitude. | m | empty | one row per knot | finite; bounds as for targets |
| `velocity_m_s` | Scene-frame velocity at each knot. Empty: centered differences of the positions (zero with one knot). | m/s | empty | no | one row per knot when given |
| `attitude` | Body-to-scene quaternion `[w, x, y, z]` at each knot; between knots the shortest-arc rotation at constant rate (slerp). Empty: the identity (body axes = scene axes: nose along +x, left wing along +y). | – | empty | no | one row per knot; norm within 1e-3 of 1; a turn in a vanishing time interval is refused (`platform.attitude[k]`) |

A platform at rest away from the origin needs either two knots with the same position and zero
velocity (any times that cover the dwells), or a `linear` motion model without velocity
([motion models](#motion-models)); the examples use the latter (fmcw-mimo, sea-clutter, meshes).

The knots must cover every dwell like target knots do. `setup()` accepts platform knots that do
not cover the first dwell (you can still `update_platform` before `execute()`), except when a
model reads the platform's poses while the pipeline is prepared: terrain with an automatic patch
spacing or visibility interval, a mesh with `MeshMethod::sbr` or `MeshMethod::table`, or a `mesh_scene`. Then the knots
given to `setup()` must already cover the first dwell ([terrain requirements](#terrain-setup-checks)).
With targets in the configuration (`SimulatorConfig::targets`) they must cover it as well:
`setup()` then checks the first dwell's knot coverage, as `execute()` does
([the first dwell's targets and beam](#the-first-dwells-targets-and-beam)).

## Motion models

`SimulatorConfig::motions` is a list of built-in motions (the scenario file's `kinematics`
section). Each `MotionModel` is a **body**: a moving frame with a position, an attitude and
velocities at every instant, computed by the library from a few parameters. Bodies are used by:

- plain targets (`PlainTarget::body`): a target rides the body;
- platforms (`Platform::motion`): the radar moves by the body instead of by knots;
- meshes (`Mesh::kinematics`): a 3-D model rides the body;
- other models: an `oscillation` or a `seakeeping` model adds motion on top of a *base* model.

Model i is `motions[i]`; indices are how everything refers to a model. The motion models are set
by `setup()` only; no update call changes them. Each model must give finite poses over every
dwell that uses it, or `execute()` refuses the dwell (`motions[i]`).

### `MotionKind`

| Value | What moves the body | Fields it reads | A platform may use it |
|---|---|---|---|
| `linear` (default) | Constant velocity and constant attitude from a position at the reference time. With zero velocity: a fixed point (a mast, a tower). | `reference`, `position_m`, `velocity_m_s`, `attitude` | yes |
| `track` | A horizontal track of one of the `TrackKind`s; the body's nose follows the course. | `reference`, `position_m`, `track`, `heading_rad`, `speed_m_s`, `turn_rate_rad_s`, `lateral_amplitude_m`, `wavelength_m`, `phase_rad` | yes |
| `oscillation` | Another model (`base`) plus sums of sinusoids along and about the base's axes (a hovering helicopter, a rolling buoy). | `reference`, `base`, `surge`, `sway`, `heave`, `roll`, `pitch`, `yaw` | yes |
| `sampled` | Knots given once at `setup()` (`trajectory`); no extrapolation. | `trajectory` | **no** (give a platform's knots as its own `trajectory`) |
| `seakeeping` | Another model (`base`, normally a track) plus the heave, roll and pitch the waves of `SimulatorConfig::sea` force on a hull. | `base`, `seakeeping` | yes |

> **A platform on knots or on a motion model?** On knots (`Platform::trajectory`), your program
> supplies the motion and can change it every dwell with `update_platform`; a pipeline whose
> platform already has knots takes new knots in place. On a motion model (`Platform::motion`),
> the library computes the motion and you send nothing per dwell; `update_platform` on such a
> platform replaces the model with knots for good (a rebuild), and only a new `setup()` brings
> the model back.

> **A `sampled` model or a platform trajectory?** Both hold knots and interpolate them the same
> way. A platform trajectory belongs to one platform and can be replaced every dwell. A `sampled`
> model is fixed at `setup()`, is never replaced, and exists so that plain targets, meshes or
> another model (`oscillation`, `seakeeping`) can ride knots; a platform cannot use one. Its
> knots must cover every dwell that evaluates it, so give them for the whole run (example:
> motion-models gives a drone's knots every 0.5 s over 5 s).

### `TrackKind`

The shape of a `track` model. Every track is horizontal (z stays at `position_m[2]`) and turns the
body's x axis along the course.

| Value | Motion | Fields it reads |
|---|---|---|
| `stationary` (default) | Stands at `position_m`, facing `heading_rad`. | `position_m`, `heading_rad` |
| `constant_velocity` | A straight line at `speed_m_s` along `heading_rad`. | and `speed_m_s` |
| `constant_turn_rate` | A circular arc: the heading turns at `turn_rate_rad_s` at constant speed. | and `turn_rate_rad_s` |
| `serpentine` | A sine weave about the `heading_rad` course: lateral offset `A (sin(2π s / wavelength + phase) − sin phase)` at distance s along the course. | `speed_m_s`, `lateral_amplitude_m`, `wavelength_m`, `phase_rad` |

### `Sinusoid`

One term `amplitude · sin(2π t / period_s + phase_rad)` of an `oscillation` model, t in seconds
from the model's reference.

| Field | Meaning | Units | Default | Required | Range / typical |
|---|---|---|---|---|---|
| `amplitude` | Peak displacement. Meters in the `surge`, `sway` and `heave` lists, radians in `roll`, `pitch` and `yaw`. Signed. | m or rad | 0 | yes, to have any effect | finite. Typical: heave 2 m over 4 s, sway 1 m over 6 s for a hovering helicopter (example: motion-models) |
| `period_s` | Period of the term. | s | 1 | no | finite, > 0 |
| `phase_rad` | Phase at the reference time. | rad | 0 | no | finite |

### The seakeeping types

*Seakeeping* is how a ship moves on waves. A `MotionKind::seakeeping` model computes the heave
(up-down), roll (about the fore-aft axis) and pitch (about the athwartships axis) that the waves
of `SimulatorConfig::sea` force on a hull, and adds them to a base motion (usually a
`constant_velocity` track that gives the ship's course and speed). **You do not give the ship's
motion; you give a few properties of the hull, and the model computes the motion from the sea.**
The physics is on [ship motion](../../explanation/simulation/physics/ship-motion-and-ship-sea.md).

#### `SeakeepingMethod`

| Value | How the response is computed | What you must give |
|---|---|---|
| `wave_follower` (default) | Three independent damped oscillators (heave, roll, pitch), each driven by the sea under the hull's waterplane: the average height of the water (heave) and its slopes (roll, pitch). Surge, sway and yaw come from the base only. The response is integrated in time from a steady start over a **spin-up** of max(5, 1.1 / smallest damping ratio) × the longest natural period before each dwell, so that the start transient has died out. | The hull's size, natural periods (or metacentric heights) and damping ratios. |
| `rao` | All six motions from a **response amplitude operator** table read from a file, applied to each wave of the sea. No spin-up, so it is the cheaper method per dwell. | A `curf.rao` file (`Seakeeping::rao_path`). The `hull` fields are still read and checked (the model's schema requires them); `damping_ratio` and `waterplane` act only in the wave follower. |

> **Which method?** Use `wave_follower` when you know (or can estimate) the hull's natural
> periods and damping, which covers most radar studies: it needs no special data. Use `rao` when
> a naval architect has given you RAOs for the ship (from a seakeeping code or tank tests) and you
> want all six motions; it is also cheaper per dwell, since it has no spin-up.

A **response amplitude operator (RAO)** is the ship's transfer function from waves to motion: for
each wave frequency and each wave direction relative to the ship (and optionally each ship
speed), the amplitude of a motion per meter of wave amplitude (m/m for surge, sway, heave; rad/m
for roll, pitch, yaw) and its phase. Ship designers compute RAOs with seakeeping codes or measure
them in model basins. The file format (`format: curf.rao`, `version: 1`, `frequency_rad_s`,
`heading_deg` with 180° meaning head seas, optional `speed_m_s`, and `dofs` with `amplitude` and
`phase_deg` arrays) is listed under [parameters](../../explanation/simulation/physics/ship-motion-and-ship-sea.md#parameters).

#### `WaterplaneShape`

The outline of the hull at the waterline, over which the wave follower averages the sea:
`rectangle` (default) or `ellipse`, `length_m` by `beam_m`, centered on the center of gravity. An
ellipse suits a rounded hull; the difference matters little for waves much longer than the ship.

#### `HullModes`

One value for each of the three modes of the wave follower, in the order heave, roll, pitch:

| Field | Meaning |
|---|---|
| `heave` | The value for heave (vertical motion). |
| `roll` | The value for roll (rotation about the body x axis; positive raises the port side). |
| `pitch` | The value for pitch (rotation about the body y axis; positive puts the bow down). |

`HullModes` is used twice in `SeakeepingHull`, as natural periods (s) and as damping ratios
(dimensionless). **These are inputs that describe the hull, not outputs**: the model does not
compute them from a mesh. All three default to 0, which is refused wherever a `HullModes` is read.

#### `Waterplane`

How finely the wave follower samples the waterplane. Both fields are optional; absent values are
the model's defaults.

| Field | Meaning | Default | Range |
|---|---|---|---|
| `shape` | The `WaterplaneShape`. | absent: `rectangle` | `rectangle`, `ellipse` |
| `points` | Gauss-Legendre quadrature nodes `[along the length, across the beam]` used to average the sea over the waterplane. More nodes resolve waves shorter than the hull better. | absent: `[64, 16]` | each 2 to 512 |

#### `SeakeepingHull`

The hull, in its own body frame: x toward the bow, y to port, z up, z = 0 the design waterline.

| Field | Meaning | Units | Default | Required | Range / typical |
|---|---|---|---|---|---|
| `length_m` | Waterline length L. | m | 0 (refused) | yes | finite, > 0. Typical: 120 (a patrol ship), 24.36 (a harbor tug) (example: ship-motion) |
| `beam_m` | Waterline beam (width) B. | m | 0 (refused) | yes | finite, > 0. Typical: 15, 12.14 (example: ship-motion) |
| `draft_m` | Draft T: depth of the hull below the waterline. It sets how fast the wave forcing dies with depth. | m | 0 (refused) | yes | finite, > 0. Typical: 4.5, 3.0 (example: ship-motion) |
| `center_of_gravity_m` | Center of gravity `[x, y, z]` in the hull's (mesh) coordinates. It is the point whose pose the model reports (so the base track's `position_m` is where the center of gravity goes), the center of the waterplane, and the point a mesh on this model must rotate about (`MeshBody::rotation_center_m`, within 1e-9 m). | m | `[0, 0, 0]` | no | finite. Typical: z a few meters above or below the waterline: 2 (patrol ship), 1.02 (the tug, whose center of gravity is also 2.13 m aft of the mesh origin) (example: ship-motion) |
| `natural_periods_s` | The undamped **natural periods** of heave, roll and pitch: the period at which the ship oscillates by itself after a disturbance in calm water. Give these, *or* both metacentric heights below, never both. | s | absent | one of the two forms | each > 0. Typical: heave 7, roll 11, pitch 6 s (120 m ship); 4.20, 6.32, 3.64 s (the 24 m tug) (example: ship-motion). Rule of thumb: roll periods of ships are typically 8 to 20 s, heave and pitch periods a few seconds to about 10 s. |
| `gm_t_m` | Transverse **metacentric height** GM_T: the height of the metacenter above the center of gravity for rolling, the standard measure of a ship's initial roll stability (a larger GM gives a stiffer, quicker roll). With `gm_l_m`, the model estimates the natural periods: heave 2π√(2T/g), roll 2π·0.35B/√(g GM_T), pitch 2π·0.25L√(2/(g GM_L)). | m | absent | with `gm_l_m`, instead of the periods | > 0. Rule of thumb: about 0.5 to 2 m for many ships |
| `gm_l_m` | Longitudinal metacentric height GM_L, for pitch; of the order of the ship's length. | m | absent | with `gm_t_m` | > 0. Rule of thumb: roughly the waterline length |
| `damping_ratio` | The **damping ratio** ζ of each mode: how fast an oscillation dies out, as a fraction of critical damping (0 never dies out, 1 does not oscillate). It also sets the spin-up: max(5, 1.1/ζ_min) × the longest natural period. | – | all 0 (refused) | yes | each in (0, 1). Typical: heave 0.2, roll 0.1, pitch 0.2 and 0.25, 0.08, 0.25 (example: ship-motion). Rule of thumb: roll is lightly damped (a few percent to about 0.1), heave and pitch strongly (0.2 to 0.3) |
| `waterplane` | The [`Waterplane`](#waterplane) rule. | – | rectangle, [64, 16] | no | |

How would you know these numbers? From the ship's stability booklet or design data (GM,
natural periods), from a naval architect, or by estimate: the GM form above is the model's own
estimate and is a good start when only GM is known. The [ship-motion example](../../../examples/simulation/embedded/ship-motion/README.md)
uses published-style values for a patrol ship and the particulars of a
30 m harbor tug (the ship-sea example's ship before its container feeder). With the tug's roll ζ = 0.08
and period 6.32 s, the spin-up is max(5, 13.75) × 6.32 ≈ 87 s of simulated sea before every
dwell (the patrol ship's, with ζ = 0.1 and 11 s, is 121 s).

#### `Seakeeping`

The hull and the method of one `seakeeping` motion model (`MotionModel::seakeeping`).

| Field | Meaning | Units | Default | Required | Range / typical |
|---|---|---|---|---|---|
| `method` | The `SeakeepingMethod`. | – | absent: `wave_follower` | no | |
| `hull` | The [`SeakeepingHull`](#seakeepinghull). | – | placeholders | yes | |
| `rao_path` | Path of the `curf.rao` version 1 JSON file; a relative path is resolved against the working directory at `setup()`. Required with `rao`, refused with `wave_follower`. The file must not change afterwards: every `execute()` refuses it if its size, modification time or inode changed (`motions[i].seakeeping.rao_path`). | – | empty | with `rao` | a readable regular file |
| `step_s` | Time step of the response table the model precomputes; poses between rows are interpolated. | s | absent: 0.05 | no | > 0; the table may hold at most 2²² rows |

### `MotionModel`

One built-in motion. Its `kind` selects which fields are read; the others are ignored (keep their
defaults), except `base`, which only an `oscillation` or a `seakeeping` model may set. Ranges are the models' ([simulation models](plugins/simulation.md#platform-models)),
and refusals name the field (`motions[2].speed_m_s`).

```cpp
std::array<sim::MotionModel, 4> models{};
models[0] = {.position_m = {0.0, 0.0, 20.0}};                         // a 20 m mast (linear)
models[1] = {.kind = sim::MotionKind::track, .position_m = {3000.0, 500.0, 2.0},
             .track = sim::TrackKind::constant_velocity,
             .heading_rad = std::numbers::pi, .speed_m_s = 10.0};      // a boat heading -x
models[2] = {.kind = sim::MotionKind::track, .position_m = {7000.0, 1500.0, 300.0},
             .track = sim::TrackKind::stationary};                     // a hover point
const std::vector<sim::Sinusoid> heave{{2.0, 4.0, 0.0}};
models[3] = {.kind = sim::MotionKind::oscillation, .base = 2, .heave = heave};
config.motions = models;                                              // (example: motion-models)
```

| Field | Kinds | Meaning | Units | Default | Range / typical |
|---|---|---|---|---|---|
| `kind` | all | The `MotionKind`. | – | `linear` | |
| `reference` | linear, track, oscillation | The time zero of the motion and of the sinusoids. Absent: the motion reference S₀ (the first dwell's start), which is what you usually want. `sampled` ignores it (its knots carry their own reference); `seakeeping` refuses it. | `Epoch` | absent | ≥ 0 |
| `position_m` | linear, track | Position at the reference time (the track's start point). | m | `[0, 0, 0]` | finite. Typical: `{0, 0, 20}` for a mast (example: motion-models) |
| `velocity_m_s` | linear | Constant velocity. Zero makes a fixed point. | m/s | `[0, 0, 0]` | finite, each component below the speed of light |
| `attitude` | linear | Constant body-to-scene attitude `[w, x, y, z]`. | – | identity | norm within 1e-3 of 1 |
| `track` | track | The `TrackKind`. | – | `stationary` | |
| `heading_rad` | track | Course at the reference time, counterclockwise from +x toward +y. The body's nose points along it. | rad | 0 (+x) | finite. Typical: π (toward −x), π/2 (toward +y) (example: motion-models) |
| `speed_m_s` | track | Speed along the course. | m/s | 0 | ≥ 0; serpentine > 0. Typical: 4 to 10 for ships, 150 for an aircraft (examples: ship-motion, motion-models) |
| `turn_rate_rad_s` | `constant_turn_rate` | Signed yaw rate; positive turns counterclockwise (to the left). | rad/s | 0 | finite. Typical: 0.05 (example: motion-models). Turn radius = speed / rate. |
| `lateral_amplitude_m` | `serpentine` | Signed amplitude of the weave; positive is to port (left). | m | 0 | finite |
| `wavelength_m` | `serpentine` | Distance along the course of one full weave. | m | 0 (refused for serpentine) | > 0 |
| `phase_rad` | `serpentine` | Phase of the weave. | rad | 0 | finite |
| `base` | oscillation, seakeeping | The model this one adds its motion to: an index into `motions` (`std::optional<std::size_t>`). It may not be the model itself, and following bases may not come back around (no cycle). An `oscillation` or `seakeeping` model without one is refused (`motions[i].base`), and so is a base on a `linear`, `track` or `sampled` model, which has none. | index | absent | required for these two kinds: another model. A seakeeping model's base is normally a `constant_velocity` track. |
| `surge`, `sway`, `heave` | oscillation | Sums of `Sinusoid` terms along the base body's x (forward), y (left) and z (up) axes, in meters. | m | empty | 0 to 64 terms each |
| `roll`, `pitch`, `yaw` | oscillation | Sums of `Sinusoid` terms about the base body's x, y and z axes, in radians (roll positive raises port, pitch positive puts the bow down, yaw positive turns left). | rad | empty | 0 to 64 terms each |
| `trajectory` | sampled | The knots, a [`PlatformTrajectory`](#platformtrajectory) with at least one knot; covered for every dwell that evaluates the model, and, under a seakeeping model, for its response table (spin-up included). | – | no knots | at least one knot |
| `seakeeping` | seakeeping | The hull and method ([`Seakeeping`](#seakeeping)). Needs `SimulatorConfig::sea`. | – | placeholders | Pulse-Doppler and SAR fast time only; SAR's frequency domain refuses it (`not_supported`, `motions[i].kind`). |

A few rules that are easy to miss:

- A model's entity ID (the scenario's) is the largest platform entity ID (1 with no platform)
  plus 1 + i. You never need it in the typed interface.
- A model's speed must stay below the speed of light and its positions within about 1.7e38 m.
  The bounds are computed from the parameters and are conservative
  ([bounds](embedded-dwells.md#trajectories)).
- A seakeeping model's host checks use its base's pose without the wave motion: the waves move a
  ship by meters at most in the ship-motion example, but a mesh the waves bring onto a radar is not caught
  before the dwell and fails it.

### Ship motion setup checks

| Check | Requirement |
| --- | --- |
| Sea and mode | Use a configured sea with monostatic pulse-Doppler or fast-time SAR. |
| Motion models | Give each seakeeping model a valid base and cover the response history. |

## Platforms

A *platform* is what carries the radar equipment: an aircraft, a ship, a mast, a car.
`SimulatorConfig::platforms` lists them. With an empty list there is one monostatic platform,
entity 1, standing still at the scene origin with the identity attitude.

### `PlatformRole`

| Value | Meaning |
|---|---|
| `monostatic` (default) | The platform transmits and receives: the usual radar. One platform with this role. |
| `transmitter` | Transmits only. With one `receiver` platform it makes the radar **bistatic**: the transmitter and the receiver on two separate platforms, so an echo's delay is the *range sum* (transmitter to target plus target to receiver) over c, and its Doppler comes from the rate of change of that sum. |
| `receiver` | Receives only; the other half of a bistatic pair. |

The allowed lists are: empty, one `monostatic`, or one `transmitter` and one `receiver` in either
order. Bistatic is pulse-Doppler only, takes point targets only (no clutter, terrain, sea or
meshes), and needs scalar antennas (isotropic, or analytic not pitched or rolled by mounting or
beam) and no STC ([bistatic](#bistatic-setup-checks)). In the bistatic geometry the
transmit antenna, its mounting and `ReceiveArray::tx_offset_body_m` ride the transmitter; the
receive antenna, its mounting and the receive offsets ride the receiver.

### `Platform`

```cpp
// A tower transmitter on a fixed linear model, and an airborne receiver on knots.
const sim::MotionModel tower{.position_m = {0.0, 0.0, 15.0}};
const std::array<sim::Platform, 2> platforms{
    sim::Platform{.role = sim::PlatformRole::transmitter, .entity_id = 1, .motion = 0},
    sim::Platform{.role = sim::PlatformRole::receiver, .entity_id = 2,
                  .trajectory = {{config.epoch, first_times}, first_path, first_velocity,
                                 first_attitude}}};
config.motions = {&tower, 1};
config.platforms = platforms;                                        // (example: bistatic)
```

| Field | Meaning | Default | Required | Range / typical |
|---|---|---|---|---|
| `role` | The `PlatformRole`. | `monostatic` | no | see above |
| `entity_id` | The platform's number. In the bistatic geometry `update_platform(entity_id, trajectory)` names the platform by it. | 1 | no | ≥ 1, distinct between the two platforms. Typical: 1 and 2 (example: bistatic) |
| `trajectory` | The platform's knots ([`PlatformTrajectory`](#platformtrajectory)). No knots and no `motion`: static at the origin. | no knots | no | covered for every dwell |
| `motion` | Move by a motion model instead of knots: an index into `SimulatorConfig::motions` of a `linear`, `track`, `oscillation` or `seakeeping` model. Not with knots in `trajectory`, and not a `sampled` model (`invalid_argument`, `platforms[i].motion`). SAR's frequency domain accepts only a `linear` model here (`not_supported` otherwise). The model stays a body too: plain targets and meshes may ride the same model, which is how a target and the radar share one ship. | absent | no | e.g. `.motion = 0` for a mast (examples: fmcw-mimo, terrain-sar, sea-clutter); `.motion = 1` to ride a seakeeping hull (example: ship-motion) |

### Bistatic setup checks

| Refused | Code | Path |
|---|---|---|
| a lone transmitter or receiver, two monostatic platforms, monostatic with another role, two transmitters or two receivers, a role that is no enumerator | `invalid_argument` | `platforms[i].role` |
| two platforms with one entity ID | `invalid_argument` | `platforms[1].entity_id` |
| three or more platforms | `not_supported` | `platforms` |
| bistatic with `Mode::sar` or `Mode::fmcw` | `not_supported` | `mode` |
| a polarized or table antenna | `not_supported` | `antenna.transmit.type`, `antenna.receive.type` |
| an analytic pattern tilted by its mounting or its side's beam | `not_supported` | `antenna.*.pattern_to_body`, `beam.*.elevation_rad` |
| STC (at `setup()`, or brought by `update_receiver` at `execute()`) | `not_supported` | `receiver.stc` |
| scene content other than point targets (land clutter; each kind states whether it supports bistatic) | `not_supported` | the content's typed part (`clutter`) |
| the direct path with a receive phase center on the transmit one while both platforms stand still (no knots, or knots with one position, zero velocity and one attitude; the attitude may change on a side whose offsets are all zero), compared in the scene frame after each platform's attitude and the single-precision rounding of the receive offset | `invalid_argument` | `advanced.synthesis.direct_path` |
| the direct path while both platforms move on the same trajectory (equal reference, knot times, positions, velocities and attitudes): always without offsets, otherwise when a receive phase center falls on the transmit one at a knot under its attitude | `invalid_argument` | `advanced.synthesis.direct_path` |
| the direct path while both platforms move by the same motion model, or by two linear or two track models with equal values and references: always without offsets, otherwise when a receive offset (rounded to single precision) is a transmit offset, which then meet at every pose | `invalid_argument` | `advanced.synthesis.direct_path` |

## Timing

### `Timing`

When the pulses go out and how each receive window is sampled. A dwell starts at its epoch, and
its pulses go out at a fixed **PRF** (pulse repetition frequency: pulses per second; its inverse
is the PRI, the pulse repetition interval), at a repeating staggered pattern of PRIs, or at
explicit times. After each pulse the receiver records one *receive window* of `samples` complex
samples at `sample_rate_hz`, starting `sample_delay_s` after the pulse. A dwell lasts `pulses`
PRIs.

```cpp
config.timing.prf_hz = 5000.0;          // PRI 200 us: 30 km unambiguous range
config.timing.pulses = 256;             // 256 pulses per dwell (51.2 ms)
config.timing.samples = 450;            // 450 samples per window ...
config.timing.sample_rate_hz = 10.0e6;  // ... at 10 MHz: 15 m per sample, 6.75 km of window
config.timing.sample_delay_s = 5.0e-6;  // window opens at 750 m       (example: closed-loop)
```

Range of sample s: `c (sample_delay_s + s / sample_rate_hz) / 2` (monostatic). The window covers
ranges from `c sample_delay_s / 2` to that plus `c samples / (2 sample_rate_hz)`.

| Field | Meaning | Units | Default | Required | Range / typical |
|---|---|---|---|---|---|
| `prf_hz` | Pulse repetition frequency (FMCW: ramps per second; a sawtooth ramp every 1 / `prf_hz`, a triangle's up/down pair every 2 / `prf_hz`). | Hz | 0 | yes, unless `pri_pattern_s` or `pulse_times_s` is given (then it must be 0) | > 0. Typical: 1 kHz (airborne SAR), 2 to 5 kHz (surveillance), 20 kHz (77 GHz FMCW ramps every 50 µs) (examples: sar, sea-clutter, closed-loop, fmcw-mimo) |
| `pulses` | Pulses (FMCW: ramps) per dwell: the output's pulse axis. | – | 0 (refused) | yes | 1 to 2³¹−1. Typical: 32 to 512 (examples) |
| `samples` | Samples per receive window: the output's sample axis. In SAR's frequency domain the number of frequency steps. | – | 0 (refused) | yes | 1 to 2³¹−1. Typical: 128 to 680 (examples) |
| `sample_rate_hz` | Receive sample rate. Sets the range spacing of samples, c / (2 fs). In SAR's frequency domain it must be 0. | Hz | 0 | yes, except SAR frequency domain (must be 0) | > 0. Typical: at least the waveform bandwidth (10 MHz for a 5 MHz LFM, 120 MHz for 100 MHz) (examples: bistatic, sar) |
| `sample_delay_s` | Time of the first sample after each pulse's transmit time (FMCW: after each ramp's start). Sets where the range window opens. In SAR's frequency domain it must be 0. | s | 0 | no | finite; may be negative, except in FMCW: ≥ 0 (`invalid_argument`), and the last sample, `sample_delay_s` + (`samples` − 1) / `sample_rate_hz`, before the ramp ends (`invalid_argument` at `timing.samples`), since the ADC samples within each ramp. Typical: 5 µs (750 m) (example: closed-loop) |
| `history_pulses` | How many earlier pulses' echoes can still reach each window: **multiple-time-around** echoes from beyond the unambiguous range c / (2 PRF). 0 means a window hears only its own pulse. The dwell then also transmits that many "fill" pulses before its first window. | – | 0 | no | ≥ 0. Refused in SAR, FMCW (use `Ramp::history_ramps`), with a sea or meshes other than scatterer tables, and with a staggered PRI or jitter. Typical: 0; 1 for a long-range target past one PRI |
| `transmission_ids` | One ID per pulse. Transmission IDs key the per-pulse random draws (receiver noise, Swerling 2 and 4, jitter, the phase error). Empty: 1 to `pulses`. Each dwell offsets them so that no ID repeats ([dwell identity](embedded-dwells.md#dwell-identity)). | – | empty | no | each ≥ 1 and distinct; refused in FMCW. Usually leave empty. |
| `first_window` | The global index of the dwell's first receive window, a label carried with the data. In FMCW it is the first ramp ID (0 is read as 1), which keys the per-ramp draws. | – | 0 | no | ≥ 0. Usually leave 0. |
| `collection_id` | The collection number of the first dwell after `setup()`; later dwells count on from it (+1 per dwell). It keys Swerling 1 and 3 draws. An `update_timing` after the first dwell does not change the count. | – | 1 | no | 1 to 2⁶³−2 |
| `pri_pattern_s` | A **staggered PRI**: a repeating pattern of pulse intervals, used to break up blind speeds and range ambiguities. Empty: fixed PRF. | s | empty | no | 1 to 64 intervals, each > 0; then `prf_hz` 0 and no history pulses. Refused in FMCW and SAR's frequency domain (`not_supported`). |
| `jitter_bound_s` | Random pulse-time jitter: each pulse moves by a random amount within ± this bound (keyed draws). | s | 0 (none) | no | ≥ 0 and below half of every PRI; 0 with history pulses. Refused in FMCW and SAR frequency domain. |
| `jitter_seed` | Seed of the jitter draws. | – | 0 | no | ≥ 0; ignored without jitter |
| `pulse_times_s` | **Explicit** transmit times of the pulses, seconds after each dwell's start; every dwell repeats them from its own start. Empty: generated from `prf_hz` or `pri_pattern_s`. | s | empty | no | one per pulse (`pulses` equals the count), finite, first ≥ 0, strictly increasing; `prf_hz` 0, no pattern, history or jitter. Pulse-Doppler and SAR only; uniform in SAR's frequency domain. Typical: a staggered 250/280/310 µs schedule (example: motion-models) |

How long a dwell lasts with explicit times: last time + (t₁ − t₀) when the intervals are uniform,
otherwise last time + `sample_delay_s` + `samples` / `sample_rate_hz`
([explicit pulse times](embedded-dwells.md#explicit-pulse-times)). `next_dwell()` reports the
duration for any timing.

Which fields each mode reads: FMCW reads `prf_hz`, `pulses` (ramps), `samples`,
`sample_rate_hz`, `sample_delay_s`, `first_window` and `collection_id`; SAR's frequency domain
reads `prf_hz` (or uniform `pulse_times_s`), `pulses`, `samples` (frequency steps),
`transmission_ids`, `first_window` and `collection_id`. Where the pipeline can run another dwell
(pulse-Doppler, SAR's time domain, land clutter), a new `prf_hz` or `pri_pattern_s`, jitter,
`sample_delay_s`, a `pulses` up to [`capacity.max_pulses`](#capacity) and `transmission_ids` are
applied in place when there are no history pulses and no explicit pulse times (with land
clutter `sample_delay_s` rebuilds, and with a receiver phase error the pulse count and the IDs
do); `samples`, `sample_rate_hz`, `history_pulses`, `first_window`, any change with history
pulses or explicit times, and a pulse count above the capacity rebuild. A change of
`collection_id` alone after the first dwell is ignored
([in place or rebuilt](embedded-dwells.md#in-place-or-rebuilt)).

## Waveform

The transmitter: its carrier frequency, power and the pulse shape. The **carrier** is the radar's
RF frequency (X band is about 8 to 12 GHz, C band 4 to 8 GHz). The pulse is described at
*baseband* (with the carrier removed): its envelope and phase modulation.

### `WaveformFamily`

Which pulse. Each family reads only its own fields of `Waveform`.

| Value | The pulse | Fields it reads |
|---|---|---|
| `lfm` (default) | **Linear FM chirp**: a pulse whose frequency sweeps linearly across `bandwidth_hz` during `duration_s`. Pulse compression gives a range resolution of about c / (2B) whatever the pulse length. | `duration_s`, `bandwidth_hz` |
| `gaussian` | A Gaussian-envelope pulse of standard deviation `sigma_s`, cut at ±`support_sigma` sigmas. Not in SAR's frequency domain. | `sigma_s`, `support_sigma` |
| `rectangular` | An unmodulated rectangular pulse (no bandwidth beyond 1 / duration). | `duration_s`, `support_origin_s` |
| `barker13` | The 13-chip **Barker code** (+++++−−++−+−+): a binary phase code whose compressed sidelobes are 1/13 of the peak. | `chip_duration_s`, `support_origin_s` |
| `phase_code` | Your own phase code: a list of unit-magnitude complex chips. | `chips`, `chip_duration_s`, `support_origin_s` |
| `barker` | A Barker code of length 2, 3, 4, 5, 7, 11 or 13. | `chip_count`, `chip_duration_s`, `support_origin_s`, `maximum_setup_bytes` |
| `polyphase` | A generated **polyphase code** (Frank, P1 to P4, Zadoff-Chu): chips whose phases step through a quadratic-like law, the digital cousin of a chirp. | `code`, `chip_count`, `sequence_index`, `chip_duration_s`, `support_origin_s`, `maximum_setup_bytes` |
| `stepped_fm` | A pulse made of `num_steps` constant-frequency steps (each restarting its phase), sampled at its own rate. | `sample_rate_hz`, `num_steps`, `step_duration_s`, `frequency_step_hz`, `start_frequency_hz`, `frequency_offset_hz`, `maximum_setup_bytes` |
| `fmcw` | **Always refused** (`not_supported`): FMCW is chosen by `SimulatorConfig::mode`, not by a pulse family. | – |
| `ideal_fd` | The ideal pulse of SAR's frequency domain: a flat (unit) spectrum with a declared energy. SAR stepped frequency only. | `pulse_energy_s` |

SAR's frequency domain takes every family except `gaussian` and `fmcw`; the time domain every
family except `ideal_fd` and `fmcw`. FMCW reads none of the family fields (see `Ramp`).

### `PolyphaseCode`

The code family of `WaveformFamily::polyphase`: `frank`, `p1`, `p2`, `p3`, `p4` (the classic
radar polyphase codes) and `zadoff_chu`. Frank, P1 and P2 need a
square `chip_count` (P2 an even square side); Zadoff-Chu needs a root `sequence_index` with
gcd(|root|, `chip_count`) = 1 ([pulsed waveform](plugins/simulation.md#curfsimulationwaveformpulsed)).

### `Waveform`

```cpp
config.waveform.carrier_hz = 9.6e9;            // X band
config.waveform.peak_power_w = 1000.0;
config.waveform.family = sim::WaveformFamily::lfm;
config.waveform.duration_s = 2.0e-6;
config.waveform.bandwidth_hz = 100.0e6;        // 1.5 m range resolution      (example: sar)
```

| Field | Families | Meaning | Units | Default | Required | Range / typical |
|---|---|---|---|---|---|---|
| `carrier_hz` | all, FMCW too | Carrier (RF) frequency. In FMCW the start frequency of every ramp. Terrain and sea clutter need C or X band. | Hz | 0 (refused) | yes | (0, 1e12]. Typical: 1.3 GHz (L band), 3 GHz (S), 9.4 to 10 GHz (X), 77 GHz (automotive) (examples) |
| `peak_power_w` | all | Peak transmit power. | W | 1 | no (but 1 W is rarely what you want) | 0 to FLT_MAX. Typical: 0.1 W (FMCW), 1 kW to 25 kW (pulsed) (examples) |
| `tx_loss` | all | Transmit loss between the transmitter and the antenna, as a linear power factor ≥ 1 (2.0 is 3 dB). | – | 1 | no | ≥ 1 |
| `family` | – | The `WaveformFamily`. | – | `lfm` | no | |
| `duration_s` | lfm, rectangular | Pulse length T. | s | 0 (refused) | for these families | > 0. Typical: 1 to 10 µs (examples) |
| `bandwidth_hz` | lfm | Swept bandwidth B; negative sweeps down. Range resolution ≈ c / (2 abs(B)). | Hz | 0 | for lfm (0 makes an unmodulated pulse with no bandwidth for automatic clutter spacing) | finite. Typical: 5 to 100 MHz (examples) |
| `sigma_s` | gaussian | Standard deviation of the Gaussian envelope. | s | 0 (refused) | for gaussian | > 0 |
| `support_sigma` | gaussian | Half-width of the pulse's support in sigmas: the pulse is cut at ±`support_sigma`·σ around its center. | – | 0 (refused) | for gaussian | (0, 8]. Rule of thumb: 3 to 4 |
| `support_origin_s` | rectangular and codes | Where the pulse begins relative to the transmit time. 0 starts it at the transmit time. | s | 0 | no | finite |
| `chip_duration_s` | codes | Length of one chip of a phase code. The code's bandwidth is about 1 / chip. | s | 0 (refused) | for codes | > 0. Typical: one chip per sample, 0.1 µs at 10 MHz (example: closed-loop) |
| `chips` | phase_code | The chips `[re, im]`, in order. | – | empty | for phase_code | 1 or more, each of magnitude 1 within 1e-12. New chips of the same count go in place between dwells (example: closed-loop switches Barker-13 and P4) |
| `chip_count` | barker, polyphase | Number of chips. | – | 0 (refused) | for these | barker: 2, 3, 4, 5, 7, 11, 13; polyphase: 1 to 2³¹−1 (see `PolyphaseCode`) |
| `code` | polyphase | The `PolyphaseCode`. | – | `frank` | no | |
| `sequence_index` | polyphase (Zadoff-Chu) | The Zadoff-Chu root; ignored by the other codes. | – | 1 | no | signed, coprime with `chip_count` |
| `sample_rate_hz` | stepped_fm | The pulse's own sample rate: each step lasts round(`step_duration_s` × this) samples. Not the receiver's rate (`Timing::sample_rate_hz`). | Hz | 0 (refused) | for stepped_fm | > 0 |
| `num_steps` | stepped_fm | Number of frequency steps. | – | 0 (refused) | for stepped_fm | ≥ 1 |
| `step_duration_s` | stepped_fm | Length of one step. | s | 0 (refused) | for stepped_fm | > 0 |
| `frequency_step_hz` | stepped_fm | Frequency increment between steps. | Hz | 0 | for stepped_fm | finite |
| `start_frequency_hz` | stepped_fm | Baseband frequency of step 0. | Hz | 0 | no | finite; step k is at start + k·step + offset |
| `frequency_offset_hz` | stepped_fm | Offset added to every step. | Hz | 0 | no | finite |
| `maximum_setup_bytes` | barker, polyphase, stepped_fm | A cap on the host memory the waveform's setup tables may take; the default is no cap (and is then not written). | bytes | largest int64 | no | ≥ 0 |
| `pulse_energy_s` | ideal_fd | The declared energy of the unit-power ideal pulse (its effective length). It sets the receiver noise bandwidth: samples / energy. | s | 0 (refused for ideal_fd) | for ideal_fd | > 0. Typical: 2 µs, 10 µs (examples: sar, terrain-sar) |

The pipeline reads only the fields `family` names (and `carrier_hz`, `peak_power_w`, `tx_loss`).
The Simulator keeps the other fields at their defaults, so changing one of them is no change.
Where the pipeline can run another dwell (pulse-Doppler, SAR's time domain), a new carrier, peak
power or transmit loss and every field the family reads change in place, a code of another
length up to [`capacity.max_chips`](#capacity) included; another family, a stepped-FM
`num_steps` and a longer code rebuild. With land clutter only the peak power, the transmit loss
and `phase_code` chips of the same count change in place; anything else rebuilds
([in place or rebuilt](embedded-dwells.md#in-place-or-rebuilt)).

## Antennas

Each side, transmit and receive, has one antenna *pattern* (`AntennaPattern`): the gain and
polarization as a function of direction. A `ReceiveArray` adds several receive channels (and, in
FMCW, several transmit antennas) at offsets on the platform. `setup()` sets them and
`update_antenna()` replaces them between dwells ([changing the antennas](#changing-the-antennas)).

### `AntennaType`

| Value | The pattern |
|---|---|
| `isotropic` (default) | The same gain in every direction; no mounting. A scalar antenna. |
| `analytic` | A closed-form beam (Gaussian, sinc or cos^n) with one peak gain. A *scalar* antenna (it carries no polarization) unless its mounting or beam pitches or rolls it, which makes it count as polarized. |
| `polarized` | A closed-form beam (or an isotropic one) with an explicit polarization. Terrain and sea clutter need a polarized antenna on at least one side. |
| `table` | A measured or computed pattern: complex H and V field on an azimuth-elevation grid. |

### `PatternFamily`

The beam shape of `analytic` and `polarized` patterns:

| Value | Shape | Width fields |
|---|---|---|
| `gaussian` (default) | Gaussian main beam. | `az_beamwidth_rad`, `el_beamwidth_rad`: full one-way half-power (−3 dB) widths |
| `sinc` | sin(x)/x beam with sidelobes, like a uniformly illuminated aperture. | `az_null_rad`, `el_null_rad`: angle from boresight to the first null |
| `cos_n` | cosⁿ voltage pattern, broad and sidelobe-free. | `az_exponent`, `el_exponent`: voltage exponents |
| `isotropic` | Uniform; `polarized` only. | none |

### `PolarizationKind`

The polarization of a `polarized` antenna: the direction in which its electric field oscillates.
H (horizontal) and V (vertical) are linear; circular polarizations rotate.

| Value | Jones vector [H, V] | Meaning |
|---|---|---|
| `h` (default) | [1, 0] | Horizontal |
| `v` | [0, 1] | Vertical |
| `rhc` | [1, −j] / √2 | Right-hand circular (IEEE) |
| `lhc` | [1, j] / √2 | Left-hand circular (IEEE) |
| `slant` | [cos a, sin a] | Linear at angle a = `angle_rad` from H toward V |
| `explicit_jones` | `jones` | Any polarization, as a **Jones vector**: the complex amplitudes of the H and V field components |

The circular senses are those of IEEE Std 145 for the transmitted wave, with the exp(+jωt)
time convention and H, V and the outgoing direction forming a right-handed set: `rhc` turns
from H toward +V (see [polarized antenna](plugins/simulation.md#curfsimulationantennapolarized)
and [polarization](conventions.md#polarization)).

### `Polarization`

| Field | Meaning | Units | Default | Required | Range |
|---|---|---|---|---|---|
| `kind` | The `PolarizationKind`. | – | `h` | no | |
| `angle_rad` | `slant` only: the angle from H toward V (π/4 is 45° slant). | rad | 0 | no | finite |
| `jones` | `explicit_jones` only: `[[H re, H im], [V re, V im]]`; normalized by the model. | – | `[[1, 0], [0, 0]]` (H) | no | finite, nonzero |

### `AntennaTable`

A tabulated pattern (`AntennaType::table`): the complex field in √gain units (the field's squared
magnitude is the power gain relative to `power_gain`) on a grid of azimuth and elevation, with
the phase center at the body origin. The grid is copied at `setup()` and `update_antenna()`
(32 N M bytes of host memory per pattern of N × M nodes; the antenna model keeps 16 N M bytes
more) and handed to the antenna model as arrays, not through the pipeline tree.

| Field | Meaning | Units | Default | Required | Range |
|---|---|---|---|---|---|
| `reference_frequency_hz` | The frequency the table was computed or measured at. | Hz | 0 (refused) | yes, for a table | [1, 1e12] |
| `azimuth_rad` | Azimuth nodes N, in the pattern frame (0 along its boresight +x). | rad | empty | yes | 2 to 4096, strictly increasing, within [−π, π] |
| `elevation_rad` | Elevation nodes M. | rad | empty | yes | 2 to 4096, strictly increasing, within [−π/2, π/2] |
| `field_h`, `field_v` | The H and V field `[re, im]`, row-major `[elevation][azimuth]`: M × N entries each. | √gain | empty | yes | components in [−1e6, 1e6] |
| `outside_h`, `outside_v` | The constant field outside the grid. | √gain | `[0, 0]` | no | finite |

A table of N × M nodes takes 8 (N + M) + 16 N M bytes of `advanced.device_memory_budget_bytes`
per antenna that uses it: two 4096 × 4096 tables need about 512 MiB, above the 256 MiB default
([antenna](#antennas)). A table antenna requires `Antenna::nominal_rx_jones`.

### `AntennaPattern`

One antenna pattern: `Antenna::transmit` or `Antenna::receive`.

```cpp
// A 3 x 8 degree Gaussian beam, vertical polarization, 32 dB, mounted 90 degrees to the left
// of the body x axis and 35 degrees down: R_z(90 deg) R_y(35 deg).
const double c = std::cos(35 * kDegree / 2), s = std::sin(35 * kDegree / 2), h = std::sqrt(0.5);
config.antenna.transmit = config.antenna.receive =
    {.type = sim::AntennaType::polarized, .family = sim::PatternFamily::gaussian,
     .az_beamwidth_rad = 3.0 * kDegree, .el_beamwidth_rad = 8.0 * kDegree,
     .power_gain = 1600.0, .pattern_to_body = {h * c, -h * s, h * s, h * c},
     .polarization = {.kind = sim::PolarizationKind::v}};          // (example: vessel-wake)
```

| Field | Types | Meaning | Units | Default | Required | Range / typical |
|---|---|---|---|---|---|---|
| `type` | – | The `AntennaType`. | – | `isotropic` | no | |
| `family` | analytic, polarized | The `PatternFamily`. | – | `gaussian` | no | `isotropic` with `polarized` only |
| `az_beamwidth_rad`, `el_beamwidth_rad` | gaussian | Full one-way half-power beamwidth in azimuth (about the pattern's z axis) and elevation. | rad | 0 (refused) | for gaussian | > 0. Typical: 2° to 10° pencil beams, 30° to 60° wide beams (examples) |
| `az_null_rad`, `el_null_rad` | sinc | First-null half angle. | rad | 0 (refused) | for sinc | > 0 |
| `az_exponent`, `el_exponent` | cos_n | Voltage exponent n of cosⁿ. | – | 0 | for cos_n | ≥ 0 (0 is uniform in that plane) |
| `power_gain` | all | Peak power gain, linear (not dBi). **It is independent of the beamwidths**: the model does not derive it, so set it. | – | 1 (0 dBi) | no | ≥ 0; a table at most 1e12. Rule of thumb: G ≈ 41,000 / (θ_az θ_el) with the widths in degrees; the examples follow it: 10° × 10° → 400 (26 dB), 3° × 8° → 1600 (32 dB) (examples: closed-loop, terrain-sar) |
| `pattern_to_body` | not isotropic | The **mounting**: the rotation from the pattern frame (boresight along pattern +x) to the platform body frame. Identity: the beam looks along body +x. A mounting that pitches or rolls an analytic pattern (a nonzero x or y quaternion component) makes it count as polarized, which the bistatic geometry and the direct path refuse; a turn about z only keeps it scalar. | – | identity | no | norm within 1e-3 of 1; must stay the identity on an isotropic antenna (`invalid_argument`). Typical: 90° about z, `[√½, 0, 0, √½]`, to look to port (example: ship-motion) |
| `polarization` | polarized | The [`Polarization`](#polarization). | – | `h` | no | |
| `table` | table | The [`AntennaTable`](#antennatable). | – | empty | for table | |

The pipeline reads only the fields the table names for the pattern's `type` (and, for
`analytic` and `polarized`, its `family` and `polarization.kind`: `angle_rad` for `slant` only,
`jones` for `explicit_jones` only). The Simulator keeps the other fields at their defaults, so
changing one of them in an `update_antenna()` is no change.

> **Mounting or beam?** `pattern_to_body` is how the antenna is bolted to the platform, set at
> `setup()` (an `update_antenna()` can replace it, with a rebuild). A [`Beam`](#beams) steers it
> between dwells, in place: the steered mounting is R_z(azimuth) R_y(−elevation) times
> `pattern_to_body`. Use the mounting for a fixed look direction (a side-looking SAR) and the
> beam for pointing that changes.

### `ReceiveArray`

Several receive channels, and in FMCW several transmit antennas, at fixed offsets on the platform.
Without an array (`Antenna::array` absent) there is one channel, and both phase centers are at the
platform's body origin.

```cpp
// Four receive elements half a wavelength apart along body y (example: closed-loop).
const double d = kSpeedOfLight / config.waveform.carrier_hz / 2;
const std::vector<Vec3> elements{{0, 1.5 * d, 0}, {0, 0.5 * d, 0}, {0, -0.5 * d, 0}, {0, -1.5 * d, 0}};
config.antenna.array = sim::ReceiveArray{.rx_offsets_body_m = elements};
```

| Field | Meaning | Units | Default | Required | Range / typical |
|---|---|---|---|---|---|
| `rx_offsets_body_m` | The receive elements' phase centers in the body frame; one output channel each, in this order. All share the receive pattern. | m | empty | yes, when `array` is given | 1 to 64 rows. Typical: half-wavelength spacing (examples: closed-loop, fmcw-mimo) |
| `tx_offset_body_m` | The one transmit antenna's phase center in the body frame. | m | absent: body origin | no | Typical: a mast top 23 m above a ship's center of gravity (example: ship-motion) |
| `tx_offsets_body_m` | Body-frame TX phase centers in antenna order. With TDM, `Ramp::tx_sequence` selects which antenna sends each ramp. With DDM, use the authored codes to separate transmit channels on replay. | m | empty: `tx_offset_body_m` applies | no | 1 to 64 rows. Multiple rows require FMCW and a TDM schedule or DDM codes. Mutually exclusive with `tx_offset_body_m`. |

SAR refuses a receive array (`invalid_argument`, `antenna.array`): SAR images from one phase
center. In the bistatic geometry the receive offsets ride the receiver and the transmit offset
the transmitter.

### `Antenna`

| Field | Meaning | Default | Required | Notes |
|---|---|---|---|---|
| `transmit` | The transmit pattern (on the monostatic platform or the transmitter). | isotropic, gain 1 | no | |
| `receive` | The receive pattern (on the monostatic platform or the receiver). | isotropic, gain 1 | no | Usually the same as `transmit` for a monostatic radar (`transmit = receive = beam`) |
| `array` | The [`ReceiveArray`](#receivearray). | absent: one channel | no | |
| `nominal_rx_jones` | The receiver's nominal polarization as a Jones vector `[[H re, H im], [V re, V im]]`, the reference the scatter stage projects polarized returns onto. Absent: derived from the antennas. | absent | yes with a table antenna | Refused when both antennas are scalar. |

### Changing the antennas

`update_antenna(const sim::Antenna&)` replaces everything `antenna` holds from the next
`execute()` on: both patterns (a table's grid included), the receive array and
`nominal_rx_jones`. It checks the value as `setup()` checks `config.antenna`, with the same
refusals, codes and `last_error()` paths (`antenna.transmit.power_gain`, ...), and copies it; the
caller's spans are read only during the call. A refusal leaves the pending state unchanged, a
later `update_antenna()` before `execute()` replaces an earlier one, and a successful `setup()`
discards a pending one.

- **Always a rebuild.** An antenna that differs from the applied one in a field the pipeline
  reads rebuilds the pipeline, with the reason "the antenna patterns changed", "the receive array
  changed" or "antenna.nominal_rx_jones changed"; an equal one changes nothing
  ([in place or rebuilt](embedded-dwells.md#in-place-or-rebuilt)). From that dwell on the output
  has one channel per receive-array row (1 without an array).
- **Table grids.** A table's grid is compared once, by `update_antenna()`: a grid equal bit for
  bit (axes and fields) to the applied grid of the same pattern, or to the pending one, shares
  that storage, and any other grid gets new storage, so `execute()` compares the grids by their
  storage and never reads them again.
- **Rules between parts.** The rules that relate the antennas to other parts are checked by that
  `execute()` against the configuration it runs, with the refusals `setup()` gives for them and
  the update still pending: in the bistatic geometry scalar patterns only, the terrain's and the
  sea's polarization rules, `nominal_rx_jones` absent with a table antenna or given with two
  scalar ones, `synthesis.direct_path` with a pattern that is not scalar, several transmit
  antennas outside `Mode::fmcw`, a table or a channel count the device budget or the memory plan
  cannot hold (a refusal at the new pipeline's prepare, which has released the prepared one), and
  caller storage too small for the new channel count (`storage`).
- **The beam.** The beam (`update_beam`) is kept across an antenna change: the last beam given,
  also one given while both patterns were isotropic (which ignore it), steers the new patterns.

**Memory while a table is replaced.** From `update_antenna()` until the dwell that applies it,
the Simulator holds the applied and the pending grid (32 N M bytes each per table pattern of N ×
M nodes; while an `update_antenna()` replaces a pending table by another one, the earlier pending
grid too, until the call returns). The rebuild configures the new pipeline and loads its tables
while the old pipeline is still held, so the old and the new antenna model each hold their host
copy (16 N M bytes each) next to both grids: the host peak per table pattern is 96 N M bytes,
about 96 MiB at 1024 × 1024 nodes. The old pipeline is released next, before the new one is
prepared, so the device holds one table per pattern at a time. The old grid is released when the
new pipeline is prepared: back to 48 N M bytes. `simulator.antenna.memory` replaces two 1024 ×
1024 tables six times and checks that the replaced storage is released and the process's
resident memory does not grow.

## Receiver

The receive chain turns the antenna's signal into the samples you get back. **The default
`Receiver` is empty: no loss, no noise, no hardware effects**: the output is the noise-free
receiver-input signal. Most runs add at least `noise`. Each effect you give is applied in this
order: gate, STC, system loss and noise, phase error, filter, gain, IQ imbalance, DC offset, ADC,
correction, blanking ([receiver hardware](../../explanation/simulation/physics/receiver-hardware.md)).

```cpp
// Thermal noise k T F B at 290 K, noise factor 3 (4.8 dB), over the sample rate.
config.receiver.noise = sim::Noise{.mode = sim::NoiseMode::hardware, .noise_factor = 3.0};
```

Which effects each mode takes: pulse-Doppler and SAR's time domain take all; FMCW all but STC;
SAR's frequency domain only noise (without `bandwidth_hz`), phase error, gain and correction
(`not_supported` for the others); the bistatic geometry all but STC. STC, the filter and the ADC
are the *receiver hardware effects*, which a build with `CURF_BUILD_RECEIVER_HW=OFF` omits
(`not_supported`). Only the fields of the selected `noise.mode` and `phase_error.mode` are read;
the Simulator keeps the others at their defaults, so changing one of them is no change. A new
`gain` alone (present before and after) is applied in place where the pipeline can run another
dwell, unless an ADC whose step follows the noise comes after it; any other receiver change
rebuilds the pipeline ([in place or rebuilt](embedded-dwells.md#in-place-or-rebuilt)).

### `Stc`

**Sensitivity time control**: a receive attenuation that is strongest for the earliest (nearest)
echoes and fades with range, to keep near clutter from saturating the receiver. Below `range_m`
the power gain is (R / `range_m`)^`exponent`, never below −`max_attenuation_db`.

| Field | Meaning | Units | Default | Required | Range |
|---|---|---|---|---|---|
| `range_m` | The range where the attenuation ends (gain 1 beyond it). | m | 0 (refused) | yes, when `stc` is given | > 0 |
| `exponent` | The range exponent of the gain law (4 matches the R⁴ of the radar equation). | – | 4 | no | > 0 |
| `max_attenuation_db` | The deepest attenuation. | dB | 60 | no | ≥ 0 |

Not in FMCW, SAR's frequency domain or the bistatic geometry.

### `NoiseMode`

| Value | Noise added |
|---|---|
| `off` | None; only `system_loss` applies. |
| `hardware` (default) | Thermal noise of power k T F B per complex sample (k Boltzmann's constant, T the temperature, F the noise factor, B the noise bandwidth). |
| `rms` | Complex Gaussian noise of a given RMS amplitude. |

### `Noise`

| Field | Modes | Meaning | Units | Default | Required | Range / typical |
|---|---|---|---|---|---|---|
| `mode` | – | The `NoiseMode`. | – | `hardware` | no | |
| `system_loss` | all | Receive-side system loss as a linear power factor; it scales the signal down, so the SNR falls by it. | – | 1 | no | ≥ 1 |
| `temperature_k` | hardware | Noise temperature T. 0 turns the noise off. | K | 290 | no | ≥ 0 |
| `noise_factor` | hardware | Noise factor F (linear; noise figure in dB is 10 log₁₀ F). | – | 1 | no | ≥ 1. Typical: 3 (4.8 dB) for pulsed radars, 10 for the 77 GHz FMCW (examples) |
| `bandwidth_hz` | hardware | Noise bandwidth B. Absent: the sample rate. Refused in SAR's frequency domain, whose noise bandwidth is `samples` / pulse energy. With a `filter` leave it absent (the filter refuses noise whose bandwidth is not the sample rate). | Hz | absent | no | > 0 |
| `rms_sqrt_w` | rms | Complex RMS of the added noise per sample. | √W | 0 | for `rms` | ≥ 0 |

`noise_power()` reports the declared noise power per output sample after the
dwell. With a receive filter, this value uses the full impulse response. The
filter starts at rest in each receive window, so early samples can have lower
variance. The mean variance in a short window can also be lower.

### `PhaseErrorMode`

`polynomial` (default) or `table`: how a `PhaseError` gives each pulse's phase.

### `PhaseError`

A residual receive phase error per pulse, such as uncompensated platform motion or oscillator
drift, to test autofocus or coherent processing. The effect follows each dwell's transmission
IDs, in place or rebuilt, so the other updates go in place as without it; a change of its
parameters rebuilds, and so do a new pulse count and new transmission IDs while the chain has
one.

| Field | Modes | Meaning | Units | Default | Required | Range |
|---|---|---|---|---|---|---|
| `mode` | – | The `PhaseErrorMode`. | – | `polynomial` | no | |
| `quadratic_rad` | polynomial | Coefficient of u² in the phase, u running from −1 to 1 across the dwell's pulses: the phase at the dwell's ends. | rad | 0 | no | finite |
| `cubic_rad` | polynomial | Coefficient of u³. | rad | 0 | no | finite |
| `phase_rad` | table | One phase per pulse, in pulse order. | rad | empty | yes for table | finite; exactly `timing.pulses` values (checked by `execute()`) |
| `source_id` | table | A label for the table. | – | empty | yes for table | 1 to 63 bytes |

### `FilterFamily`

The analog low-pass prototype of the receiver filter: `butterworth` (default; maximally flat
passband), `chebyshev1` (steeper skirt with passband ripple) or `bessel` (nearly constant group
delay, gentle skirt).

### `Filter`

The receiver's anti-aliasing (IF/baseband) filter.

| Field | Meaning | Units | Default | Required | Range |
|---|---|---|---|---|---|
| `family` | The `FilterFamily`. | – | `butterworth` | no | |
| `order` | Filter order. | – | 5 | no | 1 to 10 |
| `cutoff_hz` | Cutoff frequency (Chebyshev: the ripple-band edge; Bessel: the −3 dB point). | Hz | absent: 0.45 × sample rate | no | above 0, below half the sample rate |
| `ripple_db` | Passband ripple; `chebyshev1` only. | dB | absent: 0.5 | no | > 0 |
| `compensate_delay` | Remove the filter's group delay at DC, so echoes stay at their range. | – | true | no | |

### `IqImbalance`

Gain and phase mismatch between the in-phase (I) and quadrature (Q) rails of the receiver, which
creates an image at the mirror frequency.

| Field | Meaning | Units | Default | Range |
|---|---|---|---|---|
| `gain_i` | I-rail voltage gain. | – | 1 | a normal single-precision value, FLT_MIN to FLT_MAX |
| `gain_q` | Q-rail voltage gain. | – | 1 | as `gain_i` |
| `quadrature_error_rad` | Departure of the I/Q phase difference from 90°. | rad | 0 | finite |

### `Adc`

The analog-to-digital converter: quantizes each sample (the output stays complex float32).

| Field | Meaning | Units | Default | Range |
|---|---|---|---|---|
| `bits` | Bits per I and per Q. | – | 14 | 2 to 24 |
| `noise_lsb` | Scale the ADC so the receiver noise RMS (per rail) is this many least-significant bits. Needs noise ahead of the ADC. | LSB | absent | > 0 |
| `headroom_db` | Scale the ADC so full scale sits this far above the noise. Needs noise ahead of the ADC. | dB | absent | > 0 |
| `full_scale_sqrt_w` | Full-scale amplitude. The only scale usable without receiver noise. | √W | absent | > 0 |

Give at most one of the three scales; with none, the noise is 4 LSB.

### `Correction`

A fixed complex factor applied to every sample, such as a calibration constant.

| Field | Meaning | Default | Required | Range |
|---|---|---|---|---|
| `coefficient` | The factor `[re, im]`. | `[1, 0]` | no | finite, nonzero |
| `id` | A label. | empty | yes, when `correction` is given | 1 to 63 bytes |

### `Receiver`

| Field | Effect | Units | Default | Range |
|---|---|---|---|---|
| `gate_s` | Receive gate `[begin, end)`: samples outside it are zeroed. Times are seconds **from the pulse's transmit time** (FMCW: the ramp's start), the reference of `Timing::sample_delay_s`, not from the first sample (see below). | s | absent | finite, begin < end |
| `stc` | [`Stc`](#stc). | – | absent | |
| `noise` | [`Noise`](#noise). | – | absent: no noise, no loss | |
| `phase_error` | [`PhaseError`](#phaseerror). | – | absent | |
| `filter` | [`Filter`](#filter). | – | absent | |
| `gain` | Receiver voltage gain. Scales the declared noise power by its square. | – | absent | FLT_MIN to FLT_MAX |
| `iq` | [`IqImbalance`](#iqimbalance). | – | absent | |
| `dc_sqrt_w` | DC offset `[I, Q]` added to every sample. | √W | absent | finite |
| `adc` | [`Adc`](#adc). | – | absent | |
| `correction` | [`Correction`](#correction). | – | absent | |
| `blanks_s` | Blanking intervals `[begin, end)` in seconds **from the pulse's transmit time** (FMCW: the ramp's start), as `gate_s`, zeroed after everything else (an eclipse, a known interferer). | s | empty | sorted and disjoint |

**Gate and blank times count from transmit, not from the first sample.** Sample n of a pulse is
taken at t_n = `sample_delay_s` + n / `sample_rate_hz` after that pulse's transmit time (the
"time of sample n from the receive-window reference", t_n = a₀ + n Δt, of
[receiver hardware](../../explanation/simulation/physics/receiver-hardware.md#gate-and-blanking), with a₀ =
`sample_delay_s`). The gate keeps sample n when t_n lies in `[gate_s[0], gate_s[1])`, and a blank
zeroes it when t_n lies in one of the `blanks_s` intervals. For example, with `sample_delay_s` =
20 µs, `sample_rate_hz` = 10 MHz and 500 samples, the window spans 20 to 70 µs after transmit
(echoes from 3 km to 10.5 km, range = c t / 2). To keep only echoes from 6 km to 9 km, give
`gate_s = std::array<double, 2>{40.0e-6, 60.0e-6}` (2 × 6 km / c = 40 µs, 2 × 9 km / c = 60 µs),
which keeps samples 200 to 399; `{20.0e-6, 40.0e-6}`, counted from the first sample by mistake,
would keep samples 0 to 199 (3 km to 6 km) instead. Likewise a blank interval
`{20.0e-6, 21.0e-6}` in `blanks_s` zeroes the first 10 samples.

## Beams

### `Beam`

Where an antenna points, as angles in the **body frame of the platform that carries it**:
azimuth from body +x toward +y, elevation toward +z. A beam rotates that side's configured
pattern: the steered mounting is R_z(azimuth) R_y(−elevation) times `pattern_to_body`, so with the
identity mounting the boresight is (cos el cos az, cos el sin az, sin el). Each update rotates the
*configured* mounting, not the last steered one. Isotropic patterns ignore beams. No scan loss or
beam broadening is modeled.

| Field | Meaning | Units | Default | Range |
|---|---|---|---|---|
| `azimuth_rad` | Azimuth of the boresight, counterclockwise from body +x. | rad | 0 | finite |
| `elevation_rad` | Elevation of the boresight above the body x-y plane; negative looks down. | rad | 0 | finite |

```cpp
// Point both sides at a scene point from the platform (identity attitude: body = scene axes).
const Vec3 d{to[0] - from[0], to[1] - from[1], to[2] - from[2]};
simulator.update_beam(sim::Beam{std::atan2(d[1], d[0]),
                                std::atan2(d[2], std::hypot(d[0], d[1]))});   // (example: closed-loop)
```

The angles are in the body frame: on a platform that is turned (a ship on a track heading north,
say), subtract the heading, as the [bistatic example](../../../examples/simulation/embedded/bistatic/main.cpp)
does. A beam with a nonzero elevation tilts an analytic pattern, which makes it count as
polarized; the bistatic geometry refuses that (`not_supported`), so steer bistatic beams in
azimuth only. `SimulatorConfig::beam` gives the first dwell's beams (`Beams`: `transmit` and
`receive`, unsteered by default), which `setup()` checks with these rules
([the first dwell's targets and beam](#the-first-dwells-targets-and-beam)); a later
`update_beam` replaces a side's beam, steering the configured mounting again. A new beam is
applied in place where the pipeline can run another dwell: each side's antenna model replaces its
mounting (the transmit beam the transmit antenna's, the receive beam the receive antenna's); a
side whose pattern is isotropic ignores it, so its beam is no change. With `direct_path` a beam
that tilts a pattern is refused (`not_supported`).

### `AntennaSide`

Which pattern `update_beam(side, beam)` steers: `transmit` (`antenna.transmit`, on the monostatic
platform or the transmitter) or `receive` (`antenna.receive`, on the monostatic platform or the
receiver). The one-argument `update_beam(beam)` steers both alike.

## Scene options

### `SceneOptions`

Capacities that size the pipeline's tables, and the RCS seed. An update within the capacities can
be applied in place; a larger one rebuilds with the capacity raised to the larger of the need and
twice the old value (capacities never shrink until the next `setup()`).

| Field | Meaning | Default | Range / typical |
|---|---|---|---|
| `max_targets` | Target slots reserved in the pipeline. | 0 | ≥ 0. Set to the most targets you will send. Typical: 4 (examples) |
| `max_knots` | Knots reserved per trajectory: for the targets' shared grid and for each platform's trajectory. | 0 | ≥ 0. Set to the most knots per update. Typical: 4 to 8 (examples) |
| `rcs_seed` | Seed of the Swerling RCS draws. Change it for an independent realization of the fluctuations. | 42 | ≥ 0 |

The target tables take `max_targets × max_knots × 48` bytes on the host and on the device.

## Advanced

Run plumbing; every default is the scenario file's default, and most programs change only the
memory budget.

### `PropagationType`

`vacuum` (default): free-space spreading only. `constant_loss`: free space plus a constant
one-way power loss (`Propagation::one_way_power_loss`) on each leg, a simple stand-in for
atmospheric or rain loss. It does not attenuate the direct path.

### `Propagation`

| Field | Meaning | Default | Range |
|---|---|---|---|
| `type` | The `PropagationType`. | `vacuum` | |
| `one_way_power_loss` | `constant_loss` only: the loss on each leg as a linear power factor (2.0 is 3 dB each way, 6 dB on the echo). | 1 | ≥ 1 |

### `DelaySampling`

How synthesis places an echo between samples. `automatic` (default) is `analytic_fractional`: the
pulse is evaluated at the exact fractional delay. `integer_sample_hold` rounds the envelope to the
sample grid, like an integer-sample delay line, while the carrier phase keeps the exact delay.
FMCW and SAR's frequency domain take `automatic` only.

### `PulseMotion`

`stop_and_hop` (default): every scatterer is frozen during each pulse at its transmit-time
position. `intra_pulse_velocity`: adds the Doppler phase of the scatterer's range rate relative
to the platform (both legs, the platform's velocity included) within the pulse (refused in SAR's frequency domain).
With `Synthesis::direct_path` the direct signal takes the same phase from the rate of change of
the distance between the transmit and receive phase centers
([signal synthesis](../../explanation/simulation/physics/signal-synthesis.md)). See the signal convention under
[the collection description](#sardescription).

### `Synthesis`

| Field | Meaning | Default | Notes |
|---|---|---|---|
| `delay_sampling` | The `DelaySampling`. | `automatic` | |
| `motion` | The `PulseMotion`. | `stop_and_hop` | |
| `direct_path` | Add the direct signal from the transmit antenna to each receive element (the leakage or bistatic direct blast). | false | Needs scalar antennas and every receive phase center away from the transmit one: monostatic it needs a receive array whose offsets differ from the transmit offset; refused in SAR ([advanced](#advanced)). With `motion = intra_pulse_velocity` it carries the in-pulse Doppler of the transmitter-to-receiver baseline |

### `Advanced`

| Field | Meaning | Default | Range / typical |
|---|---|---|---|
| `rng` | The run's random-number key, two 64-bit words. It keys receiver noise and the other run-keyed draws; change it for an independent noise realization. | `{0x672fd13a5ac2114f, 0x08bb6c7399fc3bfd}` | any |
| `device_memory_budget_bytes` | GPU memory the pipeline may plan for (blocks, carriers, antenna tables, mesh tracers). The 256 MiB default is often too small with clutter or meshes. Terrain, the sea, wakes and seakeeping allocate their own memory outside it. | 268435456 (256 MiB) | ≥ 1. Typical: 2 GiB with land clutter or meshes (examples: land-clutter, meshes) |
| `pinned_budget_bytes` | Page-locked host memory budget. | 33554432 (32 MiB) | ≥ 1 |
| `host_budget_bytes` | Host memory budget. | 33554432 (32 MiB) | ≥ 1 |
| `device_index` | Logical CUDA device. Only 0 is supported: choose the GPU with `CUDA_VISIBLE_DEVICES`. | 0 | 0 |
| `pulses_per_block` | The most pulses processed per block on the GPU: a dwell runs in blocks of min(`pulses_per_block`, `timing.pulses`), so a later, shorter dwell runs as one block of its pulses. 0 lets the memory planner choose (with history pulses: min(pulses, 512); with terrain at most `max_block_rows`; with a sea min(pulses, 16)). | 0 | 0 to 512 and at most `setup()`'s `timing.pulses` (with a sea at most every dwell's `timing.pulses`, checked by `execute()`). Usually 0 |
| `radar_id` | The transmitter and receiver ID written into the data. A label. | 7 | 0 to 2³²−1 |
| `propagation` | [`Propagation`](#propagation). | vacuum | |
| `synthesis` | [`Synthesis`](#synthesis). | automatic, stop-and-hop, no direct path | |

## FMCW ramps

**FMCW** (frequency-modulated continuous wave) radars transmit *ramps* (chirps whose frequency
rises or falls linearly) back to back, and **dechirp** each echo by mixing it with the
transmitted ramp. A scatterer at two-way delay τ then becomes a constant *beat* tone of frequency
slope × τ, so the range is in the beat frequency (R = c f_beat / (2 slope)) and the ADC samples
the beat signal at a low rate. `Ramp` is read only with `Mode::fmcw` and set only by `setup()`.

### `Sweep`

| Value | Ramps |
|---|---|
| `up` (default) | Sawtooth ramps sweeping up: `slope_hz_per_s` > 0, one ramp every 1 / `timing.prf_hz`. |
| `down` | Sawtooth ramps sweeping down: `slope_hz_per_s` < 0. |
| `triangle` | Up/down pairs: `slope_hz_per_s` > 0, sampled on `author_sample_rate_hz`; `timing.pulses` must be even. A pair starts every 2 / `timing.prf_hz`; both the ramp and 1 / `prf_hz` are whole numbers of authoring samples (below). |

A triangle is drawn on its authoring grid, which stands for the ramp generator's
clock. With `fs = ramp.author_sample_rate_hz`, `ramp.duration_s` and the ramp
interval `1 / timing.prf_hz` must each be a whole number of samples:
`duration_s = N / fs` and `prf_hz = fs / M` with whole `N` and `M`, `M` at least
`N`. For example, at 200 MHz, `N` = 4,000 gives 20 µs ramps, and `M` = 4,000 gives
`prf_hz` 50 kHz, pairs back to back; `M` = 8,000 gives 25 kHz, a pair every 80 µs.
Values within rounding error of a whole count are accepted; any other value is
refused (`invalid_argument` at `ramp.duration_s` or `timing.prf_hz`, the message
naming the nearest whole counts), never rounded, so the ramps run exactly as
configured.

### `Ramp`

```cpp
config.mode = sim::Mode::fmcw;
config.timing.prf_hz = 20000.0;       // a ramp every 50 us
config.timing.pulses = 128;           // 128 ramps (64 per transmit antenna)
config.ramp.duration_s = 40.0e-6;
config.ramp.slope_hz_per_s = 7.5e12;  // 300 MHz in 40 us: 0.5 m range resolution
config.ramp.tx_sequence = sequence;   // {0, 1}: ramp k from antenna k mod 2   (example: fmcw-mimo)
```

| Field | Meaning | Units | Default | Required | Range / typical |
|---|---|---|---|---|---|
| `duration_s` | Ramp duration T. The ramp interval 1 / `prf_hz` must be at least this (for a triangle, the pair interval 2 / `prf_hz` must hold two ramps on the authoring grid). | s | 0 (refused) | yes | > 0. Typical: 40 µs (example: fmcw-mimo) |
| `slope_hz_per_s` | Signed sweep slope: swept bandwidth / T. The swept bandwidth B = slope × T sets the range resolution c / (2B). | Hz/s | 0 (refused) | yes | > 0 for up and triangle, < 0 for down. Typical: 7.5e12 (example: fmcw-mimo) |
| `sweep` | The `Sweep`. | – | `up` | no | |
| `author_sample_rate_hz` | Triangle only: the sample rate of the grid each ramp is authored on; the ramp's swept bandwidth and its last up frequency must stay within half of it. | Hz | 0 | for triangle | > 0 for triangle, 0 for up and down |
| `origin_s` | Start of the dwell's first ramp after the dwell's start. Negative values start ramps before the dwell. | s | 0 | no | finite |
| `ddm_doppler_offsets` | Linear DDM codes in transmit-antenna order, in cycles per sawtooth ramp or triangle pair. | cycles | empty | no | Mutually exclusive with explicit phase codes and `tx_sequence`. |
| `ddm_initial_phase_rad` | Initial phase for each linear DDM code. | rad | empty | no | Requires `ddm_doppler_offsets`. |
| `ddm_phase_codes_rad` | Explicit finite phase table in transmit-major order, one sample per ramp or triangle pair. | rad | empty | no | Mutually exclusive with linear offsets and `tx_sequence`. |
| `history_ramps` | Earlier ramps of the same dwell whose echoes still reach each ramp's samples (long-range echoes). A dwell hears no ramp of the previous dwell. Split dwells carry the earlier transmit rows required by each block. Each ramp’s ADC samples must end by the next ramp’s start. | – | 0 | no | 0 to 2³¹−1. Refused with meshes other than scatterer tables |
| `tx_sequence` | TDM-MIMO: which transmit antenna (row of `ReceiveArray::tx_offsets_body_m`, or 0 for the single transmit element) sends each ramp; ramp i uses `tx_sequence[i mod length]`. | – | empty: antenna 0 always | no | 1 to 4096 entries; `timing.pulses` a whole number of repetitions; every antenna named. Typical: `{0, 1}` (example: fmcw-mimo) |

After a DDM dwell, call `Simulator::ddm_description()` with a
`sim::DdmDescription`. It returns `triangle`, `num_tx`, `ramps`, the configured
`doppler_offsets`, `initial_phase_rad` and `phase_codes_rad`, and the body-frame
TX and RX phase centers. An unspecified array reports its single phase center
at the body origin. The spans borrow the last dwell's configuration until the
next successful `setup()` or `execute()`. An uncoded dwell returns `invalid_argument`.


In FMCW the output's pulse axis is the ramps in transmit order and the sample axis the beat
samples; `pulse_info()` names each ramp's antenna. Every FMCW dwell after the first is a rebuilt
pipeline. For simultaneous coded transmission, see [FMCW DDM](scenario.md#fmcw-ddm).

### MIMO schedules and IQ

**TDM-MIMO.** `antenna.array.tx_offsets_body_m` lists the transmit antennas (1 to 64 rows) and
`ramp.tx_sequence` the antenna of each ramp. Every entry must name a row
(`ramp.tx_sequence[i]`), every row must be named (`antenna.array.tx_offsets_body_m`) and the
ramp count must be a whole number of repetitions (`ramp.tx_sequence`), all `invalid_argument`
as the schedule and the timeline refuse them. Without `tx_offsets_body_m` there is one transmit
antenna (`tx_offset_body_m` or the body origin), so every entry must be 0. The ramps for antenna `a` are `iq[:, slot::length, :]` for a permutation,
where `slot` is that antenna’s position in the sequence. For identity order,
the slice is `iq[:, a::length, :]`
([TDM-MIMO example](../../../examples/simulation/scenarios/fmcw/tdm-mimo/README.md)).

**DDM-MIMO.** Set `ramp.ddm_doppler_offsets` and optional
`ramp.ddm_initial_phase_rad` to author linear codes, or supply the TX-major
`ramp.ddm_phase_codes_rad` table for nonlinear codes. Code samples follow the
transmit offsets and advance once per sawtooth ramp or up/down pair from the
start of each dwell. The output still has one receive window per ramp.
`pulse_info()` identifies the TX-zero emission for each ramp.
`ddm_description()` returns the last dwell's authored codes and TX/RX
geometry. Each default single-element array reports one offset at the body origin.
See the [scenario reference](scenario.md#fmcw-ddm)
for the emission ID convention. Apply `conjugate()` to native IQ before the checked
range and Doppler FFTs and standalone DDM processing.

### FMCW setup checks

| Check | Requirement |
| --- | --- |
| Transmit sequencing | A whole number of schedule periods, valid TX rows, and mutually exclusive TDM and DDM |
| Ramp timing | Supply a valid receive window and reserve one transmission ID past the last ramp. With first window `F` (0 means 1), dwell offset `O`, and ramp count `N`, keep `F + O + N` at or below `INT64_MAX / tx`, where `tx` is the DDM transmitter count or 1 for uncoded ramps. A dwell that exceeds this bound returns `work_limit` at `timing.first_window`. |

## Mode and domain

### `Mode`

| Value | Radar |
|---|---|
| `pulse_doppler` (default) | Pulsed radar with fixed, staggered or explicit pulse times; monostatic or bistatic; receive arrays and history pulses allowed. |
| `fmcw` | FMCW ramps, dechirped ([FMCW ramps](#fmcw-ramps)). |
| `sar` | A synthetic-aperture radar collection: the pulse-Doppler radar without a receive array and without history pulses; one dwell is one phase history (one aperture). Image formation is left to you; `collection()` describes what an imager needs. |

### `SampleDomain`

| Value | Samples |
|---|---|
| `time` (default) | Fast-time samples: each window is sampled in time after its pulse. |
| `frequency` | **Stepped frequency**, SAR only: each pulse is described by its response at `timing.samples` RF frequencies around the carrier, `frequency_step_hz` apart, with the phase referenced to a scene point. It is how wideband SAR collections are often simulated: no fast-time sampling at the full bandwidth. |

Both are fixed by `setup()`: no update changes them.

## SAR in the frequency domain

### `SarCollection`

Read only with `Mode::sar` and `SampleDomain::frequency`, and set only by `setup()`. Pulse p is
sampled at the RF frequencies `f_k = carrier_hz − (samples − 1)/2 × frequency_step_hz +
k × frequency_step_hz`, k = 0 to `timing.samples` − 1, so the collection spans a bandwidth of
`samples × frequency_step_hz` centered on the carrier.

```cpp
config.mode = sim::Mode::sar;
config.domain = sim::SampleDomain::frequency;
config.timing.samples = 128;                        // frequency steps
config.timing.sample_rate_hz = 0;                   // time-domain fields: 0 here
config.timing.sample_delay_s = 0;
config.waveform.family = sim::WaveformFamily::ideal_fd;
config.waveform.pulse_energy_s = 2.0e-6;
config.sar.scene_reference_m = {0.0, 0.0, 0.0};
config.sar.frequency_step_hz = 1.0e6;               // 128 MHz, 150 m unambiguous
config.sar.delay_support_s = {-0.25e-6, 0.25e-6};   // +-37.5 m of differential range (example: sar)
```

| Field | Meaning | Units | Default | Required | Range / typical |
|---|---|---|---|---|---|
| `scene_reference_m` | The **scene reference point** (SRP): the point every pulse's phase is referenced to. A scatterer exactly on it has phase 0 at every frequency; others carry the phase of their *differential* delay (their two-way delay minus the SRP's). Usually the scene center. A platform whose phase center sits exactly on it is refused, so a platform left at the origin with the default SRP at the origin fails. | m | `[0, 0, 0]` | no | finite |
| `delay_support_s` | `[earliest, latest]` differential two-way delay that every target must stay within at every pulse; it tells the pipeline how much scene depth to expect. `execute()` refuses a target outside it. Differential range = c × delay / 2. | s | `[−1e-6, 1e-6]` (±150 m) | no | finite, earliest ≤ latest. Typical: ±0.25 µs (±37.5 m), ±0.5 µs (examples: sar, terrain-sar) |
| `frequency_step_hz` | Step between frequency samples. The unambiguous scene depth (range) is c / (2 step): echoes farther than that from the SRP wrap around. | Hz | 0 (refused) | yes | > 0, with the first frequency above 0. Typical: 0.75 to 1.5 MHz (100 to 200 m unambiguous) (examples) |

A dwell without targets declares the support `[0, 0]`; terrain or sea clutter without targets
keeps the configured delay support.

The RF frequencies `f_k` are defined above; the matched-weight convention follows
the [SAR imaging equations](../../explanation/simulation/physics/sar-imaging.md#equations).

- **Matched weights** `w_k`: the pulse's spectrum `W` (closed form for the rectangular,
  phase-code and stepped-FM families, Gauss-Legendre panels for LFM) at the baseband offset
  `f_k − carrier_hz`, divided by `T_ref = sqrt(E) / sqrt(samples) / sqrt(frequency_step_hz)`, where E is the waveform’s unit-power energy in seconds:

  | Family | E |
  |---|---|
  | `lfm`, `rectangular` | `duration_s` |
  | `barker13`, `phase_code`, `barker`, `polyphase` | chips × `chip_duration_s` (13; the number of `chips`; `chip_count`; `chip_count`) |
  | `stepped_fm` | `num_steps` × round(`step_duration_s` × `sample_rate_hz`) / `sample_rate_hz`, rounded to nearest with ties to even as the waveform model rounds it |
  | `ideal_fd` | `pulse_energy_s`, with `w_k = 1` |

  The `gaussian` family is refused in this domain. The Simulator does not expose `w_k`: an
  imager computes `W` from `waveform`.
- There is no noise-equivalent value to report: synthesis declares none in this domain (its
  `nesz_m2` is NaN). `noise_power()` is the per-sample noise variance; hardware noise uses the
  bandwidth `samples / E`.

### SAR setup checks

| Check | Requirement |
| --- | --- |
| Both domains | One phase center and no history pulses or direct path |
| Stepped frequency | Positive RF grid, supported pulse family, and delay support that covers the scene |

## Land clutter

**Clutter** is the echo of everything that is not a target: here, the ground. `LandClutter` is
statistical ground clutter for pulse-Doppler and FMCW radars: flat ground (the plane z = 0)
divided into square *patches*, each a scatterer whose mean reflectivity follows the grazing angle
and whose amplitude fluctuates by a chosen distribution, optionally with wind-blown internal
motion. The mean reflectivity is **σ⁰** ("sigma-nought"), the RCS per square meter of ground, a
function of the **grazing angle** (the angle between the line of sight and the ground). For SAR
over relief and vegetation use [terrain](#terrain) instead; land clutter is refused in SAR.

```cpp
sim::ClutterRegion farmland;
farmland.shape.kind = sim::ClutterShapeKind::annulus;
farmland.shape.annulus = {{0.0, 0.0}, {2000.0, 5000.0}, std::array<double, 2>{30.0, 120.0}};
farmland.terrain = {.kind = sim::ClutterTerrainKind::preset,
                    .preset = sim::ClutterTerrainPreset::agricultural_low_relief};
farmland.distribution = sim::ClutterDistribution{sim::ClutterFamily::weibull, 1.2};
farmland.seed = 5;
config.clutter = sim::LandClutter{.max_patches = 30000, .regions = {&farmland, 1}};
config.advanced.device_memory_budget_bytes = std::int64_t{2} << 30;   // (example: land-clutter)
```

The clutter is the same ground in every dwell of one `setup()`: its random draws are keyed by
each region's seed, its index and the patch, not by the dwell. Device memory: about 24 bytes per
patch for the field and at least 44 bytes per patch and transmit row of a block, all within
`advanced.device_memory_budget_bytes`, whose 256 MiB default is often too small
([setup checks](#land-clutter-setup-checks), [physics](../../explanation/simulation/physics/land-clutter.md)).

### `ClutterShapeKind`

Which of the two shapes of a region is read: `annulus` (default) or `polygon`.

### `ClutterAnnulus`

An annular sector on the ground: the ring between two ranges from a center, optionally limited to
an azimuth sector.

| Field | Meaning | Units | Default | Required | Range / typical |
|---|---|---|---|---|---|
| `center_m` | Center `[x, y]` of the ring (usually under the radar). | m | `[0, 0]` | no | within 1e9 m of the origin |
| `range_m` | `[min, max]` ground range from the center. | m | `[0, 0]` (refused) | yes | 0 ≤ min < max ≤ 1e9. Typical: `[2000, 5000]` (example: land-clutter) |
| `azimuth_deg` | `[min, max]` azimuth sector, **degrees**, counterclockwise from +x; may wrap. | deg | absent: the full circle | no | 0 < max − min ≤ 360, \|min\| ≤ 1e6. Typical: `[30, 120]` (example: land-clutter) |

### `ClutterShape`

| Field | Meaning | Default |
|---|---|---|
| `kind` | The `ClutterShapeKind`: which of the next two is read. | `annulus` |
| `annulus` | The [`ClutterAnnulus`](#clutterannulus), read when `kind` is `annulus`. | |
| `polygon` | Read when `kind` is `polygon`: 3 to 1024 `[x, y]` vertices in meters, within 1e9 m of the origin; a simple polygon (not self-intersecting) with nonzero area and no repeated consecutive vertex. | empty |

A patch belongs to a region when its center lies inside the shape.

### `ClutterTerrainPreset`

The terrain presets: `urban`, `mountains`, `forest_high_relief`, `forest_low_relief`,
`agricultural_high_relief`, `agricultural_moderate_relief`, `agricultural_low_relief`,
`desert_marsh_grassland`. Each is Billingsley's measured low-angle median clutter strength for
that class below 2° grazing, joined to a constant-γ model above, for the radar band that holds
the carrier. Carriers from 30 MHz to 12 GHz only (`not_supported` outside).

### `ClutterTerrainKind`

How a region's mean reflectivity is given:

| Value | σ⁰ |
|---|---|
| `preset` (default) | From a preset, a `ClutterTerrainPreset` (30 MHz to 12 GHz). |
| `gamma` | The **constant-γ model**, σ⁰ = γ sin(grazing), at every carrier: a common one-number description of ground reflectivity. |
| `sigma0_table` | Your own table of σ⁰ against grazing angle. |

### `Sigma0Table`

σ⁰ at a list of grazing angles, linear in dB between nodes and never extrapolated.
A block whose grazing span leaves the table's range (first node to last node) is refused, so start
the table at or below the lowest grazing angle the radar sees (0 is allowed).

| Field | Meaning | Units | Required | Range |
|---|---|---|---|---|
| `grazing_deg` | The grazing angles. | deg | yes, for a table | 2 to 64, strictly increasing, within [0, 90] |
| `sigma0_db` | σ⁰ at each angle. | dB (m²/m²) | yes | one per angle, finite |

### `ClutterTerrain`

| Field | Meaning | Default | Read when |
|---|---|---|---|
| `kind` | The `ClutterTerrainKind`. | `preset` | always |
| `preset` | The `ClutterTerrainPreset`. | `urban` | `kind` is `preset` |
| `gamma_db` | γ in dB. Rule of thumb: −20 dB is a common figure for rural land at microwave frequencies; the repository's surveillance scenario uses −20 dB. | 0 | `kind` is `gamma` |
| `sigma0_table` | The [`Sigma0Table`](#sigma0table). | empty | `kind` is `sigma0_table` |

### `ClutterFamily`

The amplitude statistics of the patches (each at unit mean power, scaled by σ⁰):

| Value | Distribution |
|---|---|
| `k` (default) | **K distribution**: a slowly varying *texture* (gamma-distributed with shape ν) times complex Gaussian *speckle*. Small ν gives spiky clutter; large ν approaches Rayleigh. |
| `weibull` | Weibull amplitude of each patch's static value; a smaller shape is spikier. |
| `lognormal` | Log-normal power; the shape is the standard deviation of ln(power). |
| `rayleigh` | Complex Gaussian speckle (Rayleigh amplitude): the classic homogeneous clutter. No shape. |

### `ClutterDistribution`

| Field | Meaning | Default | Range / typical |
|---|---|---|---|
| `family` | The `ClutterFamily`. | `k` | |
| `shape` | The family's shape parameter; ignored by `rayleigh`. | 1 | k 0.05 to 1000, weibull 0.1 to 50, lognormal 0.01 to 8. Typical: Weibull 1.2 (example: land-clutter) |

With wind, Weibull and log-normal regions keep the family only on average over time (the motion
modulates each patch's power); use K or Rayleigh when the statistics at one instant must be exact.

### `ClutterRegion`

| Field | Meaning | Units | Default | Required | Range / typical |
|---|---|---|---|---|---|
| `shape` | Where the region lies on z = 0 ([`ClutterShape`](#cluttershape)). | – | annulus `[0, 0]` (refused) | yes | |
| `terrain` | Its mean reflectivity ([`ClutterTerrain`](#clutterterrain)). | – | preset `urban` | no (but choose it) | |
| `distribution` | Its amplitude statistics ([`ClutterDistribution`](#clutterdistribution)). | – | absent: K with shape 1 | no | |
| `wind_mps` | Wind speed for the **internal motion** of the patches (vegetation moving in the wind, which spreads the clutter's Doppler spectrum). 0 is off. | m/s | 0 | no | 0, or 0.44704 to 26.8224 (1 to 60 mph); only with carriers of 30 MHz to 12 GHz |
| `patch_spacing_m` | The side of each square patch. Absent: automatic, c / (2B) for the waveform bandwidth B, one patch per range resolution cell; that needs B > 0 (not a rectangular pulse). | m | absent: automatic | no | (0, 1e5]. Typical: automatic (30 m for 5 MHz, example: land-clutter) |
| `seed` | Seed of the region's random draws. Change it for another realization of the ground. | – | 0 | no | ≥ 0 |

### `LandClutter`

| Field | Meaning | Default | Range / typical |
|---|---|---|---|
| `max_patches` | The most patches all regions may hold together, a declared limit (never thinned): a larger total is refused at the region that exceeds it. It also sizes the pipeline's work limits. | 100000 | 1 to 2³¹−1. Typical: just above the expected count (30,000 for about 18,000 patches, example: land-clutter) |
| `regions` | The clutter regions. | empty (refused) | 1 to 256 |

Land clutter is set by `setup()` only. A platform that stands still is checked by `setup()` and
`execute()` against the model's geometry rules (not within half a patch spacing of a patch
center; grazing angles inside a σ⁰ table); a moving platform is not, and a dwell that breaks a rule
fails while it runs ([land clutter refusals](#land-clutter-setup-checks)).

### Land clutter setup checks

| Refused | Code | Path |
|---|---|---|
| clutter with `Mode::sar` | `invalid_argument` | `clutter` |
| clutter in the bistatic geometry (after the value checks: a value the model refuses is refused first, `invalid_argument` at its field) | `not_supported` | `clutter` |
| a number that is not finite, a kind or preset that is not an enumerator | `invalid_argument` | the field |
| a value outside the model's range, a polygon that is not simple, a sigma0 table out of order | `invalid_argument` | the field, as the model names it |
| a preset or wind at a carrier outside 30 MHz to 12 GHz | `not_supported` | `clutter.regions[i].terrain`, `clutter.regions[i].wind_mps` |
| an automatic spacing without bandwidth (a rectangular waveform) or above 1e5 m | `invalid_argument` | `clutter.regions[i].patch_spacing_m` |
| a patch total above `max_patches` (at `setup()`, or at `execute()` after a bandwidth change) | `invalid_argument` | `clutter.regions[i]`, the first region that exceeds it |
| a region with no patch center | `invalid_argument` | `clutter.regions[i]` |
| a platform staying at one position within half a patch spacing of a region's patch centers | `invalid_argument` | `clutter.regions[i]` |
| a platform staying at one position whose grazing span over a region leaves its sigma0 table | `invalid_argument` | `clutter.regions[i].terrain.sigma0_table` |

## Terrain

`Terrain` is ground with relief and vegetation for **SAR** (both domains, monostatic): a
*surface* generated on the GPU from a seed (elevation, land cover, tree canopy, soil), its
*clutter* (the radar return of the ground, the canopy layers and the tree trunks, with terrain and
crown shadow, speckle and wind-blown vegetation), and optional *objects* standing on it. Its
returns are polarimetric (separate HH and VV), so **the antennas must be polarized** (a polarized
or table antenna, or an analytic one tilted by mounting or beam; `invalid_argument` at
`antenna`), and **the carrier must be in the C band [4, 8) GHz or the X band [8, 12) GHz**
(`waveform.carrier_hz`). Terrain is set by `setup()` only; every dwell after the first is a
rebuilt pipeline that regenerates the surface ([configuration limits](limitations.md#simulator),
[terrain plug-in](plugins/terrain.md), [physics](../../explanation/simulation/physics/terrain.md)).

```cpp
sim::Terrain terrain;
terrain.surface.seed = 11;
terrain.surface.origin_m = {-128.0, -128.0};
terrain.surface.extent_m = {256.0, 256.0};
terrain.surface.spacing_m = 0.5;
terrain.surface.preset = sim::SurfacePreset::rolling_mixed;
terrain.clutter.seed = 3;
terrain.clutter.region = {{-50.0, -50.0}, {100.0, 100.0}};
terrain.clutter.patch_spacing_m = 0.5;    // the ideal pulse has no bandwidth for "automatic"
terrain.clutter.wind_mps = 5.0;
config.terrain = terrain;                  // (example: terrain-sar)
```

> **Land clutter or terrain?** Land clutter is flat, statistical, scalar ground for pulse-Doppler
> and FMCW, cheap and set by a few numbers per region. Terrain is a generated 3-D landscape with
> elevation, fields, hedgerows and trees for SAR imagery, polarimetric, much heavier, and only in
> SAR.

### `SurfacePreset`

A scene preset that sets the relief style and the land-cover defaults:

| Value | Relief style | Character (land-cover fractions from the preset table) |
|---|---|---|
| `flat_farmland` | `flat` | mostly crops (50 %) and grass, few trees |
| `rolling_mixed` (default) | `rolling` | mixed fields, grass and 20 % forest |
| `hilly_forest` | `hilly` | half forest |

The full table is in the [terrain plug-in](plugins/terrain.md#parameters).

### `ReliefStyle`

The style of the generated height field: `flat` (style values: roughness 4, roll-off 1000 m,
elevation range 10 m), `rolling` (5, 1000 m, 45 m), `hilly` (4.5, 500 m, 100 m).

### `Relief`

The surface's relief. Every field is optional: absent takes the style's value, and the style the
preset's.

| Field | Meaning | Units | Default | Range |
|---|---|---|---|---|
| `style` | The `ReliefStyle`. | – | absent: the preset's | |
| `elevation_range_m` | Highest minus lowest generated elevation. | m | absent: the style's | (0, 2000] |
| `roughness` | Spectral exponent β of the height field: larger is smoother. | – | absent: the style's | [2, 8] (below 4 logs a warning) |
| `rolloff_length_m` | The scale above which the height spectrum is flat: the size of the largest hills. | m | absent: the style's | > 0 |

### `LandCoverFractions`

The target area fraction of every land-cover class. When given, all eight are used: `bare_soil`,
`grass`, `crop`, `shrub`, `forest_broadleaf`, `forest_conifer`, `water`, `road`, each in [0, 1],
summing to 1 within 1e-6. All default to 0, so a `LandCoverFractions` you set must be filled in
completely.

### `Hedgerows`

Hedgerows along field boundaries.

| Field | Meaning | Default | Range |
|---|---|---|---|
| `enabled` | Whether there are hedgerows. | absent: the preset's (true for every preset) | |
| `gap_fraction` | Share of hedgerow length left open. | absent: the preset's (0.15, 0.2, 0.3) | [0, 1] |

### `SurfaceCover`

The land cover. Every field is optional; absent takes the preset's value.

| Field | Meaning | Units | Range |
|---|---|---|---|
| `fractions` | The [`LandCoverFractions`](#landcoverfractions). | – | |
| `parcel_size_m` | Typical field-parcel size. | m | > 0 |
| `road_width_m` | Road and track width. | m | > 0 |
| `forest_clumping` | How strongly forest gathers into clumps. | – | [0, 1] |
| `terrain_preference` | How strongly tree stands prefer valleys, aspect and gentle slopes. | – | [0, 1] |
| `isolated_trees_per_km2` | Trees per km² of bare soil, grass and crop, in copses or alone. | 1/km² | [0, 10000] |
| `stand_spacing` | Spacing factor of trees in a stand, relative to their crowns. | – | (0, 4] |
| `height_correlation_m` | Distance over which neighboring trees' heights stay alike. | m | > 0 |
| `hedgerows` | The [`Hedgerows`](#hedgerows). | – | |
| `riparian` | Trees and shrubs along the water margins. | – | |
| `river` | A river along the steepest descent. | – | |

### `Soil`

Soil statistics; they drive the ground's σ⁰. Each field is optional, with the model's default.

| Field | Meaning | Units | Default | Range |
|---|---|---|---|---|
| `moisture_mean` | Mean volumetric soil moisture (water volume per soil volume); wetter soil reflects more. | m³/m³ | 0.2 | [0.09, 0.31] |
| `valley_wetness` | How much wetter valleys and water margins are. | – | 0.5 | [0, 1] |
| `rms_height_m` | `[low, high]` of the soil's RMS surface height (small-scale roughness). | m | `[0.005, 0.02]` | 0.0025 ≤ low ≤ high ≤ 0.029 |
| `correlation_length_m` | `[low, high]` of the roughness correlation length. | m | `[0.02, 0.08]` | 0.013 ≤ low ≤ high ≤ 0.097 |

### `FoliageVariation`

How much the canopy's brightness varies, per tree and within crowns. Optional fields.

| Field | Meaning | Units | Default | Range |
|---|---|---|---|---|
| `tree_db` | Spread of each tree's brightness factor. | dB | 3.5 | [0, 10] |
| `clump_db` | Spread of the clumps within a crown. | dB | 2 | [0, 10] |
| `clump_scale_m` | Size of those clumps. | m | 1 | [0.25, 10] |

### `VegetationTemplates`

The tree and shrub templates. Optional fields.

| Field | Meaning | Default | Range |
|---|---|---|---|
| `variations` | Per-tree variation of height, crown, lean, rotation and brightness; false makes every instance of a template identical. | true | |
| `crown_scale` | Factor on the crown diameter of trees. | 1 | [0.5, 2.5] |
| `foliage_variation` | The [`FoliageVariation`](#foliagevariation). | model defaults | |

### `TerrainSurface`

The generated landscape: a rectangle of raster layers. Its layers take 38 bytes per cell of GPU
memory **outside** `advanced.device_memory_budget_bytes` (a 256 m surface at 0.5 m: about 10 MB;
2 km at 0.5 m: 608 MB).

| Field | Meaning | Units | Default | Range / typical |
|---|---|---|---|---|
| `seed` | Seed of every generated layer and tree. | – | 1 | ≥ 0 |
| `origin_m` | Lower-left corner `[x, y]` of the rectangle. | m | `[−1000, −1000]` | finite |
| `extent_m` | Size `[x, y]`. | m | `[2000, 2000]` | each in [1, 2000] and a whole number of `spacing_m` cells. Typical: 256 m (example: terrain-sar) |
| `spacing_m` | The layer cell size. | m | 0.5 | [0.25, 1] |
| `preset` | The [`SurfacePreset`](#surfacepreset). | – | `rolling_mixed` | |
| `terrain` | The [`Relief`](#relief). | – | the preset's | |
| `land_cover` | The [`SurfaceCover`](#surfacecover). | – | the preset's | |
| `soil` | The [`Soil`](#soil). | – | model defaults | |
| `templates` | The [`VegetationTemplates`](#vegetationtemplates). | – | model defaults | |
| `layers_import` | A directory of layers to import instead of generating them (a `layers.json` manifest and the files it lists), read at every pipeline build. Empty: generate everything. | – | empty | a readable manifest and files, checked at `setup()` and every `execute()`; `execute()` refuses any of them changed since `setup()` |

### `TerrainRegion`

The part of the surface that scatters.

| Field | Meaning | Units | Default | Required | Range |
|---|---|---|---|---|---|
| `origin_m` | Lower-left corner `[x, y]`. | m | `[0, 0]` | no | inside the surface, on its layer grid |
| `extent_m` | Size `[x, y]`. | m | `[0, 0]` (refused) | yes | each > 0, a whole number of patches, inside the surface |

### `TerrainComponents`

Switches of the terrain clutter's parts, all on by default: `ground` (the soil's return),
`canopy` (the tree crowns, in layers), `trunk` (the trunk-ground double bounce), `shadow`
(terrain and crown shadowing; off lets every return through) and `motion` (the wind motion of
vegetation; off makes everything static).

### `TerrainClutter`

| Field | Meaning | Units | Default | Range / typical |
|---|---|---|---|---|
| `seed` | Seed of the speckle, canopy dither and motion draws. | – | 1 | ≥ 0 |
| `region` | The scattering [`TerrainRegion`](#terrainregion). | – | `[0, 0]` extent (refused) | required. Typical: 100 m × 100 m (example: terrain-sar) |
| `patch_spacing_m` | Patch size: the layer spacing divided by a whole number. Absent: automatic, no coarser than the range resolution or the planned aperture's cross-range resolution, which needs a waveform bandwidth (so give it yourself with `ideal_fd`, which has none) and platform poses at `setup()`. | m | absent | e.g. 0.5 (example: terrain-sar) |
| `canopy_layers` | Vertical layers of canopy scatterers per patch. | – | 2 | 1 to 8 |
| `components` | The [`TerrainComponents`](#terraincomponents). | – | all on | |
| `wind_mps` | Wind for the vegetation motion (Billingsley's wind-dependent spectrum) and for the water's σ⁰. | m/s | 4 | 2 to 20 |
| `visibility_interval_ns` | How often the horizon (shadow) test is redone, in GPS nanoseconds; 0 tests every pulse. Absent: automatic, from the platform's planned speed and the relief, which needs platform poses at `setup()`. | ns | absent | ≥ 0 |
| `footprint_radius_m` | Keep only scatterers within this horizontal distance of each pulse's scene reference point: a cheap cut for a small spotlight. Frequency domain only (`not_supported` in the time domain). | m | absent: no culling | > 0 |
| `max_tile_carriers` | The largest sub-batch of scatterers processed at once. | – | 4194304 | ≥ 1 |
| `max_trunks` | Trunk capacity; more trunks in the region are refused when the pipeline is prepared. | – | absent: ⌈region area / 4 m²⌉ | ≥ 0 |
| `max_block_rows` | The most pulses in one block. The Simulator plans blocks of at most this many and refuses a larger `advanced.pulses_per_block`. | – | 16 | 1 to 2²⁰ |

With an automatic `patch_spacing_m` or `visibility_interval_ns`, the platform's knots given to
`setup()` must already cover the first dwell (or use a motion model, as the example does).

### `ObjectMode`

How a terrain object stands: `upright` (default; vertical, its base at the lowest terrain under
its footprint) or `conform` (tilted to the plane fitted to the terrain under its footprint).

### `TerrainObject`

An object standing on the terrain: a fixed pose that a [mesh](#mesh) can ride (`Mesh::placement`)
and, with `shadow`, a box that shadows the terrain clutter behind it. Objects get their entity
IDs from the Simulator.

| Field | Meaning | Units | Default | Required | Range |
|---|---|---|---|---|---|
| `position_m` | Footprint center `[x, y]`; the height comes from the terrain. | m | `[0, 0]` | no | finite; the footprint must lie on the surface |
| `heading_deg` | Azimuth of the object's body x axis, **degrees**, counterclockwise from +x. | deg | absent: 0 | no | finite |
| `mode` | The `ObjectMode`. | – | absent: `upright` | no | |
| `footprint_m` | `[length, width]` along body x and y. | m | `[0, 0]` (refused) | yes | each > 0 |
| `height_m` | Top above the base (for the shadow box). | m | 0 (refused) | yes | > 0 |
| `base_offset_m` | Added to the base height; negative sinks a foundation. | m | absent: 0 | no | finite |
| `shadow` | Whether the terrain clutter binds the object so that its box shadows the clutter. An object with `shadow` false must place a mesh. | – | true | no | |

### `Terrain`

| Field | Meaning | Default |
|---|---|---|
| `surface` | The [`TerrainSurface`](#terrainsurface). | the defaults above (a 2 km rolling surface) |
| `clutter` | The [`TerrainClutter`](#terrainclutter). | needs a `region` |
| `objects` | The [`TerrainObject`](#terrainobject)s; object i is `o<i>`. Built in every build; a mesh on an object needs OptiX. | empty |

### Terrain setup checks

| Rule | Code | Path |
|---|---|---|
| a carrier in the C band [4, 8) GHz or the X band [8, 12) GHz (the clutter's sigma0 tables; it binds to the timeline carrier's band and refuses a row outside it) | `invalid_argument` | `waveform.carrier_hz` |
| a polarized capability on the transmit or receive antenna: a polarized or table antenna, or an analytic pattern its mounting or its side's beam pitches or rolls (the scatter stage needs one to project diagonal carriers) | `invalid_argument` | `antenna` |
| blocks of at most `clutter.max_block_rows` pulses: with `advanced.pulses_per_block` 0 the memory plan's `maximum_windows` is capped there, and a larger `pulses_per_block` is refused (the clutter refuses a larger block at run time) | `invalid_argument` | `advanced.pulses_per_block` |
| `footprint_radius_m` in the frequency domain only (it reads each window's scene reference point, which only frequency-domain blocks carry; a time-domain scenario takes it and fails every block at run time) | `not_supported` | `terrain.clutter.footprint_radius_m` |
| a layer directory that holds a readable `layers.json` whose listed layer and instance files are readable regular files (a file the model cannot read at prepare would fail the pipeline with `io_error`) | `invalid_argument` | `terrain.surface.layers_import` |
| at `execute()`: `layers.json` and every file it lists with the size, modification time and inode `setup()` recorded, before anything runs (every dwell after the first rebuilds the pipeline and imports the layers again, so a rewritten directory would otherwise change later dwells silently; call `setup()` again to use changed layers) | `invalid_argument` | `terrain.surface.layers_import` |
| with an automatic `patch_spacing_m` or `visibility_interval_ns`, platform knots that cover the first dwell, at `setup()` already: the clutter reads the platform's pose at every planned transmission when the pipeline is prepared (the same rule holds with a mesh of method `sbr`, with `mesh_scene` and with wake vessels, see [meshes](#meshes) and [wakes](#wakes); otherwise `setup()` without targets in the configuration takes knots that do not cover the dwell, which an update may replace, and `execute()` refuses the dwell) | `invalid_argument` | `platform.times` |

## Sea

`Sea` is the ocean surface and its radar return, in pulse-Doppler and SAR (both domains,
monostatic). The *surface* is a random wind sea generated on the GPU; the *clutter*
(`Sea::clutter`, optional) samples it on a grid of moving patches and computes their HH and VV
returns. Leave the clutter out (`std::nullopt`, the default) for a sea that only serves as the
surface ships ride or a mesh scene traces. Like terrain, the sea clutter needs **polarized
antennas** and **a C- or X-band carrier** (or one within 1 % of `SeaClutter::frequency_hz`), and
refuses history pulses. The clutter runs in a scatter stage of its own, beside the point
targets' (a detail of the generated pipeline: the IQ is the sum of both, and the placeholder
target that a sea-only SAR scenario file writes in its raw carrier records does not concern the
Simulator, which writes no files). A sea cannot be
combined with land clutter or terrain, and it is refused in FMCW. Every dwell after the first is a rebuilt pipeline
that creates the sea again (seconds per dwell); the waves continue across dwells, but the
clutter's speckle restarts at each dwell boundary ([configuration limits](limitations.md#simulator),
[ocean surface](plugins/ocean_surface.md), [sea clutter](plugins/sea_clutter.md)).

```cpp
sim::Sea sea;
sea.surface.seed = 7;
sea.surface.sea_state = 4;
sea.surface.direction_deg = 180.0;                      // waves travel toward -x
sea.surface.region.center_m = std::array<double, 2>{532.0, 0.0};
sea.surface.region.extent_m = std::array<double, 2>{96.0, 96.0};
sea.surface.region.spacing_m = 0.25;
sea.surface.second_order.enabled = false;
sea.clutter = sim::SeaClutter{.seed = 3,
                              .region = {{500.0, -16.0}, {64.0, 32.0}},  // patches 500 to 564 m out
                              .patch_spacing_m = 1.0};
config.sea = sea;                                       // (example: sea-clutter)
```

Terms used below. **Sea state** is a 0 (calm) to 9 (phenomenal) scale of how rough the sea is;
each value here selects a wind speed, a significant wave height and a peak period from the
model's table. **Significant wave height H_s** is the average height (trough to crest) of the
highest third of the waves, about four times the standard deviation of the surface elevation.
**Peak period T_p** is the period of the most energetic waves. The wave spectrum is
**JONSWAP**, the standard spectrum of a wind-driven sea, whose *peak enhancement* γ sharpens its
peak (γ = 1 is the fully developed Pierson-Moskowitz sea). **Directional spreading** (cos-2s)
says how widely the waves' directions spread around the mean: a larger exponent gives more
long-crested waves. **U10** is the wind speed 10 m above the sea.

| `sea_state` | U10 (m/s) | H_s (m) | T_p (s) |
|---|---|---|---|
| 0 | 0.5 | 0.02 | 2.0 |
| 1 | 2.0 | 0.10 | 2.5 |
| 2 | 4.0 | 0.35 | 3.5 |
| 3 (default) | 6.5 | 0.85 | 5.0 |
| 4 | 9.0 | 1.75 | 6.5 |
| 5 | 12.0 | 3.0 | 8.0 |
| 6 | 15.5 | 5.0 | 10.0 |
| 7 | 19.0 | 7.5 | 12.0 |
| 8 | 23.0 | 11.5 | 14.0 |
| 9 | 28.0 | 16.0 | 16.0 |

(from the [ocean surface model](plugins/ocean_surface.md), with γ 3.3 and spreading
exponent 10.)

### `SeaOverrides`

Replace a preset value of the sea state. Each optional field keeps the preset's when absent.

| Field | Meaning | Units | Range |
|---|---|---|---|
| `hs_m` | Significant wave height. | m | (0, 30] |
| `tp_s` | Peak period. | s | [1, 30] |
| `gamma` | JONSWAP peak enhancement (preset 3.3). | – | [1, 10] |
| `spreading_s_max` | Peak exponent of the cos-2s directional spreading (preset 10). | – | [1, 100] |
| `wind_speed_mps` | Wind speed U10. It does not change the surface; the radar models read it (the sea clutter needs it above 0). | m/s | [0, 60]; above 0 with the clutter |

### `SeaRegion`

The area the sea must cover without visibly repeating (the sea is built from periodic tiles).
Optional fields.

| Field | Meaning | Units | Default | Range / typical |
|---|---|---|---|---|
| `center_m` | Center `[x, y]`. | m | absent: `[0, 0]` | finite |
| `extent_m` | Size `[x, y]`. Cover the clutter region (and any ship's waterplane) with some margin. | m | absent: `[2000, 2000]` | each in (0, 100000]. Typical: 96 to 160 m around a small patch; 600 × 2400 m around two ships (examples: sea-clutter, vessel-wake, ship-motion) |
| `spacing_m` | Finest raster spacing of the sea: the shortest waves resolved are about twice this. | m | absent: 0.25 | (0, 100]. Typical: 0.25 to 0.5; 2 when only ships ride it (examples) |

### `SeaTile`

One explicit FFT tile of the sea's cascade. Leave `OceanSurface::cascade` empty and the model
plans the tiles; give tiles only to reproduce a specific plan.

| Field | Meaning | Units | Default | Range |
|---|---|---|---|---|
| `size_m` | The tile's period. | m | 0 (refused when given) | > 0 |
| `n` | Samples per tile side. | – | 0 (refused when given) | even, 16 to 4096 |

Tiles are listed coarsest first, 1 to 4, sizes decreasing, the coarsest at least the region
extent.

### `SeaSecondOrder`

Second-order (bound) waves: the nonlinear correction that makes crests sharper and troughs
flatter than a sum of sine waves. Optional fields.

| Field | Meaning | Default | Range |
|---|---|---|---|
| `enabled` | Add the correction. Turning it off saves time (the examples do). | absent: true | |
| `rank` | Terms per kernel of the low-rank expansion. | absent: 8 | 1 to 64 |

### `OceanSurface`

Every field is optional: an absent value takes the model's default and is not written.

| Field | Meaning | Units | Default | Range / typical |
|---|---|---|---|---|
| `seed` | Seed of the sea's random realization. | – | 0 | ≥ 0 |
| `sea_state` | The sea-state preset (table above). | – | 3 | 0 to 9. Typical: 3 or 4 (examples) |
| `direction_deg` | The direction the waves **travel toward**, degrees counterclockwise from +x (not a compass bearing, not where they come from). | deg | 0 (toward +x) | finite. Typical: 180 for waves running toward a radar at the origin looking along +x (example: sea-clutter) |
| `current_mps` | A uniform surface current `[x, y]`; it Doppler-shifts every wave. | m/s | `[0, 0]` | magnitude ≤ 5 |
| `choppiness` | Horizontal displacement factor: how much the surface points move sideways, which sharpens crests. 0 is the linear surface. | – | 1 | [0, 1] |
| `mean_level_m` | Mean water level z. | m | 0 | finite |
| `overrides` | The [`SeaOverrides`](#seaoverrides). | – | none | |
| `region` | The [`SeaRegion`](#searegion). | – | `[0, 0]`, 2 km, 0.25 m | |
| `cascade` | Explicit [`SeaTile`](#seatile)s; empty: planned by the model. | – | empty | 1 to 4 when given |
| `second_order` | The [`SeaSecondOrder`](#seasecondorder). | – | on, rank 8 | |
| `max_device_bytes` | The most GPU memory the sea may hold; outside `advanced.device_memory_budget_bytes`. A larger sea is refused when the pipeline is prepared. | bytes | 4 GiB | ≥ 64 MiB |
| `epoch` | The sea's time origin. Absent: the first dwell's start, kept for later dwells so the waves continue. Set it only to align the sea with another simulation. | `Epoch` | absent | ≥ 0 |

### `SeaComponents`

Switches of the sea clutter's mechanisms, each on by default:

| Field | Mechanism |
|---|---|
| `bragg` | **Bragg scattering**: resonant scattering from the short surface waves whose wavelength matches half the radar wavelength projected on the surface; it dominates at moderate grazing angles and gives the clutter's Doppler lines toward and away from the radar. |
| `specular` | **Specular** (mirror-like) reflection from wave facets that face the radar. |
| `breaking` | **Breakers**: breaking waves (whitecaps), whose short strong returns are the "sea spikes" of low-grazing radars. |
| `modulation` | **Hydrodynamic modulation**: the long waves bunch and stretch the short waves, so the Bragg return rises and falls along the long waves. |
| `speckle` | **Speckle**: the random interference of many scatterers in a patch; off, every component factor is 1. |

### `SeaPatchRegion`

The rectangle of clutter patches.

| Field | Meaning | Units | Default | Required | Range |
|---|---|---|---|---|---|
| `origin_m` | Lower corner `[x, y]`. | m | `[0, 0]` | no | finite |
| `extent_m` | Size `[x, y]`. | m | `[0, 0]` (refused) | yes | each > 0 |

Patches sit at the cell centers; the grid is ⌈extent / spacing⌉ cells each way.

### `SeaClutter`

The clutter of a sea, held in `Sea::clutter` when the sea scatters.

| Field | Meaning | Units | Default | Range / typical |
|---|---|---|---|---|
| `seed` | Seed of the clutter's draws (speckle, breakers), independent of the sea's. | – | 0 | ≥ 0 |
| `region` | The [`SeaPatchRegion`](#seapatchregion). | – | empty (refused) | required. Typical: 32 m × 32 m to 64 m × 32 m (examples) |
| `patch_spacing_m` | Patch size. With three carriers per patch plus the breaker pool, the count must fit a 32-bit index. | m | 1 | ≥ 0.5. Typical: 1 (examples) |
| `frequency_hz` | The radar frequency of the clutter's reflectivity tables. Absent: the carrier. | Hz | absent | C band [4, 8) GHz or X band [8, 12) GHz; the carrier within 1 % of it |
| `components` | The [`SeaComponents`](#seacomponents). | – | all on | |
| `breaker_pool_capacity` | Breaker slots per pulse; breakers beyond it are dropped. | – | absent: derived (a 1e-9 overflow probability) | 0 to the patch count |
| `sea_time_step_s` | How often the sea is sampled in time for the clutter (pulses in between are interpolated). 0 samples every pulse exactly. | s | absent: derived, at most 50 ms | 0, or a whole number of ns dividing 1 s |

The block size is `advanced.pulses_per_block`, or with 0 the smaller of the pulses and 16; it is
also the clutter's `max_block_rows`.

### `Sea`

| Field | Meaning | Default | Notes |
|---|---|---|---|
| `surface` | The [`OceanSurface`](#oceansurface). | model defaults | |
| `clutter` | The [`SeaClutter`](#seaclutter), a `std::optional`: present, the sea scatters; absent, the sea scatters nothing itself and only serves as the surface that a seakeeping model rides or a `mesh_scene` traces (`MeshSurface::sea`), as a scenario's `sea` without `clutter`. Without it the clutter's rules (polarized antenna, C/X band, no history pulses, blocks of 16) do not apply. | absent | A sea without clutter that nothing reads is refused (`sea.clutter`), and so are hulls (`sea.hulls`) and a wake that no mesh scene traces (`wakes`) without it. Typical: absent for ships riding the sea (example: ship-motion); a `SeaClutter` with a `region` to see the sea (examples: sea-clutter, vessel-wake) |
| `hulls` | Indices into `SimulatorConfig::meshes` of closed meshes that **hide** the sea patches inside or behind them (a ship's hull masks the water it sits in and shadows the water behind it). A hull may also scatter. | empty | each at most once; needs the clutter and a build with OptiX (`not_supported`, `sea.hulls`) |

### Sea setup checks

| Rule | Path |
|---|---|
| no history pulses (the clutter refuses look-back rows at run time) | `timing.history_pulses` |
| without `clutter.frequency_hz`, a carrier in the C band [4, 8) GHz or the X band [8, 12) GHz; with it, a carrier within 1% of it (the clutter refuses either at run time) | `waveform.carrier_hz` |
| a polarized capability on the transmit or receive antenna: a polarized or table antenna, or an analytic pattern its mounting or its side's beam pitches or rolls (the scatter stage needs one to project diagonal carriers) | `antenna` |

## Meshes

A *mesh* is a 3-D model made of triangles (a ship, a car, a corner reflector) whose radar return
the library computes from its geometry, or reads from a scatterer table baked from it
([bake a scatterer table](../../how-to/simulation/bake-a-scatterer-table.md)). Meshes run in
every mode (monostatic only). A ray-traced mesh (`po`, `sbr` or `scene`) needs a build of the
library with the OptiX headers; without them it is refused with `not_supported` at `meshes`, and
every dwell after the first is a rebuilt pipeline that reads the mesh files and builds the ray
tracer again. A scatterer-table mesh (`table`) runs in every build, and when every mesh is a
table and there is no `mesh_scene`, later dwells re-arm the pipeline in place ([configuration limits](limitations.md#simulator),
[complex scene](plugins/complex_scene.md), [physics](../../explanation/simulation/physics/complex-scene-scattering.md)).

```cpp
std::array<sim::Mesh, 2> meshes{};
// A 1 m square plate 200 m away, turned to face the radar, by physical optics.
meshes[0].mesh.procedural = sim::ProceduralMesh{.shape = sim::MeshShape::plate,
                                                .width_m = 1.0, .height_m = 1.0, .subdivisions = 2};
meshes[0].mesh.id = 1;
meshes[0].position_m = {-20.0, 200.0, 10.0};
meshes[0].attitude = turn({0.0, 0.0, 1.0}, toward_radar(meshes[0].position_m));  // normal (+z) onto the radar
meshes[0].scattering = {.method = sim::MeshMethod::po, .max_tile_m = 0.25};
// A car-sized box driving at 10 m/s, traced in one scene with the other scene meshes.
meshes[1].mesh.procedural = sim::ProceduralMesh{.shape = sim::MeshShape::box,
                                                .size_x_m = 1.8, .size_y_m = 4.5, .size_z_m = 1.5};
meshes[1].mesh.id = 3;
meshes[1].position_m = {0.0, 420.0, 0.75};
meshes[1].velocity_m_s = {0.0, -10.0, 0.0};
meshes[1].scattering.method = sim::MeshMethod::scene;
config.meshes = meshes;
config.mesh_scene = sim::MeshScene{};
config.mesh_scene->scattering.max_tile_m = 0.5;
config.mesh_scene->scattering.max_paths_per_row = 16384;
config.advanced.device_memory_budget_bytes = std::int64_t{2} << 30;   // (example: meshes)
```

### `MeshShape`

The built-in shapes, all perfectly conducting (PEC):

| Value | Shape | Size fields |
|---|---|---|
| `plate` (default) | A flat `width_m` × `height_m` plate in the z = 0 plane, centered on the origin, normal +z. | `width_m`, `height_m`, `subdivisions` |
| `box` | A closed box centered on the origin. | `size_x_m`, `size_y_m`, `size_z_m` |
| `dihedral` | A right-angle dihedral (two plates at 90°), its fold along x, plates spanning +y and +z. | `fold_length_m`, `plate_width_m`, `subdivisions` |
| `trihedral` | A square trihedral corner reflector, its corner at the origin, plates along +x, +y, +z (boresight (1, 1, 1)/√3). | `edge_m`, `subdivisions` |
| `sphere` | An icosphere of 20 × 4^`refinement` triangles. | `radius_m`, `refinement` |

### `ProceduralMesh`

Only the fields of `shape` are read.

| Field | Shapes | Meaning | Units | Default | Range |
|---|---|---|---|---|---|
| `shape` | – | The `MeshShape`. | – | `plate` | |
| `width_m`, `height_m` | plate | Plate size. | m | 0 (refused) | > 0 |
| `size_x_m`, `size_y_m`, `size_z_m` | box | Box size. | m | 0 (refused) | > 0 |
| `fold_length_m`, `plate_width_m` | dihedral | Fold length and plate width. | m | 0 (refused) | > 0 |
| `edge_m` | trihedral | Edge length. | m | 0 (refused) | > 0 |
| `radius_m` | sphere | Radius. | m | 0 (refused) | > 0 |
| `subdivisions` | plate, dihedral, trihedral | Triangle subdivisions per edge. | – | 1 | 1 to 4096 |
| `refinement` | sphere | Icosphere refinement level. | – | 0 | 0 to 10 |

### `MeshSource`

A mesh's geometry and materials: exactly one of an OBJ file, a procedural shape and a scatterer
table file. File paths
are resolved against the working directory at `setup()`; the files must stay unchanged afterwards
(every `execute()` checks size, modification time and inode). Arrays of vertices and triangles are
not accepted.

| Field | Meaning | Default | Required | Range |
|---|---|---|---|---|
| `obj` | Path of a Wavefront OBJ file. | empty | one of `obj`, `procedural` or `table` | readable, parseable |
| `procedural` | A [`ProceduralMesh`](#proceduralmesh). | absent | one of the three | |
| `table` | Path of a scatterer table file ([format](scatterer-table-format.md)), for example one written by [`curf-bake-scatterers`](curf-bake-scatterers.md). Scattered by `MeshMethod::table` only, and takes no `materials`, `material_map` or `material_frequency_hz`. | empty | one of the three | readable, a valid table |
| `materials` | Path of a materials file; empty: every face is a perfect conductor. | empty | no | |
| `material_map` | Path of a JSON file mapping OBJ material labels to catalog names; needs `materials`. | empty | no | |
| `material_frequency_hz` | The frequency the materials are evaluated at; with `materials` only. | absent: the carrier | no | > 0 |
| `id` | The mesh's instance ID, carried by its returns. A wake vessel is identified by it, so vessels need distinct IDs. | absent: 0 | no | ≥ 0. Typical: 1, 2, 3 (example: meshes) |

### `MeshBody`

The fixed transform from the mesh file's coordinates to the mesh's body frame (x forward, y port,
z up): use it when the model was drawn in another orientation or with its origin elsewhere.

| Field | Meaning | Units | Default |
|---|---|---|---|
| `rotation_center_m` | The body origin in mesh coordinates: the point the pose positions and the mesh turns about. On a seakeeping model it must be the hull's `center_of_gravity_m` (within 1e-9 m); absent `body` gets that automatically. | m | `[0, 0, 0]` |
| `attitude` | Mesh-to-body rotation `[w, x, y, z]`. | – | identity |

### `MeshMethod`

How a mesh scatters:

| Value | Method | Use it for |
|---|---|---|
| `none` (default) | It does not scatter. Allowed only for a mesh that is a sea hull, a terrain shadow or a wake vessel. | A hull that only hides sea patches or makes a wake |
| `po` | **Physical optics** (PO): each lit facet radiates by the current the incident wave induces on it; one bounce only. Fast; right for plates and smooth convex bodies. | Single-bounce objects, quick looks |
| `sbr` | PO plus **shooting and bouncing rays** (SBR): rays traced through the mesh find multi-bounce paths (the double bounce of a dihedral, the triple bounce of a corner reflector) and add their returns. | One object with corners and cavities |
| `scene` | Scattered together with every other `scene` mesh by `SimulatorConfig::mesh_scene`: PO of every mesh, each shadowing the others, with paths that may bounce between meshes and, with a surface, off the ground or sea. | Several objects that interact (a car on the ground, ships on the sea) |
| `table` | The scattering centers of a scatterer table (`MeshSource::table`) for the dwell's mid-dwell look direction. Nothing is ray traced at run time, so it runs in a build without OptiX, re-arms in place between dwells and allows history pulses. Takes no solver controls; a look direction outside the table's coverage is refused. | An object simulated over many dwells, or on a build without OptiX |

> **Which method?** Use `po` for a lone single-bounce object, `sbr` for a lone object whose
> multiple bounces matter, and `scene` when objects shadow or bounce off each other or off the
> terrain or sea. A `scene` mesh takes no solver controls of its own: `MeshScene::scattering`
> holds them, and setting one on the mesh is refused. Use `table` when the same object runs for
> many dwells and a table baked over its look directions is accurate enough
> ([bake a scatterer table](../../how-to/simulation/bake-a-scatterer-table.md)).

> **Polarization.** Mesh scattering computes one co-polarized amplitude, taken from the
> antennas: HH when both antennas are scalar (isotropic or analytic) or polarized H, VV when both
> are polarized V. Any other pair (H with V, circular, slant, explicit Jones, a table antenna) is
> refused at `setup()` when a mesh scatters (`po`, `sbr`, `table` or `scene`).

### `MeshDiffuse`

Diffuse scattering from the meshes' materials: extra random point scatterers on rough material
faces. Optional fields; needs a materials file with a scattering coefficient.

| Field | Meaning | Default | Range |
|---|---|---|---|
| `enabled` | Turn diffuse scattering on. | absent: false | |
| `density_per_m2` | Points per m². | absent: 16 | > 0 |
| `seed` | Seed of the points and phases (repeats every dwell). | absent: 1 | ≥ 0 |

### `MeshGrid`

The uniform launch grid of SBR path discovery: rays launched from the radar per anchor pulse.

| Field | Meaning | Default | Range |
|---|---|---|---|
| `launch_nodes` | Rays per anchor; 0 turns the grid off. | absent: the model's (2²², or 2²¹ for a scene with a surface) | 0 or 64 to 2²⁶. Typical: 65536 (example: meshes) |
| `refinement_levels` | Extra rays at the boundaries between face sequences. | absent: 0 (2 for a scene with a surface) | 0 to 8, needs launch nodes |

### `MeshFacetSeeds`

| Field | Meaning | Default | Range |
|---|---|---|---|
| `rays` | Rays launched at each triangle per anchor: 0 off, 1 at the centroid, 4 at the centroid and three more points. | absent: 1 | 0, 1 or 4 |

### `MeshDiscovery`

SBR finds its multi-bounce paths once per dwell, at a few *anchor* pulses, then evaluates them at
every pulse. Optional fields.

| Field | Meaning | Default | Range |
|---|---|---|---|
| `anchors` | Number of anchor pulses; exclusive with `coverage_rad`. | absent | ≥ 2 |
| `coverage_rad` | Every pulse's look direction lies within this angle of an anchor's. | absent: 0.75° (0.0131 rad) | > 0 |
| `grid` | The [`MeshGrid`](#meshgrid). | model defaults | |
| `facet_seeds` | The [`MeshFacetSeeds`](#meshfacetseeds). | model defaults | |
| `from_receiver` | Also launch rays from the receiver, reversed. | absent: true | |

### `MeshScattering`

The solver controls of a `po` or `sbr` mesh, or (as `MeshScene::scattering`) of the mesh scene.
Optional fields take the model's defaults.

| Field | Methods | Meaning | Units | Default | Range / typical |
|---|---|---|---|---|---|
| `method` | – | The `MeshMethod` (not read in `MeshScene`). | – | `none` | |
| `max_tile_m` | all | Largest tile edge: triangles are split until every edge is at most this, one return per tile. Smaller is more accurate and slower. | m | 0 | **required** (> 0) for `po`, `sbr` and the scene. Rule of thumb: a fraction of the object's size; the example uses 0.25 m for a 1 m plate and 0.5 m for the scene (example: meshes) |
| `shadowing` | all | Shadow tiles that the mesh hides from the radar. | – | absent: true | |
| `max_chunk_entries` | all | Work per GPU chunk (results do not depend on it). | – | absent: 2²⁰ | a power of two, 256 to 2²⁴ |
| `max_bounces` | sbr, scene | Most bounces of a path. | – | absent: 3 | 2 to 8 |
| `max_paths_per_row` | sbr, scene | Path slots per pulse: at least the number of paths discovery finds. | – | absent | 1 to 2²⁴; **required** for `sbr` and for a scene without a surface. Typical: 16384 (example: meshes) |
| `discovery` | sbr, scene | The [`MeshDiscovery`](#meshdiscovery). | – | model defaults | |
| `diffuse` | all | The [`MeshDiffuse`](#meshdiffuse). | – | off | |

### `Mesh`

One mesh, mesh i being the scenario's `m<i>`. Its pose comes from exactly one of: a motion model
(`kinematics`), a terrain object (`placement`), or its own linear motion (`position_m`,
`velocity_m_s`, `attitude`, which must keep their defaults when an index is given).

| Field | Meaning | Units | Default | Range / typical |
|---|---|---|---|---|
| `mesh` | The [`MeshSource`](#meshsource). | – | none (refused) | required |
| `body` | The [`MeshBody`](#meshbody). | – | absent: identity (on a seakeeping model: the hull's center of gravity) | |
| `position_m` | Position of the body origin at the first dwell's start (S₀); the linear motion continues across dwells. | m | `[0, 0, 0]` | finite |
| `velocity_m_s` | Constant velocity. | m/s | `[0, 0, 0]` | finite |
| `attitude` | Body-to-scene attitude. | – | identity | norm within 1e-3 of 1 |
| `kinematics` | Ride a motion model: an index into `SimulatorConfig::motions`. | index | absent | e.g. a ship's track or seakeeping model (example: vessel-wake) |
| `placement` | Stand on a terrain object: an index into `Terrain::objects` (SAR only, since terrain is). | index | absent | |
| `terrain_shadow` | With `placement` on an object whose `shadow` is true: the mesh itself (not just the object's box) shadows the terrain clutter. | – | false | |
| `scattering` | The [`MeshScattering`](#meshscattering): how it scatters. | – | `none` | |

Before every dwell `execute()` refuses a `po` or `sbr` mesh posed by its keys or a motion model
whose tiles would enclose a transmit phase center of the radar (`meshes[i]`); in SAR's frequency
domain its delays must lie within `sar.delay_support_s`. Meshes count against
`advanced.device_memory_budget_bytes`: the 256 MiB default is usually too small.

### `MeshSurface`

The surface `mesh_scene` traces with the meshes: `none` (default; the meshes alone), `terrain`
(the terrain surface; needs `SimulatorConfig::terrain`, so SAR) or `sea` (the ocean surface;
needs `SimulatorConfig::sea`, with or without clutter).

### `SurfaceRoughness`

How the traced surface's reflection is reduced for roughness finer than its grid:
`miller_brown` (default) or `ament`, two classical coherent-reflection reduction factors for a
rough sea ([ship motion physics](../../explanation/simulation/physics/ship-motion-and-ship-sea.md#sea-reflection-on-hullsea-paths)).

### `MeshSurfacePatch`

The surface in the scene's ray tracer: a grid of the terrain or sea around the meshes. With a
surface only. Optional fields.

| Field | Meaning | Units | Default | Range |
|---|---|---|---|---|
| `spacing_m` | Grid spacing; the surface is resolved down to about twice this. | m | the surface model's preferred spacing, else 0.5 | > 0 |
| `max_extent_m` | Largest side of the grid; a reflection point beyond it is refused. | m | 2000 | > 0 |
| `update_s` | How often a moving surface (the sea) is resampled; linear in between. | s | the period of the shortest resolved wave / 50 | > 0; refused with a static surface |
| `sea_temperature_c` | Sea-water temperature for the water's reflection coefficient. | °C | 15 | −2 to 29 |
| `salinity_psu` | Sea-water salinity. | PSU | 35 | 0 to 40 |
| `roughness` | The `SurfaceRoughness`. | – | `miller_brown` | |
| `sample_every_pulse` | Resample a moving surface at every pulse instead of every `update_s`. | – | false | refused with a static surface |
| `foam_void_fraction` | Air fraction of foam, for its permittivity; required when the surface carries foam (a wake with foam). | – | none | (0, 1) |

### `MeshScene`

One scene of every mesh whose method is `scene`. It needs such a mesh, and such a mesh needs it.

| Field | Meaning | Default |
|---|---|---|
| `surface` | The `MeshSurface`. | `none` |
| `scattering` | The scene's [`MeshScattering`](#meshscattering) (its `method` is not read). `max_tile_m` is required; `max_paths_per_row` is required without a surface. | |
| `surface_patch` | The [`MeshSurfacePatch`](#meshsurfacepatch); with a surface only. | model defaults |
| `anchor_max_s` | The longest time between discovery anchors. | absent: unlimited (with a moving surface: the shortest resolved wave's period / 40) |

With SBR or table meshes or a mesh scene, the platform's knots and the knots of every `sampled`
model the dwell evaluates must already cover the first dwell at `setup()`, since discovery or the
table's bin selection reads the poses when the pipeline is prepared.

### Mesh setup checks

| Check | Requirement |
| --- | --- |
| Build and mode | OptiX-enabled build for ray-traced meshes (table meshes need none) and a supported monostatic mode |
| Pose and resources | Cover the queried aperture times and allow enough device memory |

## Wakes

`Wakes` adds the wakes of moving vessels to the sea, so that the sea clutter (and a mesh scene
tracing the sea) sees them. It needs `SimulatorConfig::sea` and is allowed wherever the sea is
(pulse-Doppler and SAR, monostatic). Each vessel is one of the meshes (its hull), which carries the
vessel's motion and need not scatter. A vessel needs a build with OptiX; a wake without vessels
runs everywhere and gives the plain sea ([configuration limits](limitations.md#simulator),
[wake model](plugins/wake.md), [physics](../../explanation/simulation/physics/wake.md)).

```cpp
// A 60 x 10 x 8 m box hull on a 7 m/s track (motions[1]), not scattering: seen by its wake only.
sim::Mesh hull;
hull.mesh.procedural = sim::ProceduralMesh{.shape = sim::MeshShape::box,
                                           .size_x_m = 60.0, .size_y_m = 10.0, .size_z_m = 8.0};
hull.mesh.id = 1;
hull.kinematics = 1;
hull.scattering.method = sim::MeshMethod::none;
sim::WakeVessel vessel{.mesh = 0, .bubble_source_m = 4.5};
sim::Wakes wakes;
wakes.components.kelvin = false;     // the Kelvin grids take the most time and memory
wakes.max_age_s = 120.0;             // two minutes of wake history
wakes.vessels = {&vessel, 1};
config.meshes = {&hull, 1};
config.wakes = wakes;                // (example: vessel-wake)
```

### `WakeComponents`

The four parts of a wake, each on by default (all four are written when one is off):

| Field | Part |
|---|---|
| `kelvin` | The **Kelvin wake**: the V-shaped pattern of waves a moving hull makes (classically confined to a wedge of about 19.5° half-angle behind the ship). |
| `film` | The **surfactant film**: a thin layer of surface-active material that the ship's passage leaves on the water. It damps the short waves that Bragg scattering needs, so the wake looks **dark** in radar images. |
| `bubbles` | The bubbles of vessels that have `WakeVessel::bubble_source_m`. |
| `foam` | The white foam close behind the stern. |

### `WakeEvaluation`

`per_pulse` (default): the wake is evaluated at every sample time. `frozen`: computed once at a
reference epoch and moved rigidly with each vessel, which is cheaper.

### `KelvinRefinement`

Finer Kelvin source. Each optional field is 0 to 3 (absent: 0): `x` and `z` double the panel
counts along the hull's length and depth per level, `t` halves the history step per level.

### `WakeVessel`

One vessel. Every optional override takes the model's rule (from the hull's waterline length and
beam and its speed) when absent.

| Field | Meaning | Units | Default (the model's rule) | Range |
|---|---|---|---|---|
| `mesh` | The hull: an index into `SimulatorConfig::meshes`; each mesh at most once; its `MeshSource::id` distinct from every other vessel's. | index | 0 | required |
| `initial_width_m` | Initial width (Gaussian σ) of the dark (film) wake. | m | 1.156 × beam | > 0 |
| `diffusivity_m2_s` | How fast that width grows by diffusion. | m²/s | 0.0552 × speed × beam² / length | ≥ 0 |
| `entrainment_m_s` | Linear growth of the width with age. | m/s | 0 | ≥ 0 |
| `film_source_mol_m` | Film deposited per meter of track. | mol/m | half the calibrated deposit at the speed | ≥ 0 |
| `film_yield_mol_m2` | Film yielded by the rising bubbles; needs `bubble_source_m`. | mol/m² | none | ≥ 0 |
| `film_lifetime_s` | Film lifetime. | s | about 1671 | > 0 |
| `bubble_source_m` | Bubble content per meter of track. **Absent: the vessel emits no bubbles** (no default exists). | m | none | ≥ 0. Typical: 4.5 (example: vessel-wake) |
| `bubble_lifetime_s` | Bubble lifetime. | s | 150 | > 0 |
| `foam_coverage` | Foam coverage at the stern. | – | 1 | [0, 1] |
| `foam_width_m` | Foam width (Gaussian σ). | m | beam / 2.355 | > 0 |
| `foam_lifetime_s` | Foam lifetime. | s | min(2 × beam / (speed × ln 10), 10.4) | > 0 |
| `kelvin_amplitude_scale` | Scale on the Kelvin wave amplitude (1 is uncalibrated thin-ship theory). | – | 0.407 | > 0 |

### `Wakes`

| Field | Meaning | Units | Default | Range / typical |
|---|---|---|---|---|
| `components` | The [`WakeComponents`](#wakecomponents). | – | all on | |
| `max_age_s` | Cap on the wake's history. Absent: each component's measured horizon. With it, sampled tracks must cover that long before the dwell. | s | absent: no cap | > 0. Typical: 120 (example: vessel-wake) |
| `fade_threshold_db` | The Bragg contrast below which the film counts as faded (sets the film's history). | dB | absent: 0.2 | ≥ 0; 0 needs `max_age_s` or the film off |
| `evaluation` | The `WakeEvaluation`. | – | absent: `per_pulse` | |
| `frozen_epoch` | `frozen` only: the epoch the wake is frozen at. With the Kelvin waves on it must lie at most 0.5 s after the dwell's last window and at least the Kelvin history before its first, or the dwell is refused when the pipeline is prepared. | `Epoch` | absent: each dwell's run center | |
| `kelvin_k_max_rad_m` | Cap on the Kelvin waves' wavenumber band; lower is cheaper. | rad/m | absent: 2π | > 0 |
| `kelvin_history_s` | Kelvin history length. | s | absent: measured for the region | > 0 |
| `kelvin_refinement` | The [`KelvinRefinement`](#kelvinrefinement). | – | all 0 | |
| `vessels` | The [`WakeVessel`](#wakevessel)s. Empty: the plain sea. | – | empty | |

A rebuilt dwell's wake reaches the sea clutter's reads on either side of the dwell (with breaking
on, up to 1 s before and two sea knot steps after) when each vessel's motion model covers those
times. Its film, bubbles and foam equal one long collection's only for a vessel at constant
speed: each pipeline takes a vessel's film width, contents and fade age from its mean speed over
that pipeline's run, so a vessel that changes speed gets other film histories in a short dwell
than in a long collection. The equality is shown for the box at constant speed, with the
clutter's per-patch recursions (Bragg, modulation, speckle) off, since those restart at each
dwell. With the Kelvin waves on a rebuilt dwell still differs from one long collection, a known
limitation ([embedded Simulator limits](limitations.md#simulator)).

### Wake setup checks

| Check | Requirement |
| --- | --- |
| Inputs | Configure the sea, and use OptiX for vessel hulls |
| Vessel track | Cover the dwell and required wake history |

## Capacity

### `Capacity`

Sizes set at `setup()` for in-place pulse-count and code-length changes. Only `setup()` sets
them; a `timing.pulses` above `max_pulses` or a longer code raises them, as targets raise
`scene.max_targets`. They matter where the pipeline can run another dwell (pulse-Doppler, SAR's
time domain, land clutter); FMCW, SAR's frequency domain, terrain, the sea, wakes and meshes
other than scatterer tables rebuild every dwell anyway (FMCW and SAR's frequency domain reserve no chip table).

| Field | Meaning | Default | Range |
|---|---|---|---|
| `max_pulses` | The longest dwell, in pulses, applied in place. | 0: `timing.pulses` | `timing.pulses` to 2³¹−2 − `timing.history_pulses` (so that `pulses + history_pulses + 1` stays within 2³¹−1) |
| `max_chips` | The longest code, in chips, applied in place. | 0: the configured code's length (`phase_code`: the chips; `barker`, `polyphase`: `chip_count`; `barker13`: 13) | the configured code's length to what the family allows (`phase_code`, `polyphase`: 2³¹−1; `barker`, `barker13`: 13) |

A value outside its range is refused by `setup()` with `invalid_argument` at
`capacity.max_pulses` or `capacity.max_chips`. A family without chips (`lfm`, `gaussian`,
`rectangular`, `stepped_fm`, `ideal_fd`) and `Mode::fmcw` do not read `max_chips`: it is not
checked and is kept as 0.

```cpp
config.capacity.max_pulses = 512;   // dwells of up to 512 pulses in place
config.capacity.max_chips = 64;     // codes of up to 64 chips in place
```

**`max_pulses`.** Without history pulses or explicit pulse times, a later `timing.pulses` up to
`max_pulses` is applied in place. The prepared pipeline keeps the block shape the memory planner
chose for the pulse count it was built with (that count, up to 512, when the budget allows), and
runs another count as blocks of that shape, the last one shorter: a dwell longer than the
prepared one runs as more blocks than a pipeline built for it would use, which costs time, never
bytes (the blocks are byte-identical either way, `simulator.timing.large`). `max_pulses` reserves
no device memory in the pipeline: the stages' buffers stay sized for the prepared block. It sets
two things only:

- When a pulse count rebuilds: above it, once, with `max_pulses` raised to the larger of
  `timing.pulses` and twice the old value, at most 2³¹−2 − `timing.history_pulses` (reason
  "timing.pulses exceeded capacity.max_pulses").
- The size of the library-owned output buffer and of the pinned host copy (`channels ×
  max_pulses × samples × 8` bytes), so that a longer dwell within it allocates neither again.
  The buffers follow the `max_pulses` that `setup()` was given, not a value raised since: a
  dwell longer than `setup()`'s `max_pulses` gets buffers of its own size, allocated again for
  each dwell longer than any before it. The sizing is best-effort: when the device (or, for
  `host_output()`, pinned host memory) cannot hold `max_pulses` pulses, the buffer is sized for
  the dwell, and a longer dwell within the capacity allocates it again; only a dwell that does
  not fit by itself fails (`simulator.timing.reserve`). Caller storage is checked against each
  dwell's size.

With `advanced.pulses_per_block` set, every pipeline is built with blocks of at most the pulses
of the dwell it is built for, so a pipeline rebuilt for a short dwell, for any reason, runs later
longer dwells within the capacity as blocks of that short size: the bytes are the same, only the
time grows.

**`max_chips`.** The length of the longest code applied in place. When it is above the
configured code's length, the pipeline's waveform model is given `chip_capacity: max_chips`
([pulsed waveform](plugins/simulation.md#curfsimulationwaveformpulsed)), and its device table
holds `max_chips` chips and `max_chips` + 1 chip boundaries: 24 bytes per chip, allocated at
prepare from `advanced.device_memory_budget_bytes` and counted by the memory plan. A table the
budget cannot hold is refused by `setup()` (`work_limit`), with the Simulator kept as it was.

- A later code of up to `max_chips` chips (`phase_code` chips of another count, a `barker`
  `chip_count`, a `polyphase` `code` and `chip_count`) is applied in place and rewrites that
  table.
- A longer one rebuilds once with `max_chips` raised to the larger of its length and twice the
  old value, at most 2³¹−1 (reason "the code length exceeded capacity.max_chips"). When that
  rebuild is refused with `work_limit` at the new pipeline's prepare (where the memory plan
  counts the table), it is tried once more with `max_chips` at the code's own length, so the
  dwell runs if the raised table was what did not fit; a later, longer code rebuilds again. A
  refusal at any other step, or of a rebuild that reserves no chips beyond the code, is not
  retried. The prepare refusal does not say which allocation did not fit, so a refusal there
  for another reason (a channel count, say) pending together with a longer code is retried too
  and refused again.
- A Barker code never has more than 13 chips: with a Barker family `max_chips` is 13 at most,
  and a larger one (raised for a longer code of another family) is lowered to 13 by the update
  that switches to it.

The reservation changes no output: a dwell is the same, byte for byte, with any `max_chips`
(`simulator.waveform.codes`). Nothing is reserved on the host for it: the model's host tables
hold the code it runs.

## `SimulatorConfig`

Everything `setup()` needs, in one struct. The mode and the domain are fixed by `setup()`; a new
`setup()` is the only way to change them, the scene content or the motion models.

| Field | Meaning | Default | Required | Notes |
|---|---|---|---|---|
| `timing` | [`Timing`](#timing). | placeholders | yes | |
| `waveform` | [`Waveform`](#waveform). | no carrier | yes (`carrier_hz` and the family's fields) | |
| `antenna` | [`Antenna`](#antenna). | isotropic, gain 1, one channel | no | |
| `receiver` | [`Receiver`](#receiver). | empty: no noise | no | |
| `platforms` | The [`Platform`](#platform)s: empty, one `monostatic`, or a `transmitter` and a `receiver`. | empty: one monostatic platform, entity 1, at the origin | no | three or more: `not_supported` |
| `scene` | [`SceneOptions`](#sceneoptions). | capacities 0, seed 42 | no | |
| `advanced` | [`Advanced`](#advanced). | scenario defaults | no | |
| `epoch` | The start of the first dwell, GPS nanoseconds. It is also the motion reference S₀ unless the first dwell is started elsewhere with `execute(start)`. | GPS 0 | in practice yes (any value ≥ 0 works) | Typical: `Epoch{1400000000000000000}` (examples) |
| `mode` | [`Mode`](#mode). | `pulse_doppler` | no | |
| `domain` | [`SampleDomain`](#sampledomain). | `time` | no | `frequency` with `sar` only |
| `ramp` | [`Ramp`](#ramp). | placeholders | with `fmcw` | ignored otherwise |
| `clutter` | [`LandClutter`](#landclutter). | absent | no | pulse-Doppler and FMCW, monostatic |
| `motions` | The [`MotionModel`](#motionmodel)s; model i is `m<i>`. | empty | no | |
| `sar` | [`SarCollection`](#sarcollection). | | with `sar` + `frequency` | ignored otherwise |
| `terrain` | [`Terrain`](#terrain-1). | absent | no | SAR, monostatic |
| `sea` | [`Sea`](#sea-1). | absent | no | pulse-Doppler and SAR, monostatic; not with land clutter or terrain |
| `meshes` | The [`Mesh`](#mesh)es; mesh i is `m<i>`. | empty | no | every mode, monostatic; an OptiX build and no history pulses or ramps, except for scatterer-table meshes |
| `mesh_scene` | [`MeshScene`](#meshscene). | absent | with a `scene` mesh | |
| `wakes` | [`Wakes`](#wakes-1). | absent | no | needs `sea` |
| `targets` | The first dwell's point targets, a [`TargetUpdate`](#targetupdate). | absent: none | no | as `update_targets()`; with it `setup()` also runs the first dwell's coverage and geometry checks ([details](#the-first-dwells-targets-and-beam)) |
| `beam` | The first dwell's beams, `Beams` (`transmit`, `receive`: a [`Beam`](#beam) each). | neither side steered | no | as `update_beam(side, beam)`; replaced by a later `update_beam` |
| `capacity` | [`Capacity`](#capacity): the reserved pulse count and code length. | 0: the configured values | no | set by `setup()` only; raised by an update beyond it |

A minimal pulse-Doppler configuration (based on the closed-loop example):

```cpp
sim::SimulatorConfig config;
config.timing.prf_hz = 5000.0;
config.timing.pulses = 256;
config.timing.samples = 450;
config.timing.sample_rate_hz = 10.0e6;
config.timing.sample_delay_s = 5.0e-6;
config.waveform.carrier_hz = 9.5e9;
config.waveform.peak_power_w = 10.0e3;
config.waveform.family = sim::WaveformFamily::lfm;
config.waveform.duration_s = 1.0e-6;
config.waveform.bandwidth_hz = 10.0e6;
config.antenna.transmit = config.antenna.receive =
    {.type = sim::AntennaType::analytic, .family = sim::PatternFamily::gaussian,
     .az_beamwidth_rad = 10.0 * kDegree, .el_beamwidth_rad = 10.0 * kDegree, .power_gain = 400.0};
config.receiver.noise = sim::Noise{.mode = sim::NoiseMode::hardware, .noise_factor = 3.0};
config.scene.max_targets = 4;
config.scene.max_knots = 8;
config.epoch = curf::Epoch{1400000000000000000};
```

(The example itself uses a 13-chip phase code and a four-channel array.)

## The calls after setup

### The update calls

Each update is checked against its ranges and copied when you call it, and applied by the next
`execute()`. A refused update changes nothing pending. A later update of the same part replaces an
earlier one. Rules that relate two parts (a phase-error table against `pulses`, jitter against the
PRI, an FMCW ramp against the timing) are checked by `execute()`, which then refuses with the
update still pending; correct it with another update of that part. Every update is refused with
`invalid_argument` before `setup()`.

| Call | Argument | What it changes | Applied |
|---|---|---|---|
| `update_timing(const Timing&)` | a whole [`Timing`](#timing) | the pulse timing and sampling; `collection_id` is ignored after the first dwell | in place: without history pulses or explicit times, the PRF or PRI pattern, jitter, `sample_delay_s`, `pulses` within `capacity.max_pulses` and `transmission_ids`; rebuild: anything else |
| `update_waveform(const Waveform&)` | a whole [`Waveform`](#waveform) | the transmitter and pulse | in place: the carrier, peak power, transmit loss and any field of the same family (a code within `capacity.max_chips`); rebuild: another family, a stepped-FM `num_steps`, a longer code |
| `update_receiver(const Receiver&)` | a whole [`Receiver`](#receiver) | the receive chain | in place: the gain alone; rebuild: anything else |
| `update_antenna(const Antenna&)` | a whole [`Antenna`](#antenna) | the patterns, the receive array and `nominal_rx_jones` | rebuild ([changing the antennas](#changing-the-antennas)) |
| `update_beam(const Beam&)` | a [`Beam`](#beam) | both antenna sides' pointing | in place (no change for an isotropic side) |
| `update_beam(AntennaSide, const Beam&)` | a side and a beam | one side's pointing | in place (no change for an isotropic side) |
| `update_targets(const TargetUpdate&)` | a [`TargetUpdate`](#targetupdate) | every target | in place within the capacities for trajectory targets with an unchanged forward-scatter list; rebuild for any plain-target scene |
| `update_platform(const PlatformTrajectory&)` | a [`PlatformTrajectory`](#platformtrajectory) | the monostatic platform's knots (no knots: static at the origin); on a platform that moves by a motion model, replaces the model for good | in place when the platform already has knots and they fit `max_knots`; otherwise rebuild |
| `update_platform(std::int64_t entity_id, const PlatformTrajectory&)` | an entity ID and knots | that platform's knots: in the bistatic geometry the only form (the one-argument form is refused there) | as above, per platform |

To update one field, copy the part you configured, change the field and send the copy:

```cpp
sim::Timing timing = config.timing;
timing.prf_hz = 4000.0;
timing.pulses = 200;
simulator.update_timing(timing);           // (example: closed-loop)
```

The "Applied" column holds where the pipeline can run another dwell: pulse-Doppler (monostatic
and bistatic), SAR's time domain and land clutter, where a carrier, a range gate start or a
waveform change other than the power, the transmit loss and same-count chips rebuilds. FMCW,
SAR's frequency domain, terrain, the sea, wakes, seakeeping and meshes other than scatterer
tables rebuild every dwell after
the first whatever changes; the updates still work. Rules beyond the column (a pulse count with a
receiver phase error, a gain before an ADC scaled to the noise, a capacity exceeded) are in
[in place or rebuilt](embedded-dwells.md#in-place-or-rebuilt), and `last_dwell()` reports each
dwell's route and the reason for a rebuild. The first dwell after `setup()` runs the pipeline
`setup()` prepared when nothing is pending; with updates pending it is a restage of that
pipeline (in place) where the rules allow it. Give the first dwell's targets and beams in the
configuration all the same: with the contents that rebuild every dwell, an update before the
first dwell rebuilds it ([the first dwell's targets and beam](#the-first-dwells-targets-and-beam)).

### `next_dwell()` and `NextDwell`

`next_dwell(sim::NextDwell&)` reports the dwell the next `execute()` will run, with the pending
updates applied, and the interval its knots must cover. Call it after `update_timing` and before
building the knots. (`next_dwell(Epoch&, double&)` reports only the start and the duration.)

| Field | Meaning |
|---|---|
| `start` | Where `execute()` starts the dwell: `config.epoch` for the first, then where the last one ended. |
| `duration_s` | The dwell's length, rounded to the nanosecond; the next dwell starts this long after `start`. |
| `first_query_s` | The earliest instant (seconds after `start`) any trajectory is queried: 0 without history pulses and jitter; negative with them (FMCW: a negative `ramp.origin_s`). |
| `last_query_s` | The latest instant queried: the last pulse's transmit time plus the jitter bound, below `duration_s`. |

Knots at `start + first_query_s` and `start + last_query_s` (or wider) always cover the dwell.
Knot times must increase strictly, so when the two are equal (a single pulse without history or
jitter) give one knot, or widen the second.
In pulse-Doppler and SAR without history and jitter, knots at `start` and
`start + duration_s` suffice (the examples use `{next.first_query_s, next.duration_s}`).

### `execute()`

`execute()` runs the next dwell where the last one ended; `execute(curf::Epoch start)` runs
it at `start` instead, which may not come before the last dwell's end (`invalid_argument`,
`"start"`). Use `execute(start)` for a radar that revisits a sector at intervals (the examples
motion-models, meshes and ship-motion look every 1 to 4 s); motion models carry everything along
in the gap, but knots must cover the new start. A first dwell started anywhere but `config.epoch`
is a restage of the pipeline `setup()` built, or a rebuild with land clutter, motion models or
plain targets (whose clocks are pinned to the first dwell's start) and with the contents that
rebuild every dwell. `execute()` returns when the dwell's samples are written. A refused `execute()`
keeps the updates pending and the last dwell's output valid.

### `set_output_storage()` and `OutputStorage`

By default the dwell is written into GPU memory the library owns. `set_output_storage` makes the
following dwells go into your memory instead, for example straight into a buffer your processing
kernel reads.

| Field | Meaning | Default |
|---|---|---|
| `data` | Your buffer, 8-byte aligned; null returns to library-owned storage. | null |
| `bytes` | Its size. A dwell that does not fit is refused by `execute()` (`"storage"`). Size it for the largest dwell: channels × pulses × samples × 8. | 0 |
| `device` | What kind of memory it is, checked against the CUDA runtime: `Device::cuda` (device memory of logical device 0, `cudaMalloc`, or managed memory), `cuda_managed` (`cudaMallocManaged`), `host_pinned` (page-locked: `cudaMallocHost`, `cudaHostAlloc`, `cudaHostRegister`), or `host` (any host memory). | `Device::cuda` |

Your buffer must stay allocated as long as the Simulator may write to it: free it after the
Simulator is destroyed or after returning to library storage (the closed-loop example declares
its buffer before the Simulator so that it is freed after it). A successful `setup()` returns to
library-owned storage.

### What comes back

These are outputs; they are listed here so the inputs above can be read against them.

#### `DwellOutput`

From `device_output()` or `host_output()`:

| Field | Meaning |
|---|---|
| `data` | The first sample: complex float32 `[re, im]` pairs, row-major `[channels, pulses, samples]`, channel outermost. |
| `device` | Where the samples are. `host_output()` gives caller host or managed storage as it is, or a pinned copy made once per dwell; `device_output()` is refused when caller host storage holds the dwell. |
| `channels`, `pulses`, `samples` | The shape: receive-array rows (1 without an array), `timing.pulses` (FMCW: ramps), `timing.samples` (SAR frequency domain: frequency steps). |
| `bytes` | channels × pulses × samples × 8. |

The pointer stays valid until the next successful `execute()` or `setup()`, a failed `execute()`,
or destruction. Sample s of pulse p is taken `sample_delay_s + s / sample_rate_hz` after that
pulse's transmit time (FMCW: ramp start), in √W.

#### `SarDescription`

`collection(sim::SarDescription& d)` describes the last SAR dwell, from the rows synthesis used:

| Field | Meaning |
|---|---|
| `start` | The dwell's start, as `dwell_start()` |
| `pulses`, `samples` | The output's rows and samples per row |
| `sample_rate_hz`, `sample_delay_s` | Sample `s` of pulse `p` is received at `transmit_time_s[p] + sample_delay_s + s / sample_rate_hz` |
| `waveform` | The dwell's `sim::Waveform`, `carrier_hz` and `chips` included |
| `transmit_time_s` | `[pulses]`, s after `start`, as `pulse_times()` (staggering and jitter included) |
| `transmit_position_m` | `[pulses]`, the transmit phase center at the pulse's transmit time, scene frame, m |
| `receive_position_m` | `[pulses]`, the receive phase center at the receive window's reference time, which for this monostatic radar is the transmit time; equal to `transmit_position_m` |
| `domain` | The sample domain; the fields below are 0 in the time domain |
| `first_frequency_hz`, `frequency_step_hz` | Frequency domain: sample `k` is at the RF frequency `first_frequency_hz + k frequency_step_hz`, as the pipeline's signal blocks declare it |
| `scene_reference_m` | Frequency domain: the scene reference point the phase is referenced to |
| `delay_support_s` | Frequency domain: the delay support the dwell declared. With no targets it is `[0, 0]` unless terrain or sea clutter preserves the configured support. |

The rest of this section is the time domain's; the frequency domain's convention is in
[SAR in the frequency domain](#sar-in-the-frequency-domain).

The signal convention:

- Sample `s` of pulse `p` is taken `t = sample_delay_s + s / sample_rate_hz` after the pulse's
  transmit time. An echo from a scatterer at `x` has the two-way delay
  `tau = (|x - transmit_position_m[p]| + |x - receive_position_m[p]|) / c` and is the
  transmitted baseband pulse `u` at `t - tau`, times `exp(-i 2 pi carrier_hz tau)`: a negative
  propagation phase, with the positions held at the transmit instant for the whole pulse. The
  baseband pulse of each family is in [the waveform model](plugins/simulation.md); an LFM
  pulse is `exp(i 2 pi (0.5 (B / T) t^2 - 0.5 B t))` on `[0, T)`, with `B = bandwidth_hz` and
  `T = duration_s`.
- That envelope holds for `Synthesis::delay_sampling` `automatic` (the default) and
  `analytic_fractional`. With `integer_sample_hold` the envelope is
  `u((round(t fs) - floor(tau fs)) / fs)`, `fs = 1 / (1 / sample_rate_hz)`, rounding to
  nearest with ties to even, like an integer-sample delay line (a `stepped_fm` pulse received
  at its own `sample_rate_hz` takes its sample of index `round(t fs) - floor(tau fs)`); the
  carrier phase keeps the exact `tau`.
- With `Synthesis::motion = intra_pulse_velocity` the phase gains `exp(-i 2 pi f_D t)` with
  `f_D = carrier_hz / c * ((v - v_tx) . (x - transmit_position_m[p]) / |x - transmit_position_m[p]| +
  (v - v_rx) . (x - receive_position_m[p]) / |x - receive_position_m[p]|)`: the two-way range
  rate of the scatterer (velocity `v`) relative to the transmitter (velocity `v_tx`) and the
  receiver (velocity `v_rx`) at pulse `p`, with `tau` and the positions still those of the
  transmit instant. With `stop_and_hop` (the default) there
  is no such term. Motion compensation should therefore not remove it twice. The direct path
  (`Synthesis::direct_path`) gains the same factor, with `f_D` from the rate of change of the
  distance between the transmit and receive phase centers.
- The transmitter and the receiver share one phase reference, so no clock phase term applies.
- The samples are neither range compressed nor motion compensated. The receive chain is applied
  as configured, and the effects that change the samples' amplitude, phase or timing are not in
  the description: the gate and the blanks (zeroed samples), STC (a range-dependent
  attenuation), the phase error (a phase per pulse), the filter (its phase response, and its
  group delay unless `compensate_delay`), the gain, IQ imbalance, DC offset, the ADC
  (quantization) and the correction (a complex factor). The noise power is `noise_power()`.
- There is no scene reference point in the description: in the time domain it is the imager's
  choice.

The spans (and `waveform.chips`) stay valid on the terms of the output pointer: until the next
successful `execute()` or `setup()`, a failed `execute()` (a runtime failure, after which the
Simulator is broken), or destruction; a refused `execute()` or `setup()`, and
`set_output_storage()`, leave them valid. `collection()` is refused with `invalid_argument`
before `setup()` and before the first dwell (path empty) and in another mode (path `mode`),
checked in that order, so before the first dwell of a pulse-Doppler Simulator the path is
empty; it leaves `description` unchanged then. It follows the other const queries: it takes the object's
call reservation, so it returns `work_limit` while another call on the object is active.

#### `PulseInfo`

From `pulse_info()`, one per pulse or ramp: `transmission_id` (the key of the
pulse's random draws), `waveform_id` (1 for a triangle's down ramp, else 0) and
`transmit_antenna` (the TDM-MIMO antenna that sent the ramp, else 0).

#### The other queries

`dwell_start()`, `pulse_times()` (each pulse's transmit time after
`dwell_start()`, staggering and jitter included), `noise_power()` (the declared noise power per
output sample, W), `last_dwell()` (`sim::DwellReport`: the route the last dwell took,
`sim::DwellRoute::as_prepared`, `in_place` or `rebuilt`, and the reason when it rebuilt,
[in place or rebuilt](embedded-dwells.md#in-place-or-rebuilt)) and `last_error()`.

## Common mistakes

Drawn from the header, the reference and the examples:

- **Leaving the receiver empty.** The default `Receiver` adds no noise: every sample is the
  noise-free signal and `noise_power()` is 0. Add `receiver.noise`.
- **Leaving `peak_power_w` and `power_gain` at 1.** They default to 1 W and 0 dBi; the
  beamwidths do not set the gain.
- **A platform without knots sits at the origin.** No knots and no motion model means the
  platform stands at `[0, 0, 0]`, which in SAR's frequency domain is the default scene reference
  point (refused). Use two equal knots with zero velocity, or a `linear` motion model without
  velocity, for a platform at rest elsewhere.
- **One knot covers nothing.** Knots are never extrapolated, and one knot covers only its own
  instant: a dwell needs knots from `start + first_query_s` to `start + last_query_s`. Knots that
  covered dwell 0 do not cover dwell 1 unless they reach that far.
- **Building the knots before `update_timing`.** `next_dwell()` reports the interval with the
  pending updates applied; call it after changing the timing.
- **Giving the first dwell's targets or beam by update.** With FMCW, SAR's frequency domain,
  terrain, the sea, meshes or wakes, any update pending before the first `execute()`, or a start
  other than `config.epoch`, makes the first dwell a rebuild: that costs time (seconds with a sea
  or terrain), not correctness. Elsewhere it is a restage of the prepared pipeline, except a
  pending `timing.collection_id` and, with land clutter, motion models or plain targets, a start
  other than `config.epoch`. Put the first dwell's targets and beams in
  `SimulatorConfig::targets` and `SimulatorConfig::beam` instead, and update from the second
  dwell on.
- **Sizing `capacity`.** `capacity.max_chips` reserves device memory for the waveform's table
  (24 bytes per chip, in the device budget). `capacity.max_pulses` reserves none in the
  pipeline, but a pipeline prepared for a short dwell runs a longer one as more blocks of its
  prepared size, so set it up (`setup()`) with the dwell length that dominates.
- **Targets in the configuration with knots that do not cover the first dwell.** With
  `SimulatorConfig::targets` given, `setup()` runs the first dwell's coverage and geometry checks: target
  and platform knots must already cover it (`targets.times`, `platform.times`), and a target
  outside the frequency-domain delay support or on a phase center is refused by `setup()`.
- **Expecting `update_beam` to add to the configuration's beam.** A beam is absolute: it steers
  the configured mounting (`pattern_to_body`), and an update replaces the configuration's angles.
- **A plain target's position is at S₀, not at the current dwell.** `PlainTarget::position_m` is
  where the target was at the first dwell's start; it then moves at its velocity.
- **Sending a plain target every dwell and expecting it in place.** Any target update of a scene
  with a plain target rebuilds. Use plain targets on motion models when the motion has a closed
  form, so that nothing needs resending.
- **Terrain and sea need polarized antennas and C or X band.** Their returns are HH/VV; an
  isotropic or untilted analytic antenna is refused (`antenna`), and so is an S-band or 77 GHz
  carrier (`waveform.carrier_hz`).
- **Sizing the device budget.** Land clutter, meshes and large antenna tables usually need more
  than the 256 MiB default `advanced.device_memory_budget_bytes`; the examples use 2 GiB. Terrain,
  the sea, wakes and seakeeping use memory outside that budget, so a shared GPU can still run out.
- **Changing a file after `setup()`.** Mesh OBJ, materials and material-map files, an RAO file
  and a terrain layer directory (its `layers.json` and every file it lists) are read again for
  rebuilt dwells; `execute()` refuses one whose size, modification time or inode changed. To use
  changed files, call `setup()` again: it records them anew and starts a new dwell sequence.
- **Span lifetimes.** Spans and strings in the configuration and the updates are read only during
  the call; the Simulator copies them, so temporaries are fine as long as they live until the call
  returns. The outputs' pointers and spans (`DwellOutput::data`, the `SarDescription` spans) are
  valid only until the next successful `execute()` or `setup()`; caller output storage must outlive
  its use.
- **`direction_deg` of the sea is where the waves go, not where they come from**, and every
  azimuth is counterclockwise from +x, not a compass bearing.
- **Beams are in the platform's body frame.** On a platform heading north, a beam at azimuth 0
  looks north; subtract the heading to point at a scene direction.
- **Tilting an analytic beam in the bistatic geometry.** Any nonzero elevation (or a pitched or
  rolled mounting) makes an analytic pattern polarized, which the bistatic geometry refuses.
- **Expecting continuity across rebuilt dwells for every content.** The sea clutter's speckle
  and Bragg state restart at each dwell, a wake with the Kelvin waves on is not continuous
  across dwells, and SBR discovery runs per dwell; the waves, the motion models and the
  platform motion do continue.
- **Seakeeping cost.** The wave follower simulates a spin-up of max(5, 1.1/ζ_min) natural
  periods before every dwell (87 s of sea for the tug, 2 minutes for a 120 m ship with a roll period of 11 s); a lightly damped roll makes
  it longer. The `rao` method has no spin-up.
- **A `sampled` model or a platform trajectory under SBR, table meshes, terrain automatics or wakes.** These
  read poses when the pipeline is prepared, so the knots must already cover the first dwell at
  `setup()` (and, for wake vessels, the history before it).
- **Reusing one ID for forward-scatter targets.** Targets with `silhouette_area_m2` need distinct
  IDs; targets without one may share an ID, and then share their Swerling draws.
