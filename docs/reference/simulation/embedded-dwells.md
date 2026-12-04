<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Embedded dwell contracts

`curf::Simulator` (`<curf/simulator/simulator.hpp>`, target `cuRF::simulator`) runs
one radar dwell by dwell inside a C++ program, over point targets, [land clutter](simulator-config.md#land-clutter),
[terrain](simulator-config.md#terrain), [the sea](simulator-config.md#sea), [meshes](simulator-config.md#meshes), [vessel wakes](simulator-config.md#wakes) and
[ships riding the sea](simulator-config.md#motion-models): pulse-Doppler (monostatic or [bistatic](simulator-config.md#bistatic-setup-checks)), a SAR
collection in fast time or in stepped frequency, or FMCW (sawtooth or triangle ramps,
TDM-MIMO). `setup()` takes the whole radar as one typed struct of SI values; `update_*` calls change one part between dwells;
`execute()` runs one whole dwell and leaves its raw receive IQ in one buffer shaped
`[channels, pulses, samples]`. Targets and the radar platforms move on time-sampled
trajectories that the program supplies. No call reads or writes YAML, loads a plug-in file,
throws, or exposes a block, stream or lease.

[`examples/simulation/embedded`](../../../examples/simulation/embedded/README.md) holds complete
programs, each with its expected output: a [closed loop](../../../examples/simulation/embedded/closed-loop/README.md)
of eight dwells with moving targets, a moving platform, a code change, a beam change, a PRF
change and caller output storage, and one program per kind of scenario (SAR in both domains with
the collection description, FMCW TDM-MIMO, bistatic, land clutter, motion models and explicit
pulse times, terrain, sea clutter, meshes, a vessel wake, ships riding the sea), each checking its
own output against physics it computes by hand.

For a plain-language explanation of every struct and field (units, defaults, typical values, when each is needed, common mistakes), see the [configuration guide](simulator-config.md).

Contents: [what it is for](#what-it-is-for), [building and linking](#building-and-linking),
[the setup struct](#the-setup-struct) (with [the first dwell's targets and beam](simulator-config.md#the-first-dwells-targets-and-beam)),
[trajectories](#trajectories),
[motion models](#motion-models), [explicit pulse times](#explicit-pulse-times),
[the dwell cycle](#the-dwell-cycle), [in place or rebuilt](#in-place-or-rebuilt),
[dwell identity](#dwell-identity), [SAR](simulator-config.md#mode-and-domain), [FMCW](simulator-config.md#fmcw-ramps), [bistatic](simulator-config.md#bistatic-setup-checks),
[land clutter](simulator-config.md#land-clutter), [terrain](simulator-config.md#terrain), [sea](simulator-config.md#sea), [meshes](simulator-config.md#meshes),
[wakes](simulator-config.md#wakes), [ship motion](simulator-config.md#motion-models), [failures](#failures),
[threads and devices](#threads-and-devices),
[limits](#limits).

## What it is for

| | `curf::Simulator` | Pipeline from code ([tree layer](../../how-to/simulation/pipeline-from-code.md)) | Scenario YAML ([`curf-run`](cli.md)) |
|---|---|---|---|
| Input | Typed structs (`curf::sim`), SI doubles | A `ParamTree` pipeline document and run context | A scenario or pipeline file |
| Scope | Point targets in PD (monostatic or bistatic), SAR in fast time and in stepped frequency, and FMCW; land clutter in monostatic PD and FMCW, terrain in monostatic SAR, the sea in monostatic PD and SAR, meshes in every monostatic mode (ray-traced meshes need OptiX), vessel wakes over the sea, ship motion in monostatic PD and fast-time SAR | Any pipeline of registered stages and models | Every mode and scene |
| Output | Raw receive IQ of one dwell, one buffer | Every published port, block by block | Writer files |
| Between dwells | `update_*`; applied in place or by a rebuild, chosen by the library | `Session::rearm` for what a re-arm can change; anything else needs a new `Session` | One collection per run |
| Caller manages | Nothing below the dwell | Session, run context, streams, leases, block loop | Files |

Use the Simulator when a program owns the scene (it flies the targets and the platform) and
picks each dwell's radar parameters, and needs the raw IQ of each dwell back. Use the tree
layer for other pipelines (processing stages, plug-in models, writers, several receivers) or
to see per-block outputs. For SAR the Simulator returns the phase history and
a description of the collection, which the processing library can image ([SAR imaging](../../explanation/simulation/physics/sar-imaging.md)).

What it is not:

- **Raw IQ only.** The output is the receive signal after the receive chain. No pulse
  compression, Doppler processing, detection, imaging or file writing.
- **Point targets, land clutter, terrain, the sea, meshes, wakes and ship motion;
  pulse-Doppler, SAR or FMCW.** Land clutter in pulse-Doppler and FMCW
  ([land clutter](simulator-config.md#land-clutter)), terrain in SAR ([terrain](simulator-config.md#terrain)), the sea in
  pulse-Doppler and SAR ([sea](simulator-config.md#sea)), meshes in every mode
  ([meshes](simulator-config.md#meshes); ray-traced meshes need a build with OptiX, scatterer tables do not), vessel wakes over the sea ([wakes](simulator-config.md#wakes)), ships riding the sea in
  pulse-Doppler and fast-time SAR ([ship motion](simulator-config.md#motion-models));
  `WaveformFamily::fmcw` is refused with `not_supported` (FMCW is a mode, not a waveform
  family: [FMCW](simulator-config.md#fmcw-ramps)); the frequency domain is SAR's only
  ([SAR in the frequency domain](simulator-config.md#sar-in-the-frequency-domain); `SampleDomain::frequency` with
  another mode is refused with `invalid_argument`).
- **One monostatic platform, or a transmitter and one receiver.** Bistatic is pulse-Doppler
  only ([bistatic](simulator-config.md#bistatic-setup-checks)); three or more platforms (several receivers) are refused with
  `not_supported`.
- **Logical CUDA device 0 only** (`advanced.device_index` other than 0 is refused with
  `not_supported`).

How it works: each part is checked against the ranges of the model it configures, then the
typed values become a scenario-shaped tree that the scenario parser and builders read with
every default and derivation a scenario file gets ([scenario reference](scenario.md#scenario)).
The library then edits the result where a scenario cannot express it (the point scene's
[trajectory targets](plugins/simulation.md#curfsimulationscenepoints),
[sampled platforms](plugins/simulation.md#curfsimulationplatformsampled), the timeline's
staggered PRI, jitter, transmit loss and [transmission-ID offset](../../how-to/simulation/plugins/support-rearm.md#a-pipeline-configured-for-a-later-dwell),
a stepped-frequency SAR timeline's per-pulse SRP Doppler,
and the execution section; an FMCW dwell's identity is its scenario first window and a
stepped-frequency SAR dwell's its scenario transmission IDs, so they need no edit) and configures a `Session` from the tree
([pipeline from code](../../how-to/simulation/pipeline-from-code.md)) with the simulation types registered as
built-ins. Between dwells it applies changes with `Session::rearm` (for the first dwell after
`setup()`, `Session::restage`), new model parameters included
([collection and re-arm](../../how-to/simulation/plugins/support-rearm.md)), when it can and builds a new
pipeline when it cannot; the dwells are the same byte for byte either way.

## Building and linking

```cmake
find_package(cuRF REQUIRED COMPONENTS simulator)
target_link_libraries(my_program PRIVATE cuRF::simulator)
```

- **Target.** `cuRF::simulator` (`libcurf_simulator.so`). Its link interface is
  `cuRF::common` and `cuRF::config`, the libraries whose types the header uses (`Status`,
  `Epoch`, `Device`, `config::Error`). `cuRF::common` brings `CUDA::cudart`, `matx::matx` and
  `CCCL::CCCL`. The runtime, the scenario builders, the simulation models, the land clutter
  model (`cuRF::land_clutter_core`, always built), the terrain models (`cuRF::terrain_core`
  and `curf_terrain_mechanism`, always built), the sea models (`cuRF::ocean_surface_model`
  with the ocean-surface core, and `cuRF::sea_clutter_mechanism` with the sea-clutter
  physics, always built; the terrain and sea-clutter mechanisms bring the complex-scene mesh
  occlusion, the OptiX tracer in a build with the OptiX headers), the vessel wake model
  (`cuRF::wake_model`: the model, the Kelvin waves and the film, bubble and foam fields,
  always built), the complex-scene models
  (`cuRF::complex_scene_models`, always built; its solver core and tracer only with the
  OptiX headers) and (with `CURF_BUILD_RECEIVER_HW=ON`) the receiver hardware effects are
  linked privately, their symbols kept local; nothing is loaded from disk.
- **Needed libraries and size.** `libcurf_simulator.so` needs the SDK libraries
  `libcurf_simulation`, `_runtime`, `_radio`, `_contracts`, `_taper`, `_core` and `_config`
  (in its public link interface; the wake model validates its params with it), the CUDA
  runtime and cuFFT, besides the toolchain's C and C++ runtime libraries. The content linked in
  adds no other: the tracer links the CUDA driver library, but nothing in the Simulator's library
  calls the driver directly (it reaches OptiX through `dlopen`), so the linker records no
  `libcuda`.
- **Configure time.** `simulator` is a native component, so `find_package` runs the package's
  full dependency path ([build reference](../build-options.md#package-consumers)): the GCC 13,
  C++20, ABI and index-width toolchain checks, CUDA Toolkit 13, and the CCCL 3.3.4 and MatX 1.1.0
  package configurations found exactly, with the CCCL header probe. The dependency prefix must be
  on `CMAKE_PREFIX_PATH` next to the SDK prefix, although the program calls neither CCCL nor
  MatX: `cuRF::common`'s interface names their targets.
- **Run time.** `libcurf_simulator.so` and the SDK libraries it needs sit in
  `<install-prefix>/lib` and find each other through their `$ORIGIN` run path; a CMake build
  of the program records `<install-prefix>/lib` and the CUDA runtime's directory in its run
  path. The CUDA Toolkit libraries the SDK loads (cuFFT, cuRAND, cuBLAS, cuSOLVER, cuSPARSE)
  and spdlog, fmt, yaml-cpp and OpenSSL's crypto library must be found by the dynamic loader.
  No plug-in directory, run-context file or environment variable is read.
- **Header.** Includes `<curf/core/status.hpp>` and `<curf/simulator/config/schema.hpp>`
  only. Value types are in namespace `curf::sim`; the class is `curf::Simulator`.
- **Log lines.** Building a pipeline with a receive array prints
  `[curf] [info] array: <n> receive elements, ...` on stderr, and a failing dwell prints the
  pipeline's error there.

[`examples/simulation/embedded/CMakeLists.txt`](../../../examples/simulation/embedded/CMakeLists.txt)
is a complete project whose programs link `cuRF::simulator`. The pulse-Doppler example also links
`cuRF::core`. [Open the embedded examples](../../../examples/simulation/embedded/README.md) for runnable consumers.

## The setup struct

See the [configuration reference](simulator-config.md) for fields, defaults, and constraints.

## Trajectories

**Targets.** `update_targets(sim::TargetUpdate)` replaces every target. All targets share one
knot grid: `times.reference` (an `Epoch`) plus `times.times_s`, finite and strictly
increasing seconds within 2^35 s of the reference. Each `TargetTrajectory` has:

| Field | Unit | Range | Default |
|---|---|---|---|
| `id` | | ≥ 1; keys the target's RCS draws; may repeat (shared draws, one warning); distinct among targets with `silhouette_area_m2` | 0 (must be set) |
| `rcs_sqm` | m² | finite, ≥ 0 | 1 |
| `fluctuation` | | `swerling_0` to `swerling_4` | `swerling_0` |
| `coefficient` | | `[re, im]`, finite; multiplies the return | `[1, 0]` |
| `silhouette_area_m2` | m² | > 0; adds a forward-scatter lobe | absent |
| `position_m` | m | one scene-frame row per knot, finite | required |
| `velocity_m_s` | m/s | empty or one row per knot, finite | empty: derived |

An empty target list is a scene without point targets (noise, plus any land clutter, terrain,
sea or meshes the configuration has) and needs no knots. The forward-scatter model keys
its lobes by target ID, so two targets with `silhouette_area_m2` and one ID are refused
(`invalid_argument`, path `targets.targets[i].id` of the later one). Targets without a
silhouette area may share an ID on purpose: they then share their Swerling draws (several
scatterers of one body that fade together), and a forward-scatter lobe applies to every target
with its ID. The point scene logs one warning per pipeline naming the first repeat, at the
setup or rebuild that configures it or at the first in-place update that shares an ID, and no
more until a rebuild.

**Platform.** `update_platform(sim::PlatformTrajectory)` replaces the monostatic platform's
trajectory, and `update_platform(entity_id, trajectory)` the trajectory of the platform with
that entity ID (either [bistatic](simulator-config.md#bistatic-setup-checks) platform, or the monostatic one), each with its
own knot grid: `position_m` and optionally `velocity_m_s` and `attitude`
(body-to-scene `[w, x, y, z]` per knot, norm within 1e-3 of 1, scaled to unit norm; empty: the
identity). No knots make the platform static at the origin. The slerp angular velocity
between consecutive attitudes must be finite: a turn in a vanishing interval is refused
(`invalid_argument`, path `platform.attitude[k]`, k the later knot).

**Interpolation bound.** On every knot interval of h seconds, with P the largest
\|position component\| and V the largest \|velocity component\| of its two knots (velocities
given or derived), `update_targets` and `update_platform` require P, P / h, V and h V to be at
most DBL_MAX / 8, so the cubic Hermite cannot overflow (`invalid_argument`, path
`targets.targets[i].position_m[k]` or `platform.position_m[k]`, k the later knot). This is
the point scene's bound ([simulation](plugins/simulation.md#curfsimulationscenepoints));
the Simulator applies it to the platform's knots as well. It refuses only positions or
velocities above about 2.2e307 m or m/s, or knots so close that P / h exceeds that. The
[bounds](#trajectories) below are far tighter and are checked after it.

**Bounds on positions and velocities.** The point carriers hold a target's position (relative
to the block anchor, the scene origin here) and velocity in single precision. A component above
the largest single-precision value is flagged by the carrier kernel, but the carrier is still
written and the flag is read only by a later block (and a rebuild discards it), so such a value
would give a corrupted dwell that `execute()` reports as a success. The typed layer therefore
refuses, with `invalid_argument` at the field that sets it:

| Input | Bound | When | Path |
|---|---|---|---|
| A knot position (targets, platforms, sampled models) | every component at most half the largest single-precision value, 1.7014117331926443e38 m, so the difference of two positions stays representable | `update_targets`, `update_platform`, `setup()` | `targets.targets[i].position_m[k]`, `platform.position_m[k]`, `platforms[i].trajectory.position_m[k]`, `motions[i].trajectory.position_m[k]` |
| A knot velocity, given or derived | every component at most the speed of light, 299792458 m/s | the same | `...velocity_m_s[k]` (given) or `...position_m[k]` (derived) |
| A knot interval's mean velocity (position change over the interval) | every component at most the speed of light | the same | `...position_m[k]`, k the later knot |
| A plain target's `position_m` and `velocity_m_s` | the position bound and the speed of light per component | `update_targets` | `targets.plain[i].position_m`, `targets.plain[i].velocity_m_s` |
| A linear model's `position_m` and `velocity_m_s`, a track's `position_m` and `speed_m_s`, a serpentine's peak speed `speed_m_s` √(1 + (2π `lateral_amplitude_m` / `wavelength_m`)²) | the same | `setup()` | `motions[i].position_m`, `motions[i].velocity_m_s`, `motions[i].speed_m_s`, `motions[i].lateral_amplitude_m` |
| Every model the dwell uses: its position over the dwell; an oscillation's speed | position bound (norm); speed of light | `execute()` | `motions[i]` |
| A plain target over the dwell: without a body, each component of its position; on a body, the composed position and velocity bounds (norms, which bound every component); a bound that overflows to infinity is refused too | position bound; speed of light | `execute()` | `targets.plain[i]` |

The dwell-time bounds come from the models' parameters, not from samples: a linear model or a
track moves from its reference position by at most its speed times the elapsed time, which is
largest at one end of the dwell's queried interval, so the two ends suffice; a track's and an
oscillation's speed and angular rate do not grow with time, and an oscillation's terms can peak
anywhere within the dwell, so they are bounded by their amplitudes (a term a sin(ω t + φ)
moves by at most \|a\| at a rate of at most \|a\| ω; its angular rate is at most the sum of
the three Euler rates). An oscillation's speed bound is its base's speed plus the base's rate
times the sum of its translation amplitudes plus the sum of their rates; a body-borne target's
is the body's speed plus the body's rate times the target's distance from the body's origin plus
its own velocity. A sampled model's speed is that of its knots (their velocities and each
interval's mean velocity: the bound applies to the knots, not to the cubic Hermite between them,
which stays within 3.5 times it per component), and its position the knots' plus the longest
interval times 3.5 times that speed. The bounds are conservative: a configuration within the
speed of light whose bound exceeds it (an oscillation's composed bound, a far lever arm on a
fast-rotating body) is refused. With these bounds no accepted input reaches the carrier
kernel's single-precision limit. The
rule for a plain target is per component, as at `update_targets`: a target without a body moving
at (2.5e8, 2.5e8, 0) m/s runs, and one on a body whose composed bound overflows to infinity (a
far offset on a body turning at 1e300 rad/s) is refused.

**A leg of zero length.** The scatter stage flags a leg of zero length (a target on a transmit or
receive phase center) as a fault and still writes the carrier, so the dwell would be corrupted
without a report. When the platforms stand still (as for the land clutter pre-check) and a target
stands still (knots of one position and zero velocity, or a plain target without velocity or
body) exactly on a phase center (exact coincidence only: a target a nanometer away is
accepted), `execute()` refuses the dwell with `invalid_argument` at the
target (`targets.targets[i]`, `targets.plain[i]`), in pulse-Doppler, FMCW and the SAR time
domain; the frequency domain's host certification refuses it already. A moving target or
platform whose phase center meets it at a pulse is not foreseen.

**Interpolation.** As [`curf.simulation.platform.sampled`](plugins/simulation.md#curfsimulationplatformsampled)
does: a query exactly at a knot returns that knot's row; between knots the position is the
cubic Hermite of the two bracketing knots (positions and velocities) and the velocity its
analytic derivative; the attitude is the shortest-arc slerp with constant angular velocity on
each interval; nothing is extrapolated. Velocities left empty are the centered difference of
the neighboring positions, one-sided at the ends, zero with one knot. Query and knot times are
compared as exact instants (integer nanoseconds plus the double offset, without rounding).
Targets are interpolated on the device by the point scene's
[trajectory mode](plugins/simulation.md#curfsimulationscenepoints); the platform by the
sampled platform model. Frames and quaternions follow [conventions](conventions.md#coordinate-frames).

**Coverage.** Each set of knots must span every instant the dwell queries:

```text
first knot <= start + first_query_s     and     last knot >= start + last_query_s
```

`next_dwell(sim::NextDwell&)` reports `start`, `duration_s`, `first_query_s` and
`last_query_s` for the next `execute()`, with the pending updates applied (call it after
`update_timing`). `first_query_s` is the first nominal transmit time minus
`timing.jitter_bound_s`: 0 without history pulses, −(`history_pulses` + 1) PRIs with them.
`last_query_s` is the last pulse's nominal transmit time plus the jitter bound, below
`duration_s` (equal to `first_query_s` for a single pulse; knot times must increase
strictly, so give one knot then). Without history pulses and jitter, knots at `start` and `start + duration_s`
suffice. FMCW queries the ramp starts and the dwell's start ([FMCW](simulator-config.md#fmcw-ramps)). One interval
covers every trajectory (the targets, and the monostatic platform or both bistatic
platforms), so for some it is wider than what the pipeline queries: a bistatic receiver is
queried at the windows' reference times (the pulses' transmit times, not the history fills'),
and in FMCW the platforms are queried at the ramp starts only, the dwell's start being the
targets' snapshot. Knots may span many dwells; they need no update until the motion changes.
The same bounds hold for any `execute(start)`. Knots that do not cover the dwell are refused by
`execute()` with `invalid_argument` at `targets.times`, `platform.times` or (bistatic)
`platforms[i].trajectory.times`, with nothing changed.

**Capacities.** `scene.max_targets` target slots and `scene.max_knots` knots per trajectory
(shared by the targets' grid and every platform) are reserved when the pipeline is built:
a host and a device table of `max_targets × max_knots × 48` bytes for the targets. An update
within them is applied in place unless something else rebuilds the pipeline
([in place or rebuilt](#in-place-or-rebuilt)). A larger one rebuilds the pipeline with that
capacity raised to the larger of the need and twice the old value; capacities never shrink
until the next `setup()`. Size them for the largest update the program will make.

## Motion models

`SimulatorConfig::motions` holds the scenario's built-in motion models, its `kinematics`
section, as typed values (`sim::MotionModel`). Model i is the scenario's `kinematics.m<i>`,
the pipeline's model `kinematics_m<i>`, and its entity ID is the scenario's: the largest
platform entity ID (1 with no platform given) plus 1 + i. The models are set by `setup()` only.
Knots stay the way a program moves things itself; a motion model is the alternative for motion
the scenario describes in closed form.

| `kind` | Fields it reads | Model | Extrapolates |
|---|---|---|---|
| `linear` | `position_m`, `velocity_m_s` (finite), `attitude` (norm within 1e-3 of 1) | [`curf.simulation.platform.linear`](plugins/simulation.md#curfsimulationplatformlinear) | yes |
| `track` | `track` (`stationary`, `constant_velocity`, `constant_turn_rate`, `serpentine`), `position_m`, `heading_rad`; `speed_m_s` (≥ 0; serpentine > 0); `turn_rate_rad_s`; serpentine `lateral_amplitude_m`, `wavelength_m` (> 0), `phase_rad` | [`curf.simulation.platform.track`](plugins/simulation.md#curfsimulationplatformtrack) | yes |
| `oscillation` | `base` (required: another model, no cycle), `surge`, `sway`, `heave` (m), `roll`, `pitch`, `yaw` (rad): 0 to 64 `Sinusoid` terms each (`amplitude`, `period_s` > 0, `phase_rad`) | [`curf.simulation.platform.oscillation`](plugins/simulation.md#curfsimulationplatformoscillation) over its base | as its base |
| `sampled` | `trajectory` (at least one knot, the platform trajectory's rules) | [`curf.simulation.platform.sampled`](plugins/simulation.md#curfsimulationplatformsampled) | no: its knots must cover every dwell that evaluates it (`motions[i].trajectory.times`) |
| `seakeeping` | `base` (required: another model, no cycle), `seakeeping` (the hull, the method, an RAO file, the step); needs `SimulatorConfig::sea` | [`curf.simulation.platform.seakeeping`](plugins/simulation.md#curfsimulationplatformseakeeping) over its base | as its base; see [ship motion](simulator-config.md#motion-models) |

Every kind but `sampled` and `seakeeping` reads `reference`, the epoch of its time zero (a
seakeeping model refuses one); absent, it is the
[motion reference](#the-motion-reference-across-dwells), the start of the first dwell after
`setup()`. Each value is refused with `invalid_argument` at its field (`motions[i].speed_m_s`,
`motions[i].roll[k].period_s`, `motions[i].base`, ...), with the models' ranges.
`MotionModel::base` is a `std::optional<std::size_t>`: an oscillation or a seakeeping model
without one is refused at `motions[i].base`, and so is a base set on a linear, track or sampled
model, as the scenario writes `base` for those two kinds only.

**Platforms.** `Platform::motion` moves a platform by a linear, track, oscillation or seakeeping
model instead of knots (a seakeeping platform model is also the ship's body: one model, see
[ship motion](simulator-config.md#motion-models)). A linear model is written as the scenario's own platform keys
(`position_m`, `velocity_m_s`, `attitude`), so its pipeline is the scenario's; a track or an
oscillation as the platform's `kinematics`
([scenario reference](scenario.md#platform-and-platforms)), whose platform model
is that model with the platform's entity ID. Either platform of a bistatic pair may use one. A
`sampled` model is refused as a platform's motion (the platform's knots are its
`trajectory`), and so are an index out of range and a motion together with knots
(`invalid_argument`, `platforms[i].motion`).

**Targets.** `TargetUpdate::plain` gives the scenario's plain targets: `id`, the scattering
fields of a trajectory target, `position_m` and `velocity_m_s` (finite), and `body`, an index
into `motions` (absent: the scene frame). At time t a plain target is at x = `position_m` +
`velocity_m_s` (t − S₀), S₀ the motion reference; on a body with pose (p, R, ω) at p + R x,
moving with v + ω × (R x) + R `velocity_m_s`. A body index out of range is refused at
`targets.plain[i].body`; forward-scatter IDs must be distinct over both lists.

**The two scene forms.** The point scene is built in one of two forms, from the targets of the
dwell:

| Targets | Form | What the pipeline holds |
|---|---|---|
| no plain target (every target on knots, or none) | trajectory | the trajectory form as before: every target on the shared knot grid, interpolated on the device; no body is bound to the scene, and the motion models no platform uses are left out |
| at least one plain target | plain | the scenario's own scene: each trajectory target first, on a sampled body `k<j>` of its own (its knots, the target at the body's origin, knot capacity `scene.max_knots`), then the plain targets; every motion model is a body bound to the scene |

So a scene of plain targets is the expansion of the scenario with the same `kinematics`
section, and a mixed scene that of the scenario with the trajectory targets on sampled bodies
listed after the models. The plain form
evaluates every body on the host for every queried time of a block; the trajectory form
avoids that cost, which is why it stays the form for knots. A knot target gives the same samples in
both forms: one knot target alone (trajectory form) equals, byte for byte, the same target on
its sampled body beside a plain target of zero RCS.

**What rebuilds.** Every target update of a plain scene rebuilds the pipeline (replacing plain
targets in place would drop their bodies), and so does one that switches the form ("the target
update has or replaces plain targets"). A pipeline with motion models re-arms otherwise: every
model supports a next collection. An `update_platform` on a platform that moves by a model
replaces the model with the knots given and rebuilds ("a platform's motion model was replaced by
its trajectory"); with no knots the platform becomes static at the origin. The model cannot be
restored without `setup()`; later knot updates of that platform are in place.

**Finite poses and bounds.** Before each dwell `execute()` evaluates every model the dwell uses
(all of them in the plain form; a platform's model and its base chain in the trajectory form)
at the dwell's first and last queried instants on the host, with the models' own laws, and every
plain target's position, and refuses a pose that is not finite (`invalid_argument`,
`motions[i]` or `targets.plain[i]`): at run time it would fail the dwell and leave the
Simulator broken. It also checks the [bounds](#trajectories) over the
dwell. A model that extrapolates has no knots to cover; a `sampled` model's knots
are covered like a platform's (`motions[i].trajectory.times`).

### The motion reference across dwells

A re-armed pipeline keeps every motion clock where it was set when the pipeline was built. The
Simulator builds the first dwell's pipeline with every motion reference at S₀, the start of
the first dwell after `setup()` (`config.epoch`, or the start given to the first
`execute(start)`): a linear platform's `reference_epoch_gps_ns`, each model's without a
`reference` of its own, and the plain scene's anchor `epoch_gps_ns`. A pipeline built for a
later dwell (every FMCW dwell after the first, every pulse-Doppler rebuild) writes the same
references, so the motion continues instead of restarting at the dwell's epoch, and the dwell
is the same on either route. Dwell k equals, byte for byte, the scenario configured for it
(its epoch, collection ID and transmission-ID offset or first window) with those references at
S₀. Land clutter's internal-motion clock is pinned the same way
([land clutter](simulator-config.md#land-clutter)). A restage moves the collection, not these
clocks, so with land clutter, motion models or plain targets a first dwell started by
`execute(start)` elsewhere than `config.epoch` is a rebuild ("the first dwell starts away from
setup()'s epoch with motion clocks pinned there"); without them it is a restage of the pipeline
`setup()` built ([in place or rebuilt](#in-place-or-rebuilt)).

## Explicit pulse times

`timing.pulse_times_s` gives each pulse's transmit time, seconds after the dwell's start (the
timeline's explicit `pulse_times_s`, which no scenario key sets). The Simulator writes the
timeline without its generated `timing` block, with the times and the transmission IDs as a
list (1 to `pulses`, or `timing.transmission_ids`). The typed rules are stricter than the
timeline's, so that dwells never overlap and the times repeat every dwell: one time per pulse
(`timing.pulses`), finite, the first at or after 0, strictly increasing
(`timing.pulse_times_s[k]`); `prf_hz` 0 (`timing.prf_hz`) and no `pri_pattern_s`
(`timing.pri_pattern_s`), all `invalid_argument`; history pulses and jitter are `not_supported`
(`timing.history_pulses`, `timing.jitter_bound_s`); and `Mode::fmcw` (the dechirped timeline
takes none) is `not_supported` (`timing.pulse_times_s`). In the frequency domain the times must
be uniform (below), since a pulse there has no receive window to end a non-uniform dwell
(`not_supported`, `timing.pulse_times_s`). SAR in the time domain and the bistatic geometry take
explicit times as pulse-Doppler does.

**Duration.** A dwell lasts as the timeline's explicit times end: last + (t₁ − t₀) when every
interval is within 64 ulp of the first (two or more pulses), otherwise last + `sample_delay_s`
+ `samples` × (1 / `sample_rate_hz`). That end, rounded to the nanosecond, must come after the
last pulse (`invalid_argument`, `timing.pulse_times_s`). `next_dwell()` reports it, with
`first_query_s` 0 (the point scene's snapshot at the dwell's start) and `last_query_s` the last
pulse.

**Dwells.** Every dwell repeats the same offsets from its own start, and its identity advances
as for any pulse-Doppler dwell (O_{k+1} = O_k + max(T)); such a pipeline re-arms. Any timing
change with explicit times, before or after it, rebuilds ("the timing changed with explicit pulse
times"; [in place or rebuilt](#in-place-or-rebuilt)). `examples/simulation/scenarios/pulse-doppler/point-target/config/pd.yaml`
and `pd-array.yaml` list explicit times; the Simulator with the same times equals them byte for
byte, and equals `pd-scenario.yaml` (generated) given its generated times explicitly.

## The dwell cycle

```cpp
curf::Simulator simulator;
config.targets = first_targets;           // optional: the first dwell's targets and beams
simulator.setup(config);                  // checks, copies, prepares the first dwell's pipeline
for (int dwell = 0;; ++dwell) {
  sim::NextDwell next;
  simulator.next_dwell(next);             // start and the interval to cover
  if (dwell > 0) {
    simulator.update_targets(targets);    // knots over [start + first_query_s, start + last_query_s]
    simulator.update_platform(platform);
  }
  simulator.execute();                    // the whole dwell; returns when its IQ is written
  sim::DwellOutput iq;
  simulator.device_output(iq);            // or host_output(iq)
}
```

**Updates.** `update_timing`, `update_waveform`, `update_receiver`, `update_antenna`,
`update_beam` (both forms), `update_targets` and `update_platform` (both forms) check their
part's ranges and copy it now, and apply it at the next `execute()`. A refusal leaves the
pending state unchanged. A later update of the same part replaces an earlier one. Rules between
parts are checked by `execute()`, which then refuses with the offending update still pending
(correct it with another update of that part): `invalid_argument` for a phase-error table
without one phase per pulse, jitter not below half of every PRI and, with a sea,
`pulses_per_block` above `pulses`; `not_supported` for a staggered PRI or jitter with history
pulses ([timing](simulator-config.md#timing)); and the rules between the antennas and the
other parts ([changing the antennas](simulator-config.md#changing-the-antennas)).
`update_timing` does not change the collection counter. Before `setup()` every update returns
`invalid_argument`.

**Beam.** Each antenna side has its own `sim::Beam{azimuth_rad, elevation_rad}`, in the body
frame of the platform that carries that antenna. `update_beam(beam)` gives both sides the same
angles (replacing a pending update of either side); `update_beam(sim::AntennaSide::transmit,
beam)` or `update_beam(sim::AntennaSide::receive, beam)` steers one side and keeps the other,
in every geometry (paths `beam.transmit.azimuth_rad` and so on; a side that is no enumerator:
`invalid_argument` at `side`). Each steered `pattern_to_body` is R_z(azimuth) R_y(−elevation)
times the configured one, so with the identity mounting the boresight is (cos el cos az, cos el
sin az, sin el). Each update rotates the configured pattern, not the last steered one (nor the
configuration's `beam`, which it replaces). Isotropic patterns ignore it. No scan loss or beam broadening is modeled. A steer that pitches
or rolls an analytic pattern makes it polarized; the [bistatic](simulator-config.md#bistatic-setup-checks) geometry refuses
that. A new beam is applied in place: each side's antenna model replaces its mounting, the
transmit beam the transmit antenna's only and the receive beam the receive antenna's
([in place or rebuilt](#in-place-or-rebuilt)). An `update_antenna()` keeps the last beam given,
also one given while both patterns were isotropic, and steers the new patterns with it.

**Execute.** `execute()` starts the dwell where the last one ended (`config.epoch` for the
first), rounded to the nanosecond as the timeline rounds it; `execute(start)` starts it at
`start`, which may not precede the last dwell's end ("start", `invalid_argument`). It applies
the pending updates, in place or by a rebuild, runs every block, gathers each block's IQ into
the dwell buffer and returns when all of it is written.

**Output.** `sim::DwellOutput`:

| Field | Meaning |
|---|---|
| `data` | First sample: complex float32 `[re, im]` pairs, row-major `[channels, pulses, samples]`, channel outermost |
| `device` | Where the samples are (`Device::cuda`, `cuda_managed`, `host_pinned`, `host`) |
| `channels`, `pulses`, `samples` | Shape: receive-array rows of the dwell's antenna (1 without an array), `timing.pulses` (FMCW: the ramps), `timing.samples`; each follows the updates applied to that dwell |
| `bytes` | `channels × pulses × samples × 8` |

The sample type is always complex float32, also after an ADC. Pulse `p` of channel `c` is the
receive window of the dwell's `p`-th pulse; sample `s` is at `sample_delay_s + s /
sample_rate_hz` after that pulse's transmit time (FMCW: that ramp's start). The pointer stays
valid until the next successful `execute()` or `setup()`, a failed `execute()` (a runtime
failure, which leaves the Simulator broken: the dwell buffer may have been replaced and the
per-pulse vectors refilled before it failed), or destruction; a refused `execute()` or
`setup()`, and `set_output_storage()`, leave it valid.

| Call | Returns |
|---|---|
| `device_output(out)` | The dwell in device memory (library-owned, or caller device or managed storage). `invalid_argument` before the first dwell or when caller host storage holds it. |
| `host_output(out)` | The dwell in host memory: caller host or managed storage as it is, otherwise a pinned copy the library makes once per dwell on the first call. A failed pinned allocation returns `out_of_memory` and changes nothing else. |
| `set_output_storage({data, bytes, device})` | Write the next dwells into caller storage, 8-byte aligned: `Device::cuda` (device memory of logical device 0, or managed), `cuda_managed`, `host_pinned` (page-locked) or `host` (any host memory); the kind is checked against the CUDA runtime's view of the pointer. A null `data` returns to library-owned device storage. Storage too small for a dwell is refused by that `execute()` ("storage"). |
| `dwell_start(start)` | The last dwell's start. |
| `pulse_times(times_s, count)` | Each pulse's transmit time, s after `dwell_start()`, staggering and jitter included (FMCW: each ramp's start); a span shorter than `count` is refused. |
| `pulse_info(info, count)` | Each pulse's transmit row as the schedule wrote it: `transmission_id` (the key of its draws), `waveform_id` (1 for a triangle's down ramp, else 0) and `transmit_antenna` (the TDM-MIMO antenna, else 0); on the terms of `pulse_times()` (path `info` for a short span). |
| `ddm_description(out)` | FMCW DDM only: the last coded dwell’s authored codes and transmit and receive phase centers. The returned spans borrow the configuration until a successful `setup()` or `execute()`. |
| `noise_power(power_w)` | The noise power per complex sample of the output as the receive chain declares it (W): k T F B for hardware noise, times the square of later gains; 0 without noise. |
| `collection(description)` | SAR only: the last dwell's timing, sampling, waveform and per-pulse transmit times and phase centers, for image formation ([collection fields](simulator-config.md#sardescription)); `invalid_argument` at `mode` in another mode once a dwell has run (before the first dwell the path is empty, in every mode). |
| `next_dwell(start, duration_s)`, `next_dwell(next)` | The next dwell, with the pending updates applied ([coverage](#trajectories)). |
| `last_dwell(report)` | How the last dwell applied its changes: `sim::DwellReport` with `route` (`sim::DwellRoute::as_prepared`, `in_place` or `rebuilt`) and, when rebuilt, `reason`, a static string ([in place or rebuilt](#in-place-or-rebuilt)). A refused `execute()` leaves it; a successful `setup()` clears it. |
| `last_error()` | Path and message of the last refusal or failure ([failures](#failures)). |

The accessors of the last dwell return `invalid_argument` before the first dwell. A
successful `setup()` discards the pending updates and the last dwell, restarts the dwell
counter and the IDs, and returns to library-owned storage.

## In place or rebuilt

`execute()` applies the pending changes to the prepared pipeline in place when the pipeline can
take them all, and otherwise builds and prepares a new pipeline for the dwell. In place means one
`Session::rearm`, or, for the first dwell after `setup()`, one `Session::restage` of the dwell the
pipeline was built for, which keeps its collection ID and transmission IDs
([restaging the configured dwell](../../how-to/simulation/plugins/support-rearm.md#restaging-the-configured-dwell)).
New model parameters (the timeline's, the waveform's, the antennas' mountings and the receiver
gain) go in as the whole parameters a rebuild would configure for the dwell
([replaceable parameters](../../how-to/simulation/plugins/support-rearm.md#replaceable-parameters)).
A rebuilt pipeline whose scene is in the trajectory form and that can restage is built without
its targets and takes them as arrays after prepare, with one `Session::restage` of its dwell;
only the forward-scatter targets' IDs and silhouette areas go into its configuration. The dwells
are the same, byte for byte, either way.

The in-place rules below hold where the pipeline can run another dwell: pulse-Doppler
(monostatic and [bistatic](simulator-config.md#bistatic-setup-checks)), SAR in the time domain
and [land clutter](simulator-config.md#land-clutter) (with the land clutter rows below). In SAR
`collection()` describes each dwell with the values it ran, in place or rebuilt. FMCW, SAR in
the frequency domain, terrain, the sea, wakes and meshes other than scatterer tables rebuild
every dwell (see "A pipeline
that cannot be re-armed" below the tables).

A part updated to values equal (bit for bit) to the current ones counts as unchanged, with one
exception: a target update is always applied (in place, or with the rebuild), even with values
equal to the current ones. Only the fields the pipeline reads are compared, so a change to one it
does not read is no change:

| Field | Not read when |
|---|---|
| A `waveform` field other than `carrier_hz`, `peak_power_w`, `tx_loss` and `family` | the selected `family` does not name it ([waveform](simulator-config.md#waveform)) |
| `waveform.sequence_index` | the `polyphase` code is not `zadoff_chu` |
| `receiver.noise.temperature_k`, `noise_factor`, `bandwidth_hz` | `noise.mode` is not `hardware` |
| `receiver.noise.rms_sqrt_w` | `noise.mode` is not `rms` |
| `receiver.phase_error.quadratic_rad`, `cubic_rad` | `phase_error.mode` is `table` |
| `receiver.phase_error.phase_rad`, `source_id` | `phase_error.mode` is `polynomial` |
| `timing.jitter_seed` | `timing.jitter_bound_s` is 0 |
| A side's beam | that side's pattern is `isotropic` |
| An `antenna.transmit` or `antenna.receive` field other than `type` and `power_gain` | the pattern's `type` does not name it, nor its `family` and `polarization.kind` ([antenna pattern](simulator-config.md#antennapattern)): for example a beamwidth of a `sinc` pattern, `polarization` of an `analytic` one, `table` of any type but `table` |

The update calls keep the fields the selected family, mode or pattern type does not read at
their defaults, and store a -0.0 beam angle or `timing.jitter_bound_s` as 0.0, which steers and
times the same. A table's grid is compared by `update_antenna()` itself, bit for bit, against the
applied one and the pending one ([changing the antennas](simulator-config.md#changing-the-antennas)).
Every other field is compared, including a filter's `ripple_db` outside `chebyshev1` (the filter
refuses it there).

| Pending change | Applied |
|---|---|
| The first dwell after `setup()`, nothing pending, at `config.epoch` | as prepared: the pipeline `setup()` built runs it, with the configuration's targets and beams ([targets and beam](simulator-config.md#the-first-dwells-targets-and-beam)) |
| The first dwell after `setup()` with updates pending that the rows below apply in place (the first targets, platform knots, a carrier, peak power or transmit loss, a waveform change within the family, a beam, a gain, the timing changes below, values equal to the current ones), or `execute(start)` at a start other than `config.epoch` | in place: a restage of the pipeline `setup()` built, with collection `timing.collection_id` and offset 0 |
| The first dwell after `setup()` with a `timing.collection_id` other than `setup()`'s pending (alone or with other updates) | rebuild: a restage keeps the collection ID the pipeline was built with |
| The first dwell after `setup()` at a start other than `config.epoch`, with land clutter, motion models or plain targets | rebuild: their clocks are pinned to the first dwell's start when the pipeline is built ([the motion reference](#the-motion-reference-across-dwells)), and a restage moves the collection, not those clocks |
| Later dwells: none; a new start (`execute()` or `execute(start)`) | in place |
| Trajectory targets and knots within `max_targets` and `max_knots`, including to and from zero targets | in place |
| Targets whose forward-scatter list (IDs with `silhouette_area_m2`, and the areas, in order) changed | rebuild |
| Any target update of a scene with a plain target, or one that adds or removes the last plain target | rebuild ([the two scene forms](#motion-models)) |
| Platform knots within `max_knots`, when the pipeline's platform already has knots, with or without velocities and attitudes; bistatic: the transmitter's, the receiver's or both (two motion entries in one re-arm), each under that condition | in place |
| A platform (any of them) that gains or loses its trajectory | rebuild |
| A platform that moves by a [motion model](#motion-models) given knots, or none | rebuild (the model is replaced) |
| `phase_code` chips of the same count, every other waveform field equal | in place: the chips are replaced as chips (`DwellChips`), which builds no parameters |
| `carrier_hz`, `peak_power_w` and `tx_loss`, alone or together, and with any in-place waveform change below | in place: the timeline takes the new values, and its transmit rows and the description every stage takes at the dwell's start carry them |
| Any other field the family reads (`lfm` `duration_s`, `bandwidth_hz`; `gaussian` `sigma_s`, `support_sigma`; `rectangular` `duration_s`, `support_origin_s`; the codes' `chip_duration_s`, `support_origin_s`, `chips`, `chip_count`, `code`, `sequence_index` and `maximum_setup_bytes`; `stepped_fm` fields other than `num_steps`), and a code of another length up to `capacity.max_chips`, alone or together, with any other in-place change | in place: the waveform model takes its whole parameters, as a rebuild would configure them for the dwell; it rewrites its device tables at the dwell's start, and the synthesize stage takes the new pulse (support, energy, law) there |
| Another `family` | rebuild |
| A `stepped_fm` `num_steps` | rebuild: the step table is sized for the configured count |
| A code longer than `capacity.max_chips` | rebuild, with the capacity raised (to the code's own length when the device budget cannot hold the raised table; [capacity](simulator-config.md#capacity)) |
| `collection_id` alone, after the first dwell | ignored: in place, and the collection counter continues ([dwell identity](#dwell-identity)) |
| Without history pulses or explicit pulse times: `prf_hz` or `pri_pattern_s` (fixed and staggered either way), `jitter_bound_s` and `jitter_seed`, `sample_delay_s`, and `pulses` up to `capacity.max_pulses` with or without `transmission_ids` (a list as long as the pulses), alone or together, and with any other in-place change | in place: the timeline takes its whole parameters, as a rebuild would configure them for the dwell, and lays the dwell out with them (each pulse time, jitter draw and transmission ID as a pipeline built for the dwell has them); another pulse count runs as the prepared pipeline's blocks of that count ([capacity](simulator-config.md#capacity)) |
| `samples` or `sample_rate_hz` | rebuild |
| `history_pulses` (added, removed or changed); any timing change while `history_pulses` is above 0; `first_window` | rebuild |
| Any timing change with explicit pulse times (`pulse_times_s`) before or after it | rebuild |
| `pulses` above `capacity.max_pulses` | rebuild, with the capacity raised |
| `pulses` or `transmission_ids` with a receiver phase error | rebuild: the effect's table follows the configured IDs, one phase per pulse (a PRF, PRI pattern, jitter or range gate change with a phase error stays in place) |
| The receiver gain alone (present before and after) | in place: the gain effect replaces its coefficient and the receive chain is described again, so `noise_power` follows; before an ADC whose step follows the noise (`noise_lsb`, `headroom_db` or neither) the re-arm is refused and the dwell rebuilds |
| Any other receiver change, including the gain together with another receiver field, a gain added or removed, and a phase error's parameters | rebuild |
| Any antenna change (`update_antenna`): a pattern's type, family, shape, gain, mounting or polarization, a table's settings or grid, the receive array (rows added, removed or moved, the transmit offset) or `nominal_rx_jones` (given, changed or removed) | rebuild: the patterns are the antenna models' parameters, the channel count sizes the pipeline's buffers and work limits, and the receive reference is checked when the pipeline is composed; the dwell's output has the new channel count |
| A beam of a side whose pattern is not isotropic | in place: that side's antenna model replaces its mounting (in the bistatic geometry the transmit beam the transmitter's antenna, the receive beam the receiver's); with `direct_path` a beam that tilts a pattern is refused in place, and the rebuilt pipeline refuses it |
| A change only to fields the pipeline does not read (table above), or to the beam of an isotropic side | as no change |
| With land clutter: `carrier_hz`; `sample_delay_s`; any waveform change but `peak_power_w`, `tx_loss` and `phase_code` chips of the same count | rebuild: the clutter's patch lattice and tables follow the carrier, the range gate and the pulse's support and bandwidth |
| Targets or knots beyond a capacity | rebuild, with the capacity raised |
| Anything, in a pipeline that cannot run another dwell (FMCW, SAR in the frequency domain, terrain, the sea, wakes, meshes other than scatterer tables) | rebuild, every dwell after the first, and the first when anything is pending or it starts elsewhere than `config.epoch` |
| No prepared pipeline (a refusal at prepare, or of the targets loaded after it, released it) | rebuild |
| An in-place change whose re-arm or restage is refused before anything is applied (`invalid_argument`, `not_supported` or `work_limit` from the Session's check phase) | rebuild, silently and once per `execute()`; a refusal of the rebuilt pipeline is returned |

`last_dwell(report)` tells which route the last dwell took (`sim::DwellRoute::as_prepared`,
`in_place` or `rebuilt`) and, when it rebuilt, why. Calling it is optional and changes nothing.
The reason is one of these static strings, empty unless the dwell was rebuilt:

| Reason | When |
|---|---|
| `no prepared pipeline (a refusal released it)` | A refusal at prepare, or of the targets loaded after it, released the pipeline |
| `a dechirped timeline cannot restart for a next collection` | `Mode::fmcw` |
| `a stepped-FD timeline cannot restart for a next collection` | `Mode::sar` with `SampleDomain::frequency` |
| `the terrain models cannot restart for a next collection` | `SimulatorConfig::terrain` |
| `the ocean surface and sea clutter cannot restart for a next collection` | `SimulatorConfig::sea` (ship motion needs it) |
| `the complex-scene models of a mesh other than a scatterer table cannot restart for a next collection` | `SimulatorConfig::meshes` with a mesh of another method than `MeshMethod::table`, or `SimulatorConfig::mesh_scene` |
| `the vessel wakes cannot restart for a next collection` | `SimulatorConfig::wakes` |
| `timing.collection_id changed before the first dwell` | The first dwell after `setup()` with another `timing.collection_id` |
| `the first dwell starts away from setup()'s epoch with motion clocks pinned there` | The first dwell after `setup()` at a start other than `config.epoch`, with land clutter, motion models, plain targets or meshes |
| `the samples or sample rate changed` | `timing.samples` or `timing.sample_rate_hz` changed |
| `timing.history_pulses changed` | `timing.history_pulses` changed |
| `the timing changed with history pulses` | Another timing field (other than `collection_id`) changed while `history_pulses` is above 0 |
| `timing.first_window changed` | `timing.first_window` changed |
| `the timing changed with explicit pulse times` | A timing field (other than `collection_id`) changed with `pulse_times_s` given before or after |
| `timing.pulses exceeded capacity.max_pulses` | `timing.pulses` above `capacity.max_pulses` |
| `the pulse count or transmission IDs changed with a receiver phase error` | `timing.pulses` or `timing.transmission_ids` changed with a receiver phase error |
| `timing.sample_delay_s changed with land clutter` | `timing.sample_delay_s` changed with land clutter |
| `the receiver changed` | A receiver field other than the gain changed (a phase error's parameters among them), or the gain was added or removed |
| `the antenna patterns changed` | A field the pipeline reads of `antenna.transmit` or `antenna.receive` changed (a table's grid among them) |
| `the receive array changed` | `antenna.array` was added or removed, or its rows or transmit offsets changed |
| `antenna.nominal_rx_jones changed` | `antenna.nominal_rx_jones` was given, changed or removed |
| `a scene capacity was raised` | Targets or knots beyond `max_targets` or `max_knots` |
| `waveform.family changed` | Another waveform `family` |
| `waveform.num_steps changed` | Another `stepped_fm` `num_steps` |
| `the code length exceeded capacity.max_chips` | A code longer than `capacity.max_chips` |
| `waveform.carrier_hz changed with land clutter` | `waveform.carrier_hz` changed with land clutter |
| `the waveform changed with land clutter` | Any waveform field but the peak power, the transmit loss and `phase_code` chips of the same count changed with land clutter |
| `a platform's motion model was replaced by its trajectory` | `update_platform` on a platform that moves by a motion model |
| `the target update has or replaces plain targets` | A target update of a scene with a plain target, or one that switches between that scene and one of trajectory targets only |
| `the platform gained or lost its trajectory` | The monostatic platform's knots went from none to some, or back |
| `the transmitter platform gained or lost its trajectory` | The same for the bistatic transmitter |
| `the receiver platform gained or lost its trajectory` | The same for the bistatic receiver |
| `the forward-scatter targets changed` | The forward-scatter list differs |
| `out of memory comparing the forward-scatter targets` | The forward-scatter lists could not be formed |
| `the pipeline refused the in-place update` | The Session's re-arm or restage check refused the update: for example a new gain before an ADC whose step follows the noise, or a beam that tilts a pattern with `direct_path` |

The rows are checked in this order, and the first that applies gives the reason: the pipeline,
the contents that cannot restart, the first dwell, the timing, the receiver, the antenna
(patterns, then array, then receive reference), the scene capacities, the waveform (family,
`num_steps`, `max_chips`, then the land clutter rows), the motion models, the plain targets, the
platforms, the forward-scatter targets, and last a refused in-place update. The tables follow
the code in `src/simulator/embedded/src/simulator.cpp` (`classify` and `apply`).
`simulator.dwell.equivalence` checks the route of each dwell of a scripted sequence and that
every dwell equals the same dwell rebuilt; `simulator.dwell.paths` checks the `collection_id`,
platform, chips-with-carrier (in place) and refused re-arm rows against references;
`simulator.dwell.transmit` the carrier, peak power and transmit loss row;
`simulator.dwell.first_updates` the first-dwell rows, the `simulator.waveform.*` tests the
waveform rows and their reasons, the `simulator.antenna.*` tests the antenna row and its three
reasons, `simulator.dwell.rebuilt_targets` rebuilt dwells that take their targets as arrays,
`simulator.dwell.routes` `last_dwell()` and the reasons it can reach,
`simulator.dwell.unread` the fields the pipeline does not read, `simulator.mapping.steering`
and `simulator.mapping.gain` the beam and gain rows, the `simulator.timing.*` tests the timing
rows and their reasons, and `simulator.dwell.route_bistatic`, `route_sar` and `route_clutter` the
in-place rows in the bistatic geometry, SAR's time domain and land clutter, and the land clutter
reasons ([validation](../../validation/simulation.md#simulator)).

**A pipeline that cannot be re-armed.** A re-arm needs every model and stage of the pipeline
to support a next collection, and the timeline to restart. FMCW (a dechirped timeline), SAR in
the frequency domain (a stepped-frequency timeline), terrain, the sea (and so ship motion, which
needs it), wakes and meshes other than scatterer tables cannot. With them the Simulator builds a pipeline for every dwell
after the first, configured for that dwell's identity ([dwell identity](#dwell-identity)), and
for the first dwell too when anything is pending or `execute(start)` starts it elsewhere than
`config.epoch`; `last_dwell()` gives the content's reason (table above). It decides this from
the configuration before the dwell, never by trying a re-arm and falling back; the dwells are
the same as on the in-place route, byte for byte. A receiver phase error does not keep a pipeline
from re-arming (below).

**Phase error.** A receiver phase error works on every dwell, in place or rebuilt: its
polynomial or table runs over that dwell's pulses in order, so a table gives pulse `p` the
phase `phase_rad[p]` on every dwell. A rebuilt pipeline configures the effect for the dwell's
transmission IDs T_k + O_k ([dwell identity](#dwell-identity)); a re-arm moves the effect's IDs
by the same amount as the timeline's, so the in-place dwell is the same, byte for byte
(`simulator.dwell.phase_error`, `simulator.dwell.phase_changes`). A change of the phase
error's parameters rebuilds ("the receiver changed"), and so does a new pulse count or new
transmission IDs while the chain has one.

**Measured cost.** These figures were measured on the branch that introduced the in-place
parameter changes (pulse-Doppler only), before that work was moved
onto the cuRF tree with its other modes; they have not been measured again since. Measured on
one NVIDIA H100 NVL with a Release build, by a program built against the installed SDK that
links the simulator library alone, one process per target count: 512 pulses of 1024 samples (a
102.4 ms dwell at 5 kHz), one channel, a 13-chip phase code, isotropic antennas, thermal noise
and a receiver gain, `max_targets` 1000, `max_knots` 16, targets with 16 knots (with
velocities). Each value is the median of `execute()` alone over 20 dwells. "No change" sends
nothing before the dwell; "new knots" sends new target knots before every dwell; each "alone"
column changes one value before every dwell, alternating between a changed and the configured
value, with knots that cover the whole run sent once before (receiver gain 2 and 1; carrier 9.6
and 9.5 GHz; peak power 2 and 1 kW; PRF 4 and 5 kHz; range gate start 11 and 10 µs; chip
duration 0.11 and 0.1 µs); "pulse count" alternates 448 and 512 pulses with new knots (so it
averages a shorter dwell in); "rebuilt" alternates the transmit antenna's gain 999 and 1000
(`update_antenna`, which always rebuilds) with new knots.

| Targets | No change | New knots | Gain alone | Carrier alone | Power alone | PRF alone | Range gate alone | Chip duration alone | Pulse count + knots | Rebuilt + knots |
|---|---|---|---|---|---|---|---|---|---|---|
| 10 | 0.68 ms | 0.71 ms | 0.76 ms | 0.79 ms | 0.77 ms | 0.78 ms | 1.21 ms | 0.86 ms | 1.03 ms | 3.4 ms |
| 100 | 1.63 ms | 1.51 ms | 1.76 ms | 1.58 ms | 1.58 ms | 1.57 ms | 1.57 ms | 1.55 ms | 1.56 ms | 5.1 ms |
| 1000 | 9.0 ms | 9.3 ms | 9.1 ms | 9.3 ms | 9.1 ms | 9.1 ms | 9.7 ms | 9.6 ms | 8.9 ms | 11.9 ms |

So a change applied in place cost at most about 0.7 ms over an unchanged dwell at these sizes.
In that run a rebuild cost about 3 ms (2.6 to 3.6 ms) over the same dwell in place with new
knots at any target count (the targets go to the rebuilt pipeline as arrays). That is the
lower end. Nearly all of a rebuild is releasing the old pipeline and preparing the new one
(device memory, streams and worker threads), and both vary with the load on the machine:
three later runs of the same program, with other users' jobs on the machine (load average
about 20) and another process holding memory on the same GPU, gave rebuilt medians of 5.8,
11.7 and 15.7 ms at 100 targets and 17.3, 26.8 and 27.0 ms at 1000, with minimums of 4.2 and
11.9 ms and single rebuilds of 70 to 290 ms. The dwells in place were steady in the same
runs: 1.5 to 1.7 ms at 100 targets and 9.3 to 10.1 ms at 1000. In the same runs
`update_antenna()` with `update_targets()` took 0.006, 0.03 and 0.25 ms (the targets' copy),
`setup()` took 350 to 400 ms when it was the process's first CUDA work (CUDA context creation
included) and 1.8 to 5.2 ms for a later Simulator in the same process, and `host_output()` of
the 4 MiB dwell took 0.08 ms.

The profile program of the test build (`tests/simulator/profile.cpp`, the same radar and target
counts, 20 dwells after three warm-ups, medians; built, not registered as a test) put the cost
of an antenna update next to it in the same measurement: with analytic Gaussian patterns, a dwell
after an `update_antenna()` that changes the beamwidths took 3.1, 4.5 and 31.8 ms at 10, 100 and
1000 targets, against 0.71, 2.19 and 10.3 ms with nothing pending; with a four-element array and
a new transmit offset, 4.9, 8.0 and 65.6 ms against 2.2, 5.2 and 34.7 ms; with two 1024 by 1024
tables replaced by tables of other values, 14.1, 16.9 and 40.1 ms against 0.72, 1.52 and 9.9 ms
(about 3.7 ms of it loading the two grids into the new antenna models), plus 5.9 ms for the
`update_antenna()` call that checks and copies the two grids. The rebuilt rows at 1000 targets
spread widely in that run (a forced rebuild there: median 26.5 ms, 16.0 to 153 ms). The
[closed-loop example](../../../examples/simulation/embedded/closed-loop/README.md#expected-output)
prints its own times for its four-channel, 256-pulse dwells with two targets.

## Dwell identity

The Simulator keeps a running transmission-ID offset O and collection counter C. The first
dwell after `setup()` has O₀ = 0 and C₀ = `timing.collection_id` (of `setup()`, or of an
`update_timing()` made before the first dwell). Dwell k runs with collection ID C_k and
transmission IDs T_k + O_k, where T_k are its base IDs (`timing.transmission_ids`, or 1 to
`pulses`) followed, with history pulses, by the fill IDs max + 1 to max + `history_pulses` + 1.
Then O_{k+1} = O_k + max(T_k), fills included, and C_{k+1} = C_k + 1.

- **No repeated draws.** Neither counter decreases, also when the timing changes, so no
  transmission ID repeats within one `setup()`. Receiver noise is drawn per transmission ID,
  channel and sample, Swerling 1 and 3 per collection ID, Swerling 2 and 4 per transmission ID
  ([random numbers](conventions.md#random-numbers-seeds-and-run-identity)), and jitter per
  transmission ID, so no draw repeats across the dwells of one `setup()`. Land clutter is the
  exception: its draws are keyed by region seed, region index and lattice cell, and repeat in
  every dwell by design, the same ground ([land clutter](simulator-config.md#land-clutter)).
- **Equal to a fresh pipeline.** Dwell k equals, byte for byte, a pipeline configured fresh with
  its epoch, collection ID C_k, base IDs T_k and `transmission_id_offset` O_k, and every
  motion reference at the first dwell's start ([the motion reference](#the-motion-reference-across-dwells))
  ([a pipeline configured for a later dwell](../../how-to/simulation/plugins/support-rearm.md#a-pipeline-configured-for-a-later-dwell)),
  whether the dwell ran in place or rebuilt; with unchanged timing, a pipeline re-armed k
  times gives the same IDs. A timing applied in place (another pulse count or other IDs among
  it) moves the timeline's IDs by the running sum of max(T) as well
  ([replaceable parameters](../../how-to/simulation/plugins/support-rearm.md#replaceable-parameters)). FMCW carries the
  offset in its first window ([FMCW](simulator-config.md#fmcw-ramps)) and SAR in the frequency domain in its scenario
  transmission IDs T_k + O_k ([SAR in the frequency domain](simulator-config.md#sar-in-the-frequency-domain)).
- **Reproducible.** The same `setup()` configuration and the same sequence of updates and starts
  give the same bytes, in any process and in several Simulators at once. A new `setup()`
  restarts O and C, so it repeats the earlier draws; a different `advanced.rng` gives an
  independent realization.

## Failures

Every call returns a `curf::Status`; its `message` is always static text.

- **Refusal.** An invalid value, knots that do not cover the dwell, an unsupported request, a
  configuration or a budget the pipeline refuses: the call returns `invalid_argument`,
  `not_supported` or `work_limit`. The typed checks refuse with those codes only. Whether a
  failure of the pipeline is a refusal depends on the stage that reports it (table below); the
  thread's CUDA error state is never consulted. A refusal changes no configuration, pending
  update, dwell counter, ID bookkeeping or output: the pending updates stay pending and the
  last dwell's outputs stay valid. The one thing a refusal can change is the prepared
  pipeline. A `setup()` refused by a check before the pipeline is built, and a rebuilt
  pipeline refused at its build or configuration, keep it. A refusal at the new pipeline's
  prepare (budgets or the memory plan it does not fit), in `setup()` or in a rebuild by
  `execute()`, or of the targets it takes after prepare, has already released it: the object stays usable with its previous
  configuration, and the next `execute()` builds the pipeline again (one rebuild) with the
  same results. While the refused updates stay pending, each `execute()` is refused the same
  way.
- **Runtime failure.** A device fault, out of memory, an I/O or internal error or a failed
  dwell, once the call has begun to change the Simulator, leaves it broken: no part of the
  failed dwell is exposed, no copy of it writes into the output storage after `execute()`
  returns, and every later call except `setup()`, moving and destruction returns the same
  status and detail. A successful `setup()` recovers it; a refused one leaves it broken. This
  covers every pipeline failure the table below does not count as a refusal, applying updates
  in place, allocating the library's dwell buffer, running the dwell, copying it to the host,
  and an allocation failure outside the input checks (for example while `execute()` copies the
  pending configuration).
- **Runtime failure before anything changes.** These return their runtime code and leave the
  object as it was, usable, because nothing was changed yet: logical device 0 cannot be made
  current (any call that touches CUDA); the consumer stream cannot be created (`setup()`); the
  pinned host copy cannot be allocated (`host_output()`, `out_of_memory`;
  [output](#the-dwell-cycle)); and an allocation failure (`out_of_memory`) or an unexpected
  error (`internal`) inside the input checks: checking and copying a part (`setup()` and the
  `update_*` calls), the rules between parts (`setup()`, `execute()`), forming the dwell
  timing (`setup()`, `execute()`, `next_dwell()`) and the knot coverage check (`execute()`).

Which pipeline failures are refusals, by the stage that reports them (in `setup()` and in a
rebuild by `execute()`):

| Stage | A refusal when | Otherwise |
|---|---|---|
| Building the pipeline from the typed values (scenario rules) | the code is `invalid_argument` | runtime failure, broken |
| `Session::configure` of the pipeline | its failure origin is `configuration` or `factory` and the code is `invalid_argument`, `not_supported` or `work_limit` | runtime failure, broken |
| `RunContextOwner::from_params` (the run context) | never | runtime failure, broken |
| Prepare (consumer stream, `Session::prepare`, output endpoints) | the code is `invalid_argument`, `not_supported` or `work_limit` | runtime failure, broken |
| Loading the targets into the prepared pipeline (`Session::restage`) | the code is `invalid_argument`, `not_supported` or `work_limit`; as a refusal at prepare, the new pipeline is released ("the pipeline refused the targets") | runtime failure, broken |
| `Session::rearm` or `Session::restage` of an in-place update (`execute()`) | the code is `invalid_argument`, `not_supported` or `work_limit`; the dwell then falls back to one rebuild | runtime failure, broken |

- **A CUDA error the caller left pending.** `setup()` and `execute()` first clear a non-sticky
  CUDA error pending in the calling thread (`cudaGetLastError`): the pipeline's kernel-launch
  checks read that state and would report the caller's error as their own failure. A sticky
  error (a device fault) stays, and the pipeline reports it. The other calls do not clear a
  pending error, and leave it as they find it while their own CUDA calls succeed. A failing
  CUDA call records its own error as the thread's last error, replacing any pending one: when
  one of their own CUDA calls fails, `set_output_storage()` and `host_output()` clear that
  error again only if none was pending when they began (so a pending error of the caller is
  then replaced by theirs), and the other failures leave it pending.

| Code | Typical causes |
|---|---|
| `invalid_argument` | A value out of range, including the [bounds on positions and velocities](#trajectories); `SampleDomain::frequency` with `Mode::pulse_doppler` or `Mode::fmcw`; a sample rate or delay, a hardware noise bandwidth, a delay sampling or intra-pulse motion in the frequency domain, and a frequency-domain geometry the pipeline would not certify (a pulse on the scene reference point, a target outside the delay support); platform roles other than none, one monostatic, or a transmitter and a receiver, and a repeated entity ID; an unknown entity ID or the one-argument `update_platform` with two platforms; a rule between parts, among them a receive array or history pulses with `Mode::sar`, the FMCW ramp schedule and transmit sequence, and the direct path with a receive element on a transmit antenna; knots that do not cover the dwell or exceed the interpolation bound; forward-scatter targets sharing an ID; a non-finite attitude slerp rate; overlapping `execute(start)`; caller storage too small, misaligned or of another kind; a call before `setup()`; an accessor before the first dwell; `collection()` outside `Mode::sar` |
| `not_supported` | In the frequency domain a staggered PRI, jitter, non-uniform explicit times, the `gaussian` pulse, the receive effects other than noise, phase error, gain and correction, and a track or oscillation platform; `ideal_fd` outside it; several transmit antennas outside `Mode::fmcw`, in `Mode::fmcw` a staggered PRI, jitter or STC, three or more platforms, in the bistatic geometry a mode other than pulse-Doppler, a polarized, table or tilted antenna and STC ([bistatic](simulator-config.md#bistatic-setup-checks)), the `fmcw` waveform family, `device_index` other than 0, a staggered PRI or jitter with history pulses, STC, filter or ADC in a build without the receiver hardware effects |
| `work_limit` | The dwell's IDs, collection ID or byte size overflow; budgets the memory plan does not fit; an overlapping call on the same object |
| `out_of_memory`, `cuda_error`, `internal`, `io_error`, other codes | Runtime failures |

`last_error()` (`config::Error`, `path` and `message`) holds the detail of the last refusal
or failure of a call that ran, and is empty after a success:

| `path` | When |
|---|---|
| A typed field: `timing.prf_hz`, `targets.targets[2].position_m[0]`, `targets.targets[1].id`, `platform.attitude[1]`, `receiver.phase_error.phase_rad`, `sar.scene_reference_m`, `motions[1]` | Range checks, the update calls' trajectory rules and rules between parts |
| `timing.collection_id` (at `setup()`), `timing.transmission_ids` (at `execute()`; `timing.first_window` in FMCW), `timing` | The dwell's collection or transmission IDs overflow; `timing` for a dwell timing that cannot be formed (its IDs or length out of range) |
| `start`, `storage`, `storage.bytes`, `storage.data`, `storage.device`, `targets.times`, `platform.times`, `platforms[i].trajectory.times`, `times_s`, `info`, `entity_id`, `platform`, `side` | An overlapping start or a dwell that leaves the `Epoch` range, unsuitable caller storage, knots that do not cover the dwell, a `pulse_times()` or `pulse_info()` span that is too short, an unknown entity ID, the one-argument `update_platform` with two platforms, an antenna side that is no enumerator |
| A pipeline path starting with `$.`, such as `$.models.waveform.params.chips` or `$.execution` | A refusal by the pipeline that the typed checks do not foresee, including budgets |
| A typed part and the scenario key below it (`timing.pulses`, `waveform.duration`), or `scenario $...` | A scenario rule that refuses a key |
| empty | Refusals without a field (before `setup()`, no dwell yet) and runtime failures, except as below |
| The path the pipeline reported, often a `$.` pipeline path | A runtime failure at the pipeline's configure or prepare, or of its run context, that breaks the Simulator: the detail is kept as the pipeline wrote it |

For a runtime failure the message is the pipeline's status text (for example "executor
invalid argument"), or the Simulator's own text when the pipeline gave none; the pipeline's
own error is logged on stderr. A broken Simulator returns that same path and message from
every later call.

### Plausibility warnings at setup

`setup()` runs the scenario's [plausibility checks](scenario.md#plausibility-checks)
on the pipeline it builds, and only there: `execute()`, its rebuilds and the update calls never
run them, so they cost nothing per dwell. Each check logs at most one warning, named by the
typed field, and `setup()` still succeeds:

| Check | Example warning |
|---|---|
| carrier below 1 MHz | `waveform.carrier_hz: 10 Hz is below 1 MHz (a wavelength of 3e+07 m); ...` |
| receive window past the next pulse, with no history pulses | `timing.samples: the receive window runs to 2218.46 m (timing.sample_delay_s to sample_delay_s + samples / sample_rate_hz), past the next pulse at 1 / timing.prf_hz = 1e-06 s (the unambiguous range, 149.896 m); ... gate the window to the PRI with receiver.gate_s: [0, 1e-06] (such targets then vanish) or set timing.history_pulses with a window within the PRI (they then fold)` |
| a plain target's echo outside the receive window | `targets.plain[0]: its echo at the first pulse, from 5000 m, falls outside the receive window, 299.792 to 2218.46 m (...)` |
| a plain target beyond the unambiguous range, with no history pulses | `targets.plain[i]: at the first pulse it is at ... m, beyond the unambiguous range ...` |
| FMCW beat above `timing.sample_rate_hz` / 2 | `targets.plain[i]: at ... m its dechirped beat, \|ramp.slope_hz_per_s\| x delay = ... Hz, ...` |
| SAR platform that does not move | `platforms[0].trajectory: the SAR platform does not move, ...` |

With staggered or explicit pulse times the window is checked against the shortest interval
(`the shortest interval of timing.pri_pattern_s`, or `timing.pulse_times_s`), and the warnings
do not suggest history pulses, which those timings, and jitter, refuse.

A plain target on a transmit or receive phase center for the whole collection is refused with
`invalid_argument` at `targets.plain[i]` (`the target is at the radar for the whole
collection ...`): one moving with its platform (the same position and velocity, the platform on
a linear motion model) or riding the platform's own motion model at its origin. The typed checks
already refuse a target and a platform that both stand still (`the target stands still on a
transmit or receive phase center ...`).

What `setup()` cannot judge it leaves alone: trajectory targets (their knots), platforms on knots,
a platform on a linear motion model whose reference is not the first dwell's start, targets and
platforms on other motion models, and the targets an `update_targets()` brings. Positions are
taken at the first and last pulse of the first dwell, from the platform origins.

## Threads and devices

- **One caller at a time per object.** A call that overlaps another call on the same
  Simulator returns `work_limit` ("another Simulator call is active") and changes nothing,
  `last_error()` included. Several Simulators may run concurrently in one process. Underneath,
  the executor runs blocks on its own threads and streams.
- **Moves.** The Simulator is movable, not copyable. A moved-to Simulator takes the
  moved-from one's state, a broken state included, and continues where it was; the moved-from
  one behaves as newly constructed (or, when allocating its new empty state fails, refuses
  every call with `out_of_memory`). Move assignment first releases the assigned-to object's
  state, waiting for its outstanding work, so assigning a working Simulator onto a broken one
  replaces the broken one. Moving an object while a call on it is active is undefined.
- **Device.** Every call that touches CUDA (`setup`, `execute`, `host_output`,
  `set_output_storage`, move assignment, destruction) makes logical device 0 current and
  restores the caller's current device before it returns. Only logical device 0 is
  supported: choose the physical GPU with `CUDA_VISIBLE_DEVICES` before the process starts.
  `setup()` and `execute()` clear a non-sticky CUDA error pending in the calling thread
  ([failures](#failures)).

## Limits

See the [embedded Simulator limits](limitations.md#simulator) for supported combinations and dwell continuity.
