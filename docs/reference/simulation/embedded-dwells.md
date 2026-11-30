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
| Scope | Point targets in PD (monostatic or bistatic), SAR in fast time and in stepped frequency, and FMCW; land clutter in monostatic PD and FMCW, terrain in monostatic SAR, the sea in monostatic PD and SAR, meshes in every monostatic mode (with OptiX), vessel wakes over the sea, ship motion in monostatic PD and fast-time SAR | Any pipeline of registered stages and models | Every mode and scene |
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
  pulse-Doppler and SAR ([sea](simulator-config.md#sea)), meshes in every mode in a build with OptiX
  ([meshes](simulator-config.md#meshes)), vessel wakes over the sea ([wakes](simulator-config.md#wakes)), ships riding the sea in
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
built-ins. Between dwells it applies changes with `Session::rearm`
([collection and re-arm](../../how-to/simulation/plugins/support-rearm.md)) when it can and builds a new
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
  (`cuRF::complex_scene_models` with the solver core and the tracer, built only with the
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
targets in place would drop their bodies), and so does one that switches the form. A pipeline
with motion models re-arms otherwise: every model supports a next collection. An
`update_platform` on a platform that moves by a model replaces the model with the knots given
and rebuilds; with no knots the platform becomes static at the origin. The model cannot be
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
([land clutter](simulator-config.md#land-clutter)).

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
as for any pulse-Doppler dwell (O_{k+1} = O_k + max(T)); such a pipeline re-arms. A change of
the times is a timing change and rebuilds. `examples/simulation/scenarios/pulse-doppler/point-target/config/pd.yaml`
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

**Updates.** `update_timing`, `update_waveform`, `update_receiver`, `update_beam` (both forms),
`update_targets` and `update_platform` (both forms) check their part's ranges and copy it now, and apply it
at the next `execute()`. A refusal leaves the pending state unchanged. A later update of the
same part replaces an earlier one. Rules between parts are checked by `execute()`, which then
refuses with the offending update still pending (correct it with another update of that
part): `invalid_argument` for a phase-error table without one phase per pulse, jitter not
below half of every PRI and `pulses_per_block` above `pulses`; `not_supported` for a staggered
PRI or jitter with history pulses ([timing](simulator-config.md#timing)). `update_timing`
does not change the collection counter. Before `setup()` every update returns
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
that.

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
| `channels`, `pulses`, `samples` | Shape: receive-array rows (1 without an array), `timing.pulses` (FMCW: the ramps), `timing.samples` |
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
| `last_error()` | Path and message of the last refusal or failure ([failures](#failures)). |

The accessors of the last dwell return `invalid_argument` before the first dwell. A
successful `setup()` discards the pending updates and the last dwell, restarts the dwell
counter and the IDs, and returns to library-owned storage.

## In place or rebuilt

`execute()` applies the pending changes to the prepared pipeline with one `Session::rearm`
when the pipeline can take them all, and otherwise builds and prepares a new pipeline for the
dwell. After the first dwell, a part updated to values equal (bit for bit) to the current ones
counts as unchanged, with one exception: a target update is always applied (re-armed in place,
or with the rebuild), even with values equal to the current ones. The comparison runs over
every field of the part, whether or not the pipeline reads it: a change to any waveform field
rebuilds even when the selected `family` does not read that field (the pipeline's content is
then the same, and so is the dwell), and likewise any field of a receiver effect.

| Pending change | Applied |
|---|---|
| The first dwell after `setup()`, nothing pending, at `config.epoch` | as prepared: the pipeline `setup()` built runs it, with the configuration's targets and beams ([targets and beam](simulator-config.md#the-first-dwells-targets-and-beam)) |
| The first dwell after `setup()` with any update pending (the first targets, a `collection_id` alone, or values equal to the current ones included), or `execute(start)` at a start other than `config.epoch` | rebuild: a re-arm always starts the next collection, and the first dwell's identity (collection `timing.collection_id`, offset 0) needs the pipeline as built |
| Later dwells: none; a new start (`execute()` or `execute(start)`) | in place |
| Targets and knots within `max_targets` and `max_knots`, including to and from zero targets | in place |
| Targets whose forward-scatter list (IDs with `silhouette_area_m2`, and the areas, in order) changed | rebuild |
| Platform knots within `max_knots`, when the pipeline's platform already has knots, with or without velocities and attitudes; bistatic: the transmitter's, the receiver's or both (two motion entries in one re-arm), each under that condition | in place |
| A platform (any of them) that gains or loses its trajectory | rebuild |
| A platform that moves by a [motion model](#motion-models) given knots, or none | rebuild (the model is replaced) |
| Any target update of a scene with a plain target, or one that adds or removes the last plain target | rebuild ([the two scene forms](#motion-models)) |
| `phase_code` chips of the same count, every other waveform field equal | in place |
| Chips together with another waveform field (the carrier, say), chips of another count, any other waveform change | rebuild |
| `collection_id` alone, after the first dwell | ignored: in place, and the collection counter continues ([dwell identity](#dwell-identity)) |
| Any other timing change | rebuild |
| Any receiver change | rebuild |
| Any beam change, either side | rebuild |
| Targets or knots beyond a capacity | rebuild, with the capacity raised |
| Anything, while the receive chain has a phase error (the effect cannot be re-armed) | rebuild, every dwell |
| Anything in `Mode::fmcw` after the first dwell (a dechirped timeline cannot restart) | rebuild, every dwell ([FMCW](simulator-config.md#fmcw-ramps)) |
| Anything in `Mode::sar` with `SampleDomain::frequency` after the first dwell (a stepped-frequency timeline cannot restart) | rebuild, every dwell ([SAR in the frequency domain](simulator-config.md#sar-in-the-frequency-domain)) |
| No prepared pipeline (a refusal at prepare released it) | rebuild |
| An in-place change whose re-arm is refused before anything is applied (`invalid_argument`, `not_supported` or `work_limit` from the re-arm's check phase) | rebuild, silently and once per `execute()`; a refusal of the rebuilt pipeline is returned |

**A pipeline that cannot be re-armed.** A re-arm needs every model and stage of the pipeline
to support a next collection, and the timeline to restart. When the configuration's pipeline
cannot (a receive chain with a phase error, FMCW, or SAR in the frequency domain), the Simulator builds a pipeline for every
dwell after the first, configured for that dwell's identity ([dwell identity](#dwell-identity)).
It decides this from the configuration before the dwell, never by trying a re-arm and falling back; the dwells
are the same as on the in-place route, byte for byte.

**Phase error.** A receiver phase error works on every dwell: the Simulator configures the
effect for each dwell's transmission IDs T_k + O_k ([dwell identity](#dwell-identity)), and its
polynomial or table runs over that dwell's pulses in order, so a table gives pulse `p` the
phase `phase_rad[p]` on every dwell. The pipeline is rebuilt every dwell while the chain has
one.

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
  ([a pipeline configured for a later dwell](../../how-to/simulation/plugins/support-rearm.md#a-pipeline-configured-for-a-later-dwell));
  with unchanged timing, a pipeline re-armed k times gives the same IDs. FMCW carries the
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
  `execute()`, has already released it: the object stays usable with its previous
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
| `Session::rearm` of an in-place update (`execute()`) | the code is `invalid_argument`, `not_supported` or `work_limit`; the dwell then falls back to one rebuild | runtime failure, broken |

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
