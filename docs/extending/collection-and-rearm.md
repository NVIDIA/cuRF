<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Collection start and re-arm

A **collection** (dwell) is one pass over a timeline's receive windows: one
`collection_id`, one `collection_epoch`, and the transmissions and windows the
timeline defines. `Session::rearm` starts the next collection on a pipeline
that is already prepared, without composing or preparing it again: device
memory, CUDA graphs, filters and plug-ins stay in place, and only the
collection identity, start time, point targets (and their trajectory knots),
phase-code chips and the knots of sampled motion models change.
This page describes the protocol, what a stage or model implements to take
part, what may change and what is refused. Re-arm is a C++ API of
`curf::Session` (`<curf/simulator/runtime/session.hpp>`); `curf-run` has no
re-arm option.

## The caller's side

```cpp
struct DwellTargets {
  ParamString scene;                      // a model name under models:
  Epoch anchor{};                         // ignored with a trajectory
  std::span<const PointTarget> targets;
  std::optional<TrajectoryKnots> trajectory{};  // knots of a trajectory scene
};
struct DwellChips {
  ParamString waveform;                   // a model name under models:
  std::span<const c128> chips;            // chips of its waveform ID 0
};
struct DwellMotion {
  ParamString model;                      // a model name under models:
  MotionKnots knots;                      // epoch, times_s, positions_m [, velocities_m_s, attitudes]
};
struct DwellUpdate {
  std::optional<Epoch> start;             // absent: where the current dwell ends
  std::span<const DwellTargets> targets;
  std::span<const DwellChips> chips;
  std::span<const DwellMotion> motions{}; // empty: every motion keeps its knots
};

Status Session::rearm(const DwellUpdate& update) noexcept;
```

The spans, and the knot arrays they reach, are read only during the call. A
typical closed loop:

1. Configure and prepare a `Session` once.
2. Push, step and pull every block of the dwell (`Session::block_count`,
   `block_at`, `push`, `step`, `pull`).
3. Call `rearm` with the next start, any new target list, any new code and
   any new knots.
4. Read the new block headers with `block_at` (their epochs have moved with
   the collection epoch) and run the dwell again.

`examples/pulse-doppler-radar/dwell-timing/bench/dwell_bench.cpp` is a complete
program that does this with moved targets and alternating phase codes
([examples.md](../examples.md#pulse-doppler-radardwell-timing)).

## What happens in a re-arm

`Composition::Impl::rearm` in `src/simulator/runtime/composer/composer.cpp` runs in two
phases. Any refusal in the check phase returns its status with nothing
changed. A refusal that a stage or model returns is prefixed with its name
(`"<model or stage name>: <reason>"`); the Session's own refusals
(quiescence, unknown model names, a missing interface) are not.

```mermaid
flowchart TD
    A["rearm(update)"] --> B["Session quiescent? every block pushed once (or none) and pulled"]
    B --> C["drained device faults of the dwell (IStageDrainStatus, mechanism drained_status)"]
    C --> D["every stage and model implements ICollectionStart; exactly one ICollectionTimeline"]
    D --> E["IPointScene::check_targets (ITrajectoryScene::check_trajectories with a trajectory) for each DwellTargets"]
    E --> F["IWaveform::check_chips(0, chips) for each DwellChips"]
    F --> F2["IKnotMotion::check_knots(knots) for each DwellMotion"]
    F2 --> G["ICollectionTimeline::next_collection(start) stages the restart"]
    G --> H["check_collection_start on every component"]
    H --> I["new block epochs fit the Epoch range"]
    I --> J["apply: replace_knots, replace_targets or replace_trajectories, replace_chips, timeline apply, then every other apply"]
    J --> K["block headers moved, admission and real-time pacing reset"]
```

Check phase, in order:

1. The Session must be prepared and not closed. Every block of the current
   dwell must have been pushed exactly once (or none of them), and every
   pushed block pulled; a block pushed twice, or a block index that is not one
   of the dwell's, makes the dwell stray.
2. A device fault that the dwell's completed work reports through
   `IStageDrainStatus::drained_status` (stages) or
   `IScatteringMechanism::drained_status` is returned and latched as the run
   fault.
3. Every model and every stage must implement `ICollectionStart`. Exactly
   one model must implement `ICollectionTimeline` (and `ITimeline`).
4. Each `DwellTargets` entry must name a model that implements `IPointScene`,
   at most once per scene; its `check_targets(anchor, targets)` must succeed.
   An entry with a `trajectory` must name a scene that also implements
   `ITrajectoryScene` ("re-arm trajectory targets need a point scene with
   trajectories" otherwise), and its `check_trajectories(targets, *trajectory)`
   must succeed instead ([Replaceable trajectory targets](#replaceable-trajectory-targets)).
   A name longer than 127 bytes, or a null pointer with a nonzero size, is
   refused before the lookup ("re-arm target entry is invalid").
5. Each `DwellChips` entry must name a model that implements `IWaveform`, at
   most once per waveform; its `check_chips(0, chips)` must succeed. The same
   entry checks apply ("re-arm chip entry is invalid").
6. Each `DwellMotion` entry must name a model that implements `IKnotMotion`,
   at most once per model; its `check_knots(knots)` must succeed. A name
   longer than 127 bytes, or a knot array with a null pointer and a nonzero
   size, is refused before the lookup ("re-arm motion entry is invalid").
   The names are looked up in an index of the model names that the Session
   builds once, so hundreds of entries per re-arm cost O(entries log models).
7. The timeline's `next_collection(start, out)` stages the restart and fills
   the `CollectionStart` that every component then sees.
8. `check_collection_start(start)` runs on every component, the timeline
   included.
9. The moved block epochs must fit `int64` nanoseconds.

Apply phase, in order: `replace_knots` on each named motion model (first, so
that targets replaced next already ride the new motion); `replace_targets`, or
`replace_trajectories` for an entry with a trajectory, on each named scene (the
new trajectory knots are on the device when it returns);
`replace_chips(0, chips)` on each named waveform (the new chips are on the
device when it returns, before any stage rebuilds from them); the timeline's
`apply_collection_start`; then every other component's
`apply_collection_start`. The block list moves to the new epochs, the
admission count and the push record reset, and real-time pacing restarts on
the next push. An apply failure is returned with the component's name and
latched as the run fault: every later `push`, `step` and `rearm` fails with
the fault's status code, and `close` returns it too. In
`session_rearm.refusals` the apply failure is `io_error` ("raw: writer output
file operation failed") and the later calls return `io_error` with the writer's message.

Output leases on blocks of earlier dwells may be held across the call and
released later.

## What a stage or model implements

`<curf/simulation/interfaces.hpp>`:

```cpp
struct CollectionStart {
  TimelineDescription timeline;  // only collection_id and collection_epoch differ
  std::uint64_t dwell;           // 1 at the first re-arm; the configured collection is dwell 0
};

class ICollectionStart {
 public:
  virtual ~ICollectionStart();
  virtual Status check_collection_start(const CollectionStart& start) const noexcept = 0;
  virtual Status apply_collection_start(const CollectionStart& start) noexcept = 0;
};

class CollectionIndependent : public ICollectionStart { /* both return success() */ };
```

The Session finds the interface with `dynamic_cast` on the object the factory
returned, so derive it on the stage or model class itself. Every stage and
every model in the pipeline must implement it, including models that only
other models bind; a single component without it makes the whole pipeline
refuse re-arm with `not_supported` and the message
`<name> does not support re-arm`.

| Component keeps | Implement |
| --- | --- |
| Nothing derived from the collection: draws keyed by `collection_id` or transmission ID read per call, no cached description | Derive from `CollectionIndependent`. `curf.simulation.rcs.swerling` does (`src/simulator/plugins/simulation/scene/swerling_rcs.cpp`). |
| A cached `TimelineDescription`, per-collection counters, output files, filters built from the waveform | Implement both calls. |

Rules for the two calls:

- `check_collection_start` must not change any state. Return a failure if
  the component cannot follow this restart; nothing has changed yet, so the
  Session stays usable.
- `apply_collection_start` replaces what the component derived from the
  previous collection. It may fail only on a CUDA or I/O error; the Session
  latches that as the run fault. Apply may call its own check first and return
  the same failure.
- Both run on a quiescent pipeline: no block is in flight and the work of
  every earlier block is complete. The caller may still hold leases on earlier
  published outputs, and their readers may still run on the caller's streams,
  so apply must not change storage that a published output aliases. Private
  host state, and device storage that only this component's own completed work
  reads, may change.
- Re-arm runs on the caller's thread. A component that queues CUDA work in
  apply (a rebuilt filter, an upload) runs it on its own stream; the caller's
  current device must be the Session's, and no stream of the Session may be
  capturing. The Session itself checks neither. `curf.dsp_pc_rd.pulse_compression`
  checks, in its `check_collection_start`, that the current device is its
  stream's device ("PC/RD current CUDA device differs") and that its own
  stream is not capturing ("PC/RD capture support is pending")
  (`src/simulator/plugins/dsp_pc_rd/src/stage_pc_rd.cu`, `src/signal/pulse_doppler/pc_rd_internal.hpp`). A pipeline
  without that stage gets no device or capture check.

The shipped schedule stage is the common case: it keeps its bindings and
replaces the cached description, and queries windows and poses from the
restarted timeline per block (`src/simulator/plugins/simulation/synthesis/schedule_stage.cu`):

```cpp
Status check_collection_start(const CollectionStart&) const noexcept override {
  return success();
}
Status apply_collection_start(const CollectionStart& start) noexcept override {
  timing_ = start.timeline;
  return success();
}
```

What the shipped components do in apply:

| Component | Apply |
| --- | --- |
| `curf.simulation.timeline` | Commits the restart staged by `next_collection` (below). |
| `curf.simulation.stage.schedule`, `curf.simulation.stage.scatter`, `curf.land_clutter.clutter` | Replace the cached `TimelineDescription`. Land clutter keeps its motion reference epoch, so the internal motion continues across dwells. |
| `curf.simulation.stage.synthesize` | Replaces the cached description in the stage and its engine, and marks the physical-FD weights for a new fill. Its check refuses an unconfigured stage. |
| `curf.simulation.scattering.points` | Invalidates its per-window truth snapshot. |
| `curf.dsp_pc_rd.pulse_compression` | Re-reads the waveform samples and rebuilds its matched filter (with its taper) on its stream. |
| `curf.dsp_pc_rd.range_doppler` | Starts the next CPI at the first window; moves a default Doppler time reference to the new collection epoch (an authored `reference_epoch_gps_ns` stays). Its check refuses a CPI that is part way through ("PD range-Doppler re-arm needs a complete CPI"). |
| `curf.signal_io.signal_writer`, `curf.signal_io.detection_writer` | Close the current `frames.jsonl`, publish the finished dwell's `manifest.json` (`"complete":true`) in place of its `manifest.partial`, and write the next dwell, with its own `manifest.partial`, into `collection-<collection_id>/` under `output_dir`. The check refuses the re-arm if that directory exists ([docs/plugins/signal_io.md](../plugins/signal_io.md)). |

The shipped stages and models without `ICollectionStart`, which make a
pipeline that contains them refuse re-arm, are listed in
[architecture.md](../architecture.md#limits).

## Replaceable motion knots

```cpp
struct MotionKnots {
  Epoch epoch{};                          // knot times are seconds after it
  std::span<const double> times_s;        // [N], strictly increasing
  std::span<const double> positions_m;    // [N, 3], row-major
  std::span<const double> velocities_m_s{};  // [N, 3], or empty
  std::span<const double> attitudes{};       // [N, 4] quaternions [w, x, y, z], or empty
};

class IKnotMotion {
 public:
  virtual ~IKnotMotion();
  virtual Status check_knots(const MotionKnots& knots) const noexcept = 0;
  virtual Status replace_knots(const MotionKnots& knots) noexcept = 0;
};
```

An `IKinematics` model whose motion is a table of knots implements
`IKnotMotion` (`<curf/simulation/interfaces.hpp>`) next to `ICollectionStart`.
`check_knots` changes nothing; `replace_knots` accepts exactly what it accepts,
does not allocate, and leaves the model posing as one constructed from the new
knots would.

`curf.simulation.platform.sampled` implements it
(`SampledKinematics` in `src/simulator/plugins/simulation/radio/platform.cpp`).
Its constructor and `check_knots` run the same checks (`check_knots` in its own
order: the knot count and array sizes, then the finiteness of every array, then
the times, the derived velocities and the attitudes), and its constructor and
`replace_knots` the same derivations, on the same arrays: strictly increasing
times that are representable instants, finite values, three values per
position and velocity row and four per attitude row, centered-difference
velocities when none are given (one-sided at the ends, zero for one knot), and
each attitude's norm within 1e-3 of 1, rescaled to unit norm as an authored
`attitude` is. The model reserves `knot_capacity` knots (default: the authored
count) at prepare, 112 bytes each, after checking capacity beyond the authored
knots against what the run's host pool has left of its budget (`work_limit`
when it does not fit), so a replacement has at most that many knots and
allocates nothing. `kinematics.knots_replace`
shows that a replaced model poses bit for bit as a freshly constructed one.
The linear, track, oscillation and seakeeping motions do not implement it, and
a re-arm naming them is refused.

Knots are replaced in place; a component that keeps data derived from a
motion model's poses past the call that computed them would not see the new
knots. In a point-target pipeline nothing does: the schedule stage queries the
platform per block, the point scene queries its bodies per query, and
`curf.simulation.scattering.points` drops its per-window snapshot in its
collection start. The components that precompute poses or motion from a bound
kinematics model (seakeeping, terrain clutter, the complex-scene mechanism and
the wake models) do not implement `ICollectionStart`, so a pipeline with them
refuses re-arm altogether. A new component that caches anything derived from
a bound motion and implements `ICollectionStart` must rebuild it in
`apply_collection_start`, which runs after the knots are replaced.

An authored point target rides a body through the scene's
`kinematics_entity`, and replacing a body's knots moves it. Targets that
`DwellTargets` replaces are in the scene frame
([simulation](../plugins/simulation.md)).

## Replaceable trajectory targets

```cpp
struct TrajectoryKnots {
  Epoch epoch{};                          // knot times are seconds after it
  std::span<const double> times_s;        // [N], strictly increasing, shared by every target
  std::span<const double> positions_m;    // [M, N, 3]: target, then knot, then axis
  std::span<const double> velocities_m_s{};  // [M, N, 3], or empty (derived)
};

class ITrajectoryScene {
 public:
  virtual ~ITrajectoryScene();
  virtual Status check_trajectories(std::span<const PointTarget> targets,
                                    const TrajectoryKnots& knots) const noexcept = 0;
  virtual Status replace_trajectories(std::span<const PointTarget> targets,
                                      const TrajectoryKnots& knots) noexcept = 0;
};
```

An `IPointScene` whose targets follow knot trajectories implements
`ITrajectoryScene` (`<curf/simulation/interfaces.hpp>`). `targets[i]` (its
ID, RCS, coefficient and fluctuation model; the position and velocity fields
are ignored) follows row `i` of the knots. `check_trajectories` changes
nothing; `replace_trajectories` accepts exactly what it accepts, does not
allocate, and leaves the scene answering `snapshot` and `evaluate` as one
configured with the new targets and knots. `DwellTargets::anchor` has no
meaning for a trajectory and is ignored. An empty target list (with at least
one knot) leaves the scene empty; a later re-arm can fill it again within its
capacity.

`curf.simulation.scene.points` implements it (`src/simulator/plugins/simulation/scene/point_scene.cpp`).
A scene configured with `trajectory` accepts only trajectory updates, and one
configured without it only plain ones; each refuses the other with
`invalid_argument` ("point scene has trajectory targets; replace them with
trajectory knots", "point scene has no trajectory; replace its targets without
knots"). Its configuration and `check_trajectories` apply the same knot rules
with the same functions: at least one knot, finite values, strictly
increasing times that are representable instants, valid scattering fields,
centered-difference velocities that do not overflow when none are given, and
the interpolation bound (on every knot interval, the largest position and
velocity components P and V and the interval h satisfy P, P / h, V and h V <=
DBL_MAX / 8, so the device never interpolates a nonfinite state; see
[simulation](../plugins/simulation.md#curfsimulationscenepoints)). They
differ in two ways. Velocities are optional per target at configuration
(`velocities_m_s` on some targets and not others), but all or nothing in a
re-arm: `TrajectoryKnots::velocities_m_s` holds every target's or is empty.
And the size and row refusals are worded for their input: configuration says
"point scene trajectory positions_m needs one row per knot" and "point scene
trajectory velocities_m_s needs one row per knot", `check_trajectories` says
"point scene trajectory positions need three values per target and knot" and
"point scene trajectory velocities need three values per target and knot";
an invalid scattering field is "point scene target is invalid" at
configuration and "point live target is invalid" in a re-arm. More targets
than `target_capacity` or more knots than `trajectory.knot_capacity` return
`work_limit` in a re-arm. Configuration keeps only the authored knots; the
tables of `target_capacity` x `knot_capacity` knots are reserved at prepare
against the run's budgets, so a capacity they cannot hold is refused there
with `work_limit`. `replace_trajectories`
rewrites the host table and copies the first `M` target rows (M x
`knot_capacity` x 48 bytes) to the scene's resident device table in one copy
on its setup stream, then waits, so the next dwell's work reads the new knots;
no output of an earlier block aliases that table. A failed copy is latched as
the run fault.

The knots must cover every time the next dwell queries (see
[simulation](../plugins/simulation.md#curfsimulationscenepoints)): a query
outside the first and last knot fails the block with `not_supported` ("point
scene trajectory query is outside coverage"). `session_rearm.trajectories`
shows that a re-armed dwell equals, byte for byte, a fresh run configured with
that dwell's trajectory, and that refused updates change nothing.

## The timeline restart

```cpp
class ICollectionTimeline {
 public:
  virtual ~ICollectionTimeline();
  virtual Status next_collection(const Epoch* start, CollectionStart& out) noexcept = 0;
};
```

An `ITimeline` model that can restart implements `ICollectionTimeline` as well
as `ICollectionStart`. `next_collection` stages the restart and fills `out`
without changing anything a query can see; the timeline's own
`apply_collection_start` commits it, and a new `next_collection` call replaces
an uncommitted one. The contract, as `curf.simulation.timeline` implements it
(`Timeline::next_collection` in `src/simulator/plugins/simulation/radio/timeline.cpp`):

- **Epoch.** `*start`, or, when `start` is null, the end of the current
  collection rounded to the nearest nanosecond. A start before that end is
  refused: "dwells may not overlap: the next collection starts before this one
  ends". The end is the last window edge for generated PD timing, the last
  window time plus the PRI for a uniform PRI, and otherwise the last window
  time plus its sample span.
- **Collection ID.** The current one plus one.
- **Transmission IDs.** Every authored ID $t$, fill transmissions included,
  becomes $t + O + k \cdot \max(T)$ for dwell $k$, where $T$ is the authored
  IDs and $O$ the timeline's `transmission_id_offset` (default 0), so the IDs
  of different dwells are disjoint and keyed random draws do not repeat. An
  overflow of the ID or collection range returns `work_limit`.
- **Pulse times.** Keep their offsets from the epoch. With PD jitter, the
  jitter is redrawn from the new collection and transmission IDs, as a fresh
  run of that collection would draw it.
- **Everything else** in the `TimelineDescription` stays as configured; a
  restart that would change it is refused.

Its `check_collection_start` refuses a `CollectionStart` that differs from the
staged one ("timeline collection start differs from its staged restart").

### A pipeline configured for a later dwell

A pipeline can be configured, instead of re-armed, for a later dwell of a
sequence, for example after a Session was closed and a new one is prepared.
It then continues the sequence when re-armed if its timeline is given the
sequence's position as values, not IDs read from a re-armed timeline:

- `collection_id`: the sequence's first collection ID plus the number of
  earlier dwells $k$. A re-arm adds one, as always.
- The authored IDs $T$ as for the first dwell (the same `transmission_ids` or
  `first_transmission_id`), and `transmission_id_offset` $O$: the sum of
  $\max(T)$ over the earlier dwells, which is $k \max(T)$ when the timing has
  not changed. The first collection uses $T + O$, fills included, and re-arm
  $j$ uses $T + O + j \max(T)$. A caller that changes the timing between
  dwells keeps a running offset $O_{k+1} = O_k + \max(T_k)$, so no ID repeats.

With the same epoch, such a timeline answers every query as the timeline of
the re-armed sequence at that dwell: collection ID, IDs, jitter (drawn from
the collection ID, the seed and each transmission ID) and window times, and
the Swerling and noise draws keyed by them. Configuring the IDs $T + k
\max(T)$ explicitly gives the same first collection, but a re-arm then steps
by the largest of those IDs instead of $\max(T)$. `CollectionStart::dwell`
counts the re-arms of the Session, from 1, in either case
(`timeline_ids.id_offset`, `session_rearm.id_offset`).

## What may change between collections

| Changes | How |
| --- | --- |
| Start epoch | `DwellUpdate::start`, at or after the end of the current collection. |
| Collection ID, transmission IDs, jittered pulse times, block epochs | Automatically, as above. |
| Point targets of an `IPointScene` | `DwellTargets`: the new list replaces the scene's dynamic points, anchored at `anchor`. For `curf.simulation.scene.points` the count must not exceed `target_capacity` (default: the configured target count), and every target must have finite position, velocity and coefficient, a finite nonnegative RCS and a fluctuation model 0 to 4. |
| Trajectory targets of a trajectory scene | `DwellTargets` with `trajectory`: the targets and their knots on a new shared grid replace the scene's, up to `target_capacity` targets and `trajectory.knot_capacity` knots, with the checks of its configuration; `anchor` is ignored. An empty list empties the scene. A scene not named keeps its targets and knots. |
| Knots of a sampled motion model (a platform or a target body) | `DwellMotion`: replaces the knots of a `curf.simulation.platform.sampled` model, up to its `knot_capacity`, with the checks of its construction. A model not named keeps its knots. |
| Phase code of a pulsed waveform | `DwellChips`: replaces the chips of waveform ID 0 of a phase-coded `curf.simulation.waveform.pulsed` (`barker13`, `barker`, `polyphase` or `phase_code`). The count must equal the configured chip count; every chip must be finite with unit magnitude. Only the values change; family, count, timing, support and energy stay as configured. A waveform not named keeps its current code. |
| Swerling 1 and 3 amplitudes | Drawn again because the collection ID changed ([conventions.md](../conventions.md#random-numbers-seeds-and-run-identity)). |

Everything else stays fixed: the graph, every parameter, every capacity and
budget, the number and size of blocks, the number of windows, the PRI and the
sample axis. A change to any of these needs a new Session.

## Refusals

| Situation | Code | Message contains |
| --- | --- | --- |
| Before `prepare`, or after `close` | `invalid_argument` | `re-arm needs a prepared, open Session` |
| A block of the dwell in flight, or the dwell only partly pushed | `invalid_argument` | `re-arm needs a quiescent Session` |
| A block pushed twice, or a block that is not one of the dwell's | `invalid_argument` | `pushed exactly once` |
| A stage or model without `ICollectionStart` | `not_supported` | `<name> does not support re-arm` |
| No restartable timeline model, or more than one | `not_supported` | `re-arm needs a timeline model that restarts` / `re-arm needs exactly one timeline model` |
| A timeline that is not `fast_time` (stepped FD, dechirped) | `not_supported` | `timeline re-arm supports fast-time timelines only` |
| Start before the end of the current collection | `invalid_argument` | `dwells may not overlap` |
| Redrawn jitter would change the PRI the timeline reports | `not_supported` | `re-arm would change the timeline's pulse interval` |
| Redrawn jitter would change which earlier pulses a window hears (PD history) | `invalid_argument` | `re-arm would change the windows' transmit history` |
| More targets than the scene's capacity | `work_limit` | `point live target count exceeds capacity` |
| An invalid target | `invalid_argument` | `point live target is invalid` |
| Targets, chips or knots for an unknown model name | `invalid_argument` | `re-arm targets name no model '<name>'` / `re-arm chips name no model '<name>'` / `re-arm motions name no model '<name>'` |
| Knots for a model without `IKnotMotion` (linear, track, oscillation, seakeeping, a non-motion model) | `invalid_argument` | `re-arm motions need a model with replaceable knots` |
| The same motion model twice | `invalid_argument` | `re-arm motions repeat this model` |
| More knots than the model's `knot_capacity` | `work_limit` | `sampled motion knot count exceeds its knot_capacity` |
| Invalid knots: none, wrong row sizes, non-finite values, times not strictly increasing or not representable, a derived velocity that overflows, an attitude norm off by more than 1e-3 | `invalid_argument` | `sampled motion needs at least one knot` / `... need three values per knot` / `... need four values per knot` / `sampled motion knots must be finite` / `sampled motion times must increase strictly` / `sampled motion physical time is not representable` / `sampled motion derived velocity overflows` / `attitude quaternion norm must be within 1e-3 of 1` |
| A trajectory for a point scene without `ITrajectoryScene` | `invalid_argument` | `re-arm trajectory targets need a point scene with trajectories` |
| A trajectory for a scene configured without one; a plain target list for a trajectory scene | `invalid_argument` | `point scene has no trajectory; replace its targets without knots` / `point scene has trajectory targets; replace them with trajectory knots` |
| More trajectory targets than `target_capacity`, or more knots than `trajectory.knot_capacity` | `work_limit` | `point trajectory target count exceeds capacity` / `point scene trajectory knot count exceeds its knot_capacity` |
| Invalid trajectory: a null array with a nonzero size, no knot, wrong array sizes, non-finite values, times not strictly increasing or not representable, a derived velocity that overflows, knots beyond the interpolation bound, an invalid scattering field | `invalid_argument` | `point scene trajectory knot arrays are invalid` / `point scene trajectory needs at least one knot` / `... positions need three values per target and knot` / `... velocities need three values per target and knot` / `point scene trajectory knots must be finite` / `point scene trajectory times must increase strictly` / `point scene trajectory time is not representable` / `point scene trajectory derived velocity overflows` / `point scene trajectory knots can overflow the interpolation` / `point live target is invalid` |
| Targets for a model that is not a point scene; chips for a model that is not a waveform | `invalid_argument` | `re-arm targets need a point scene` / `re-arm chips need a waveform` |
| The same scene or waveform twice | `invalid_argument` | `re-arm targets repeat this scene` / `re-arm chips repeat this waveform` |
| Chip count differs | `invalid_argument` | `replacement chips differ from the configured chip count` |
| A chip not finite, or not of unit magnitude | `invalid_argument` | `replacement chips must be finite` / `phase-code chips must have unit magnitude` |
| A waveform that is not phase-coded (for example LFM) | `not_supported` | `chip replacement needs a phase-coded waveform` |
| A waveform that keeps the `IWaveform` default | `not_supported` | `waveform does not support chip replacement` |
| A PD range-Doppler CPI part way through | `invalid_argument` | `PD range-Doppler re-arm needs a complete CPI` |
| A writer's `collection-<id>/` directory already exists | `invalid_argument` | `writer collection directory already exists` |
| A `DwellTargets`, `DwellChips` or `DwellMotion` entry with a name over 127 bytes or a null pointer with a nonzero size | `invalid_argument` | `re-arm target entry is invalid` / `re-arm chip entry is invalid` / `re-arm motion entry is invalid` |
| Moved block epochs outside the `int64` nanosecond range | `invalid_argument` | `re-arm block epochs exceed the Epoch range` |
| Collection or transmission IDs would overflow | `work_limit` | `timeline collection or transmission IDs overflow` |
| Pulse compression: current device differs from its stream's, or its stream is capturing | `invalid_argument` / `not_supported` | `PC/RD current CUDA device differs` / `PC/RD capture support is pending` |
| Another Session call in progress | `work_limit` | `another Session call is active` |

`IPointScene::check_targets` / `replace_targets` and `IWaveform::check_chips`
/ `replace_chips` have default implementations that return `not_supported`
("point scene is not mutable", "waveform does not support chip replacement").
A custom scene or waveform that should accept re-arm updates overrides both of
its pair; `check_*` must not change state, and `replace_*` must accept exactly
what `check_*` accepts.

## Tests

| Test | What it checks |
| --- | --- |
| `session_rearm.equivalence` | Five dwells of a PD scenario with point targets, land clutter with wind and receiver noise, through one Session (two blocks in flight, CUDA graphs on), with irregular start gaps and targets moved and changed in count: each dwell equals, byte for byte, a fresh one-dwell run with that dwell's epoch, collection ID, transmission IDs and targets and the land-clutter motion reference pinned to the first epoch. Running the closed loop twice is byte-identical; a fresh dwell 1 without the pinned motion reference differs. |
| `session_rearm.generated` | The same comparison for generated PD timing with fill pulses and look-back, and with jitter redrawn per dwell; a look-back exactly at two PRIs makes the redrawn jitter change a window's history, and that re-arm is refused twice with nothing changed. |
| `session_rearm.ids` | Swerling 0 constant, Swerling 1 constant within a dwell and different between dwells, Swerling 2 varying pulse to pulse; with an authored range-Doppler reference epoch, the map's `tnow` is the epoch offset. |
| `session_rearm.codes`, `session_rearm.codes_taper` | A phase code replaced at re-arm (Barker-13, a custom 13-chip code, P4) equals a fresh run configured with those chips; `codes_taper` adds a Hann range taper to pulse compression. |
| `session_rearm.refusals` | Re-arm before `prepare` and after `close`, a partly pushed dwell, a block in flight, a block pushed twice, too many targets, an unknown model name for targets or chips, targets or chips for the wrong kind of model, a repeated waveform, an overlapping start, wrong chip counts, non-unit, zero, NaN and infinite chips, the `IWaveform` defaults, and an existing writer collection directory are each refused with the code and message in the table, and the refused calls leave the outputs unchanged (the dwells equal a run without them). An LFM waveform refuses chips. A writer that cannot create its directory fails in apply with `io_error`, and the latched fault fails the following `push`, `step`, `rearm` and `close`. A pipeline with `curf.simulation.receiver.phase_error`, and a sea-clutter pipeline, are refused with `<name> does not support re-arm`. |
| `timeline_ids.equivalence` | A timeline with `first_transmission_id` answers every query exactly as one with the same IDs listed, before and after one re-arm. |
| `session_rearm.motions` | A PD pipeline with a sampled platform and targets on two sampled bodies and a linear one (`kinematics_entity`), whose knots cover one dwell each: knots replaced at dwells 1 and 2 (more, then fewer knots than authored) and kept at dwell 3 give dwells equal, byte for byte, to fresh runs configured with those knots; without the new knots dwell 1 fails outside the knots. Each motion refusal (unknown model, the timeline, the linear body, a repeated model, too many knots, decreasing times, a quaternion off unit norm, a null array) is refused with its message and the dwells equal a run without those calls. |
| `session_rearm.trajectories` | A PD pipeline whose scene is a trajectory scene with knots covering one dwell each: trajectories replaced at dwells 1 and 2 (five targets on 12 derived-velocity knots, then two with authored velocities on 4 knots covering dwells 2 and 3) and kept at dwell 3 give dwells equal, byte for byte, to fresh runs configured with those trajectories; a second loop empties the scene and fills it with three targets again (without CUDA graphs: a re-arm to an empty scene changes the captured graphs' topology, which their update refuses, for plain targets as well); without new knots dwell 1 fails outside the knots. Each trajectory refusal (too many targets or knots, decreasing or repeated times, non-finite knots, wrong array sizes, a null array, plain targets) is refused with its message and the dwells equal a run without those calls; a trajectory for a plain scene is refused. The same knots run by `curf-run` as trajectories and as one sampled body per target give byte-identical raw IQ on x86-64 (elsewhere within 1e-6 of the peak \|IQ\|). A re-arm carrying a trajectory whose apply fails (the raw writer cannot create its collection directory) latches `io_error` for the following `push`, `step` and `rearm`. |
| `session_rearm.trajectories_tolerance` | The sampled-body comparison of `session_rearm.trajectories` alone (`check_rearm.py` mode `trajectory_bodies` with `--tolerance-comparison`), under the tolerance on any architecture: the raw IQ of the trajectory and sampled-body routes agrees within 1e-6 of the peak \|IQ\|; one sample moved by 2e-6 of the peak must be reported and one moved by 0.5e-6 accepted; the run fails unless every comparison it made used the tolerance. |
| `session_rearm.combined` | The trajectory pipeline with a sampled platform and a phase code: one re-arm carries a trajectory, platform knots and chips together (at dwells 1 and 2), and every dwell equals, byte for byte, a fresh run configured with all three. Before dwell 3, which keeps them, a re-arm with dwell 1's three parts and exactly one of them invalid (too few chips, decreasing trajectory times, decreasing platform knot times) is refused with that part's message, and the dwells equal a run without those calls, so none of the three applied. |
| `point_legs.scene_trajectory` | Trajectory states on the device against the host snapshot (bit for bit), one sampled body per target (byte-identical on x86-64, elsewhere within 1e-12 max(1, \|value\|)) and constant-velocity targets (within 1e-12 max(1, \|value\|)); `ITrajectoryScene` replacement against freshly configured scenes; every replacement and configuration refusal. |
| `point_legs.scene_trajectory_tolerance` | The comparison of `point_legs.scene_trajectory` with one sampled body per target alone, under the tolerance 1e-12 max(1, \|value\|), from a build of the test with `CURF_TEST_TOLERANCE_COMPARISON` (which fails without it), so it runs on any architecture; the trajectory states first equal the host snapshot bit for bit; one route state moved by 1e-10 max(1, \|value\|) must be reported and one moved by 2.5e-13 max(1, \|value\|) accepted. |
| `point_legs.scene_trajectory_limits` | A `knot_capacity` of 2^31 - 1 configures in milliseconds without allocating for it and is refused at prepare with `work_limit`, for a trajectory scene and for a sampled body; the interpolation bound refuses the same knots at configuration and in `check_trajectories`, and knots just inside it give finite states; `knot_capacity` equal to the knot count; a single-knot replacement; `target_capacity: 0` with a trajectory. |
| `session_rearm.id_offset` | With noise and Swerling targets: dwell 2 of a pipeline re-armed twice equals dwell 1 of one configured with `collection_id` + 1 and `transmission_id_offset` max(T), and one configured with `collection_id` + 2 and offset 2 max(T); an offset of 100 equals the IDs moved by 100 and re-arms to IDs moved by 100 + max(T); the same with fills and with jitter. |
| `timeline_ids.id_offset` | The same equivalences query by query on the timeline, for fixed and staggered PRI, fills, jitter and explicit times, and the next two re-arms; the stepped-FD, negative and overflowing offsets (`INT64_MAX - max(T) + 1` and `INT64_MAX`) are refused; with `INT64_MAX - 2 max(T)` one re-arm reaches the ID `INT64_MAX` and the next is refused with `work_limit`, changing nothing. |
| `kinematics.knots_replace`, `kinematics.knots_refusals` | `replace_knots` against a freshly constructed sampled model, bit for bit; every knot refusal with its code and message, changing nothing. |

The refusals for a missing or second timeline, a stepped-FD or dechirped
timeline, a changed pulse interval, an invalid target, a repeated scene, an
incomplete range-Doppler CPI, invalid entries, the epoch and ID ranges, the
pulse-compression device and capture checks, a trajectory for a point-scene
model that does not implement `ITrajectoryScene` ("re-arm trajectory targets
need a point scene with trajectories"; the built-in scene implements it, so
only a custom scene can reach this refusal), and a concurrent call are not
exercised by these tests.

The `session_rearm.*` tests are registered in
`tests/session_rearm/CMakeLists.txt` and driven by
`tests/session_rearm/check_rearm.py` and `rearm_check.cpp`; they need the
installed SDK (fixture `physics_sdk`) and write their runs under
`examples/pulse-doppler-radar/simulate-data/data/output/rearm/`, deleted on
success.
