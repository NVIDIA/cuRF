<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Support collection start and re-arm

A **collection** (dwell) is one pass over a timeline's receive windows: one
`collection_id`, one `collection_epoch`, and the transmissions and windows the
timeline defines. `Session::rearm` starts the next collection on a pipeline
that is already prepared, without composing or preparing it again: device
memory, CUDA graphs, filters and plug-ins stay in place, and only the
collection identity, start time, point targets (and their trajectory knots),
phase-code chips, the knots of sampled motion models and the parameters that
a model can replace in place (an antenna's mounting, a receiver gain, the
timeline's carrier and timing, a pulsed waveform's parameters and code)
change.
`Session::restage` takes the same update before the configured collection
runs, and stages that collection again at another start with its collection
ID and transmission IDs unchanged ([restaging the configured
dwell](#restaging-the-configured-dwell)).
This page describes the protocol, what a stage or model implements to take
part, what may change and what is refused. Re-arm and restage are a C++ API
of `curf::Session` (`<curf/simulator/runtime/session.hpp>`); `curf-run`
has no re-arm option.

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
struct DwellParams {
  ParamString model;                      // a model name under models:
  Params params;                          // its whole parameter object, as configured
};
struct DwellUpdate {
  std::optional<Epoch> start;             // absent: where the current dwell ends
  std::span<const DwellTargets> targets;
  std::span<const DwellChips> chips;
  std::span<const DwellMotion> motions{}; // empty: every motion keeps its knots
  std::span<const DwellParams> params{};  // empty: every model keeps its parameters
};

Status Session::rearm(const DwellUpdate& update) noexcept;
Status Session::restage(const DwellUpdate& update) noexcept;
```

The spans, and the knot arrays and parameter trees they reach, are read only
during the call. A typical closed loop:

1. Configure and prepare a `Session` once.
2. Push, step and pull every block of the dwell (`Session::block_count`,
   `block_at`, `push`, `step`, `pull`).
3. Call `rearm` with the next start, any new target list, any new code,
   any new knots and any new model parameters.
4. Read the new block headers with `block_at` (their epochs have moved with
   the collection epoch) and run the dwell again.

`examples/simulation/pipelines/dwell-timing/bench/dwell_bench.cpp` is a complete
program that does this with moved targets and alternating phase codes
([Pulse-Doppler dwell timing](../../../../examples/simulation/pipelines/dwell-timing/README.md)).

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
    D --> D2["with parameter entries: every stage implements IParamUpdateStage and every model IParamUpdateModel"]
    D2 --> E["IPointScene::check_targets (ITrajectoryScene::check_trajectories with a trajectory) for each DwellTargets"]
    E --> F["IWaveform::check_chips(0, chips) for each DwellChips"]
    F --> F2["IKnotMotion::check_knots(knots) for each DwellMotion"]
    F2 --> F3["each DwellParams normalized against its model's schema; IParamUpdate::check_params"]
    F3 --> F3b["no waveform named by both chips and params"]
    F3b --> F4["IParamUpdate::replace_params on each named model (restored on any later refusal)"]
    F4 --> G["ICollectionTimeline::next_collection(start) stages the restart (restage: ICollectionRestage::restage_collection)"]
    G --> H["check_collection_start on every component"]
    H --> H2["with parameter entries: consumed stage descriptions unchanged (IStageDescriptionUpdate)"]
    H2 --> I["new block epochs fit the Epoch range"]
    I --> I2["a new window count: the memory plan's blocks of it (QueuedExecutor::check_collection_windows)"]
    I2 --> J["apply: the executor takes the window count; the models keep their new parameters; replace_knots, replace_targets or replace_trajectories, replace_chips, timeline apply, then every other apply"]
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
4. An update with any `DwellParams` entry needs every stage to implement
   `IParamUpdateStage` ([stages and parameter
   replacement](#stages-and-parameter-replacement)); the first stage without it
   refuses the re-arm with `not_supported` ("<stage>: re-arm params need a
   stage that follows parameter replacement"), and every model to implement
   `IParamUpdateModel` ("<model>: re-arm params need a model that follows
   parameter replacement"), before any entry is looked up or
   any model takes new parameters. An update without parameter entries skips
   this step.
5. Each `DwellTargets` entry must name a model that implements `IPointScene`,
   at most once per scene; its `check_targets(anchor, targets)` must succeed.
   An entry with a `trajectory` must name a scene that also implements
   `ITrajectoryScene` ("re-arm trajectory targets need a point scene with
   trajectories" otherwise), and its `check_trajectories(targets, *trajectory)`
   must succeed instead ([Replaceable trajectory targets](#replaceable-trajectory-targets)).
   A name longer than 127 bytes, or a null pointer with a nonzero size, is
   refused before the lookup ("re-arm target entry is invalid").
6. Each `DwellChips` entry must name a model that implements `IWaveform`, at
   most once per waveform; its `check_chips(0, chips)` must succeed. The same
   entry checks apply ("re-arm chip entry is invalid").
7. Each `DwellMotion` entry must name a model that implements `IKnotMotion`,
   at most once per model; its `check_knots(knots)` must succeed. A name
   longer than 127 bytes, or a knot array with a null pointer and a nonzero
   size, is refused before the lookup ("re-arm motion entry is invalid").
   The names are looked up in an index of the model names that the Session
   builds once, so hundreds of entries per re-arm cost O(entries log models).
8. Each `DwellParams` entry must name a model that implements `IParamUpdate`,
   at most once per model. The entry is copied and normalized against the
   model's schema as configuration normalized the pipeline's parameters
   (`config::normalize_params` for a pipeline from `configure`,
   `config::normalize_authored_params` for one from `configure_yaml`, with the
   composer's `config` limits), so the model sees what its constructor saw;
   then the model's `check_params` must succeed ([Replaceable
   parameters](#replaceable-parameters)). A name longer than 127 bytes, or a
   null pointer with a nonzero size, is refused before the lookup ("re-arm
   parameter entry is invalid"). A waveform named by a `DwellChips` entry and
   by a `DwellParams` entry of the same update is refused with
   `invalid_argument` ("<name>: re-arm chips and params name the same
   waveform"): its chips were checked against its current chip count, which
   the parameters may change.
9. The timeline describes the current collection, then every named model
   takes its new parameters (`replace_params`), so that the checks below see
   them. From here on, a refusal first restores each of those models with the
   parameters it had (`replace_params` again), so it still changes nothing.
10. The timeline's `next_collection(start, out)` stages the restart and fills
    the `CollectionStart` that every component then sees (for `restage`, its
    `restage_collection(start, out)`).
11. `check_collection_start(start)` runs on every component, the timeline
    included.
12. With parameter entries: for every flow whose producer implements
    `IStageDescriptionUpdate`, the description the producer would publish
    after the re-arm must equal the one its consumer was composed with. An
    output that only the caller pulls may change.
13. The moved block epochs must fit `int64` nanoseconds.
14. When the staged collection has another window count than the current one
    (`TimelineDescription::planned_windows`; a timeline that took a new pulse
    count), the Session lays out the plan's blocks of that count: blocks of the
    shape the memory plan selected at prepare (`PlanReport::shape`), the last
    one shorter, from the plan's first window and block index, each a copy of
    the first moved block otherwise. It needs a memory plan whose collection is
    the whole timeline and no authored release offsets, and the executor's
    `QueuedExecutor::check_collection_windows` (every stage repartitionable, at
    most `maximum_blocks` blocks, a declared `natural_unit_windows` that fits
    the new count, the last block's model workspaces within the selected ones). Anything else refuses with `not_supported`, "<timeline>:
    re-arm would change the collection's window count: <reason>". Nothing is
    allocated on the device: the stages' buffers stay sized for the prepared
    shape, so a longer collection runs as more blocks.

Apply phase, in order: with a new window count, the executor takes it
(`QueuedExecutor::set_collection_windows`, which admits the new partition from
then on); the named models keep the parameters they took in step
9; `replace_knots` on each named motion model (first, so
that targets replaced next already ride the new motion); `replace_targets`, or
`replace_trajectories` for an entry with a trajectory, on each named scene (the
new trajectory knots are on the device when it returns);
`replace_chips(0, chips)` on each named waveform (the new chips are on the
device when it returns, before any stage rebuilds from them); the timeline's
`apply_collection_start`; then every other component's
`apply_collection_start`, the models in the order they were created and
prepared (each after the models it binds), then the stages (a waveform whose parameters
were replaced writes its device tables there, before the stages take its
form). The block list moves to the new epochs (or becomes
the new partition, which `authored_block_count` and `authored_block_at` then
return as well, since the authored partition no longer describes the
collection), the admission count and the push record reset, and real-time pacing restarts on
the next push. An apply failure is returned with the component's name and
latched as the run fault: every later `push`, `step` and `rearm` fails with
the fault's status code, and `close` returns it too.

Output leases on blocks of earlier dwells may be held across the call and
released later.

## Restaging the configured dwell

`Session::restage(update)` applies a `DwellUpdate` to a prepared Session
before its configured collection (dwell 0) runs, without starting the next
collection. It is for a caller that prepares a pipeline before it knows the
first dwell's start or targets, and for one that configures a pipeline
without its targets (cheaper to configure for large target lists) and gives
them as arrays after prepare. The dwell then runs as the same pipeline
configured with those targets, knots and chips at that start would run it,
byte for byte (`session.restage.equivalence`).

- **When.** After prepare and before close, while no block has been pushed
  since prepare and no `rearm` has succeeded. Otherwise `invalid_argument`
  ("restage needs the configured collection with no block pushed"). It may
  be called more than once before the first push; each call stages the
  configured collection anew from the current state, and models it does not
  name keep what an earlier restage gave them. A `rearm` after a restage
  continues from the restaged collection as from the configured one: the
  next collection ID, the IDs moved by $\max(T)$, and a start no earlier
  than the restaged collection's end.
- **What it keeps.** The collection ID, the transmission IDs (so every draw
  keyed by them: noise, Swerling, jitter) and `CollectionStart::dwell` 0.
- **What changes.** The start: `update.start`, or the current collection
  epoch when it is absent. Any epoch in the `Epoch` range is accepted, before
  or after the configured one, since no earlier collection ran. The targets,
  trajectory knots, motion knots, chips and model parameters of `update`, as
  in a re-arm.
- **Two phases.** The same as a re-arm: the Session checks first and changes
  nothing on a refusal, then applies the knots, targets and chips, the
  timeline's and every other component's collection start, and moves the
  block headers with the epoch. Every refusal of a re-arm's check phase
  applies, and every component must implement `ICollectionStart`.
- **The timeline.** The timeline model must also implement
  `ICollectionRestage` ([the timeline restart](#the-timeline-restart));
  otherwise `not_supported`. The timeline's `restage_collection` replaces
  `next_collection` in the check phase.

Every component sees a `CollectionStart` with `dwell` 0, the configured
collection ID and the new epoch, before any of its work ran. The shipped
simulation models and stages (timeline, point scene, Swerling and
forward-scatter RCS, point scattering, antennas, waveform, propagation,
platforms, array, receive effects, and the schedule, scatter, synthesize and
receive stages) take it as they take a re-arm's: they replace their cached
description, or keep nothing from the collection. So do the pulse-compression,
range-Doppler, MTI, CFAR, cluster and beamforming stages and the land-clutter
mechanism. The signal and detection writers refuse it with `not_supported`
("signal writer does not support restage", "detection writer does not support
restage"): a collection start moves their output into `collection-<id>/`, and
the configured dwell's files stay in the output directory.

## What a stage or model implements

`<curf/simulation/interfaces.hpp>`:

```cpp
inline constexpr std::int64_t kUnknownTransmissionIdShift = INT64_MIN;

struct CollectionStart {
  TimelineDescription timeline;  // collection_id and collection_epoch differ, and values the
                                 // re-arm replaced in the timeline's parameters
  std::uint64_t dwell;           // 1 at the first re-arm; the configured collection is dwell 0
  // Every transmission ID minus its configured value: for curf.simulation.timeline the
  // sum of max(T) over the earlier collections (dwell * max(T) while T stays as configured),
  // 0 at a restage; kUnknownTransmissionIdShift when the timeline does not report it, or
  // when its base IDs T are not the configured ones (a replacement changed them).
  std::int64_t transmission_id_shift = kUnknownTransmissionIdShift;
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
| `curf.simulation.stage.schedule`, `curf.simulation.stage.scatter`, `curf.land_clutter.clutter` | Replace the cached `TimelineDescription`. Land clutter keeps its motion reference epoch, so the internal motion continues across dwells; its patches, reflectivity tables and internal motion are built for the carrier at prepare, its receive span for the range gate (`axis0`, sample count and step, look-back) and for the waveform's support, and its automatic patch spacing for the waveform's bandwidth, so its check refuses a new carrier, range gate, or waveform support or bandwidth (`not_supported`); it reads the PRF and the pulse count per block. The schedule stage checks each block against the cached description's window count, and the scatter stage sizes its transmit rows for the planned block shape, not the collection. The scatter stage's check runs its composition checks of the antennas again (a polarized pattern needs an authored receive reference and a scalar pair an H one, bistatic geometry no polarized pattern, diagonal carriers a polarized pattern), since a re-arm may have changed an antenna's mounting. |
| `curf.simulation.stage.synthesize` | Replaces the cached description in the stage and its engine (the carrier, and the transmit loss the engine applies to every path and the direct path), takes the waveform's form again (support, energy and law: a waveform whose parameters were replaced; every block reads the law and the device tables from the form), and marks the physical-FD weights for a new fill. Its check refuses an unconfigured stage; with the direct path, a pattern that has become polarized; a form of another family; outside fast time any change of the form (prepare derives the FD tables, their scale and the noise bandwidth from the support and the energy, the LFM quadrature panels from the slope and bandwidth, and the spectrum work from the chip or step count); with receive history a support origin that changed to before 0 (an unchanged form is not checked again: composition never refused a non-causal pulse, point synthesis does per block); and, for a carrier capacity of `kLargeBatchCarriers` or more without the recurrence scratch (planned at configure only when the look-back pass count was above 0), a collection whose pass count, from the timeline description it starts with and the new form, is above 0 (a count that drops to 0 keeps the direct sum, as a pipeline composed for it does); all `not_supported`. A collection start with the form and the timeline's description unchanged refuses nothing. |
| `curf.simulation.stage.receive` | When the re-arm replaced the parameters of an effect of its chain (the effect's `IParamUpdate::params_revision()` changed), its check describes the chain again from the first such effect, over the description before it; the earlier effects keep theirs and are not described. An effect that refuses the new description (`invalid_argument`, `not_supported` or `work_limit` from its `describe()`) refuses the re-arm with `not_supported` and the effect's message; a `describe()` that fails with another code (a fault such as `out_of_memory` or `internal`) fails the re-arm with that code. Its apply installs those descriptions, so the next blocks' `noise_power` is that of a chain composed with the new parameters. A re-arm that replaced no parameter of the chain describes nothing and keeps the descriptions. |
| `curf.simulation.receiver.phase_error` | Follows the transmission IDs: its table, keyed by the configured IDs, is looked up at each ID minus `transmission_id_shift`, so every phase stays with the same transmission of the collection, as in a pipeline configured with the IDs moved by that amount. Its check refuses `kUnknownTransmissionIdShift` (`not_supported`), which the shipped timeline reports for a collection whose base IDs a parameter replacement changed (another pulse count or other IDs: the table has no phase for them), and a shift that would move an ID out of the positive `int64` range (`invalid_argument`). Host state only. |
| `curf.simulation.scattering.points` | Invalidates its per-window truth snapshot. |
| `curf.dsp_pc_rd.pulse_compression` | Re-reads the waveform samples and rebuilds its matched filter (with its taper) on its stream. |
| `curf.dsp_pc_rd.range_doppler` | Starts the next CPI at the first window; moves a default Doppler time reference to the new collection epoch (an authored `reference_epoch_gps_ns` stays). Its check refuses a CPI that is part way through ("PD range-Doppler re-arm needs a complete CPI"). |
| `curf.signal_io.signal_writer`, `curf.signal_io.detection_writer` | Close the current `frames.jsonl`, publish the finished dwell's `manifest.json` (`"complete":true`) in place of its `manifest.partial`, and write the next dwell, with its own `manifest.partial`, into `collection-<collection_id>/` under `output_dir`. The check refuses the re-arm if that directory exists ([src/simulator/plugins/signal_io.md](../../../reference/simulation/plugins/signal_io.md)), and refuses a restage (`dwell` 0). |

The shipped stages and models without `ICollectionStart`, which make a
pipeline that contains them refuse re-arm, are listed in
[Simulation architecture](../../../explanation/simulation/architecture.md#limits).

## Replaceable parameters

```cpp
struct Params;  // <curf/simulator/config/schema.hpp>

class IParamUpdate {
 public:
  virtual ~IParamUpdate();
  virtual Status check_params(const Params& params) const noexcept = 0;
  virtual Status replace_params(const Params& params) noexcept = 0;
  virtual std::uint64_t params_revision() const noexcept = 0;
};

class IStageDescriptionUpdate {  // <curf/simulator/runtime/capacity.hpp>
 public:
  virtual ~IStageDescriptionUpdate();
  virtual const SignalDescription* staged_description(std::size_t port) const noexcept = 0;
};

class IParamUpdateStage {  // <curf/simulator/runtime/capacity.hpp>
 public:
  virtual ~IParamUpdateStage();
};

class IParamUpdateModel {  // <curf/simulation/interfaces.hpp>
 public:
  virtual ~IParamUpdateModel();
};
```

A model with parameters it can change without new device memory implements
`IParamUpdate` (`<curf/simulation/interfaces.hpp>`) next to
`ICollectionStart`. A `DwellParams` entry carries the model's whole parameter
object, as it would be configured under `models:`; the Session normalizes it
against the type's schema as configuration did (defaults filled in), so both
calls see what the constructor would see.

- `check_params` changes nothing. It refuses with `invalid_argument` what the
  model's construction refuses, and with `not_supported` a change it cannot
  make in place: a difference from the current parameters outside the values
  it documents as replaceable. It may allocate host memory, for example to
  construct a candidate and compare it.
- `replace_params` leaves the model equal to one constructed from the new
  parameters (and given the same state it took after construction, such as a
  loaded antenna table). It accepts exactly what `check_params` accepts, does
  not allocate device memory or run device work, and changes nothing on a
  refusal.
- The Session calls `replace_params` in the check phase, after every entry was
  checked, so that the other components' `check_collection_start` see the new
  values; on a later refusal it calls `replace_params` with the parameters the
  model had, which the model accepts. A failure to restore is latched as the
  run fault (with its own message; the refusal returned keeps its own). Both
  calls run on a quiescent pipeline, on the caller's thread, and read the
  parameter tree only during the call. The shipped models' restore builds a
  candidate from the parameters on the host (the timeline's and the
  waveform's), so it cannot fail except when host memory runs out.
- `params_revision` identifies the parameters the model holds: it differs
  from an earlier value whenever `replace_params` has since given the model
  other parameters, and may equal it again after a restore (a count of the
  successful calls qualifies; the gain returns the bits of its value, so a
  restored gain describes nothing again). A stage that derived something from
  the model compares it with the value it derived at.

| Model | Replaceable in place | Refused with `not_supported` |
| --- | --- | --- |
| `curf.simulation.antenna.isotropic`, `.analytic`, `.polarized`, `.table` (`src/simulator/plugins/simulation/radio/antenna.cpp`) | `pattern_to_body`. The field kernel takes the host profile by value at each call; a table keeps the grid it loaded. A mounting that tilts an analytic pattern makes it report `kAntennaPolarized`, which the scatter and synthesize stages check again (above). A table is compared without building a grid or reading its file: its node counts, its `table_path` string (the file is not read again), or its inline grid value by value. | Any other difference: gain, family, widths or exponents, polarization, the table's settings, node counts, `table_path` or inline grid |
| `curf.simulation.receiver.gain` (`src/simulator/plugins/simulation/receiver/effects.cpp`) | `gain`. The kernel takes the coefficient by value at each call; the receive stage describes the chain again from the gain, so the noise power after it, and what derives from it, follows. | Nothing (a gain the effect refuses is `invalid_argument`) |
| `curf.simulation.timeline` (`src/simulator/plugins/simulation/radio/timeline.cpp`, `timeline_params.cpp`), fast time only | `carrier_hz`, `peak_power_w` and `tx_loss`. The transmit rows read them per block; the description carries the carrier and the loss to every component's collection start (the scatter and synthesize stages' cached descriptions and the synthesis engine's transmit loss). With generated timing (`timing`) without fill pulses or look-back, before and after, also the receive layout: the pulse count, the PRF or PRI pattern and mode, the start time, the jitter bound and seed, the transmission IDs (listed or `first_transmission_id`) and `axis0` (the range gate start). The layout is held pending (host tables reserved for it): queries keep answering for the current collection, the next staged collection (re-arm or restage) is laid out with it, each pulse time and jitter draw as a timeline constructed with it and that collection's identity has them, and its collection start commits it. The description then carries the new window count (`planned_windows`), `axis0` and pulse interval; a new window count needs the Session's re-planned blocks (check phase, step 14). `epoch_gps_ns`, `collection_id` and `transmission_id_offset` are the collection's identity: the check ignores them and the replacement keeps the identity the timeline has, which only `next_collection` and `restage_collection` change. | Any other difference: the domain (and any stepped-FD or dechirped timeline), the sample count and axis step, fills and look-back (and any timing change of a timeline with them), explicit `pulse_times_s` and their IDs, `first_window`, the receiver, transmitter and phase-reference IDs, the receive Jones reference, the geometry |
| `curf.simulation.waveform.pulsed` (`src/simulator/plugins/simulation/radio/waveform.cpp`, `waveform_params.cpp`) | Every parameter of the configured family whose tables keep their size: LFM `duration` and `bandwidth`; Gaussian `sigma` and `support_sigma`; rectangular `duration` and `support_origin`; for the codes (`barker13`, `phase_code`, `barker`, `polyphase`) `chip_duration`, `support_origin`, the `chips`, `chip_count`, `code` and `sequence_index`, a code of up to `chip_capacity` chips (default: the configured count); stepped-FM `sample_rate_hz`, `step_duration_s`, `frequency_step_hz`, `start_frequency_hz` and `frequency_offset_hz` with the configured `num_steps`; `maximum_setup_bytes` (the candidate is checked against it as construction checks it). Ideal FD takes `pulse_energy` as a replacement, but the synthesize stage refuses any form change outside fast time, so an ideal-FD pipeline cannot run it. `replace_params` installs the new host state (law, description, chips, edges, step tables) at once, so the other components' checks see the new form; its own `apply_collection_start` writes the device tables (within the table reserved at prepare: `chip_capacity` chips and `chip_capacity` + 1 edges, or the configured steps) and waits. A named code generated from the same inputs is copied, not generated again. The state before the first replacement since the last collection start is kept, so the restore after a refusal returns it exactly, chips that `DwellChips` replaced included. | Another family, another `chip_capacity` (an entry without it keeps the reserved one), a stepped-FM `num_steps` change (`not_supported`); an entry without `chip_capacity` (or with the reserved one) whose code has more chips than the reserved `chip_capacity` (`work_limit`, "waveform chip count exceeds its chip_capacity"); an entry whose own `chip_capacity` is below its code (`invalid_argument`, "waveform chip_capacity must hold the code's chips and fit int32", from construction) |

Two consequences of how the checks compare:

- A table antenna's entry is checked without building its grid or reading its
  file. The checks of the table's settings (gain, reference frequency, node
  count bounds, which grid keys go together) refuse as construction does, with
  `invalid_argument`. A grid is only compared: an inline grid that differs from
  the loaded one, or node counts or a `table_path` that differ, are refused with
  `not_supported` even when construction would refuse them with
  `invalid_argument` (an unsorted axis, a field of the wrong size, a file that
  cannot be read); an unchanged `table_path` is accepted without reading the
  file again.
- A waveform's new parameters take effect in its host state at
  `replace_params` (the form that `IWaveform::form` returns, which the
  synthesize stage and land clutter check in their collection start), and on
  the device at its own collection start. Between the two, no block runs.
- A timeline's new receive layout takes effect at the collection start, not
  at `replace_params`: between the two the timeline answers every query for
  the collection that just ran (its end, which the overlap rule reads, among
  them). A restore that gives it the parameters of its current layout drops
  the pending one, so a refused re-arm leaves it exactly as before.
- A timeline entry is checked by constructing a candidate timeline from the
  whole entry, its identity fields included. The check then ignores
  `epoch_gps_ns`, `collection_id` and `transmission_id_offset`, but an identity
  that construction refuses (a `transmission_id_offset` that makes the
  transmission IDs overflow, say) still refuses the entry with
  `invalid_argument` and the constructor's message.

A stage whose published `SignalBlock` descriptions follow its bound models
implements `IStageDescriptionUpdate` (`curf.simulation.stage.receive` does):
its `check_collection_start` derives the descriptions after the re-arm, and
`staged_description` returns the one an output would publish. A consuming
stage keeps the description it was composed with (the block writer and the
SAR stages compare each block's `noise_power` with it), so the Session refuses
a re-arm that would change a consumed description. A receive stage whose
output only the caller pulls, as in `curf::Simulator`'s pipeline, takes a
new gain in place.

What describing the chain again meets: only the changed effect and the
effects after it are described again; the effects before it are not called.
An effect after it sees the new input. A refused re-arm restores the changed
effect's parameters; if its `params_revision()` does not return to its earlier
value, the next collection start describes the chain again from it with the
restored parameters. An effect that may follow an effect with replaceable
parameters therefore accepts a second `describe()` of another input, or
refuses it (then a parameter change before it is refused in place), and keeps
nothing that a later `apply()` reads from a `describe()` whose re-arm was
refused ([IReceiverEffect](../../../../include/curf/simulation/interfaces.hpp)). The thermal noise and filter effects accept another
description with the same noise statistics and sample rate. The receiver
hardware ADC resolves its step from the noise at its input (`noise_lsb`,
`headroom_db`) and refuses a second, different step, since one ADC model
bound to two streams would need two steps: a new gain before such an ADC is
refused in place ("adc: applied to two streams that resolve different
steps"), and only an ADC of fixed full scale (`full_scale_sqrt_w`) keeps its
step and takes it.

### Stages and parameter replacement

A parameter entry changes a model, and through the timeline possibly the
`TimelineDescription`, under stages that were composed and prepared with the
old values. A stage that derived something from them at composition or at
prepare would run on with stale values: the range-Doppler stage's velocity
axis comes from the carrier at composition (and its consumers copy that axis),
and the beamforming stage bakes the carrier into steering weights uploaded at
prepare. The Session therefore accepts an update with any `DwellParams` entry
only when every stage of the pipeline implements the marker
`IParamUpdateStage`; otherwise it refuses with `not_supported` ("<stage>:
re-arm params need a stage that follows parameter replacement", the first
stage in pipeline order without it), in step 4 of the check phase, before any
entry is looked up and before any model takes new parameters. An update
without parameter entries does not consult the marker, so every pipeline that
re-arms without parameters re-arms as before.

A stage author implements `IParamUpdateStage` only when the stage keeps
nothing derived from a model's parameters or from the timeline description
across a collection start: every such value (a carrier, a pulse interval, a
transmit loss, a noise power, a filter, a weight, an axis) is derived again
in its `check_collection_start` / `apply_collection_start` from the models as
they are after the replacement, or read from them per block, and nothing it
derived at composition or prepare survives a replacement. A stage that
published such a value at composition (a port's `SignalDescription` that
another stage consumes, or `MapAxes`) cannot make that promise, unless it
also refuses a change of it at the collection start, as the receive stage does
for a consumed description (`IStageDescriptionUpdate`).

Models have the same opt-in, `IParamUpdateModel`: after the stages, the Session
refuses an update with any `DwellParams` entry unless every model implements
it ("<model>: re-arm params need a model that follows parameter replacement",
the first model in configuration order without it). A model author implements
it only when the model keeps no value derived from another model's parameters
or from the timeline description across a collection start: it reads such
values per block or per query, derives them again in its
`apply_collection_start`, or refuses the changes it cannot follow in its
`check_collection_start` (land clutter implements the marker and refuses a new
carrier, range gate or waveform support). Nothing inherits the marker,
`CollectionIndependent` included: a model names it in its own base list, so a
model whose author has not considered parameter replacement refuses it and
does not run on stale values. The marker records that decision; it does not
check it. Every shipped model that implements `ICollectionStart` implements
`IParamUpdateModel`.

| Stage | `IParamUpdateStage` |
| --- | --- |
| `curf.simulation.stage.schedule`, `.scatter`, `.synthesize`, `.receive` | Yes: they re-read the timeline description and their bound models at each collection start (above). The pulse interval, the window count and `axis0` are read per block or from the cached description: the window rows give each block's sample delay (`SC0`) to synthesis, STC, gates and blanks; the stages' buffers are sized for the planned block shape, not the collection; only echo history (fills and look-back, which the timeline does not replace) derives a pass count from the pulse interval. Of the waveform, only the synthesize stage reads anything: its family (the recurrence and the scratch, fixed: a family change is refused), and its form, taken again at each collection start; the scatter and schedule stages, the receive chain and its noise power do not depend on the waveform in fast time. |
| Every other shipped stage (pulse compression, range-Doppler, CFAR, clustering, MTI, beamforming, the writers, ...) | No: a pipeline with any of them refuses parameter entries. |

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
([simulation](../../../reference/simulation/plugins/simulation.md)).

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
[simulation](../../../reference/simulation/plugins/simulation.md#curfsimulationscenepoints)). They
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
[simulation](../../../reference/simulation/plugins/simulation.md#curfsimulationscenepoints)): a query
outside the first and last knot fails the block with `not_supported` ("point
scene trajectory query is outside coverage").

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
  becomes $t + O + S_k$ for dwell $k$, where $T$ is the authored IDs, $O$ the
  timeline's `transmission_id_offset` (default 0) and the shift $S_k$ the sum
  of $\max(T_j)$ over the earlier dwells $j < k$, with $T_j$ the authored IDs
  dwell $j$ ran with: $k \cdot \max(T)$ while they stay as configured, and
  after a replacement that changed them (another pulse count or other IDs)
  the running sum, so the IDs of different dwells are disjoint and keyed
  random draws do not repeat. An overflow of the ID or collection range
  returns `work_limit`. `CollectionStart::transmission_id_shift` reports
  $S_k$ while the dwell's authored IDs are the configured ones, and
  `kUnknownTransmissionIdShift` otherwise.
- **Pulse times.** Keep their offsets from the epoch. With PD jitter, the
  jitter is redrawn from the new collection and transmission IDs, as a fresh
  run of that collection would draw it.
- **Everything else** in the `TimelineDescription` stays as configured, or as
  the timeline's replaced parameters set it (`carrier_hz`, `tx_loss`, and with
  a replaced layout `planned_windows`, `axis0`, `uniform_pri` and `pri_s`); a
  restart that would change it otherwise (a redrawn jitter that changes the
  pulse interval) is refused.

Its `check_collection_start` refuses a `CollectionStart` that differs from the
staged one ("timeline collection start differs from its staged restart").

```cpp
class ICollectionRestage {
 public:
  virtual ~ICollectionRestage();
  virtual Status restage_collection(const Epoch* start, CollectionStart& out) noexcept = 0;
};
```

A timeline that `Session::restage` can stage again implements
`ICollectionRestage` next to `ICollectionTimeline`, as an optional interface
found by `dynamic_cast`, so a timeline without it keeps its vtable and only
`restage` is refused. `restage_collection` fills `out` as `next_collection`
does and changes nothing a query can see; the timeline's
`apply_collection_start` commits it, and a later `restage_collection` or
`next_collection` call replaces an uncommitted one.
`curf.simulation.timeline` shares the staging with `next_collection`:

- **Epoch.** `*start`, or the current collection epoch when `start` is null;
  no overlap rule.
- **Collection ID, dwell and transmission IDs.** Unchanged: $T + O$ for the
  configured collection (`transmission_id_shift` 0), or the replaced
  authored IDs plus $O$ when the restage carries a new layout
  (`transmission_id_shift` then `kUnknownTransmissionIdShift` if they differ
  from the configured ones).
- **Pulse times.** Their offsets from the epoch; PD jitter is drawn again from
  the same collection and transmission IDs, so it is the configured
  collection's.
- **Which collection.** Only the configured one: after a re-arm committed a
  later collection, `restage_collection` refuses with `invalid_argument`
  ("timeline restage supports the configured collection only"). The Session
  refuses that case first.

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
  dwells keeps a running offset $O_{k+1} = O_k + \max(T_k)$, so no ID repeats;
  a timeline re-armed with replaced timing keeps the same running sum
  (`session.timing.count`, `session.timing.shift`).

With the same epoch, such a timeline answers every query as the timeline of
the re-armed sequence at that dwell: collection ID, IDs, jitter (drawn from
the collection ID, the seed and each transmission ID) and window times, and
the Swerling and noise draws keyed by them. Configuring the IDs $T + k
\max(T)$ explicitly gives the same first collection, but a re-arm then steps
by the largest of those IDs instead of $\max(T)$. `CollectionStart::dwell`
counts the re-arms of the Session, from 1, in either case.

## What may change between collections

| Changes | How |
| --- | --- |
| Start epoch | `DwellUpdate::start`, at or after the end of the current collection. |
| Collection ID, transmission IDs, jittered pulse times, block epochs | Automatically, as above. |
| Point targets of an `IPointScene` | `DwellTargets`: the new list replaces the scene's dynamic points, anchored at `anchor`. For `curf.simulation.scene.points` the count must not exceed `target_capacity` (default: the configured target count), and every target must have finite position, velocity and coefficient, a finite nonnegative RCS and a fluctuation model 0 to 4. |
| Trajectory targets of a trajectory scene | `DwellTargets` with `trajectory`: the targets and their knots on a new shared grid replace the scene's, up to `target_capacity` targets and `trajectory.knot_capacity` knots, with the checks of its configuration; `anchor` is ignored. An empty list empties the scene. A scene not named keeps its targets and knots. |
| Knots of a sampled motion model (a platform or a target body) | `DwellMotion`: replaces the knots of a `curf.simulation.platform.sampled` model, up to its `knot_capacity`, with the checks of its construction. A model not named keeps its knots. |
| Replaceable model parameters | `DwellParams`: an antenna's `pattern_to_body`, a receiver gain, the timeline's `carrier_hz`, `peak_power_w` and `tx_loss`, and, for generated timing without fills or look-back, its pulse count, PRF or PRI pattern, jitter, transmission IDs and `axis0`, and a pulsed waveform's parameters within its family (a code of up to `chip_capacity` chips) ([replaceable parameters](#replaceable-parameters)), in a pipeline whose every stage implements `IParamUpdateStage` ([stages and parameter replacement](#stages-and-parameter-replacement)). A model not named keeps its parameters. A new pulse count changes the number of blocks (step 14), not their shape. |
| Phase code of a pulsed waveform | `DwellChips`: replaces the chips of waveform ID 0 of a phase-coded `curf.simulation.waveform.pulsed` (`barker13`, `barker`, `polyphase` or `phase_code`). The count must equal the current chip count (the configured one, or that of parameters a re-arm replaced); every chip must be finite with unit magnitude. Only the values change; family, count, timing, support and energy stay. A code of another count goes in a `DwellParams` entry. A waveform not named keeps its current code. |
| Swerling 1 and 3 amplitudes | Drawn again because the collection ID changed ([Conventions](../../../reference/simulation/conventions.md#random-numbers-seeds-and-run-identity)). |

Everything else stays fixed: the graph, every other parameter, every capacity and
budget, the block shape, and, without a timeline entry that replaces them, the
number of blocks, the number of windows, the PRI and the sample axis. A change
to any of these needs a new Session.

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
| A waveform named by both chips and params in one update | `invalid_argument` | `re-arm chips and params name the same waveform` |
| A chip not finite, or not of unit magnitude | `invalid_argument` | `replacement chips must be finite` / `phase-code chips must have unit magnitude` |
| A waveform that is not phase-coded (for example LFM) | `not_supported` | `chip replacement needs a phase-coded waveform` |
| A waveform that keeps the `IWaveform` default | `not_supported` | `waveform does not support chip replacement` |
| A PD range-Doppler CPI part way through | `invalid_argument` | `PD range-Doppler re-arm needs a complete CPI` |
| A writer's `collection-<id>/` directory already exists | `invalid_argument` | `writer collection directory already exists` |
| A `DwellTargets`, `DwellChips` or `DwellMotion` entry with a name over 127 bytes or a null pointer with a nonzero size | `invalid_argument` | `re-arm target entry is invalid` / `re-arm chip entry is invalid` / `re-arm motion entry is invalid` |
| Moved block epochs outside the `int64` nanosecond range | `invalid_argument` | `re-arm block epochs exceed the Epoch range` |
| Collection or transmission IDs would overflow | `work_limit` | `timeline collection or transmission IDs overflow` |
| Pulse compression: current device differs from its stream's, or its stream is capturing | `invalid_argument` / `not_supported` | `PC/RD current CUDA device differs` / `PC/RD capture support is pending` |
| Parameters for an unknown model name, a model without `IParamUpdate`, or the same model twice | `invalid_argument` | `re-arm params name no model '<name>'` / `re-arm params need a model with replaceable parameters` / `re-arm params repeat this model` |
| Parameters the model's schema refuses | the schema's code | `<name>: re-arm params<path>: <message>` |
| Parameters the model's construction refuses | `invalid_argument` | the model's message |
| A change the model cannot make in place | `not_supported` | `antenna parameters other than pattern_to_body change by a rebuild` / `timeline parameters other than carrier_hz, peak_power_w, tx_loss, axis0 and the pulse timing of generated timing without fill pulses or look-back change by a rebuild` / `timeline parameters change in place on a fast-time timeline only` / `a waveform family change needs a rebuild` / `a waveform chip_capacity change needs a rebuild` / `a stepped-FM step count change needs a rebuild` |
| A waveform entry without `chip_capacity` (or with the reserved one) whose code is longer than the reserved `chip_capacity` | `work_limit` | `waveform chip count exceeds its chip_capacity` |
| A waveform entry whose own `chip_capacity` is below its code's length (the model cannot be constructed from it, whatever the reserved capacity) | `invalid_argument` | `waveform chip_capacity must hold the code's chips and fit int32` |
| A waveform form the synthesize stage cannot follow | `not_supported` | `synthesis is composed for the waveform family it was bound with` / `the waveform's form changes in place in fast time only` (any change of the form's support, energy, bandwidth or law outside fast time) / `PD history requires a causal waveform` (with look-back, a support origin that changed to below 0) / `synthesis's look-back scratch is planned for the waveform support it was composed with` (with look-back and a large batch, a collection whose pass count, from its own timeline and the new form, is above 0 when the pipeline was composed without the recurrence scratch) |
| A new window count without a memory plan's partition of the whole collection (authored blocks, authored release offsets, blocks covering part of the timeline), with a stage that cannot be repartitioned, more blocks than the plan's `maximum_blocks`, a declared `natural_unit_windows` other than the new count, or a last block whose model workspace does not fit | `not_supported` | `<timeline>: re-arm would change the collection's window count: ` followed by `only a memory plan's partition of the whole collection follows it; authored blocks keep their windows` / `a stage that cannot be repartitioned keeps the planned window count` / `the collection needs more blocks than the plan allows` / `the declared natural unit does not fit the collection` / `a model's workspace does not fit the collection's final block` |
| A new carrier, a new range gate, or a waveform of another support or bandwidth, with land clutter | `not_supported` | `land clutter is built for the carrier it was prepared with` / `land clutter's receive span is built for the range gate it was prepared with` / `land clutter is built for the waveform support and bandwidth it was prepared with` |
| A phase error with a timeline that does not report its ID shift, or IDs moved out of range | `not_supported` / `invalid_argument` | `receiver phase error follows the transmission IDs, which this timeline's collection start does not report` / `receiver phase error IDs leave the transmission-ID range` |
| A `DwellParams` entry with a name over 127 bytes or a null pointer with a nonzero size | `invalid_argument` | `re-arm parameter entry is invalid` |
| Any `DwellParams` entry with a stage that does not implement `IParamUpdateStage` (any stage but the four simulation stages) | `not_supported` | `<stage>: re-arm params need a stage that follows parameter replacement` |
| Any `DwellParams` entry with a model that does not implement `IParamUpdateModel` (no shipped model that re-arms; a plug-in model that has not declared it) | `not_supported` | `<model>: re-arm params need a model that follows parameter replacement` |
| A receive effect that refuses the chain's new description (an ADC whose step would move) | `not_supported` | the effect's message, such as `adc: applied to two streams that resolve different steps` |
| A changed description that another stage consumes, or one that is absent after the re-arm (`staged_description` returns null) | `not_supported` | `<stage>: re-arm would change the signal description that <consumer> consumes` |
| A steered antenna that becomes polarized: with the direct path, without an authored receive reference, in bistatic geometry | `not_supported` / `invalid_argument` | `the direct path needs scalar tx_pattern and rx_pattern antennas` / `a polarized tx_antenna or rx_antenna needs an authored nominal receive reference` / `bistatic geometry does not support a polarized tx_antenna or rx_antenna yet` |
| Another Session call in progress | `work_limit` | `another Session call is active` |
| `restage` before `prepare`, or after `close` | `invalid_argument` | `restage needs a prepared, open Session` |
| `restage` after a block was pushed or after a re-arm | `invalid_argument` | `restage needs the configured collection with no block pushed` |
| `restage` with a timeline that does not implement `ICollectionRestage` | `not_supported` | `<timeline name>: restage needs a timeline model that restages its collection` |
| `restage` of a pipeline with a signal or detection writer | `not_supported` | `signal writer does not support restage` / `detection writer does not support restage` |

`IPointScene::check_targets` / `replace_targets` and `IWaveform::check_chips`
/ `replace_chips` have default implementations that return `not_supported`
("point scene is not mutable", "waveform does not support chip replacement").
A custom scene or waveform that should accept re-arm updates overrides both of
its pair; `check_*` must not change state, and `replace_*` must accept exactly
what `check_*` accepts.
