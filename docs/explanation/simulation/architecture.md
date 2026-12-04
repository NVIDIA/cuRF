<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Architecture

The [native callable architecture](../components.md) separates coordinates,
signal processing, I/O and simulation from the optional simulator described on this page.

cuRF runs a radar simulation and its signal processing as a directed graph
of **stages** that pass versioned **contract** records to each other. Stages
call **models** for physics they do not implement themselves. A pipeline
document, a YAML file or a tree that a C++ program builds
([pipeline from code](../../how-to/simulation/pipeline-from-code.md)), names the stages,
the models, how they connect and how the run executes. The
runtime loads the plug-ins that implement those types, builds the graph,
plans memory, and runs the graph one block of receive windows at a time on one
CUDA device.

This page covers the chain from a scenario file to detections and images, the
runtime parts, what a stage and a model are, and which parts you can replace.
Field-level definitions are in [Data contracts](../../reference/simulation/contracts.md); frames, units and
sign conventions are in [Conventions](../../reference/simulation/conventions.md).

## From scenario file to output

```mermaid
flowchart LR
  S["scenario YAML<br/>curf: {scenario: 1}"] -->|"scenario::expand"| P["pipeline YAML<br/>curf: {schema: 1}"]
  P -->|"Composition::configure_yaml"| G["sealed Pipeline"]
  G -->|"RunContextOwner"| RC["run context"] --> PREP
  G --> PREP["prepare: executor, memory plan,<br/>model and stage prepare"]
  PREP --> SCH

  subgraph sim ["simulation (plug-in simulation)"]
    SCH["curf.simulation.stage.schedule"] -->|"PulseBlock (1)"| SCA["curf.simulation.stage.scatter"]
    SCA -->|"CarrierBatch (2)"| SYN["curf.simulation.stage.synthesize"]
    SCH -->|"PulseBlock (1)"| SYN
    SYN -->|"SignalBlock (3)"| REC["curf.simulation.stage.receive"]
    SCH -->|"PulseBlock (1)"| REC
  end

  REC -->|"SignalBlock (3)"| PC["curf.dsp_pc_rd.pulse_compression"]
  PC -->|"PulseArrayBlock (9)"| RD["curf.dsp_pc_rd.range_doppler"]
  PC -.->|"PulseArrayBlock (9)"| BFP["curf.dsp_beamforming.beamforming"]
  BFP -.->|"PulseArrayBlock (9)"| RD
  REC -->|"SignalBlock (3)"| RF["curf.dsp_fmcw_fft.range_fft"]
  RF -->|"PulseArrayBlock (9)"| DF["curf.dsp_fmcw_fft.doppler_fft"]
  RF -.->|"PulseArrayBlock (9)"| BF["curf.dsp_beamforming.beamforming"]
  BF -.->|"PulseArrayBlock (9)"| DF
  RD -->|"DetectionMapBlock (10)"| CF["curf.dsp_cfar.cfar"]
  DF -->|"DetectionMapBlock (10)"| CF
  CF -->|"DetectionMapBlock (10)"| CL["curf.dsp_cluster.detection_cluster"]
  CF -->|"DetectionMapBlock (10)"| DW["curf.signal_io.detection_writer"]
  CL -->|"DetectionClustersBlock (11)"| OUT["reported outputs"]
  REC -->|"SignalBlock (3)"| SAR["curf.simulation.sar.image / image_td"]
  SAR -->|"ComplexRasterBlock (6)"| BW["curf.simulation.io.block_writer"]
  REC -->|"SignalBlock (3)"| SW["curf.signal_io.signal_writer"]
```

The numbers in parentheses are contract IDs. Dotted edges are the optional
beamforming path, which replaces the direct edge beside it. The PD branch, the FMCW branch
and the SAR branch are alternatives: one pipeline normally holds one of them,
although a pipeline may hold several independent chains. The diagram shows the
graphs that scenario expansion builds; a hand-written pipeline config can
connect any output to any input of the same contract ID and version.

### 1. Scenario file

A scenario (`curf: {scenario: 1}`) describes one point-target radar in a
short form: `mode` (`pd`, `fmcw` or `sar`), `domain` (`td`, or `fd` for `sar`
only), scene, platform, radar, processing and output. `curf-run` detects a
scenario by its `curf.scenario` key and expands it with
`curf::scenario::expand` (`src/simulator/scenario/src/expand.cpp`) into a pipeline
config. `--set PATH=VALUE` edits the scenario before expansion. The run
identity (`run_id`, `scenario_id`, `scene_version`) is 1, 1, 1; `--expand OUT`
writes the expansion and exits. A relative
`output.dir` is resolved against the working directory at expansion. The scenario keys are in
[Scenario reference](../../reference/simulation/scenario.md).

Expansion always builds the four simulation stages (schedule, scatter,
synthesize, receive), plus a second `curf.signal_io.signal_writer` on the
synthesis output when `output.incident` is true, and then the mode's
processing graph (`src/simulator/scenario/src/pd.cpp`, `fmcw.cpp`, `sar.cpp`):

| Mode | Processing stages added | Final outputs |
| --- | --- | --- |
| `pd` | `curf.dsp_pc_rd.pulse_compression`, `curf.dsp_beamforming.beamforming` (only with `radar.array`), `curf.dsp_pc_rd.range_doppler`, `curf.dsp_cfar.cfar`, `curf.signal_io.detection_writer`, `curf.signal_io.signal_writer` | detection maps, raw IQ files |
| `fmcw` | `curf.dsp_fmcw_fft.range_fft`, `curf.dsp_beamforming.beamforming` (only with `radar.array`), `curf.dsp_fmcw_fft.doppler_fft`, `curf.dsp_cfar.cfar`, `curf.signal_io.detection_writer`, `curf.signal_io.signal_writer` | detection maps, raw IQ files |
| `sar` | `curf.simulation.sar.image` (`fd`) or `curf.simulation.sar.image_td` (`td`), `curf.simulation.io.block_writer` | complex image, raw block files |

The expanded config splits the pulses into blocks of the scenario's
`execution.pulses_per_block` (default: all pulses, at most 512 for `pd` and in every mode with meshes, at most 16 with sea clutter) and
adds `execution.memory_plan` with `pulses_per_block` and `maximum_windows`
set to that block size, merged with the planner keys authored under the
scenario's `execution.memory_plan`. Blocks author no transmit count: the runtime
takes each block's transmit rows from the timeline, which with
`radar.history_pulses` or `radar.ramp.history_ramps` above 0 are more than its
windows (`add_execution` in
`src/simulator/scenario/src/execution.cpp`, `parse_execution` in
`src/simulator/scenario/src/parse.cpp`). The expansion sets `truth_enabled: false`,
`blocks_in_flight: 1` and `cuda_graphs: false`, then copies the scenario's
authored `pacing`, `blocks_in_flight`, `cuda_graphs`, `graph_cache_entries`,
`graph_max_nodes`, `host_queue_depth`, `completed_queue_depth`,
`host_memory_budget` and `replay_rate_hz` over them. The expansions of
`examples/simulation/scenarios/pulse-doppler/receiver-hardware/hardware.yaml`,
`examples/simulation/scenarios/fmcw/point-target/fmcw-scenario.yaml` and
`examples/simulation/scenarios/sar/spotlight/config/sar-fd-scenario.yaml`
were checked against this.

### 2. Pipeline config

A pipeline config (`curf: {schema: 1}`) accepts six top-level keys and no
others: `curf`, `plugins`, `models`, `stages`, `flows`, `execution`.
`curf`, `stages` and `execution` are required.

- `models.<name>`: `type` (a registered model type), `params`, and `models`
  for a model that binds other models.
- `stages.<name>`: `type`, `params`, `models` (slot name to model name, or a
  list of names for a repeated slot), `stream` (an index below
  `execution.stream_capacity`) and `capacity` (output capacities for a stage
  that does not derive them, and input capacities for Session inputs).
- `flows`: a list of `[producer.output_port, consumer.input_port]` pairs.
- `execution`: run identity, device, pool budgets, the block list, reported
  outputs, pacing, queueing, CUDA graphs, truth and the memory plan.

Every key is listed in [Scenario reference](../../reference/simulation/scenario.md). The
command line is in [CLI reference](../../reference/simulation/cli.md). A C++ program can
give the same document as an in-memory tree of SI values instead of YAML text
([pipeline from code](../../how-to/simulation/pipeline-from-code.md)).

### 3. Composition (`configure_yaml`)

`curf::Composition::configure_yaml` (`src/simulator/runtime/composer/composer.cpp`)
builds a sealed pipeline in this order. The first failure stops it and reports
a JSON path such as `$.stages.scatter.models.tx_antenna`.

1. Parse the YAML and apply each `--set` override.
2. Load the plug-ins listed under `plugins:`.
3. Read `execution` (stream count, truth policy, pacing, memory plan, blocks).
4. Read `models`: resolve each type in the registry, normalize its `params`
   against the type's schema (unit conversion to SI, defaults, ranges), and
   bind each model's own slots. Model binding cycles are refused.
5. Read `stages`: resolve each type, normalize `params`, bind its model slots,
   read authored capacities. A model that no stage or model binds is refused
   ("named model is unused").
6. Read `flows`: both ends must exist and carry the same contract ID and
   version; an input takes at most one flow; every required input is
   connected; the graph has no cycle.
7. Create every model through its factory, in an order where each model comes
   after the models it binds, and call `IModelBinder::bind` on models that
   declare slots. Then create every stage.
8. Derive capacities: in topological order, ask each stage that implements
   `IStageCapacity` for its output tensor capacities, given its params, its
   bound models, the largest block and its inputs' capacities. A stage that
   does not implement it must have an authored `capacity.outputs` entry for
   every output; a stage that does must not. The stage type's registration
   declares `derives_capacity`, and a created stage whose declaration
   disagrees with whether it implements `IStageCapacity` is refused at
   `$.stages.<name>.type`.
9. Construct a `Pipeline`: add the models, add the stages with their
   attachments and capacities, connect the flows, expose Session inputs, seal.

`Composition::configure` and `Session::configure` run the same steps from a
`Params` tree with no YAML processing. Step 1 is a schema-free copy of the
tree (`config::copy_params`), with no overrides, and steps 4 and 5 check each
`params` with `config::normalize_params`, which takes SI numbers only and
refuses unit strings and `{value, unit}` maps. The error paths and failure
origins are those of `configure_yaml`. An owner accepts one configuration,
from either entry, and any failure closes it
([pipeline from code](../../how-to/simulation/pipeline-from-code.md#configuring-and-its-refusals)).

`curf-run FILE --validate` runs these steps, builds the run context
(checking that every block has one identity), and then `Composition::check` (`Session::check` with `--overlap`):
`Pipeline::check_configuration` calls `IStage::configure` on every stage in
node order and checks the metadata configure must keep, on the host only. It
uses no CUDA device, allocates no device memory and creates no file or
directory; the checked composition is closed afterwards and cannot be
prepared. On success it prints `{"valid":true}`. A parameter that violates the
type's schema, or that a factory, binder or stage `configure` refuses, is
reported. A `configure` refusal reads
`$.stages.<name>: stage <name> (<type>) refused its configuration: <message>`
and exits 2. `--validate` does not prepare models or stages, does not plan
memory, does not check the pool budgets and does not check output directory
permissions; a pipeline that passes it can still fail at prepare, for example
on a memory plan that does not fit the budgets. With `execution.memory_plan`,
composition refuses a stage that has no planning contract, by name and type:
`examples/simulation/scenarios/pulse-doppler/point-target/config/pd.yaml` with an
`curf.dsp_mti.mti` stage named `mti` and `--set
"execution.memory_plan={pulses_per_block: 32}"` fails `--validate` with
`$.stages.mti: stage mti (curf.dsp_mti.mti) has no memory planning contract and
cannot be used with execution.memory_plan` (ctest
`curf_run.planning_contract`).

### 4. Preparation

`Composition::prepare` creates the executor and prepares the run
(`prepare_impl` in `src/simulator/runtime/executor/pipeline.cpp`). The steps are:

- **Configure:** call `IStage::configure(params, bindings)` on every stage,
  then check that the stage's reported metadata (ports, slots, capabilities,
  workspace) did not change.
- **Resources:** create `stream_capacity` CUDA streams and three memory pools
  (device, pinned host, host) capped by `device_budget_bytes`,
  `pinned_budget_bytes` and `host_budget_bytes`.
- **Outputs:** allocate every output tensor, host-copy target and stage
  workspace for each block slot.
- **Models:** prepare every model once, each after the models it binds.
- **Stages:** prepare every stage once (`IStage::prepare(RunContext)`).
- **Seal:** wait for all setup work, seal the allocator and start the host
  worker thread if any stage is a host stage.

Without a memory plan the order is resources, outputs (from the authored and
derived capacities), configure, models, stages, seal. With
`execution.memory_plan` it is configure, planning setup (every stage's
planning declaration and every model's workspace requirement for every
candidate block size; device and host budgets), resources, models, stage
discovery and shape selection, outputs at the selected size, stages, seal
(see [Memory plan](#memory-plan)).

With a memory plan the composition then replaces the authored block list with
the planner's partition when they differ (`Composition::block_count` returns
the planned blocks; `authored_block_count` the authored ones).

`RunContext` carries the run ID, the logical device, the allocator, the
`SceneSnapshot` and the ideal clock and phase store. `curf-run` builds them
with `RunContextOwner::from_yaml` from the configured pipeline: the first
block's identity, a zero scene frame, and clock 1 and phase reference 1 at the
first block's epoch ([CLI reference](../../reference/simulation/cli.md#run-context)). A C++
program can use `from_yaml` or build them from a tree with
`RunContextOwner::from_params`. Without a run context the scene and phase
store are absent, and the shipped simulation models refuse to prepare ("point
models require owned scene/phases, device zero and round-to-nearest").

### 5. Execution

The runtime runs the block list in order. A **block** is a contiguous range
of receive windows on one receiver's timeline, described by a `BlockHeader`
(`block_index`, `window_begin`, `window_count`, `tx_count`, `epoch`, run
identity). For each block the executor:

1. Admits the block into a free slot.
2. Calls each stage's `execute(BlockContext, Inputs, Outputs)` in topological
   order, on the stream the stage was assigned. Each input is ordered after its
   producer's work on the GPU; the host does not wait.
3. Accepts each `Outputs::publish` only if the published record carries the
   current block's identity and its payload lies in the stage's prepared
   output tensors or comes with an owner (`src/simulator/runtime/executor/executor.cpp`,
   `publication_view`).
4. Hands host stages (`kHostStage`, such as the writers and the clustering
   stage) to the host worker after copying the CUDA fields they declared into
   pinned host memory.

A stage may leave an output unpublished for a block; the PD range-Doppler
stage publishes its map only on the block that ends the CPI. A consumer whose
input is optional then sees no input and does nothing for that block; a
required input fed by an unpublished output is an error.

`curf-run` prints one JSON line per published reported output per block
(`execution.outputs`), with the run ID, block index, output name, contract ID
and record size. It does not read device tensors. Files are written by the
writer stages.

At the end of the run (`drain`) the executor completes every stream, asks each
stage that implements `IStageDrainStatus` for a fault found by its device
work, tells each `IRunFaultObserver` once about the run's first fault, and
then calls `IStage::finish` on every stage in reverse order. A run stopped
before its last block (`Composition::stop`, `Session::stop`; idempotent, and
refused with `invalid_argument` before `prepare`) admits no further block
(later steps and pushes fail with `StatusCode::stopped`); work already
admitted completes, and at drain each `IRunFaultObserver` is told
`StatusCode::stopped` once, before any finish, unless the run has a fault,
which takes its place. `curf-run` calls `stop` when it receives SIGINT or
SIGTERM.

## Runtime parts

| Part | Source | What it does |
| --- | --- | --- |
| Registry | `src/simulator/runtime/registry/registry.cpp`, `<curf/simulator/runtime/registry.hpp>` | Maps type names to a `ModelRegistration` or `StageRegistration`: metadata, parameter schema (`ParamSchema`) and factory. A plug-in registers all its types in one transaction; a name collision fails the whole registration unless the plug-in is loaded with override. |
| Loader | `src/simulator/runtime/loader/loader.cpp`, `<curf/simulator/runtime/plugin.hpp>` | Opens a plug-in `.so` (Linux only) by absolute path or basename, refuses symlinks, world-writable directories and files owned by another user, copies it into a sealed memory file while hashing it (SHA-256, optionally pinned), checks the manifest (plug-in ABI major 2, `CURF_PLUGIN_ABI_MAJOR`, CUDA runtime major, libstdc++ ABI, CUDA architectures) and calls its registration function. Plug-ins are never unloaded. Packaging is in [Package and load a plug-in](../../how-to/simulation/plugins/package-a-plugin.md). |
| Composer | `src/simulator/runtime/composer/`, `<curf/simulator/runtime/composer.hpp>` | `Composition`: owns the registry, loader, created objects and executor; turns one pipeline YAML into a sealed `Pipeline` (section 3) and drives one block at a time with `step`/`poll`. |
| Executor | `src/simulator/runtime/executor/`, `<curf/simulator/runtime/executor.hpp>` | `OneSlotExecutor` runs one block at a time. `QueuedExecutor` keeps up to `blocks_in_flight` blocks in separate slots and queues completed blocks. Both order stage work with CUDA events, own all output tensors and run host stages on one worker thread. |
| Memory planning | `src/simulator/runtime/executor/planning.cpp`, `<curf/simulator/runtime/planning.hpp>` | Optional (`execution.memory_plan`). Chooses the block size and slot count that fit the budgets. |
| Session | `src/simulator/runtime/composer/session.cpp`, `<curf/simulator/runtime/session.hpp>` | A `Composition` on the queued executor: `push` admits blocks, `step` progresses them, `pull` returns completed blocks in admission order; optional real-time pacing; external inputs; `rearm` starts the next dwell of a prepared pipeline. `curf-run --overlap` uses it. |
| Run context | `src/simulator/runtime/composer/run_context.cpp`, `<curf/simulator/runtime/run_context.hpp>` | `RunContextOwner` parses a run-context YAML (run ID, device 0, scenario ID, scene version, scene frame, 1 to 8 clocks, 1 to 8 phase references) into an empty-cloud `SceneSnapshot` and a `PhaseReferenceStore`, and tracks every CUDA stream that reads them until `drain`. |
| Config | `src/simulator/config/`, `<curf/simulator/config/schema.hpp>` | YAML parsing with unit quantities, parameter schemas, overrides, JSON Schema export. |
| Common | `src/common/` | Tensors, memory pools and leases, streams, events, counter-based RNG, shared math. |
| Contracts | `src/simulation/contracts/` | The contract records, their structural `validate` functions, the model interfaces and the phase and polarization helpers. |
| Validation | `src/common/validation/`, `<curf/validation/comparison.hpp>` | Error metrics (relative L2, signal-to-error ratio) used by tests to compare a candidate with a reference. |

### Blocks in flight and back pressure

With `--overlap` (Session), `execution.blocks_in_flight` slots (1 to 64) let
block k+1 start while block k is still on the GPU. A stage can hold work back:
a `kStatefulAcrossBlocks` stage runs its blocks in order, and a stage or model
whose `ReusePolicy` is `block_retired` or `gpu_complete` is not reused until
its earlier call retires. `push` reports `back_pressure` with the resource
that blocked (`Pressure` in `<curf/simulator/runtime/executor.hpp>`). The Session
requires `execution.host_memory_budget` (bytes for queued host-stage jobs).
Real-time pacing (`execution.pacing: real_time` with `release_offsets_ns` or
`replay_rate_hz`) requires the Session.

### CUDA graphs

With `execution.cuda_graphs: true`, a stage that declares `kGraphCapturable`
runs once uncaptured, is then captured into a CUDA graph per slot and block
shape, and is replayed. Only kernel and memset nodes are accepted in a
captured graph. In the shipped plug-ins only `curf.simulation.stage.schedule` and
`curf.simulation.stage.synthesize` declare `kGraphCapturable`. `--graph-stats` prints
the capture counters.

### Memory plan

With `execution.memory_plan`, the planner chooses the number of receive
windows per block and the number of slots before any stage allocates. Every
stage in the pipeline must implement `IStagePlanning` (`planning_info`,
`discover`, `select_shape`); composition refuses a stage without it with
"stage <name> (<type>) has no memory planning contract and cannot be used with
execution.memory_plan" (`src/simulator/runtime/composer/composer.cpp`), so `--validate`
reports it. Models may implement it too, for their own private allocations
only. A model that needs runtime-planned persistent memory in a pipeline
without `execution.memory_plan` fails at prepare with the last line
"$.execution: model <type> needs runtime-planned persistent memory; it requires
execution.memory_plan" (`src/simulator/runtime/executor/planning.cpp`).

The planner:

- reads each stage's declared output-axis scaling and private allocations
  (fixed bytes plus bytes per window and per transmission);
- caches each model's workspace requirement for every block size from 1 to
  `maximum_windows` (at most 512);
- takes the device allowance from `memory_budget_bytes`, or 90 percent of the
  device's free memory at the start of preparation when that is zero, minus
  the declared external reservations;
- with `pulses_per_block: 0`, tries block sizes in this order: whole
  multiples of the timeline unit (a CPI), from the smallest multiple at or
  above `efficiency_windows` down to one unit, then the divisors of one unit
  in decreasing order (with `pulses_per_block` above 0, only that size); for
  each size it tries `execution.blocks_in_flight` slots when that key is set,
  otherwise 3, 2, then 1 with `--overlap` and 1 without, and takes the first
  that fits (`choose_candidate` in `src/simulator/runtime/executor/planning.cpp`);
- with `latency_budget_ns`, lowers the plan's maximum block size to
  `latency_budget_ns / maximum_window_interval_ns` windows, exactly as the
  same authored `maximum_windows` would; when that bound leaves no block size
  that a stage which cannot be repartitioned accepts, preparation fails and
  the error log names the stage by node index and type ("no block size
  satisfies the 12-window bound: stage <index> (<type>) cannot be
  repartitioned, ..."), while the final status line carries only a generic
  work-limit message;
- repartitions the authored blocks, which must form one contiguous collection
  with identical metadata;
- sizes transmit-row storage for the block that hears the most transmissions
  (`ITimeline::transmit_count` for each block of the partition) and writes
  every block's `tx_count` from the same query. A timeline with a look-back
  needs an explicit `memory_plan.pulses_per_block`, because a block's transmit
  rows depend on where it starts.

`curf-run --memory-plan` writes the selected plan, each participant's
contribution and the authored-to-selected window mapping to stderr as JSON.

Two shipped stages do not implement `IStagePlanning`, so a pipeline with
`execution.memory_plan` cannot contain them: `curf.dsp_mti.mti` and
`curf.ocean_surface.probe`. Scenario expansion does not add these stages.

### Sessions and re-arm

`Session::rearm(DwellUpdate)` starts the next collection (dwell) of a
prepared pipeline without preparing it again: a new start epoch (default: the
end of the current dwell), new point-target lists for named `IPointScene`
models, and new phase-code chips for named `IWaveform` models. It runs in two
phases: every check first, with nothing changed on refusal, then every apply.
It requires that every block of the current dwell was pushed exactly once (or
none was) and pulled. Every stage and model in the pipeline must implement
`ICollectionStart` (or derive `CollectionIndependent`), and the pipeline needs
one timeline that implements `ICollectionTimeline`; otherwise `rearm` is
refused. The next dwell's collection ID is the current one plus one and its
transmission IDs are offset by dwell × the largest configured ID, so random
draws do not repeat. `Session::restage(DwellUpdate)` applies the same kind of
update to the configured dwell before any of its blocks was pushed, at a new
start but with its collection ID and transmission IDs kept; the timeline must
also implement `ICollectionRestage`
([support re-arm](../../how-to/simulation/plugins/support-rearm.md#restaging-the-configured-dwell)).
`curf-run` has no re-arm option; re-arm is a C++ API.

`curf::Simulator` (`cuRF::simulator`) packages this for a program that embeds one
pulse-Doppler radar (monostatic or bistatic), SAR collection (fast time or stepped frequency) or FMCW radar,
with point targets and the scene kinds its page lists (land clutter, terrain, sea, wakes, ship motion, meshes). It turns typed structs into a scenario-shaped tree, runs the
scenario builders, configures a Session from the resulting pipeline tree with the simulation
types registered as built-ins, re-arms it between dwells when the changes allow (restages it for the first dwell) and builds
a new pipeline when they do not, loading the targets of a new pipeline as arrays with a
restage, and gathers each dwell's receive IQ into one buffer
([embedding the simulator](../../how-to/simulation/embed-the-simulator.md)).

## Stages

A stage is a processing step in the graph: a C++ class that implements
`curf::IStage` (`<curf/simulator/stage.hpp>`) and is registered under a
type name such as `curf.dsp_cfar.cfar`. Its `StageInfo` declares:

| Field | Meaning |
| --- | --- |
| `inputs`, `outputs` | Named ports, each with one `ContractId` and an `optional` flag. |
| `models` | Named model slots (`ModelSlotInfo`): interface ID, interface major and minimum minor version, required capability bits, `optional`, `repeated`. |
| `capabilities` | `kGraphCapturable`, `kHostStage`, `kStatefulAcrossBlocks`. |
| `workspace` | Per-call scratch (minimum and preferred bytes) and persistent bytes, allocated by the runtime. |
| `reuse` | `block_retired` (default) or `gpu_complete`: when the stage may run the next block. |

Lifecycle, all `noexcept` and returning `Status`:

1. Factory: the constructor reads the normalized `params`.
2. `configure(params, bindings)`: validate params and borrow the bound models.
3. `prepare(RunContext)`: allocate resources through the run's allocator.
4. `execute(BlockContext, Inputs, Outputs)`: enqueue work on
   `BlockContext::stream()` and publish outputs. Returning does not mean the
   GPU work is done.
5. `finish(RunContext)`: complete stage-level output after all blocks.

Optional interfaces a stage may also implement, found by `dynamic_cast`:

| Interface | Header | Purpose |
| --- | --- | --- |
| `IStageCapacity` | `<curf/simulator/runtime/capacity.hpp>` | Derive output capacities at composition, so the config needs no `capacity:` block. |
| `IStagePlanning` | `<curf/simulator/runtime/planning.hpp>` | Take part in `execution.memory_plan`. |
| `ICollectionStart` | `<curf/simulation/interfaces.hpp>` | Follow `Session::rearm` and `Session::restage`. |
| `IParamUpdateStage` | `<curf/simulator/runtime/capacity.hpp>` | Marker: a re-arm or restage that replaces model parameters (`DwellUpdate::params`) is accepted only when every stage implements it. |
| `IStageDescriptionUpdate` | `<curf/simulator/runtime/capacity.hpp>` | Report the output descriptions a parameter replacement would publish, so the Session refuses a change to one that another stage consumes. |
| `ITruthControl` | `<curf/simulation/interfaces.hpp>` | Receive the `execution.truth_enabled` policy. |
| `IStageDrainStatus` | `<curf/simulator/runtime/run_outcome.hpp>` | Report a fault found by device work after the streams complete. |
| `IRunFaultObserver` | `<curf/simulator/runtime/run_outcome.hpp>` | Mark output incomplete after a run fault or a stop: called once, before any finish, with the run's first fault, or with `StatusCode::stopped` for a run stopped without a fault. |

How to write one is in
[Write a stage](../../how-to/simulation/plugins/write-a-stage.md).

The shipped `curf.dsp_*` plug-ins hold only their stages. The algorithms the
stages run (beamforming, CFAR, clustering, FMCW FFT, MTI, pulse compression and
range-Doppler) are in the private runtime library `curf_dsp`, whose capability
headers and target are private to the source build.

## Models

A model is a physics or radio component that stages (or other models) call
through a fixed C++ interface. It implements `curf::IModel` and one model
interface; `ModelInfo` names the type, the interface ID with its major and
minor version, interface-specific capability bits and a `ReusePolicy`
(`block_retired`, `gpu_complete` or `immutable_model`). The pipeline creates
each named model once and shares it, by identity, among every stage and model
that binds it.

| Interface | Header | What it provides |
| --- | --- | --- |
| `ITimeline` | `<curf/simulation/interfaces.hpp>` | Receive windows, source transmissions, collection units (CPIs) and the `TimelineDescription` (domain, sampling, carrier, PRI, geometry). |
| `IKinematics` | same | Platform or target pose (position, velocity, attitude, angular velocity) at any time. |
| `IArrayGeometry` | same | Receive element positions, pattern IDs, transmit antenna positions and channel weights in the body frame. |
| `IAntennaPattern` | same | Complex far-field voltage pattern on body-frame H and V components. |
| `IWaveform` | same | Baseband waveform: its `WaveformForm` for synthesis, plus samples, spectrum and phase. |
| `IPointScene` | same | Point-target states at any time. |
| `IRcsModel` | same | Realized RCS for point-target queries, including Swerling fluctuation and look geometry. |
| `IScatteringMechanism` | same | Scene scatterers turned into carriers for one block (points, land clutter, sea clutter, complex scenes). |
| `IPropagation` | same | Per-leg loss and phase applied to carriers. |
| `IReceiverEffect` | same | One step of the receive chain (noise, gate, gain, IQ error, ADC and so on). |
| `IEnvironmentModel` | same | Surface fields (elevation, slope, orbital velocity, land cover and others) sampled at scene points. |
| `ISarImageReference` | none (plug-in internal) | SAR matched reference; see the limits below. |
| `IComplexSceneMesh` | none (plug-in internal) | Mesh model of the complex-scene plug-in. |

### How a model is bound

A slot binds a model when the model's interface ID is equal to the slot's,
its interface major version is equal, its minor version is at least the
slot's, and it has every capability bit the slot requires
(`slot_bindings` in `src/simulator/runtime/composer/composer.cpp`). Otherwise the
composer names what differs: the interface, the version, or the missing
capabilities (for an `IEnvironmentModel` slot, the missing fields by name). A required slot must be bound; an optional slot may be left unbound and
the stage sees null; a repeated slot takes an ordered list, possibly empty,
and the stage sees the models in list order.

```yaml
models:
  scene:
    type: "curf.simulation.scene.points"
    params:
      epoch_gps_ns: 1400000000000000000
      targets:
        - id: 1
          position_m: [300.0, 0.0, 0.0]
          velocity_m_s: [15.0, 0.0, 0.0]
          rcs_sqm: 100.0
        - id: 2
          position_m: [5000.0, 0.0, 0.0]
          velocity_m_s: [-30.0, 0.0, 0.0]
          rcs_sqm: 1.0
  rcs:
    type: "curf.simulation.rcs.swerling"
    params:
      seed: 42
  points:
    type: "curf.simulation.scattering.points"
    params: {}
    models:
      scene: "scene"
      rcs: "rcs"
stages:
  scatter:
    type: "curf.simulation.stage.scatter"
    models:
      mechanism: ["points"]
      tx_antenna: "tx_antenna"
      rx_antenna: "rx_antenna"
      propagation: "propagation"
      timeline: "timeline"
    params: {}
```

This is an excerpt of the pipeline config that
`curf-run examples/simulation/scenarios/pulse-doppler/receiver-hardware/hardware.yaml --expand OUT`
writes (the full file validates with `--validate`). `points` is a model that
binds two other models; `mechanism` is a repeated slot. A model with
its own slots implements `IModelBinder`; the composer creates the bound models
first and calls `bind` once, before any capacity query. The pipeline prepares
each model after the models it binds. A stage reaches a model only through
`ModelBindings` and the model interface; the `source_rules.model_casts` test
checks that no stage source casts a binding to a concrete model class.

How to write a model is in
[Write a model](../../how-to/simulation/plugins/write-a-model.md).

## What you can replace and what is fixed

You replace a stage by registering another stage type with the same port
contracts and naming it in the config; `examples/simulation/plugins/custom-cfar` replaces
`curf.dsp_cfar.cfar` this way. You replace a model by registering a type that
implements the slot's interface. The following parts are fixed.

| Part | Status |
| --- | --- |
| Signal synthesis | One closed stage, `curf.simulation.stage.synthesize`. Its engine (`src/simulator/plugins/simulation/synthesis/synthesizer.cpp`) is chosen by the bound timeline's domain (`fast_time`, `fd_stepped`, `dechirped`) and has no model slot of its own. Its slots are `waveform`, `timeline` and, for the direct path only, `tx_pattern` and `rx_pattern`. Echo geometry, delay, Doppler, link scaling and the coherent sum are not replaceable parts; you can change what reaches synthesis (mechanisms, antennas, propagation in the scatter stage) and what follows it (receiver effects in `curf.simulation.stage.receive`). See [Signal synthesis](physics/signal-synthesis.md). |
| Waveforms | A waveform plug-in implements `IWaveform`, but synthesis evaluates only what `IWaveform::form` returns, a `WaveformForm` whose `family` is one of `lfm`, `gaussian`, `rectangular`, `ideal_fd`, `phase_code`, `stepped_fm`, `sampled`, `fmcw`. A new waveform law reaches synthesis only as `sampled`: a complex sample table at a declared rate that synthesis interpolates (cubic). The `dechirped` domain accepts only `fmcw`; `fast_time` refuses `ideal_fd` and `fmcw`; `fd_stepped` refuses `gaussian` and `fmcw`. See [Waveforms and processing](physics/waveforms-and-processing.md). |
| SAR image reference | The `reference` slot of `curf.simulation.sar.image` and `curf.simulation.sar.image_td` has interface `ISarImageReference`, which is not a public interface. The image stage casts the bound model to the shipped class and refuses any other with "SAR reference needs the installed reference model" (`bind_sar_reference` in `src/simulator/plugins/simulation/sar/matched_reference.cpp`). Only `curf.simulation.sar.matched_fd` and `curf.simulation.sar.matched_td` work there. The optional `reference` slot of `curf.simulation.io.block_writer` accepts the same two models and refuses another on the first block, not at setup, with "SAR reference is not sealed" (`match_sar_reference`, same file). See [SAR imaging](physics/sar-imaging.md). |
| Complex-scene mesh slots | The `scene` slot of `curf.complex_scene.points`, `curf.complex_scene.po` and `curf.complex_scene.sbr` and the `meshes` slot of `curf.complex_scene.scene_sbr` have interface ID `IComplexSceneMesh` but accept only `curf.complex_scene.mesh` ("complex scene mechanism needs a complex_scene mesh model", "complex scene scene_sbr meshes must be complex_scene meshes"). |
| Terrain slots | The `terrain` slot of `curf.terrain.clutter` and of `curf.terrain.placement` accepts only `curf.terrain.surface`, and the `objects` slot of `curf.terrain.clutter` accepts only `curf.terrain.placement` models on the clutter's terrain. They cast to interfaces that are not installed. The refusal messages and the code are in [Model slots that accept only shipped classes](../../reference/simulation/plugins/model-slots.md#slots-that-accept-only-the-shipped-class). |
| Stages without stage planning | `curf.dsp_mti.mti` and `curf.ocean_surface.probe` do not implement `IStagePlanning`. A pipeline with `execution.memory_plan` that contains one of them is refused at composition, so also by `--validate`, naming the stage and its type. See [Memory plan](#memory-plan). |
| Contracts | The runtime knows the field layout of contract IDs 1 to 6 and 9 to 11. A plug-in may use another contract ID, but then its ports need an authored `view_bytes` capacity, cannot use `IStageCapacity`, and every publication needs an owner. |
| Device | One logical CUDA device: `execution.devices` accepts only `[0]`, and the run context `device` must be 0. |
| Plug-in loading | Linux only; plug-in ABI major 2 (`CURF_PLUGIN_ABI_MAJOR`); 64-bit MatX indices (`MATX_INDEX_32_BIT` undefined) and `_GLIBCXX_USE_CXX11_ABI=1`. |
| Scenario files | One transmitter and one receiver, modes `pd`, `fmcw`, `sar`. The scene holds point targets plus, optionally, land clutter (`clutter`, modes `pd` and `fmcw`), terrain clutter (`terrain`, mode `sar`), a sea (`sea`, modes `pd` and `sar`, with `wakes` over it) and meshes (`meshes`, `mesh_scene`); see the [scenario reference](../../reference/simulation/scenario.md). A receiver on its own platform (bistatic) is accepted only for mode `pd`, domain `td`, without clutter, terrain, a sea, meshes, a mesh scene, wakes, a polarized antenna or STC (`src/simulator/scenario/src/parse.cpp`). Anything else is written as a pipeline config. |

## Limits

- `--validate` runs every stage's `configure` but does not catch errors raised
  by model or stage `prepare`, memory-plan sizing, the pool budgets or output
  directory permissions; run the pipeline to find them. A stage without a
  planning contract in a planned pipeline is refused at composition and so is
  reported.
- With a memory plan, any external Session input (`execution.inputs`) is
  refused, and authored `release_offsets_ns` are refused unless
  `memory_plan.pulses_per_block` is set and the authored blocks already have
  that partition.
- Re-arm is refused when any stage or model lacks `ICollectionStart`. The
  shipped components without it are `curf.simulation.sar.image`,
  `curf.simulation.sar.image_td`, `curf.simulation.sar.matched_fd`,
  `curf.simulation.sar.matched_td`, `curf.simulation.io.block_writer`, the three
  `curf.dsp_fmcw_fft.*` stages, `curf.simulation.waveform.fmcw`,
  `curf.simulation.platform.seakeeping`, `curf.complex_scene.scene_sbr`, and every
  model and stage of the `sea_clutter`, `ocean_surface`,
  `terrain` and `wake` plug-ins. The `po`, `sbr` and `points` mechanisms of
  `complex_scene` implement it and refuse a re-arm; `curf.complex_scene.table`
  follows one. A stepped-FD or dechirped timeline cannot
  restart for a next collection; only a `fast_time` timeline does.
- Every known limit of the SDK is listed in [Limitations](../../reference/simulation/limitations.md).
