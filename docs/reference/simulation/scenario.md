<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Scenario and pipeline config reference

`curf-run` ([CLI reference](cli.md)) reads two kinds of YAML file.

| Kind | Header | What it is |
|---|---|---|
| Pipeline config | `curf: {schema: 1}` | The full composition: plug-ins, named models, stages, flows and execution. Parsed by `src/simulator/runtime/composer/composer.cpp`. |
| Scenario | `curf: {scenario: 1}` | A short radar description (about 30 lines). Expanded into a pipeline config by `scenario`, then run as one. |

A scenario covers pulse-Doppler (`pd`), FMCW (`fmcw`) and stepped-frequency or
fast-time SAR (`sar`) with point targets, land clutter (`pd`, `fmcw`), SAR
terrain, or the ocean surface with sea clutter and vessel wakes (`pd`, `sar`). Anything the scenario has no key for needs a pipeline config: another
stage, a stage from another plug-in, a second scatter mechanism, a custom flow,
planned or queued execution. A scenario cannot name a stage type. Its models
can be replaced through four keys only: `radar.antenna`, `radar.tx_antenna`,
`radar.rx_antenna` and `radar.propagation` accept a model `type` with a dot
in it (the full name of a model from another plug-in).

`--expand OUT` writes the expanded config, so a scenario is a starting point
for a hand-edited pipeline config.

Per-stage and per-model parameters are on the plug-in pages. The links in this
page give the page that owns each block.

## Conventions of both formats

- Only YAML mappings, lists, strings, integers, reals and booleans are used.
  The file is at most 1 MiB, nests at most 64 levels and holds at most 65,536
  nodes.
- Names (models, stages, ports) match `[A-Za-z_][A-Za-z0-9_-]{0,126}`.
- An unknown key is an error in both formats: `$.<path>: unknown scenario key`
  in a scenario; in a pipeline config `$.<path>: unknown key` for the config's
  own keys (`$.execution.bogus`, `$.stages.cfar.bogus`) and `unknown YAML key`
  inside `params` and in a run-context document.
- Errors name the key path from `$`, for example `$.radar.pulses: must be at
  least 1`.
- A scenario error that composition, `--validate` or preparation finds in the
  expanded pipeline names the scenario key that fed it, followed by the
  pipeline path in parentheses:
  `$.radar.peak_power_w: value below minimum (pipeline path
  $.models.timeline.params.peak_power_w)`. A key below a block passed through as
  authored keeps its place under that block
  (`$.radar.waveform.bandwidth: required field is missing (pipeline path
  $.models.waveform.params.bandwidth)`). A check that relates several keys
  names their section: `$.radar` for the timeline and the receive window
  (`$.radar: PD receive window must contain a complete waveform (pipeline path
  $.stages.compress.capacity)`), the platform's mapping for the platform model.
  Errors outside anything the scenario wrote keep their pipeline path, among
  them a model or stage type the expansion chose that no loaded plug-in
  registers (`$.models.scene.type: registered type was not found`). Run
  `--expand` to see the pipeline the second path points into.
- Units: most key names end in their unit (`_hz`, `_m`, `_s`, `_w`, `_rad`,
  `_sqm`, `_ns`, `_m_s`). The scenario reader takes plain numbers in that unit.
  Inside `params` of a model or stage, whether in a pipeline config or in a
  pass-through scenario block, a quantity key also takes `"77 GHz"` or `{value:
  77, unit: GHz}`; see [`--describe`](cli.md#--describe-type) for the
  unit list.
- A count is an integer: `32` is accepted, `32.0` is not.

## Pipeline config

```yaml
curf: {schema: 1}      # required; the only value is 1
plugins: [...]            # optional; at most 64
models:  {name: {...}}    # optional; at most 256
stages:  {name: {...}}    # required; 1 to 256
flows:   [[out, in], ...] # optional; at most 4096
execution: {...}          # required
```

`curf-run --json-schema` prints the machine-readable form for the loaded
plug-ins. Top-level keys other than these six are rejected.

A C++ program can give the same document to `Composition::configure` or
`Session::configure` as a tree instead of YAML text. Every key and range on
this page applies, but values are plain SI numbers: unit strings and `{value,
unit}` maps are refused, and there are no overrides
([pipeline from code](../../how-to/simulation/pipeline-from-code.md)).

### `plugins`

A list of `{path, sha256, override}` mappings, each loading one plug-in as
`--plugin`, `--plugin-sha256` and `--plugin-override` do.

| Key | Type | Default | Meaning |
|---|---|---|---|
| `path` | string | required | Absolute path, or a bare file name that `--plugin-dir` or `--plugin-env-path` resolves. |
| `sha256` | string | none | 64 hexadecimal digits that the loaded bytes must match. |
| `override` | boolean | `false` | Allow the plug-in to replace type names already registered. |

Plug-ins named on the command line load first, in order, then these.

### `models`

A mapping from a model name to a definition.

| Key | Type | Meaning |
|---|---|---|
| `type` | string, required | A registered model type, for example `curf.simulation.antenna.isotropic`. |
| `params` | mapping | The parameters of the type; validated against its schema. Absent means an empty mapping. |
| `models` | mapping | Bindings for the model's own model slots: slot name to model name (or a list of names for a repeated slot). |

Rules the composer enforces: the type must be registered and be a model; a
slot binding must name a defined model whose interface, major version, minor
version (at least the slot's) and capability bits satisfy the slot; a required
slot must be bound; bindings may not form a cycle; and every defined model must
be used by a stage or another model (`named model is unused`). Models are
created, and prepared, after the models they bind.

### `stages`

A mapping from a stage name to a definition.

| Key | Type | Default | Meaning |
|---|---|---|---|
| `type` | string, required | | A registered stage type. |
| `params` | mapping | `{}` | The parameters of the type. |
| `models` | mapping | | Model-slot bindings: slot name to model name, or to a list of model names for a repeated slot such as `scatter.mechanism`. |
| `stream` | integer 0 to 255 | `0` | CUDA stream index of the stage; must be below `execution.stream_capacity`. |
| `capacity` | mapping | derived | Port sizes; see below. |

`capacity` has three optional keys (`composer.cpp`, `capacities` and
`derive_capacities`):

- `outputs.<port>`: the size of an output port. Every shipped stage that has
  output ports derives them itself from its params, models and inputs, and
  refuses an authored `outputs` or `host_copies` with
  `$.stages.<name>.capacity: this stage derives its own capacities` (exit 2).
  A stage that does not derive its capacities (an out-of-tree stage without
  `IStageCapacity`) must declare every output port, or the config fails with
  `output needs explicit capacity`. Omitting `capacity`, or writing
  `capacity: {}`, is the normal case for shipped stages.
- `inputs.<port>`: declares an input port that the Session caller feeds
  (Session ingress). Accepted only with `--overlap` (otherwise `external inputs
  require Session`); the port must be listed in `execution.inputs`
  (otherwise `input capacity is not exposed`) and must not be fed by a flow
  (`external input is already connected`). The stage that reads the port
  checks the declared tensors when it derives its own outputs.
- `host_copies.<input port>.<field>`: a pinned host copy of one CUDA tensor of
  an input, for a stage registered as a host stage (otherwise `host copies
  require a host stage`). The tensor spec must match the producer's tensor.

A port capacity is `{view_bytes, tensors: {<field>: {dtype, device, shape}}}`.
`view_bytes` defaults to the size of the port's contract record; it must be at
least that size and at most 1,048,576 (`contract byte capacity is outside the
allowed range`); a contract the runtime does not know needs an explicit
`view_bytes`. `tensors` names fields of the contract; `dtype` is one of `f32`,
`f64`, `c64`, `c128`, `ci16`, `i8`, `i16`, `i32`, `i64`, `u8`, `u16`,
`u32`, `u64`; `device` is `cuda` (default), `host_pinned` or `host`; `shape`
has at most 5 non-negative dimensions.

Each stage registration declares whether the stage derives its own capacities
(`derives_capacity` in `include/curf/simulator/runtime/registry.hpp`);
the composer refuses a stage type whose declaration disagrees with whether its
instance implements `IStageCapacity` (`$.stages.<name>.type: stage type ...
implements IStageCapacity but its registration does not declare
derives_capacity`, or the reverse). `--json-schema` follows the declaration
(`src/simulator/runtime/composer/schema.cpp`): for a deriving stage `capacity` offers
only `inputs` and is not required; for any other stage with output ports
`capacity` is required and must hold `outputs` with every output port except
the truth port. Every shipped stage with output ports derives its capacities.
`curf.ocean_surface.probe` has no ports and does not derive; its schema
offers empty `outputs`, `inputs` and `host_copies`.

### `flows`

Each entry is `[producer, consumer]`, both written `stage.port`. The port names
and contracts of a type are printed by
[`--describe`](cli.md#--describe-type). The composer rejects a flow
whose two contract identities or versions differ, a consumer input that is fed
twice, a required input that nothing feeds (`required input is not connected`)
and a cycle. A stage output with no flow is allowed.

### `execution`

Required keys are `run_id`, `blocks`, `device_budget_bytes`, `pinned_budget_bytes`
and `host_budget_bytes`. All integers are non-negative unless stated.

| Key | Type / range | Default | Meaning |
|---|---|---|---|
| `run_id` | integer, 0 to 2^63-1 | required | Run identity; copied into every block header and into the [run context](cli.md#run-context). |
| `blocks` | list, 1 to 65,536 | required | The block headers; see below. |
| `devices` | `[0]` | `[0]` | Only logical device 0 is supported. |
| `stream_capacity` | 1 to 256 | 1 | Number of CUDA streams the stages' `stream` indices select from. |
| `device_budget_bytes` | integer | required | Device memory the run may reserve. With `memory_plan` it is a ceiling for the planned budget, and 0 sets no ceiling. Without `memory_plan`, 0 fails at `prepare` (`memory budget is charged by leases, pending work or cache`). |
| `pinned_budget_bytes` | integer | required | Pinned host memory budget. With `memory_plan`, 0 takes `memory_plan.host_memory_budget_bytes`. |
| `host_budget_bytes` | integer | required | Pageable host memory budget. With `memory_plan`, 0 takes `memory_plan.host_memory_budget_bytes`. |
| `work_limits` | `{max_carriers, max_paths, max_bytes}`, each integer | all 0 | Per-block work bounds on scattering carriers, synthesis paths and bytes; a block over a bound fails (exit 1) after a log line with the amounts against the three limits (`work exceeds the configured limits: needs 6400 carriers, 6400 paths and 204800 bytes; limits max_carriers 4096, ...`), and the last line names the first limit exceeded with its key (`$: work exceeds the configured limits: carriers above max_carriers (execution.work_limits.max_carriers)`). With all three at 0, any block that scatters a target fails. |
| `rng` | two words | `[0, 0]` | The run's random key; each word an integer 0 to 2^63-1 or a string `0x` plus 16 hex digits. |
| `truth_enabled` | boolean | `true` | `false` drops every truth record flow and output; geometry is still required. |
| `outputs` | list of `stage.port`, at most 4,096, unique | none | The ports `curf-run` prints for every block. |
| `inputs` | list of `stage.port`, at most 4,096, unique | none | Input ports fed by the Session caller instead of a flow; the port needs `capacity.inputs`. Session only. |
| `cuda_graphs` | boolean | `false` | Capture and replay CUDA graphs. |
| `graph_cache_entries` | 1 to 256 | 16 | Graph cache size. |
| `graph_max_nodes` | 1 to 16,384 | 4,096 | Largest graph, in nodes, that is captured. |
| `memory_plan` | mapping | none | Turn on the memory planner; see [`memory_plan`](#memory_plan). |
| `blocks_in_flight` | 1 to 64 | 1 | Blocks in flight. Values above 1 need `--overlap` (`only one block slot is supported`). With `memory_plan`, `--overlap` and the key absent, the planner chooses the slot count (3, 2 or 1); written, the value is used. |
| `pacing` | `offline`, `real_time` | `offline` | `real_time` needs `--overlap` and exactly one of `release_offsets_ns`, `replay_rate_hz`. |
| `release_offsets_ns` | list, 1 to 65,536 of integers 0 to 2^63-1 | none | One non-decreasing release time per authored block. |
| `replay_rate_hz` | number > 0 | none | Block *k* is released at *k* / `replay_rate_hz` seconds. |
| `host_memory_budget` | integer, 1 to 2^63-1 | none | Host byte budget of the Session queues. Required with `--overlap`, rejected without it. |
| `host_queue_depth` | 1 to 64 | 2 | Host queue depth. `--overlap` only. |
| `completed_queue_depth` | 1 to `blocks_in_flight` (1 to 64 with `memory_plan`) | the smaller of 2 and `blocks_in_flight` | Completed-block queue depth. `--overlap` only. |

The queue and pacing keys (`blocks_in_flight` above 1, `pacing: real_time`,
`host_memory_budget`, `host_queue_depth`, `completed_queue_depth`, `inputs`)
are accepted only when `curf-run` is given `--overlap`
(its `Session` facade); the plain run uses a single block slot.

**Block headers** (`execution.blocks[]`):

| Key | Type / range | Default | Meaning |
|---|---|---|---|
| `block_index` | integer >= 0 | required | Unique index of the block. |
| `window_begin` | integer >= 0 | required | First receive window (pulse or ramp ID) of the block. |
| `window_count` | integer 0 to 2^31-1 | required | Receive windows in the block. |
| `epoch_gps_ns` | signed 64-bit integer | required | GPS time of the collection epoch in nanoseconds. |
| `scenario_id`, `scene_version`, `provenance_hash` | integer 0 to 2^63-1 | `0` when absent | Identity and provenance. `scenario_id` and `scene_version` must be the same in every block. |
| `receiver_id` | integer 0 to 2^32-1 | 0 | Receiving radar ID. |
| `presence` | integer 0 to 2^32-1 | 0 | Presence flags; the scenario expander writes 1 for frequency-domain SAR (the SAR group) and 0 otherwise. |

The stage and model objects are created from the `params` as authored.
Composition, and so `--validate`, checks them against the type's schema.
`--validate` then runs every stage's `configure` on the host, without CUDA and
without creating files or directories, and reports a refusal as
`$.stages.<name>: stage <name> (<type>) refused its configuration: <message>`
(exit 2). A range checked only in `prepare`, the memory plan, the budgets and
the permissions of output directories are checked only by a run. The shipped
`curf.dsp_cfar.cfar` states the open interval (0, 1) for `fa_prob` in its
schema; the replacement CFAR stage of `examples/simulation/plugins/custom-cfar` declares
`fa_prob` as a plain number and refuses it in `configure`. Both fail
`--validate`: the replacement with `$.stages.cfar: stage cfar
(example.cfar.cell_averaging) refused its configuration: fa_prob must be in
(0, 1)` ([stage author guide](../../how-to/simulation/plugins/write-a-stage.md#lifecycle)).

#### `memory_plan`

`execution.memory_plan` turns on the memory planner
(`src/simulator/runtime/executor/planning.cpp`). Every stage must implement the planning
contract (`IStagePlanning`); models may. Composition, and so `--validate`,
refuses a stage without it by name and type, exit 2:

```text
$.stages.mti: stage mti (curf.dsp_mti.mti) has no memory planning contract and cannot be used with execution.memory_plan
```

This is the refusal of
`examples/simulation/scenarios/pulse-doppler/point-target/config/pd.yaml` with
`--set "execution.memory_plan={pulses_per_block: 32}"`, an added stage
`--set "stages.mti={type: curf.dsp_mti.mti, params: {}}"` and its flows
rewritten to pass `compress.array_out` through `mti` to `doppler.array_in`
(ctest `curf_run.planning_contract`).

The shipped stages `curf.dsp_mti.mti` and `curf.ocean_surface.probe` have no
planning contract, so a pipeline with `memory_plan` cannot contain them. Every
other shipped stage, `curf.dsp_cluster.detection_cluster` and
`curf.dsp_fmcw_fft.rx_combine` included, implements it.

With the planner the authored blocks must form one contiguous collection
(equal `epoch_gps_ns`, `scenario_id`, `scene_version`, `receiver_id`,
`presence` and `provenance_hash`) and
`execution.inputs` must be empty; otherwise the run fails with `planning
requires ...` or `planned repartition does not map external ingress`. The
planner chooses the number of windows per block and the number of slots,
then replaces the authored blocks with its own partition if they differ. Authored
`release_offsets_ns` survive only when the partition is unchanged. The result
is printed by [`--memory-plan`](cli.md#--memory-plan).

| Key | Range | Default | Effect |
|---|---|---|---|
| `pulses_per_block` | 0 to 512 | 0 | Windows per block. 0 lets the planner choose (below); a positive value is the only candidate. A value above `maximum_windows` fails at `prepare` (`invalid memory planning options`), above the collection (`explicit block size exceeds the planned collection`) or above the latency limit (`explicit block size exceeds the latency limit`). |
| `maximum_windows` | 1 to 512 | 512 | Upper bound on windows per block; also lowered by the stages' own limits and by the collection length. |
| `efficiency_windows` | 1 to 512 | 1 | Smallest block the automatic choice prefers; a smaller selected block sets `below_efficiency_floor` in the `--memory-plan` report. |
| `natural_unit_windows` | 0 to 512 | 0 | Block size granularity for a pipeline with no timeline model, where it is required and must divide the collection. With a timeline, 0 or the timeline's own unit; any other value fails at `prepare` (`declared natural unit differs from the actual timeline`). The shipped timeline's unit is the whole collection. |
| `latency_budget_ns` | integer >= 0 | 0 | With `maximum_window_interval_ns`, lowers the plan's maximum windows per block to `latency_budget_ns / maximum_window_interval_ns`, exactly as an authored `maximum_windows` of that value (`latency budget cannot hold one receive window` when the quotient is 0). A value above 0 with `maximum_window_interval_ns: 0` fails at `prepare` (`invalid memory planning options`). |
| `maximum_window_interval_ns` | integer >= 0 | 0 | Longest time between windows. |
| `memory_budget_bytes` | integer >= 0 | 0 | Explicit device budget, less `external_device_live_bytes`; 0 uses 90 % of the free device memory at `prepare`. Always capped by `execution.device_budget_bytes` when that is above 0. |
| `host_memory_budget_bytes` | integer >= 0 | 0 | Total host budget (pinned plus pageable) in place of the sum of the two execution budgets, less `external_host_live_bytes`; also fills a pinned or host budget that is 0. |
| `external_device_live_bytes`, `external_host_live_bytes` | integer >= 0 | 0 | Memory held by other users, subtracted from `memory_budget_bytes` and `host_memory_budget_bytes` when those are above 0; ignored otherwise. |
| `external_device_headroom_bytes`, `external_host_headroom_bytes` | integer >= 0 | 0 | Memory kept free: subtracted from the device allowance and from the total host budget in every case. |
| `shared_dram_host_reservation_bytes` | integer >= 0 | 0 | Host memory reserved on a device that shares memory with the host; used only when the device reports integrated memory. |

The `--memory-plan` report shows the budgets these keys produce
([`--memory-plan`](cli.md#--memory-plan)).

With `pulses_per_block: 0` the planner tries, in order, whole multiples of the
timeline's natural unit from the smallest one at or above the efficiency floor
(`efficiency_windows`) down to one
unit, then the divisors of one unit in decreasing order, all at most the
maximum; it takes the first that fits the budgets (`choose_candidate`). Because
the shipped timeline's unit is the whole collection, the automatic choice is
the whole collection when it is at most `maximum_windows`, else the largest
divisor of the collection length at most that bound: on the 32-pulse `pd.yaml`,
`memory_plan: {}` selected 32 windows and `{maximum_windows: 8}` selected 8.
Without a timeline look-back every planned block holds one transmission per
window (`tx_count == window_count`). With one (PD `fill_count` and `lookback_s`,
or FMCW `history_ramps`), a block also holds the earlier transmissions its
windows hear, so `tx_count` exceeds `window_count` and can differ between
blocks: two 16-ramp blocks with `history_ramps: 1` have 16 and 17 rows, because
nothing transmits before the first ramp. The plan reserves transmit-row storage
for the largest block and reports it as `transmissions` in `--memory-plan`.
`pulses_per_block` must then be set (`a timeline with a look-back needs an
explicit block size`); the automatic choice does not search block sizes with a
look-back.

The latency bound lowers the same maximum. A stage whose planning declaration
does not set `partitions` (on `pd.yaml`, the CFAR stage and the two writers)
requires every block to hold exactly that maximum, so a bound below the
collection length works only when the maximum is itself a whole multiple or
divisor of the natural unit. On `pd.yaml` (32 pulses, ctest `curf_run.memory_plan_latency`),
`latency_budget_ns: 800000` with `maximum_window_interval_ns: 50000` (a bound
of 16 windows) selects 16 windows, as `maximum_windows: 16` does. A bound of
600,000 ns (12 windows) leaves no block size; the run fails at `prepare` and
the log names the first stage that cannot be repartitioned, by its index in
the plan and its type:

```text
no block size satisfies the 12-window bound: stage <index> (<type>) cannot be repartitioned, so every block must hold exactly 12 windows, and blocks are whole multiples or divisors of the 32-window natural unit
```

With an explicit `pulses_per_block` the message ends `and pulses_per_block is
<N>` instead.

For each block size the planner tries `execution.blocks_in_flight` slots when
that key is written, otherwise 3, 2 and 1 with `--overlap` and 1 in a plain
run. An authored `completed_queue_depth` or `host_queue_depth` is kept as
written, and slot counts smaller than it are skipped; unwritten depths become
the smaller of 2 and the slot count. On `pd.yaml` with `--overlap` and
`pulses_per_block: 8` the report showed 3 slots and depths 2 and 2;
`blocks_in_flight: 2` gave 2 slots; `completed_queue_depth: 3` with
`host_queue_depth: 1` gave 3 slots and depths 3 and 1.

The scenario expander writes
`memory_plan: {pulses_per_block: N, maximum_windows: N}` with `N =
execution.pulses_per_block`, plus the planner keys authored in the scenario's
`execution.memory_plan`. That includes PD with `radar.history_pulses` above 0
and FMCW with `radar.ramp.history_ramps` above 0, whose blocks have more
transmit rows than windows.

## Scenario

A scenario has these top-level keys. Required keys are marked.

| Key | Type | Meaning |
|---|---|---|
| `curf` | `{scenario: 1}` | Required header. |
| `mode` | `pd`, `fmcw`, `sar` | Required. |
| `domain` | `td`, `fd` | Default `td`. `fd` (stepped frequency) only with `sar`. |
| `epoch_gps_ns` | integer >= 0 | Required. GPS time of the collection epoch, in nanoseconds. |
| `scene` | mapping | Point targets. Required unless `clutter`, `terrain`, a sea with `sea.clutter` or a mesh with `scattering` is present. |
| `platform` | mapping | The radar platform (monostatic). Defaults to a platform at rest at the origin. Exclusive with `platforms`. |
| `platforms` | mapping | Named platforms for a bistatic radar. |
| `kinematics` | mapping | Named motion models that targets can follow and platforms can move by. |
| `radar` | mapping | Required. Timing, waveform, antennas, receiver. |
| `processing` | mapping | Processing steps. Required (with `image`) for `sar`. |
| `clutter` | mapping | Land clutter; `pd` and `fmcw` only. |
| `terrain` | mapping | SAR terrain; `sar` only. |
| `sea` | mapping | The ocean surface and sea clutter; `pd` and `sar`. |
| `meshes` | mapping | Named meshes scattered by physical optics or ray-traced bounces, or hiding the sea or shading the terrain; every mode. |
| `mesh_scene` | mapping | One scene over the meshes with `scattering: {method: scene}`. |
| `wakes` | mapping | Vessel wakes over the sea, each vessel a mesh; with `sea`. |
| `output` | mapping | Required. Where the writers put their files. |
| `execution` | mapping | Block size, budgets, random key, Session and graph options, memory-plan budgets. |

### `scene`

| Key | Type / range | Default | Meaning |
|---|---|---|---|
| `targets` | list | required if `scene` is given without clutter, terrain, sea clutter or a scattering mesh | Point targets. May be omitted or empty only when `clutter`, `terrain`, `sea.clutter` or a mesh with `scattering` is present. |
| `target_capacity` | integer >= number of targets | number of targets | Capacity of the scene model's target table. |
| `rcs_seed` | integer >= 0 | 42 | Seed of the Swerling draws. |

Each target:

| Key | Type / range | Default | Meaning |
|---|---|---|---|
| `id` | integer >= 1 | required | Target ID. It keys the target's RCS fluctuation draws and its truth rows. Targets may share an ID on purpose: they then share their fluctuation draws (several scatterers of one body that fade together), and the run logs one warning naming the first repeat, for example `targets[2] has the id 3 of targets[0]`. Two targets with `forward_scatter` may not share an ID, and a lobe applies to every target with its ID. |
| `position_m` | 3 numbers, m | required | Position in the scene frame. |
| `velocity_m_s` | 3 numbers, m/s | `[0, 0, 0]` | Constant velocity. |
| `kinematics` | string | none | Name of a `kinematics` model. The expander sets the target's `kinematics_entity` to that model's entity ID. |
| `rcs_sqm` | number, m^2 | 1 | Radar cross section. The model checks the range. |
| `fluctuation` | `swerling_0` to `swerling_4` | the model default | Fluctuation model. |
| `coefficient` | `[real, imaginary]` | `[1, 0]` | Complex scattering coefficient; it multiplies the return of `rcs_sqm` (the amplitude is the coefficient times the square root of the RCS) and does not replace it. |
| `forward_scatter` | `{silhouette_area_m2}` | none | `silhouette_area_m2` in m^2, above 0: adds a forward-scatter lobe to the RCS for bistatic geometry. |

Blocks: [`curf.simulation.scene.points`, `curf.simulation.rcs.swerling`,
`curf.simulation.rcs.forward_scatter`](plugins/simulation.md).

A scenario has no trajectory targets: the point scene's `trajectory` parameter (targets on
one shared knot grid, interpolated on the device) is set in a pipeline's `models:` entry
([simulation](plugins/simulation.md#curfsimulationscenepoints)).

### `platform` and `platforms`

`platform` and each entry of `platforms` have the same keys.

| Key | Type / range | Default | Meaning |
|---|---|---|---|
| `entity_id` | integer >= 1 | 1 (the position in `platforms`, from 1) | Entity ID. In `platforms`, IDs must differ. |
| `position_m` | 3 numbers, m | `[0, 0, 0]` | Position at the epoch. |
| `velocity_m_s` | 3 numbers, m/s | `[0, 0, 0]` | Constant velocity. |
| `attitude` | 4 numbers | `[1, 0, 0, 0]` | Body-to-scene quaternion `[w, x, y, z]`, passed to the platform model; a norm within 1e-3 of 1 is accepted and scaled to unit norm (`attitude quaternion norm must be within 1e-3 of 1` otherwise). |
| `kinematics` | string | none | The name of a `linear`, `track`, `oscillation` or `seakeeping` model of the [`kinematics`](#kinematics) section the platform moves by, in place of the three keys above (giving any of them with it is refused). The platform model is then that model's type and params with the platform's `entity_id`; the named model stays a body that targets may ride. A `seakeeping` model (a shipborne radar) is built once: the platform model is also that body, which the scene and the meshes bind as `platform`, and the targets on it carry the platform's `entity_id`. |

`platforms` is a non-empty mapping of names to platforms. It requires
`radar.transmitter` and `radar.receivers`, each naming a platform
(`{platform: name}`); exactly one receiver is accepted. A receiver on a
platform other than the transmitter's makes the collection bistatic. A
platform used by neither role is an error. A bistatic scenario must be `pd`
with `domain: td` and point targets only: `clutter`, `terrain`, `sea`, `meshes`, `mesh_scene`, a polarized
antenna and `radar.receiver.stc` are refused with `bistatic does not support
... yet`. Without `platforms`, `radar.transmitter` and `radar.receivers` are
refused.

Model: `curf.simulation.platform.linear` ([simulation](plugins/simulation.md)), or, with
`kinematics`, `curf.simulation.platform.track`, `curf.simulation.platform.oscillation` or
`curf.simulation.platform.seakeeping` (a `linear` entry gives the same model as the platform
keys).

A platform's `kinematics` is refused at its path (`$.platform.kinematics`,
`$.platforms.<name>.kinematics`) when it names no model (`names no kinematics model`), when it
names a `sampled` model (a platform moves by a linear, track, oscillation or seakeeping model), and with
`domain: fd`, whose per-pulse Doppler the expander computes from `position_m` and
`velocity_m_s`. An empty name is refused (`expected the name of a kinematics model`).

### `kinematics`

A mapping of names to motion models that targets reference by name.

| Key | Meaning |
|---|---|
| `type` | Required: `linear`, `track`, `oscillation`, `sampled` or `seakeeping`; selects `curf.simulation.platform.<type>`. |
| `base` | Required for `oscillation` and `seakeeping`, forbidden otherwise: the name of another kinematics model it rides on. No base chain may come back to itself (`$.kinematics.<name>.base: its base chain comes back to a model it passed (a cycle)`). |
| `entity_id` | Not allowed; the expander assigns IDs after the platforms', in authored order. |
| any other key | A parameter of the model type. For all but `sampled` and `seakeeping`, `reference_epoch_gps_ns` defaults to `epoch_gps_ns`; a `seakeeping` model refuses it (`$.kinematics.<name>.reference_epoch_gps_ns: a seakeeping model has no reference epoch ...`). |

Every model becomes the body model `kinematics_<name>`, bound to the point scene, when the
scene has targets. A platform's `kinematics` adds the bodies its base chain needs when the
scene has none (a scenario with clutter only), and so does a mesh's `kinematics` (see
[`meshes`](#meshes-and-mesh_scene)).

**Ship motion.** A `seakeeping` model is a hull riding the sea
([ship motion](../../explanation/simulation/physics/ship-motion-and-ship-sea.md),
[`curf.simulation.platform.seakeeping`](plugins/simulation.md#curfsimulationplatformseakeeping)):
its keys are the model's params (`hull` with `length_m`, `beam_m`, `draft_m`,
`center_of_gravity_m`, `natural_periods_s` or `gm_t_m` and `gm_l_m`, `damping_ratio`,
`waterplane`; `method` `wave_follower` or `rao`; `rao_path`; `step_s`; `diagnostics`), which the
composer and the model check. It needs the [`sea`](#sea) section
(`$.kinematics.<name>: a seakeeping model needs the sea section`), so it is refused where the sea
is (`fmcw`, bistatic). The expander binds its `base` slot to the base's body, its `sea` slot to
the model `sea` (never to the wakes over it, `wake`: the hull rides the base sea) and its
`timeline` slot to `timeline`, and writes no `reference_epoch_gps_ns` (its response table is
anchored to each collection's epoch). Targets ride it by `kinematics: <name>`, a platform by
`platform.kinematics` (one model, the platform's), a mesh by `meshes.<name>.kinematics`: such a
mesh rotates about the hull's center of gravity, so its `body.rotation_center_m` defaults to
`hull.center_of_gravity_m`, and another value is refused
(`$.meshes.<name>.body.rotation_center_m: a mesh on a seakeeping body rotates about its
hull.center_of_gravity_m ...`), as the mesh model refuses it. A hull mesh may also be a sea hull
(`sea.hulls`) and a wake vessel (`wakes.vessels`). Example: `tests/simulator/seakeeping_pd.yaml`.

```yaml
kinematics:
  tug_track: {type: track, kind: constant_velocity, position_m: [0, 2000, 1.02], heading_rad: 3.141592653589793, speed_m_s: 4}
  tug:
    type: seakeeping
    base: tug_track
    hull: {length_m: 24.36, beam_m: 12.14, draft_m: 3.0, center_of_gravity_m: [-2.13, 0, 1.02],
           natural_periods_s: {heave: 4.197, roll: 6.318, pitch: 3.635},
           damping_ratio: {heave: 0.25, roll: 0.08, pitch: 0.25}}
platform: {kinematics: tug}            # a shipborne radar, or
scene: {targets: [{id: 1, position_m: [0, 0, 10], kinematics: tug}]}
sea: {surface: {sea_state: 3}}         # no clutter: the sea that the hull rides
```

### `radar`

| Key | Type / range | Default | Meaning |
|---|---|---|---|
| `id` | integer >= 0 | 7 | Transmitter and receiver ID. |
| `collection_id` | integer >= 1 | 1 | Collection ID. |
| `first_window` | integer >= 0 (>= 1 for `fmcw`) | 0 (1 for `fmcw`) | First window ID; FMCW ramp IDs start at 1. |
| `carrier_hz` | number > 0, Hz | required | Carrier. Below 1 MHz it warns (a unit slip such as `10` for 10 GHz); see [plausibility checks](#plausibility-checks). |
| `peak_power_w` | number, W | 1 | Transmit peak power. |
| `pulses` | integer >= 1 | required | Pulses (PD, SAR) or ramps (FMCW) in the collection. |
| `prf_hz` | number > 0, Hz | required | Pulse or ramp repetition rate. For `fmcw` it is ramps per second: a sawtooth ramp starts every 1 / `prf_hz`, and a triangle's up/down pair every 2 / `prf_hz`, so `prf_hz` must be at most 1 / `ramp.duration_s`. A triangle's ramp interval 1 / `prf_hz` must be a whole number of authoring samples (below `radar.ramp`). |
| `samples` | integer >= 1 | required | Samples per pulse or ramp (td) or frequency steps (fd). |
| `sample_rate_hz` | number > 0, Hz | required for `td` | Fast-time sample rate. Forbidden for `fd`. |
| `sample_delay_s` | number, s | 0 | Time of the first sample after each pulse or ramp start. `td` only. In `fmcw` the ADC samples within each ramp: `sample_delay_s` at least 0, and the last sample, `sample_delay_s` + (`samples` − 1) / `sample_rate_hz`, before the ramp ends (`ramp.duration_s`; refused at `--validate`). |
| `frequency_step_hz` | number > 0, Hz | required for `fd` | Step of the stepped-frequency samples. Forbidden for `td`. |
| `waveform` | mapping | required for `pd`, `sar`; forbidden for `fmcw` | Params of `curf.simulation.waveform.pulsed`. `support_origin` defaults to 0 s (the transmission time) for the `rectangular`, `barker13`, `phase_code`, `barker` and `polyphase` families. |
| `ramp` | mapping | required for `fmcw`; forbidden otherwise | FMCW ramp; see below. |
| `transmission_ids` | list of `pulses` integers | `1, 2, ..., pulses` | Transmission ID of each pulse. Forbidden for `fmcw` (the ramp IDs are the IDs). |
| `history_pulses` | integer >= 0 | 0 | `pd` only: earlier transmissions whose echoes reach each receive window. Forbidden for `fmcw` and `sar`. With 0, nothing bounds the receive window by the PRI: a window that runs past the next pulse keeps listening through it, and a target beyond the unambiguous range c / (2 `prf_hz`) appears unfolded at its true range, which no real radar records. The scenario warns of both; `receiver.gate_s: [0, 1 / prf_hz]` drops such targets, and `history_pulses` above 0 (with a window within the PRI) folds them ([plausibility checks](#plausibility-checks)). |
| `antenna` | mapping | isotropic | Transmit and receive antenna: `type` and the params of that model. |
| `tx_antenna`, `rx_antenna` | mapping | `antenna` | Override for one side. |
| `nominal_rx_jones` | `[[re, im], [re, im]]`, nonzero | derived (below) | The timeline's nominal receive polarization reference (H, V components), written over the derived one; the timeline normalizes it. Required with a `table` antenna on either side (`$.radar.antenna`, `$.radar.tx_antenna` or `$.radar.rx_antenna`: `a table antenna needs radar.nominal_rx_jones`). Refused when both antennas are known to be scalar, that is isotropic or analytic without a roll or pitch (`$.radar.nominal_rx_jones: applies only with a polarized, table or tilted antenna`). All modes. |
| `propagation` | mapping | `vacuum` | `type` and params of a propagation model. |
| `array` | mapping | none | Params of `curf.simulation.scene.array`. Not allowed for `sar`. More than one row in `tx_offsets_body_m` needs `fmcw` with either a `ramp.tx_sequence` that uses every antenna or `ramp.ddm` with the matching transmit count. This limits `processing`; see [`processing`](#processing). |
| `synthesis` | mapping | `{}` | Extra params of the synthesize stage (for example `motion`, `direct_path`). |
| `receiver` | mapping | none | Receiver effect chain; see below. |
| `transmitter`, `receivers` | mapping, list | | Platform roles; see `platforms`. |

A `type` without a dot is prefixed with `curf.simulation.antenna.` (antenna
keys) or `curf.simulation.propagation.` (`propagation`): `radar.antenna.type:
analytic` is `curf.simulation.antenna.analytic`, and `propagation.type: vacuum`
is `curf.simulation.propagation.vacuum`. A `type` with a dot is used as the full
model name. The other keys of the mapping are the model's `params`. The
registered antenna types are `isotropic`, `analytic`, `polarized` and `table`.
`gaussian`, `sinc` and `cos_n` are not types but values of the `family` key
of `analytic` and `polarized`; the scenario reader refuses them as a bare
`type` at the antenna key, exit 2:

```text
$ curf-run .../pd-scenario.yaml --validate --set "radar.antenna={type: gaussian}" ...
$.radar.antenna.type: gaussian is a family of the analytic antenna, not a type; use type: analytic with family: gaussian
```

For a Gaussian beam write

```yaml
radar:
  antenna: {type: analytic, family: gaussian, az_beamwidth_rad: 0.05, el_beamwidth_rad: 0.05, power_gain: 1000}
```

(parameters on [docs/reference/simulation/plugins/simulation.md](plugins/simulation.md)).

A table antenna on either side needs the memory planner, which every scenario
uses, pulse history included.

`radar.ramp` (`fmcw`):

| Key | Type / range | Default | Meaning |
|---|---|---|---|
| `duration_s` | number > 0, s | required | Ramp duration. |
| `slope_hz_per_s` | number, Hz/s | required | Signed slope; bandwidth is slope times duration. |
| `sweep` | `up`, `down`, `triangle` | `down` for a negative slope, else `up` | Sweep shape; it must agree with the sign of the slope (`triangle` needs a positive slope). |
| `author_sample_rate_hz` | number, Hz | model default | Triangle only: authoring rate of the sampled pair. |
| `origin_s`, `history_ramps` | as the timeline's `fmcw.*` | `origin_s: 0`, `history_ramps: 0` | Passed to `curf.simulation.timeline` `fmcw`, which the expander also gives `first_ramp_id: radar.first_window`, `ramp_count: radar.pulses` and, from `prf_hz`, `interval_s: 1 / prf_hz` (sawtooth) or `sweep_interval_s: 2 / prf_hz` (triangle). With `history_ramps` above 0 and several blocks (`execution.pulses_per_block` below `radar.pulses`), a block also hears the last ramps of the block before it, so it has more transmit rows than windows; the processing stages still need a whole acquisition in every block. |
| `tx_sequence` | list of integers >= 0 | not written; the timeline's default is `[0]` | Time-division transmit antennas, passed to the timeline's `fmcw.tx_sequence`: ramp k (counted from the first ramp) transmits from antenna `tx_sequence[k mod length]` of `radar.array.tx_offsets_body_m`. `radar.pulses` must be a whole number of repetitions, every index must name an antenna and every antenna must be listed; the timeline and the schedule stage refuse anything else. |

A triangle is drawn on its authoring grid, which stands for the ramp generator's
clock. With `fs = author_sample_rate_hz`, the ramp `duration_s` and the ramp
interval `1 / prf_hz` must each be a whole number of samples: `duration_s = N / fs`
and `prf_hz = fs / M` with whole `N` and `M`, `M` at least `N`. For example, at
200 MHz, `N` = 4,000 gives 20 µs ramps, and `M` = 4,000 gives `prf_hz` 50 kHz,
pairs back to back; `M` = 8,000 gives 25 kHz, a pair every 80 µs. Values within
rounding error of a whole count are accepted; any other value is refused at its
key with the nearest whole counts, never rounded, so the ramps run exactly as
written.

`radar.receiver` builds the effect chain of `curf.simulation.stage.receive`. Each
authored key adds one effect model; the effects apply in this order:

| Key | Effect model | Notes |
|---|---|---|
| `gate_s` | `curf.simulation.receiver.gate` | `receive_gate_s`. |
| `stc` | `curf.receiver_hw.stc` | Params as authored. Needs the `receiver_hw` plug-in. |
| `system_loss`, `noise` | `curf.simulation.receiver.thermal_noise` | `noise: {rms_sqrt_w}` is complex RMS noise in sqrt(W). `noise: {temperature_k, noise_factor, bandwidth_hz}` is hardware noise. With `system_loss` and no `noise` the noise is off. |
| `phase_error` | `curf.simulation.receiver.phase_error` | `{phase_rad: [...], source_id}` (table) or `{quadratic_rad, cubic_rad}` (polynomial). |
| `filter` | `curf.receiver_hw.filter` | Params as authored. `receiver_hw`. |
| `gain` | `curf.simulation.receiver.gain` | |
| `iq` | `curf.simulation.receiver.iq_imbalance` | Params as authored. |
| `dc_sqrt_w` | `curf.simulation.receiver.dc_offset` | |
| `adc` | `curf.receiver_hw.adc` | Params as authored; `{}` is the default ADC, which ranges from receiver noise, so it needs a `noise` block (or `full_scale_sqrt_w`). `receiver_hw`. |
| `correction` | `curf.simulation.receiver.correction` | Params as authored. |
| `blanks_s` | `curf.simulation.receiver.blank` | `blank_intervals_s`. |

Models: waveform, antennas, propagation, array, receiver effects and the
timeline are on the [simulation page](plugins/simulation.md);
`stc`, `filter` and `adc` on the [receiver_hw page](plugins/receiver_hw.md).
The waveform families and the `receive`/`synthesize` stages are described in
[signal synthesis](../../explanation/simulation/physics/signal-synthesis.md) and
[waveforms and processing](../../explanation/simulation/physics/waveforms-and-processing.md).

#### FMCW DDM

For simultaneous coded FMCW transmission, set `radar.ramp.ddm` with `num_tx`
and either `doppler_offsets` or `phase_codes_rad`. The transmit count must match
the geometry's TX rows. DDM and `tx_sequence` are mutually exclusive. FMCW
supports analytic land clutter (`clutter`) but excludes `terrain` and `sea`.

```yaml
ddm:
  num_tx: 2
  doppler_offsets: [0.0, 0.5]
  initial_phase_rad: [0.0, 0.25]
```

Offsets are cycles per sawtooth chirp or per triangle pair, in `[0, 1)`.
`initial_phase_rad` is optional and follows TX order. A nonlinear
`phase_codes_rad` table is a flat TX-major list with one angle in radians for
each sawtooth chirp or each triangle pair. Both ramps of a pair share the same
angle. Earlier echoes retain the emitting ramp's code across block boundaries.

The configured peak power applies to each active TX. The simulator sums the
coded fields before receiver effects. An emission's ID is
`ramp_id * num_tx + tx_index`. TX zero supplies the nominal ID for its
receive window. Simultaneous transmitters share the ramp's Swerling 2/4 draw.
The scheduler budgets up to 1024 transmit rows per block, or 512 with meshes,
including any look-back. With 64 TXs and meshes this allows eight ramps per block
when no look-back is configured.

For hand-authored pipeline YAML, set both `execution.memory_plan.pulses_per_block`
and `execution.memory_plan.maximum_windows` explicitly to the chosen block size.
Keep the block and its look-back within the transmit-row budget. Scenario expansion
and the embedded Simulator apply this budget when choosing their default block size.

Each row in `frames.jsonl` refers to one `ddm-collection.json` sidecar per
collection. It gives the first authored ramp, code family and cadence, TX/RX
geometry, and linear offsets and initial phases or the shape and filename of
the TX-major little-endian float64 phase table. Native dechirped IQ carries
the conjugate of the emitted code coefficient. Apply `conjugate()` to native IQ before
the checked range and Doppler FFTs and standalone DDM processing.

### `processing`

`pd` and single-direction `fmcw` sweeps can use the default processing.
`sar` requires `processing.image`.

An `fmcw` scenario with DDM writes native raw IQ and the collection code metadata.
It refuses `processing.range`, `processing.beam`, `processing.doppler` and
`processing.cfar`. Process the capture with the standalone DDM workflow above.

An `fmcw` scenario with TDM gets the raw writer and the range FFT only.
The raw signal is written; the range FFT is the output port
`range.array`, which no stage writes to disk. The beamformer, the Doppler FFT
and CFAR are not TDM-aware (they would treat the chirps of all antennas as one
sequence), so the expander does not add
them and refuses `processing.beam`, `processing.doppler` and `processing.cfar`,
exit 2:

```text
$.processing.doppler: the built-in FMCW chain is not TDM-aware: with several transmit antennas (radar.array.tx_offsets_body_m) the scenario writes the raw signal and stops at the range FFT
```

| Mode | Key | Meaning | Stage |
|---|---|---|---|
| `pd` | `compress` | Params of pulse compression. | `curf.dsp_pc_rd.pulse_compression` ([dsp_pc_rd](plugins/dsp_pc_rd.md)) |
| `pd` | `range_taper` | Range taper, copied into `compress`; setting it in both places fails (`also set in processing.compress`). | |
| `pd` | `doppler` | Params of range-Doppler. | `curf.dsp_pc_rd.range_doppler` |
| `pd` | `doppler_window` | Doppler window, copied into `doppler`; setting it in both places fails. | |
| `fmcw` | `range` | Params of the range FFT; defaults `fft_size: samples`, `window: {family: hamming}`. | `curf.dsp_fmcw_fft.range_fft` ([dsp_fmcw_fft](plugins/dsp_fmcw_fft.md)) |
| `fmcw` | `doppler` | Params of the Doppler FFT; defaults `fft_size: pulses`, `window: {family: hamming}`, `reference_epoch_gps_ns: epoch_gps_ns`, `time_origin_s: 0`. | `curf.dsp_fmcw_fft.doppler_fft` |
| `pd`, `fmcw` | `beam` | Beamforming params over the defaults azimuth 0 rad, elevation 0 rad and `normalization: unit_noise`; requires `radar.array`. A `pd` or `fmcw` scenario with `radar.array` always has a beamformer; `beam` only overrides its params. | `curf.dsp_beamforming.beamforming` ([dsp_beamforming](plugins/dsp_beamforming.md)) |
| `pd`, `fmcw` | `cfar` | CFAR params over the defaults `doppler_train: 2`, `doppler_guard: 1`, `range_train: 4`, `range_guard: 1`, `fa_prob: 1.0e-4` (the default `fa_prob` is not set when `fa_prob_bits` is authored). | `curf.dsp_cfar.cfar` ([dsp_cfar](plugins/dsp_cfar.md)) |

The range FFT puts down-ramp range bins in range order, so `range.array`
agrees with its range axis for up, down and triangle sweeps, and the Doppler
FFT reverses nothing. `processing.doppler.reverse_range_bins: true` fails
validation.

For a triangle sweep, the Doppler FFT uses one ramp direction per map. Set
`chirp_stride: 2` in `processing.doppler`. For up ramps, set `first_chirp: 0`.
For down ramps, set `first_chirp: 1`.
The chirp indices count from the first ramp of the collection, across
blocks. A selection that mixes directions fails validation.

`processing.image` (`sar`):

| Key | Type / range | Default | Meaning |
|---|---|---|---|
| `center_m` | 3 numbers, m | required | Image center, which is also the scene reference point. |
| `nx`, `ny` | integer >= 1 | required | Pixels along the grid x and y directions. |
| `dx_m`, `dy_m` | number > 0, m | required | Pixel spacing. |
| `x_direction`, `y_direction` | 3 numbers | `[1,0,0]`, `[0,1,0]` | Grid directions. |
| `method` | string | required | Imaging method; the image stage validates the name (for example `exact`). |
| `delay_support_s` | `[earliest, latest]`, s | `[-1.0e-6, 1.0e-6]` | `fd` only: two-way delay support around the reference point. |
| `frequency_count`, `first_bin` | integer >= 1, integer | `samples / 4 + 1`, `-(frequency_count - 1) / 2` | `td` only: matched-filter frequency bins. |
| `frequency_window`, `pulse_window` | mapping `{family: ...}` | rectangular | Windows. |
| `normalization_id` | string | `physical_image` | Normalization label. |
| `backprojection` | mapping | none | Back-projection settings, as the image stage defines them. |

Stages: `curf.simulation.sar.image` (`fd`) or `curf.simulation.sar.image_td` (`td`) with the
reference model `curf.simulation.sar.matched_fd` or `matched_td`
([simulation](plugins/simulation.md), [SAR imaging](../../explanation/simulation/physics/sar-imaging.md)).

### `clutter` and `terrain`

`clutter` (`pd`, `fmcw`):

| Key | Type / range | Default | Meaning |
|---|---|---|---|
| `max_patches` | integer >= 1 | 100,000 | Upper bound on patches. The expander sizes the work limits from it. |
| `regions` | non-empty list | required | Clutter regions. |

Each region: `shape` (mapping, required), `terrain` (required: a preset name
string, or a single-key mapping `{gamma_db: ...}` or `{sigma0_table: ...}`),
`distribution` (mapping), `wind_mps` (number >= 0 in m/s, or `off` for 0),
`patch_spacing_m` (number > 0 in m, or `auto`) and `seed` (integer >= 0). The
scenario reader checks only the signs; the model schema of
`curf.land_clutter.clutter` bounds `wind_mps` to [0, 26.8224] m/s and
`patch_spacing_m` to (0, 1e5] m at composition, and the model refuses a
`wind_mps` between 0 and 0.44704 m/s at setup. The model checks shapes,
distributions and presets
([land_clutter](plugins/land_clutter.md), [land clutter](../../explanation/simulation/physics/land-clutter.md)).
A scenario with only `clutter` has no `scene`; its scatter stage binds the
clutter model alone. With `scene.targets` both bind, points first.

`terrain` (`sar`): `surface` (mapping) and `clutter` (mapping, required): the
params of `curf.terrain.surface` and `curf.terrain.clutter`; a clutter
key set to `auto` for `patch_spacing_m`, `visibility_interval_ns` or
`max_trunks` is left out so the model derives it
([terrain](plugins/terrain.md), [terrain physics](../../explanation/simulation/physics/terrain.md)). The clutter's
`motion_reference_epoch_gps_ns` passes through like every other key: absent, the vegetation
motion clock starts at the collection epoch.

`terrain.objects` (optional, a non-empty mapping of names to objects) places objects on the
surface. Each entry is the params of `curf.terrain.placement` as authored (`position_m`,
`heading_deg`, `mode`, `footprint_m`, `height_m`, `base_offset_m`; the composer and the model
check them), plus `shadow` (boolean, default `true`). Object `<name>` becomes the model
`terrain_object_<name>`, its `terrain` slot bound to `terrain`, its `entity_id` assigned by the
expander after the `kinematics` models' (authoring it is refused: `the scenario assigns terrain
object entity IDs`). The clutter's `objects` slot binds every object with `shadow: true`: its box
of footprint and height shadows the clutter. An object with `shadow: false` must place a mesh
(`$.terrain.objects.<name>: an object that does not shadow the clutter (shadow: false) must place
a mesh`). A mesh stands on an object with `placement: <name>` and shades the clutter with
`terrain_shadow: true`, which binds it in the clutter's `meshes` slot (see
[`meshes`](#meshes-and-mesh_scene)).

The expander raises `work_limits` to the bound the scene's own sizing gives (point targets
and clutter patches times windows times history rows times receive channels, plus the direct
path; terrain and sea clutter, and the stage that binds the mesh mechanisms, count the scatter
stage's int32 carrier capacity per transmit row), except for keys authored in
`execution.work_limits`. A point-target scene with 5 targets, 8 receive channels and blocks of
512 ramps needs 20,480 carriers, above the 4,096 default, so its limit rises to 20,480.

### `sea`

The sea clutter runs in a scatter stage of its own, `sea_scatter`, which feeds synthesis only;
in `sar` the block writer `raw` records the carriers of the stage `scatter`, never the sea's, and
without point targets no carriers (see [Sea stages](#sea-stages) below). Every record's
`execution.scene_contents` names the sea clutter behind the IQ.

`sea` (`pd`, `sar` in either domain): the ocean surface and its sea clutter, as the
sea-clutter SAR example builds them ([ocean_surface](plugins/ocean_surface.md),
[sea_clutter](plugins/sea_clutter.md), [ocean surface physics](../../explanation/simulation/physics/ocean-surface.md),
[sea clutter physics](../../explanation/simulation/physics/sea-clutter.md)).

| Key | Type | Default | Meaning |
|---|---|---|---|
| `surface` | mapping | `{}` | The params of `curf.ocean_surface.sea`, passed through: `epoch_gps_ns`, `seed`, `sea_state`, `direction_deg`, `current_mps`, `choppiness`, `mean_level_m`, `overrides`, `region`, `cascade`, `second_order`, `max_device_bytes`. The composer checks them against the model's schema and the model checks the ranges. |
| `clutter` | mapping | required unless a `seakeeping` model or `mesh_scene` reads the sea | The params of `curf.sea_clutter.ocean`, passed through: `seed`, `region` (`origin_m`, `extent_m`) and `patch_spacing_m` (each required by the model), `frequency_hz`, `components`, `breaker_pool_capacity`, `sea_time_step_s`, `diagnostics`. |
| `hulls` | list of mesh names | none | The clutter's `hulls` slot: each names a [`meshes`](#meshes-and-mesh_scene) entry (closed meshes; a patch behind a hull, seen from the transmitter, is hidden), at most once (`$.sea.hulls[i]: names no mesh in meshes`, `names a hull twice`). A hull may also scatter. Needs `clutter` (`$.sea.hulls: hulls hide the sea clutter's patches: they need sea.clutter`). |

**A sea without clutter** is the surface alone, for the [`seakeeping`](#kinematics) models that
ride it and a `mesh_scene` that traces it: the expander builds the model `sea` only, adds no
mechanism, and the clutter's rules (`history_pulses`, a polarized antenna, blocks of 16) do not
apply. It needs a reader: `mesh_scene` with `surface: sea`, or a `seakeeping` body the expansion
builds (every body when the scene has targets; otherwise one on the base chain of the platform's
or a mesh's `kinematics`); otherwise it is refused (`$.sea.clutter: required key is missing: a
sea without clutter needs a reader ...`). Wakes over it need `mesh_scene` with `surface: sea`.

The expander builds the model `sea` (`curf.ocean_surface.sea`) and, with `clutter`, the model
`ocean` (`curf.sea_clutter.ocean`, its `sea` slot bound to `sea`), which runs in the scatter
stage `sea_scatter` (below). It derives three keys:

- `sea.surface.epoch_gps_ns`, the sea's time origin: the scenario's `epoch_gps_ns` unless
  authored (any integer). It is written first in the model's params. A later collection that
  continues the same sea authors the first collection's epoch here; it keeps the waves and the
  current's phase reference, and the clutter stays on its region.
- `sea.clutter.frequency_hz`: `radar.carrier_hz` unless authored. The model refuses a frequency
  outside the C band [4, 8) GHz or the X band [8, 12) GHz, and a transmit carrier more than 1%
  from it.
- `sea.clutter.max_block_rows`: `execution.pulses_per_block`, the block size, which the clutter
  holds its block scratch for. Authoring it is refused (`$.sea.clutter.max_block_rows: the
  scenario derives it from execution.pulses_per_block`).

With a sea's clutter, `execution.pulses_per_block` defaults to the smaller of `radar.pulses` and
16 in every mode (the clutter's own default block).

Refused at the scenario: `sea` with `mode: fmcw` (`$.sea: sea applies to modes pd and sar`);
together with `clutter` or `terrain` (`$.sea: sea is exclusive with clutter and terrain: one
surface per scenario`); in a bistatic scenario (`$.sea: bistatic does not support sea yet`);
without `clutter` and anything else that reads the sea (`$.sea.clutter: required key is
missing`); with the clutter and `radar.history_pulses` above 0 (`$.radar.history_pulses: must be 0 with a sea: sea clutter refuses look-back
transmissions`); and with scalar antennas only (isotropic, or analytic without a tilt), since
the clutter's carriers are diagonal [HH, VV] (`$.sea.clutter: sea clutter writes diagonal [HH,
VV] carriers, which need a polarized, table or tilted antenna ...`). A key other than `surface`,
`clutter` and `hulls` is an `unknown scenario key`.

The model's own rules are checked when the pipeline is composed and prepared: the sea's FFT
cascade plan, its `max_device_bytes` (default 4 GiB; a sea that holds more fails at prepare
with `work_limit`), a wind above 0 for the clutter (every sea-state preset has one; an
`overrides.wind_speed_mps` of 0 is refused when the clutter is prepared). Both models allocate
their device memory themselves, outside `execution.device_budget_bytes`.

#### Sea stages

The expander wires the stages as the sea-clutter SAR example
(`examples/simulation/scenarios/maritime/sea-clutter-sar/scripts/sar_case.py`) wires its own pipeline:

- `sea_scatter` (`curf.simulation.stage.scatter`, the same antenna, propagation and timeline
  bindings as `scatter`) binds `[ocean]`, with the flows `schedule.pulse -> sea_scatter.pulse`
  and `sea_scatter.carrier -> synthesize.carrier_<n>`. Synthesis takes the carriers of
  `scatter`, `sea_scatter` and `mesh_scatter`, each stage that exists, on `carrier`,
  `carrier_1`, `carrier_2` in that order: with targets the points are in `scatter` on
  `carrier` and the sea on `carrier_1`; without them the sea is on `carrier` and there is no
  synthesis `scatter` stage. Scattering meshes run in `mesh_scatter` on the next port
  ([`meshes`](#meshes-and-mesh_scene)).
- In `pd` that is all: its writer records the signal, not carriers.
- In `sar` the block writer `raw` records the carriers of `scatter` only (`scatter.carrier ->
  raw.carrier`). With targets, `scatter` binds `[points]` and feeds synthesis and the writer.
  Without them there is no stage `scatter` and the writer has no carrier input: the raw
  directory holds no carrier records. The sea's carriers are never written (about 0.87
  million per pulse at the example's size, about 45 GB of records over its 1008 pulses). Each
  record's `execution.scene_contents` says so: `signal_mechanisms` `["curf.sea_clutter.ocean"]`,
  `carriers_recorded` false ([block writer](plugins/simulation.md#curfsimulationioblock_writer)).
  The 32 m test case writes 143,872 bytes of complex64 IQ across four blocks
  (64 pulses of 281 steps). `scenario.sea_sar_run` checks the IQ block sizes,
  the absence of carrier records, and the scene metadata.

The work limits count the sea clutter once, at the scatter stage's int32 carrier capacity
per transmit row. `curf::Simulator` builds the same simulation stages without a writer.
`scenario.sea_example` compares the expansion with the example's
own pipeline: equal but for the work limits and the matched reference's setup limits.

### `meshes` and `mesh_scene`

`meshes` (every mode, monostatic) is a non-empty mapping of names to meshes, the
complex-scene models of the [complex_scene](plugins/complex_scene.md) plug-in
([physics](../../explanation/simulation/physics/complex-scene-scattering.md)). Every method but `table` needs an SDK built with
the OptiX headers, which builds the plug-in's ray tracer and solvers; `method: table` (scatterer
tables) runs in any build, and the expansion itself needs neither.

| Key | Type | Default | Meaning |
|---|---|---|---|
| `mesh` | mapping | required | The params `mesh` of `curf.complex_scene.mesh`, passed through: `obj` (an OBJ file), `procedural` (`{shape: plate \| box \| dihedral \| trihedral \| sphere, ...}`) or `table` (a scattering-center table, for `method: table`), `materials`, `material_map`, `material_frequency_hz`, `id`. Relative paths resolve against the working directory when the pipeline is built. |
| `mesh.material_frequency_hz` | number, Hz | `radar.carrier_hz` with `materials` | Derived from the carrier when `materials` is given without it; authored, it is kept. Not written without `materials` (the model refuses it there). |
| `body` | mapping | identity | The params `body` of the mesh model (`rotation_center_m`, `attitude`), passed through. |
| `position_m`, `velocity_m_s`, `attitude` | as on `platform` | `[0, 0, 0]`, `[0, 0, 0]`, `[1, 0, 0, 0]` | The mesh's own linear motion: the model `mesh_<name>_motion` (`curf.simulation.platform.linear`, `reference_epoch_gps_ns` the scenario's epoch). Exclusive with `kinematics` and `placement`. |
| `kinematics` | string | none | A [`kinematics`](#kinematics) model the mesh rides (any type, `sampled` included): its body `kinematics_<model>`, built when the scene did not build it. |
| `placement` | string | none | A [`terrain.objects`](#clutter-and-terrain) entry the mesh stands on: its placement `terrain_object_<object>` (so `sar` with `terrain` only). |
| `terrain_shadow` | boolean | `false` | With `placement` on an object with `shadow: true`: the terrain clutter's `meshes` slot binds the mesh, which then shades the clutter. |
| `scattering` | mapping | none | How the mesh scatters: `method` (required: `po`, `sbr`, `table` or `scene`) and, for `po` and `sbr`, the params of `curf.complex_scene.po` or `.sbr` passed through (`max_tile_m`, `shadowing`, `max_chunk_entries`, `diffuse`; for `sbr` also `max_bounces`, `max_paths_per_row`, `discovery`). The solver's `polarization` is derived from the radar antennas (`hh` for scalar or H/H antennas, `vv` for V/V) and authoring it is refused; any other antenna pair is refused when a mesh scatters. `scene` takes its controls from `mesh_scene` (another key is refused). `table` needs `mesh.table` (a scattering-center table; [curf.complex_scene.table](plugins/complex_scene.md#curfcomplex_scenetable)) and takes no other key, and a mesh with `mesh.table` must use `table`. Absent: the mesh does not scatter; it must then be a sea hull (`sea.hulls`), shade the terrain (`terrain_shadow`) or be a wake vessel ([`wakes.vessels`](#wakes)). |

`mesh_scene` (optional) is one `curf.complex_scene.scene_sbr` over every mesh with
`method: scene`: its params passed through (the `sbr` controls, `surface_patch`, `anchor_max_s`,
`diagnostics`; `polarization` is derived from the antennas as for a mesh), plus `surface` (`none`, the default; `terrain`, which needs `terrain`; `sea`,
which needs `sea`), which binds that section's surface model in the scene's ray tracer (every
mesh must then be closed, a model rule). With [`wakes`](#wakes) the traced sea is the wake model
`wake`, the sea with its wakes, as the wake-sar example's close-up binds it; `scene_sbr` over a
wake then needs `surface_patch.foam_void_fraction` (a model rule).

The expander builds, per mesh `<name>` in authored order: `mesh_<name>_motion` (the linear
form), the mesh model `mesh_<name>` (`epoch_gps_ns` the scenario's epoch, `mesh` and `body` as
above, its `kinematics` slot bound to the pose model), and for `po` and `sbr` the mechanism
`mesh_<name>_po` or `mesh_<name>_sbr` (`scene: mesh_<name>`; `sbr` also binds `timeline` and
`platform`), for `table` the mechanism `mesh_<name>_table` (`scene`, `timeline`, `platform` and
`waveform`); then `mesh_scene` (`meshes`, `surface` when not `none`, `timeline`, `platform`).
Entity IDs: the mesh motions' come after the terrain objects', which come after the
`kinematics` models'. The scatter stages:

- when no other mechanism runs (no targets, `clutter`, `terrain` or sea clutter), the mesh
  mechanisms (each mesh's in authored order, then `mesh_scene`) are the mechanisms of `scatter`:
  the shape of the complex-scene diffuse-yard example;
- otherwise they run in a further scatter stage `mesh_scatter` (the same antenna, propagation
  and timeline bindings) with the flows `schedule.pulse -> mesh_scatter.pulse` and
  `mesh_scatter.carrier -> synthesize.carrier_<n>`, the port after those of `scatter` and
  `sea_scatter` (`carrier_1` beside one of them, `carrier_2` beside both): the shape of the
  boat-and-reflectors examples.

In `sar` the block writer `raw` records `scatter`'s carriers only: with targets or a surface the
mesh carriers (in `mesh_scatter`) are not written (with the sea clutter and no targets no
carriers are, [`sea`](#sea-stages)), without them (the meshes in `scatter`) every
mesh carrier is: tiles, diffuse points and path slots, 127,480 per pulse for the diffuse yard
with diffuse scattering (`max_paths_per_row` 65,536), which the example's own pipeline writes the same way.
`curf::Simulator` has no writer.

Rules: with meshes of a method other than `table`, `radar.history_pulses` and
`radar.ramp.history_ramps` must be 0 (the po, sbr and scene mechanisms refuse look-back rows:
`must be 0 with meshes other than method table`), and blocks hold at most 512 pulses
(the default `execution.pulses_per_block` is the smaller of the pulses and 512 in every mode, or
16 with sea clutter). The work limits count the int32 carrier capacity per transmit row for the stage
that binds the mesh mechanisms, unless authored. The device budget is the author's: the default
of 256 MiB is too small for the examples, which use 1.75 GiB (the diffuse yard; 1.5 GiB with
diffuse scattering off), 512 MiB (the boat with PO) and 2.25 GiB (the boat with SBR); a budget the
plan does not fit fails at prepare. The composer checks the passed-through params against the
models' schemas, and the models read the files and check the values when the pipeline is
composed.

Refused at the scenario, each at its path: an empty `meshes` (`expected a mapping of mesh names
to meshes`), a mesh without `mesh`, `kinematics` and `placement` together (`not by both`), either
with the linear keys (`exclusive with it`), a `kinematics` that names no model, a `placement`
without `terrain.objects` or naming no object, `terrain_shadow` without `placement` or on an
object with `shadow: false`, a `method` other than `po`, `sbr`, `table` and `scene`, a `scattering` without
`method`, a key besides `method` with `method: scene`, `method: scene` without `mesh_scene`,
`mesh_scene` without a scene mesh, a `surface` other than the three or without its section, a
mesh that neither scatters nor is a hull, a terrain shadow or a wake vessel, history pulses or
ramps with a mesh of another method than `table`, `method: table` without `mesh.table` or
`mesh.table` with another method, a block above 512 pulses, `meshes` or `mesh_scene` in a bistatic scenario (`bistatic does
not support meshes yet`), and a mesh whose derived model names (`mesh_<name>`, and
`mesh_<name>_motion`, `mesh_<name>_po`, `mesh_<name>_sbr` or `mesh_<name>_table`) are another mesh's or `mesh_scene`
(at the later mesh: `its model mesh_a_motion is also a model of mesh a: rename the mesh`), since
one model would replace the other.

`scenario.expansion` compares the complex-scene examples' own pipelines
(`examples/simulation/scenarios/sar/complex-scene/config/`, the diffuse yard with diffuse
scattering on and off and the four boat-and-reflectors pipelines) with the expansion of the
scenario of the same case, with the example's model and stage names mapped to the expander's.
They are equal but for what the format cannot express, none of which reaches the raw IQ: the
timeline's scene reference point and delay support (one row for every pulse in the scenario, one
per pulse in the example), the example's explicit defaults (`tx_loss: 1`, empty params), the
receive effect's `system_loss: 1` that the scenario needs to write an effect at all (the example's
`noise: {mode: off}`), the mesh motion's entity ID (the model's default in the example, assigned
in the scenario), the boat's image grid (not centered on the scene reference point), the boat's
frequency-domain SRP Doppler values (correctly rounded decimals in the example, within 4.3e-16
relative), and the block writer's file settings, the matched reference's setup limits and the
work limits. `tests/simulator/mesh_yard_16.yaml` is the diffuse yard as a scenario at test size.

### `wakes`

`wakes` (with [`sea`](#sea), so `pd` and `sar` in either domain, monostatic): the wakes of
vessels layered over the sea, the model `curf.wake.vessels` of the [wake](plugins/wake.md)
plug-in ([wake physics](../../explanation/simulation/physics/wake.md)), as the wake-sar example builds its `wake` cases. Each
vessel is a [`meshes`](#meshes-and-mesh_scene) entry, its hull, which carries its motion (its
own linear keys or a [`kinematics`](#kinematics) model such as a constant-velocity `track`) and
need not scatter. A vessel needs an SDK built with the OptiX headers (the mesh model is part of
the complex-scene plug-in); a wake without vessels needs only the wake plug-in.

| Key | Type | Default | Meaning |
|---|---|---|---|
| `vessels` | list | required | The vessels, in order; may be empty (the wake is then its sea unchanged). |
| `vessels[i].mesh` | string | required | The `meshes` entry that is the vessel's hull, at most once among the vessels. Its `mesh.id` (0 when absent) must be an integer that no other vessel's mesh has: the model tells its vessels apart by it. |
| `vessels[i].<override>` | number | the model's rule | The vessel's overrides, passed through: `initial_width_m`, `diffusivity_m2_s`, `entrainment_m_s`, `film_source_mol_m`, `film_yield_mol_m2`, `film_lifetime_s`, `bubble_source_m`, `bubble_lifetime_s`, `foam_coverage`, `foam_width_m`, `foam_lifetime_s`, `kelvin_amplitude_scale` ([wake](plugins/wake.md)). |
| other keys | | the model's defaults | The params of `curf.wake.vessels` other than `vessels`, passed through: `components` (`kelvin`, `film`, `bubbles`, `foam`), `max_age_s`, `fade_threshold_db`, `evaluation` (`per_pulse`, `frozen`), `frozen_epoch_gps_ns`, `kelvin_k_max_rad_m`, `kelvin_history_s`, `kelvin_refinement` (`x`, `z`, `t`), `diagnostics`. The composer checks them against the model's schema and the model checks the ranges. |

The expander builds the model `wake` (`curf.wake.vessels`): its params are the section's keys
as authored, then `vessels` with one entry per vessel (its mesh's id as `mesh_id`, first, then
its overrides; `[]` without vessels); its slots are `sea: sea`, `timeline: timeline` and, with
vessels, `vessels` (the vessels' mesh models `mesh_<name>` in order). The sea clutter `ocean`
binds `wake` as its sea, and so does `mesh_scene` with `surface: sea`. Nothing else changes: the
same scatter stage, mechanisms, blocks and work limits as the plain sea (the wake adds no
carriers). It derives one key, each vessel's `mesh_id`; authoring it is refused
(`$.wakes.vessels[i].mesh_id: the scenario derives it from the mesh's mesh.id`). The only model
name it adds is `wake`.

A wake without vessels gives the plain sea's raw IQ byte for byte (`simulator.wakes.none`), and
so does a wake whose four components are off (`simulator.wakes.variants`).

Refused at the scenario, each at its path: `wakes` without `sea` (`$.wakes: wakes need the sea
section`); over a sea without `clutter` unless `mesh_scene` traces the sea (`$.wakes: nothing
reads the wake ...`); where the sea is refused, `fmcw` and bistatic, at `$.sea`; `wakes` that is not a
mapping; no `vessels` (`required key is missing`) or `vessels` that is not a list; a vessel that
is not a mapping, has no `mesh`, a `mesh` that is not a name or names no mesh (`names no mesh in
meshes`), a mesh named twice (`names a vessel mesh twice`), two vessel meshes with one id
(`names a mesh whose mesh.id another vessel's mesh has`), an authored `mesh_id`, and a vessel
mesh whose `mesh.id` is not an integer (at `$.meshes.<name>.mesh.id`).

The model's own rules are checked when the pipeline is composed and prepared: a vessel's track
must cover the run and the wake's history (`max_age_s`, or each component's own horizon), a
vessel that sets `film_yield_mol_m2` needs `bubble_source_m`, a `frozen_epoch_gps_ns` must lie
in the emission window, and the Kelvin grids are admitted against 0.9 of the device memory free
when the sea clutter reserves its samples, so on a shared GPU a run can be refused when another
process holds the memory. The wake allocates its device memory itself, outside
`execution.device_budget_bytes`.

`scenario.wake_example.*` compares the wake-sar example's own pipeline of case `fdr7-u7-xvv30`
(`examples/simulation/scenarios/maritime/wake-sar/scripts/w5.py`, written by `tests/scenario/wake_example_case.py`)
with the expansion of the scenario of the same case, at its documented size and with a 96 m
patch region. They are equal but for what the format cannot express, none of which reaches the
raw IQ: the work limits and the matched reference's setup limits, the derived model
names (`kinematics_<track>` and `mesh_<hull>` for the example's `<track>` and `<hull>`), and the
track's entity ID (the example numbers its ships' tracks from 1101; the scenario assigns
entity IDs and refuses authored ones).

### `output`

| Key | Type | Default | Meaning |
|---|---|---|---|
| `dir` | string, required, not empty | | Directory the writers fill: `<dir>/raw`, `<dir>/detections` (`pd`, `fmcw`), `<dir>/incident`. A relative path is resolved against the working directory and normalized at expansion; `--expand` shows the absolute result. The writers create `<dir>` and its missing parents. `<dir>/raw` must not exist. |
| `incident` | boolean | `false` | Also write the synthesized signal before the receiver to `<dir>/incident`. |

### `execution` (scenario)

| Key | Type / range | Default | Meaning |
|---|---|---|---|
| `pulses_per_block` | 1 to `radar.pulses`, at most 512 | with sea clutter (`sea.clutter`): the smaller of `pulses` and 16; otherwise the smaller of `pulses` and 512 | Pulses per block. Above 512 is refused (`exceeds the 512-pulse block limit`; with meshes `exceeds the 512-pulse block limit of the complex-scene mechanisms`). A longer collection spans several blocks: PD and FMCW Doppler processing gather every block and publish one map on the last, and SAR image formation adds every block's pulses. |
| `rng` | two words, each an integer 0 to 2^63-1 or a string `0x` plus 16 hex digits | `["0x672fd13a5ac2114f", "0x08bb6c7399fc3bfd"]` | Random key, copied to the pipeline's `execution.rng`, which checks each word (`rng` above). Another word kind is refused at the scenario (`$.execution.rng[0]: expected an integer or 0x hex text`). |
| `provenance_hash` | integer >= 0 | 4660 | Opaque provenance value in every block. |
| `stream_capacity` | 1 to 256 | 1 | |
| `device_budget_bytes` | integer >= 1 | 268,435,456 | |
| `pinned_budget_bytes` | integer >= 1 | 33,554,432 | |
| `host_budget_bytes` | integer >= 1 | 33,554,432 | |
| `work_limits` | `{max_carriers, max_paths, max_bytes}` | 4,096 / 100,000,000 / 33,554,432, each raised to the scene's per-block bound (see [`clutter` and `terrain`](#clutter-and-terrain)) | Authored keys replace the defaults and are not raised. A `sar` scenario with `domain: fd` also takes `max_paths` (default 2^34 = 17,179,869,184) and `max_bytes` (default 64 MiB if not authored) for the matched reference's setup work, which grows with the LFM bandwidth plus the stepped span, times the pulse length and the step count (about 1.3e8 for the sea-clutter SAR example's collection; about 1 s of setup per 1e9). A collection over the limit fails at run with a last line that gives the need, the limit and the key to raise (`$.execution: SAR reference setup needs N paths (limit L) and B bytes (limit M); raise max_paths to at least the need: ...`). Raise only the key it names: an authored key also replaces that executor default. |
| `pacing`, `blocks_in_flight`, `cuda_graphs`, `graph_cache_entries`, `graph_max_nodes`, `host_queue_depth`, `completed_queue_depth`, `host_memory_budget`, `replay_rate_hz` | as the pipeline keys | `blocks_in_flight: 1`, `cuda_graphs: false`; the others absent | Copied as authored into the pipeline's `execution`; the composer checks them there (see [`execution`](#execution)). The keys that need `--overlap` need it here too: a scenario that sets `host_memory_budget` runs and validates with `--overlap`. |
| `memory_plan` | mapping | none | Planner keys merged into the derived `memory_plan`: `efficiency_windows`, `natural_unit_windows`, `latency_budget_ns`, `maximum_window_interval_ns`, `memory_budget_bytes`, `host_memory_budget_bytes`, `external_device_live_bytes`, `external_host_live_bytes`, `external_device_headroom_bytes`, `external_host_headroom_bytes`, `shared_dram_host_reservation_bytes` (meanings under [`memory_plan`](#memory_plan)). `pulses_per_block` and `maximum_windows` are refused (`the scenario derives it from execution.pulses_per_block`), as is any other key (`unknown scenario key`). |

FMCW Doppler processing covers the whole collection, whatever the block
size: the Doppler stage places each block's range bins in a buffer for the
collection and transforms it on the last block, so the map's coherent
interval and Doppler resolution are those of all `radar.pulses` ramps (with
`chirp_stride` 1, `prf_hz / radar.pulses`). For example,
`examples/simulation/scenarios/fmcw/point-target/fmcw-scenario.yaml` with
`--set radar.pulses=1024` runs in two blocks of 512 and publishes one map with
19.53 Hz (0.038 m/s) bins. Above one block the Doppler input for the whole
collection stays on the device: its channels (one beam with an array) times
ramps times range bins times 8 bytes (1 x 1024 x 64 x 8 bytes = 512 KiB
here); a chirp selection other than every ramp adds a second buffer of the
same size. A collection over the device budget is refused at
planning with the bytes it needs.

No other pipeline `execution` key is a scenario key: `run_id`, `blocks`,
`devices`, `outputs`, `inputs`, `truth_enabled` and `release_offsets_ns` are
refused with `unknown scenario key`, because the expander derives them or the
scenario cannot use them. For example, with
`examples/simulation/scenarios/pulse-doppler/point-target/config/pd-scenario.yaml`:

```text
$ curf-run .../pd-scenario.yaml --validate --overlap \
    --set "execution={host_memory_budget: 1000000000, blocks_in_flight: 2, memory_plan: {latency_budget_ns: 50000000}}" ...
{"valid":true}
```

Because `execution` is optional, `--set execution.pulses_per_block=16`
fails (`$.overrides[0]["execution.pulses_per_block"]: override parent does not
exist`) unless the file already has an
`execution` section; `--set "execution={pulses_per_block: 16}"` works.

### Plausibility checks

After every key is read, the scenario is checked as a whole for values that are valid but
almost certainly not meant (`src/simulator/scenario/src/plausibility.cpp`). They warn and
validate (exit 0), so a scenario that ran before still runs; each check logs at most one
warning, naming the first target it applies to and how many more there are. One case is
refused, exit 2, because the run would refuse it anyway.

| Check | When | Result |
|---|---|---|
| Target on the radar | A point target sits on a phase center for the whole collection: it and the platform move linearly with the same position and velocity, or it rides the platform's own `kinematics` model at `position_m: [0, 0, 0]` without moving on it. Also the receiving platform when bistatic. Not checked with `radar.array`, whose offsets move the phase centers off the platform origin. | Refused at the target: `$.scene.targets[1]: the target is at the radar for the whole collection (a zero-length leg, which synthesis cannot scatter); move it away from the platform's position` (`at the receiving platform`, `at the transmitting platform` when bistatic). |
| Carrier | `radar.carrier_hz` below 1 MHz. HF radars start at 3 MHz and the simulator is tested from 1 MHz up, so this catches unit slips only. | `$.radar.carrier_hz: 10 Hz is below 1 MHz (a wavelength of 3e+07 m); carrier_hz is in Hz, so 10 GHz is 10e9 or 1.0e10` |
| FMCW beat | `fmcw`: a target's dechirped beat, \|`ramp.slope_hz_per_s`\| times its two-way delay, above `sample_rate_hz` / 2 at the first or the last ramp. It aliases to a wrong range at full strength: there is no analog anti-alias filter before the ADC ([limitations](limitations.md#receiver-hardware)). Doppler is not added. | `$.scene.targets[0]: at 12.2147 m its dechirped beat, \|radar.ramp.slope_hz_per_s\| x delay = 8.14874e+06 Hz, is above the ADC's Nyquist frequency radar.sample_rate_hz / 2 = 2e+06 Hz (and 4 more targets), so it aliases to a wrong range; raise sample_rate_hz, lower the slope or bring the target within 2.99792 m` |
| SAR at rest | `sar`: the platform has no `kinematics` and `velocity_m_s` is zero, so there is no synthetic aperture. | `$.platform.velocity_m_s: the SAR platform does not move, so the collection has no synthetic aperture and the image no cross-range resolution; give the platform a velocity` |
| PD window past the PRI | `pd` with `history_pulses: 0`: the receive window, `sample_delay_s` + `samples` / `sample_rate_hz` cut by `receiver.gate_s` when given, ends after the next pulse, 1 / `prf_hz` (with a part in 10^6 of slack). Nothing else bounds it then: the window keeps listening through the next transmission, hears only its own pulse and sees targets beyond the unambiguous range unfolded, which no real radar can record. | `$.radar.samples: the receive window runs to 191.867 m (radar.sample_delay_s to sample_delay_s + samples / sample_rate_hz), past the next pulse at 1 / radar.prf_hz = 1e-06 s (the unambiguous range, 149.896 m); with radar.history_pulses 0 it keeps listening through that transmission and hears only its own pulse, so a target beyond 149.896 m appears unfolded at its true range, which no real radar can record; gate the window to the PRI with radar.receiver.gate_s: [0, 1e-06] (such targets then vanish) or set radar.history_pulses with a window within the PRI (they then fold)` |
| PD receive window | `pd`: at the first or the last pulse, a target's echo (its two-way delay plus the pulse support) misses every sample of the receive window, `sample_delay_s` to `sample_delay_s` + `samples` / `sample_rate_hz`, within `receiver.gate_s` when given. With `history_pulses` N the echoes of the N earlier pulses, each a PRI earlier, count too. The echo is missing from the data. Not checked for a waveform whose support the scenario cannot read (`sampled`, or keys left to the model). | `$.scene.targets[1]: its echo at the first pulse, from 500 m, falls outside the receive window, 0 to 191.867 m (radar.sample_delay_s to sample_delay_s + samples / sample_rate_hz) (and 1 more target), so it is missing from the data; move the window with radar.sample_delay_s or widen it with radar.samples` |
| PD range ambiguity | `pd` with `history_pulses: 0`: at the first or the last pulse, a target inside the window but beyond the unambiguous range c / (2 `prf_hz`). Each window hears only its own pulse, so the target appears unfolded at its true range; a real radar sees it folded onto a nearer range. | `$.scene.targets[2]: at the first pulse it is at 80 m, beyond the unambiguous range c / (2 radar.prf_hz) = 74.9481 m (and 2 more targets); with radar.history_pulses 0 each window hears only its own pulse, so it appears unfolded at its true range, which no real radar can record (a real radar sees it folded onto a nearer range); set radar.history_pulses to fold the earlier pulses' echoes in, or gate the window to the PRI with radar.receiver.gate_s: [0, 5e-07] to drop it` |

Ranges and delays are from the platform origins (array offsets are ignored) and positions at
the first and the last transmission; a monostatic range is half the two-way path, a bistatic
one half the transmitter-target-receiver path. Targets and platforms that move by a
`kinematics` model are not checked, except for the case above. A pipeline config does not run
these checks; the embedded Simulator runs them at `setup()` only, naming its typed fields
([embedded interface](embedded-dwells.md#plausibility-warnings-at-setup)). With `history_pulses` above 0, an echo longer
than the look-back still fails at run (`PD look-back must cover propagation delay and full
pulse duration`).

## Expansion to a pipeline config

`curf-run FILE --expand OUT` runs the expansion alone. The expander
(`src/simulator/scenario/src/expand.cpp`) builds, in order: the scene models, the
platform models, the radar models, the simulation chain, the mode's processing
graph and the execution section. These are the names it writes.

| Part | Names |
|---|---|
| Models, all modes | `scene` and `rcs` (or `rcs_swerling` plus `rcs` for forward scatter), `platform` (and `receiver_platform`), `kinematics_<name>`, `timeline`, `waveform`, `tx_antenna`, `rx_antenna`, `array`, `points`, `clutter`, `terrain`, `terrain_object_<name>`, `terrain_clutter`, `sea`, `wake`, `ocean`, `mesh_<name>_motion`, `mesh_<name>`, `mesh_<name>_po`, `mesh_<name>_sbr` or `mesh_<name>_table`, `mesh_scene`, `propagation`, `receiver_<effect>` |
| Simulation stages | `schedule` (`curf.simulation.stage.schedule`), `scatter` (`curf.simulation.stage.scatter`; with the sea clutter only when it binds something), `sea_scatter` (`curf.simulation.stage.scatter`) with the sea clutter, `mesh_scatter` (`curf.simulation.stage.scatter`) when meshes scatter beside another mechanism, `synthesize` (`curf.simulation.stage.synthesize`), `receive` (`curf.simulation.stage.receive`), and `incident` (`curf.signal_io.signal_writer`) when `output.incident` is true |
| `pd` processing | `raw` (`curf.signal_io.signal_writer`), `compress`, `beam` (with `radar.array`), `doppler`, `cfar`, `detections` (`curf.signal_io.detection_writer`) |
| `fmcw` processing | `raw`, `range`, `beam` (with `radar.array`), `doppler`, `cfar`, `detections`; with several transmit antennas in `radar.array` only `raw` and `range` |
| `sar` processing | model `reference`; stages `process` and `raw` (`curf.simulation.io.block_writer`) |
| `execution.outputs` | `pd`: none; `fmcw`: `range.array`, plus `beam.array_out` with `radar.array` (not with several transmit antennas); `sar`: `schedule.pulse`, `receive.signal`, `process.product` |

Rules of the expansion that are not visible in the scenario:

- A `radar.waveform` of a family that takes `support_origin` (`rectangular`,
  `barker13`, `phase_code`, `barker`, `polyphase`) gets `support_origin: 0.0`
  unless it sets one, as the embedded Simulator does.

- Timeline domain: `dechirped` for `fmcw`, `fd_stepped` for `sar` with `fd`,
  `fast_time` otherwise. Fast-time `axis0` is `sample_delay_s` and `axis_step`
  is `1 / sample_rate_hz`. For `fd`, samples are centered on the carrier:
  `axis0 = carrier_hz - (samples - 1) / 2 * frequency_step_hz`.
- Transmission IDs `F, F+1, ...` (the default `1..pulses`) are written as the
  rule `timing.first_transmission_id: F`; other IDs as a list. IDs starting at
  0 are always written as a list.
- `receiver_id` and `transmitter_id` are `radar.id`; both phase references are
  1; the synthesize stage binds the antennas only when
  `radar.synthesis.direct_path` is `true`.
- For `fd` SAR the expander computes the scene-reference-point Doppler of every
  pulse (`sar_afdop`) and writes `srp_scene_m`, `sar_toa1_s`, `sar_toa2_s` into
  the timeline.
- A PD scenario with `history_pulses` N writes `fill_count: N + 1` and a
  `lookback_s` of `(N + 1 - 1e-6) / prf_hz` into the timing; each block then has
  `window_count + N` transmit rows, which the runtime takes from the timeline. When the
  transmission IDs are written as a list, the N + 1 fill pulses take the IDs
  after the largest receive ID, listed first.
- A bistatic scenario adds `geometry: bistatic` to the timeline.
- A platform with `kinematics: <name>` is the model `platform` (or `receiver_platform`) of
  type `curf.simulation.platform.<type>` with that model's params, the platform's
  `entity_id` and `reference_epoch_gps_ns` (`epoch_gps_ns` unless the model gives its own),
  and an oscillation's or a seakeeping model's `base` slot bound to `kinematics_<base>` (a
  seakeeping model also binds `sea` and `timeline` and has no reference epoch). Without
  targets, the body models of that base chain are added after the scene's. A seakeeping
  platform model is also the body of that name: the scene's `kinematics` list and the meshes
  bind `platform` in its place, and its targets' `kinematics_entity` is the platform's.
- The timeline's `nominal_rx_jones`, in every mode (the FMCW `dechirped`
  timeline included), is `radar.nominal_rx_jones` when authored. Otherwise,
  with a polarized antenna on either side, it is the receive antenna's
  polarization as the antenna reads it, or H (`[[1, 0], [0, 0]]`) when the
  receive antenna is not polarized. Without a polarized antenna, an
  `analytic` antenna whose `pattern_to_body` rolls or pitches the pattern
  (a normalized quaternion other than the identity with a nonzero x or y
  component) gives H; a yaw-only mount gives none. With isotropic or untilted
  analytic antennas no reference is written (`tilted_antenna`,
  `nominal_receive_jones` in `src/simulator/scenario/src/radar.cpp`).
- Blocks are consecutive runs of `pulses_per_block` windows; the last takes the
  remainder. `execution.run_id` and each block's `scenario_id` and
  `scene_version` are 1.
- A relative `output.dir` is resolved against the working directory and
  normalized, so the writers' `output_dir` is absolute.
  `devices` and `truth_enabled: false` are always written;
  `blocks_in_flight: 1` and `cuda_graphs: false` are written unless authored
  in the scenario's `execution`.

An excerpt of the expansion of
`examples/simulation/scenarios/pulse-doppler/point-target/config/pd-scenario.yaml`
(`curf-run ... --expand OUT`, 190 lines in all):

```yaml
curf:
  schema: 1
models:
  scene:
    type: "curf.simulation.scene.points"
    params:
      epoch_gps_ns: 1400000000000000000
      targets:
        - id: 100
          position_m: [30.0, 0.0, 0.0]
          velocity_m_s: [-12.0, 0.0, 0.0]
          rcs_sqm: 1.0
          fluctuation_model: "swerling_0"
        # ... four more targets
      target_capacity: 7
  rcs:
    type: "curf.simulation.rcs.swerling"
    params:
      seed: 42
  platform:
    type: "curf.simulation.platform.linear"
    params:
      entity_id: 1
      reference_epoch_gps_ns: 1400000000000000000
      position_m: [0.0, 0.0, 0.0]
      velocity_m_s: [0.0, 0.0, 0.0]
      attitude: [1.0, 0.0, 0.0, 0.0]
  timeline:
    type: "curf.simulation.timeline"
    params:
      domain: "fast_time"
      collection_id: 1
      first_window: 0
      epoch_gps_ns: 1400000000000000000
      carrier_hz: 7.7e+10
      peak_power_w: 1.0
      sample_count: 128
      axis0: 0.0
      axis_step: 1.0e-08
      receiver_id: 7
      transmitter_id: 7
      tx_phase_ref_id: 1
      rx_phase_ref_id: 1
      timing:
        mode: "fixed_prf"
        pulse_count: 32
        start_time_s: 0.0
        prf_hz: 20000.0
        first_transmission_id: 1
  # waveform, tx_antenna, rx_antenna, points, propagation ...
stages:
  schedule:
    type: "curf.simulation.stage.schedule"
    models:
      timeline: "timeline"
      platform: "platform"
    params: {}
  scatter:
    type: "curf.simulation.stage.scatter"
    models:
      mechanism: ["points"]
      tx_antenna: "tx_antenna"
      rx_antenna: "rx_antenna"
      propagation: "propagation"
      timeline: "timeline"
    params: {}
  # synthesize, receive, raw, compress, doppler, cfar, detections ...
flows:
  - ["schedule.pulse", "scatter.pulse"]
  - ["schedule.pulse", "synthesize.pulse"]
  - ["scatter.carrier", "synthesize.carrier"]
  - ["schedule.pulse", "receive.pulse"]
  - ["synthesize.signal", "receive.signal"]
  - ["receive.signal", "raw.signal"]
  - ["receive.signal", "compress.signal"]
  - ["compress.array_out", "doppler.array_in"]
  - ["doppler.frame_out", "cfar.array_in"]
  - ["cfar.frame_out", "detections.frame"]
execution:
  run_id: 101
  devices: [0]
  stream_capacity: 1
  device_budget_bytes: 268435456
  pinned_budget_bytes: 33554432
  host_budget_bytes: 33554432
  work_limits:
    max_carriers: 4096
    max_paths: 100000000
    max_bytes: 33554432
  rng: ["0x672fd13a5ac2114f", "0x08bb6c7399fc3bfd"]
  truth_enabled: false
  blocks:
    - block_index: 0
      window_begin: 0
      window_count: 32
      epoch_gps_ns: 1400000000000000000
      scenario_id: 202
      receiver_id: 7
      presence: 0
      scene_version: 3
      provenance_hash: 4660
  blocks_in_flight: 1
  cuda_graphs: false
  memory_plan:
    pulses_per_block: 32
    maximum_windows: 32
```

The scenario's `scene.targets[].fluctuation` became `fluctuation_model`, the
antenna `power_gain` moved into the two antenna models, and `output.dir` became
the `output_dir` of the `raw` and `detections` writers (not shown). The expanded
file is a valid pipeline config: `curf-run <expanded file> --validate` with
the same plug-ins prints `{"valid":true}`.

## Run-context file

A run-context document is the C++ API's input for what a pipeline does not
describe by itself: the run identity, the scene frame and the oscillator
references. It is not a `curf-run` input: `curf-run` builds a fixed
context from the pipeline ([CLI reference](cli.md#run-context)). In
C++, `RunContextOwner::from_yaml` reads it as YAML or JSON of at most 128 KiB,
`RunContextOwner::schema()` is its parameter schema, and
`RunContextOwner::from_params` takes the same document as a tree, with no
YAML processing and no size bound other than the tree limits; there the
`frame` lengths are numbers in meters, and quantity strings and `{value, unit}`
maps are refused at their path
([pipeline from code](../../how-to/simulation/pipeline-from-code.md#the-run-context)).

| Key | Type / range | Meaning |
|---|---|---|
| `curf_run_context` | `{schema: 1}` | Required header. |
| `run_id` | integer, 0 to 2^63-1 | Run identity. Every block of the pipeline must carry it. |
| `device` | integer, only 0 | Logical device. |
| `scenario_id` | integer, 0 to 2^63-1 | Scenario identity; equals every block's `scenario_id`. |
| `scene_version` | integer, 0 to 2^63-1 | Scene version; equals every block's `scene_version`. |
| `frame` | mapping | Scene frame, all three keys required. |
| `frame.crs` | string, at most 63 bytes, no NUL | Projected coordinate reference identifier, for example `EPSG:32633`; empty for none. |
| `frame.reference_anchor` | 3 lengths, m | Projected origin of the reference tile. A number is meters; `"1 km"` and `{value, unit}` are accepted. |
| `frame.recenter_origin` | 3 lengths, m | Origin the scene was recentered to. |
| `clocks` | list of 1 to 8 | Ideal clocks: `{id, origin_gps_ns}`. IDs are 0 to 2^32-1 and unique. |
| `phases` | list of 1 to 8 | Phase references: `{id, clock_id, origin_gps_ns, phase_cycles}`. `id` unique; `clock_id` names a clock; `phase_cycles` is a finite real, in cycles. The timeline's `tx_phase_ref_id` and `rx_phase_ref_id` name a phase `id`. |

The context carries the frame and the references only: its scene has no
instances and no scatterers. Every key is required; an unknown key is
rejected (`$.extra: unknown YAML key`; from a tree, `$.extra: unknown object key`).

Errors, as `RunContextOwner::from_yaml` reports them; the last three come from
`RunContextOwner::check_composition`, which compares the context with a
configured `Composition`:

| Fault | Message |
|---|---|
| Missing header | `$.curf_run_context: required field is missing` |
| `device: 1` | `$.device: value above maximum` |
| Repeated clock ID | `$.phases: duplicate clock ID` |
| Phase naming no clock | `$.phases: unknown phase clock ID` |
| `frame.crs` of 64 bytes or more | `$.frame.crs: CRS must have at most 63 bytes without a null` |
| Pipeline `run_id` differs | `$.run_id: run context run_id <a> differs from the pipeline's execution.run_id <b>` |
| Block `scenario_id` differs | `$.scenario_id: run context scenario_id <a> differs from scenario_id <b> of execution.blocks[<i>]` |
| Block `scene_version` differs | `$.scene_version: run context scene_version <a> differs from scene_version <b> of execution.blocks[<i>]` |

Example:

```yaml
curf_run_context: {schema: 1}
run_id: 101
device: 0
scenario_id: 202
scene_version: 3
frame:
  crs: ""
  reference_anchor: [0, 0, 0]
  recenter_origin: [0, 0, 0]
clocks:
  - {id: 1, origin_gps_ns: 1400000000000000000}
phases:
  - {id: 1, clock_id: 1, origin_gps_ns: 1400000000000000000, phase_cycles: 0}
```

A C++ host that passes its own context must keep its identity equal to the
pipeline's; `check_composition` checks it. A pipeline that has a point-target
scene model cannot prepare without a context.
