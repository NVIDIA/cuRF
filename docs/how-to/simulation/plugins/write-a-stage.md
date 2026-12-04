<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Write a stage

A stage is one node of a pipeline: it reads contract blocks on its input ports,
runs its own CUDA work on the block's stream and publishes contract blocks on its
output ports. A stage from a plug-in can replace a shipped stage (same ports, new
type name in the config, or the shipped name loaded as an override) or add a new
node. This page covers the C++ side. Building the shared library and loading it is
in [Package and load a plug-in](package-a-plugin.md); models (antennas, waveforms,
receiver effects and the other plug points bound into shipped stages) are in
[Write a model](write-a-model.md).

The worked example is `examples/simulation/plugins/custom-cfar`. It builds against the
installed SDK only and registers two stages:

| Type name | Replaces or adds | Input port | Output port |
| --- | --- | --- | --- |
| `example.cfar.cell_averaging` | replaces `curf.dsp_cfar.cfar` | `array_in` (`DetectionMapBlock`, optional) | `frame_out` (`DetectionMapBlock`) |
| `example.detection.gate` | new stage after the detector | `frame` (`DetectionMapBlock`, optional) | `frame_out` (`DetectionMapBlock`) |

Read `src/cell_averaging_cfar.cu` first. The gate (`src/detection_gate.cu`) has the
same structure. `reject`, `describe_maps`, `read_map_record`, `is_map` and
`borrow_output_maps` in the excerpts below are the example's own helpers in
`src/map_stage_support.hpp`, not SDK functions; copy them or write your own.

The installed SDK has headers, the CMake package, libraries, the shipped plug-ins
and `curf-run`, and a copy of these pages under `share/curf/docs/`: these
pages, the [shipped plug-in list](../../../reference/simulation/plugins/index.md) and
[Data contracts](../../../reference/simulation/contracts.md) are the reference for an outside author.

## What a stage implements

| Piece | Header | Required |
| --- | --- | --- |
| `IStage`: `info`, `configure`, `prepare`, `execute`, `finish` | `curf/simulator/stage.hpp` | Always. |
| `IStageCapacity`: `output_capacities`, `host_copies` | `curf/simulator/runtime/capacity.hpp` | For every stage with an output port, unless every pipeline config that uses it writes a `capacity:` block for each output. A stage that implements it is registered with `derives_capacity` set to `true`. |
| `IStagePlanning`: `discover`, `planning_info`, `select_shape` | `curf/simulator/runtime/planning.hpp` | When the pipeline config sets `execution.memory_plan`. |
| `ICollectionStart` | `curf/simulation/interfaces.hpp` | Only for session re-arm (a new collection on a prepared pipeline). Without it the stage cannot be re-armed. |
| `IParamUpdateStage` (a marker with no methods) | `curf/simulator/runtime/capacity.hpp` | Only for a re-arm or restage that replaces model parameters (`DwellUpdate::params`): the Session accepts one only when every stage of the pipeline implements it ([stages and parameter replacement](support-rearm.md#stages-and-parameter-replacement)). |
| `IStageDescriptionUpdate`: `staged_description` | `curf/simulator/runtime/capacity.hpp` | Only for an `IStageCapacity` stage whose published descriptions follow its bound models when a re-arm replaces their parameters. |
| `IStageDrainStatus`, `IRunFaultObserver` | `curf/simulator/runtime/run_outcome.hpp` | Optional: report a fault found only after device work completes; mark output incomplete after a run fault or a stop. |
| Registration: `Registry::add_stage`, `create_stage<T>`, `delete_stage`, `CURF_DEFINE_PLUGIN` | `curf/simulator/runtime/registry.hpp`, `curf/simulator/runtime/factory.hpp`, generated `curf_plugin_build.hpp` | Always. |

The runtime finds the optional interfaces with `dynamic_cast` on the created
`IStage` object, so the stage class inherits them alongside `IStage`:

```cpp
class CellAveragingCfar final : public IStage,
                                public IStageCapacity,
                                public WindowIndependentPlanning {
```

Every method is `noexcept` and returns `curf::Status`. Nothing may throw across
the plug-in boundary; `guarded_setup` (in `curf/simulator/runtime/factory.hpp`) converts a
`ParamError`, a thrown `Status`, `std::bad_alloc` or any other exception into a
`Status`.

## Lifecycle

```mermaid
sequenceDiagram
    participant C as Composer
    participant S as Stage
    participant E as Executor
    C->>S: factory create (create_stage)
    C->>S: info()
    C->>S: output_capacities(), host_copies()  [IStageCapacity]
    E->>S: configure(params, models)
    Note over C: --validate stops here
    E->>S: discover(), planning_info(), select_shape()  [IStagePlanning, memory_plan only]
    E->>S: prepare(run)
    loop every block
        E->>S: execute(block, inputs, outputs)
    end
    E->>S: drained_status() / run_faulted()  [optional]
    E->>S: finish(run)
    C->>S: factory destroy (delete_stage)
```

| Call | When | What the stage does |
| --- | --- | --- |
| factory `create` | Composition, after the params are normalized against the registered schema. | Construct the object. Do not touch the GPU. |
| `info()` | After create, and again whenever the runtime checks the object. | Return the same `StageInfo` that was registered. The registry compares name, capabilities, reuse, port names, contracts, optionality, model slots and workspace with the registration and refuses a mismatch ("created stage metadata differs from its registered metadata"). |
| `output_capacities` | Composition, in topological order, before `configure`. | Size every output tensor from the params, bound models, `query.maximum_windows` and the input capacities. No device allocation, no kernel launch. |
| `configure(params, models)` | Pipeline setup, after composition. | Read and check params, borrow bound models. |
| `discover` / `planning_info` / `select_shape` | Only with `execution.memory_plan`, after `configure` and before stage `prepare`. Models that do not implement `IStagePlanning` are already prepared. | Declare how storage scales with windows; accept the selected block shape. |
| `prepare(run)` | Once, before the first block. Bound models are already prepared. | Allocate private storage (see [Device memory](#device-memory)). |
| `execute(context, inputs, outputs)` | Once per block. | Read inputs, enqueue work on `context.stream()`, publish outputs. |
| `finish(run)` | Once per run, when the executor drains it: after every stream has completed and after the `drained_status` and `run_faulted` calls. It is called for every stage whose `configure` (or `discover`) the executor called, in reverse stage order, also after a run fault or a stop. A quarantined run (a `cuda_error` from any call, or a failed completion query, leaves the completion of queued work unknown) calls no `finish`, and a quarantine raised during the `finish` calls stops the remaining ones. | Final output and cleanup. An output stage learns of a fault or stop through `run_faulted` (`IRunFaultObserver`) before its `finish`. |

`curf-run FILE --validate` composes the pipeline (types, params against the
schema, model slots, flows, `output_capacities`), then calls `configure` on
every stage on the host (`Composition::check`, `Pipeline::check_configuration`)
and stops. It does not call the planning calls or `prepare`, so `configure`
must not touch the GPU or the file system. A `configure` refusal names the
stage and its type and exits 2: with `--set stages.cfar.params.fa_prob=1.5`
the swap config fails `--validate` with

```text
$.stages.cfar: stage cfar (example.cfar.cell_averaging) refused its configuration: fa_prob must be in (0, 1)
```

The checked composition is closed
afterwards; a run creates and configures the stages again. A check that only
`prepare` makes passes `--validate` and fails on the first run. Put every check
that the schema can express into the schema so that `--validate` reports it
with a `$.stages.<name>.params...` path, and every other parameter check into
`configure`.

## StageInfo: name, ports, slots, reuse

```cpp
constexpr PortInfo kInputPorts[] = {{"array_in", kDetectionMapBlockId, true, {}}};
constexpr PortInfo kOutputPorts[] = {{"frame_out", kDetectionMapBlockId, false, {}}};
constexpr StageInfo kInfo{CUSTOM_CFAR_STAGE_NAME, kInputPorts, std::size(kInputPorts),
                          kOutputPorts,           std::size(kOutputPorts),
                          nullptr, 0, 0, {}, ReusePolicy::gpu_complete};
```

The fields, in order: type name, input ports, input count, output ports, output
count, model slots, slot count, capabilities, workspace requirements, reuse
policy.

- **Type name.** Characters `A-Z a-z 0-9 _ . : -`, at most 127 bytes. Use a prefix
  you own (`example.`, `acme.`). The name is a compile-time constant of the
  registration, so one class is registered under one name per registration call;
  registering it under a second name takes a second `add_stage` call with a second
  `StageInfo`.
- **Ports.** `PortInfo{name, contract, optional, reserved}`. The contract IDs
  (`kDetectionMapBlockId`, `kSignalBlockId`, `kPulseBlockId`, ...) are in
  `curf/simulation/data.hpp`; the fields of each contract are in
  [Data contracts](../../../reference/simulation/contracts.md). The composer checks the contract at both ends of
  every flow. To replace a shipped stage without editing its flows, use the
  shipped stage's port names and contracts; `curf-run --describe TYPE` prints
  them. A required (non-optional) input must be connected; composition (and
  `--validate`) refuses an unconnected one with
  `$.stages.<name>.inputs.<port>: required input is not connected`.
- **Model slots.** `ModelSlotInfo{name, interface_id, major, minor,
  required_capabilities, optional, repeated}`; see
  [Write a model](write-a-model.md#how-a-stage-binds-a-model). The
  example has none.
- **Capabilities.** `kGraphCapturable` (only prepared single-stream kernel and
  memset work, so the runtime may capture the call in a CUDA graph),
  `kHostStage` (runs on the host worker on pinned copies of its inputs) and
  `kStatefulAcrossBlocks` (keeps collection state between blocks). The example
  sets none.
- **Workspace.** `WorkspaceRequirements{minimum_bytes, preferred_bytes,
  persistent_bytes, policy}`: per-call scratch, delivered as
  `context.exec.workspace`, and persistent storage, delivered as
  `context.persistent`. The example needs neither (`{}`).
- **Reuse policy.** When the runtime may call the same stage instance for another
  block. `block_retired` (the default): only after the block, its published
  storage and every downstream user are retired. `gpu_complete`: after every
  earlier call's GPU work has completed; private writable storage must not
  escape into a published output. `immutable_model` is refused for a stage
  ("stage reuse policy is invalid"). The example and most shipped stages use
  `gpu_complete`; the shipped stages `curf.signal_io.signal_writer`,
  `curf.signal_io.detection_writer`, `curf.dsp_cluster.detection_cluster`, the three
  `curf.dsp_fmcw_fft.*` stages, `curf.simulation.sar.image_td` and
  `curf.ocean_surface.probe` use `block_retired`.

## Parameters

The registration carries a `ParamSchema` (`curf/simulator/config/schema.hpp`). The
composer normalizes the config's `params:` against it, rejects unknown keys and
missing required fields, and `curf-run --describe TYPE` prints it as JSON
Schema.

```cpp
constexpr ParamSchema kExtentSchema{.type = ParamType::integer,
                                    .has_minimum = true,
                                    .has_maximum = true,
                                    .minimum = {ParamKind::integer, {.integer = 0}},
                                    .maximum = {ParamKind::integer, {.integer = 1024}}};
constexpr ParamSchema kProbabilitySchema{.type = ParamType::real};
constexpr ParamField kParamFields[] = {
    {.name = param_string("doppler_train"), .schema = &kExtentSchema, .required = true},
    ...
    {.name = param_string("fa_prob"), .schema = &kProbabilitySchema, .required = true}};
constexpr ParamSchema kParams{.type = ParamType::object,
                              .description = param_string("Cell-averaging CFAR (example)"),
                              .fields = kParamFields,
                              .field_count = std::size(kParamFields)};
```

`curf/simulator/config/params.hpp` also builds the literal `Params` a schema uses for
defaults, bounds and enumeration values: `integer_value(std::int64_t)`,
`real_value(double)`, `boolean_value(bool)` and `string_value(std::string_view)`,
all `constexpr`. The text of `string_value` must outlive the schema; a string
literal always does. With them the bounds above read
`.minimum = integer_value(0), .maximum = integer_value(1024)`.

Schema bounds are inclusive unless `exclusive_minimum` or `exclusive_maximum`
is set. An exclusive bound refuses the bound value itself ("value must be greater
than the minimum", "value must be less than the maximum") and is valid only on a
`real` schema whose matching bound is active; `validate_schema` refuses it on
another type or without the bound ("exclusive bound needs an active real bound"),
and refuses an exclusive range whose minimum is not below its maximum ("exclusive
range is empty"). `--describe` prints such a bound as `exclusiveMinimum` or
`exclusiveMaximum`. The open interval `0 < fa_prob < 1` is therefore a schema
bound; the shipped `curf.dsp_cfar.cfar` declares it so:

```cpp
constexpr ParamSchema kProbabilitySchema{.type = ParamType::real,
                                         .has_minimum = true,
                                         .has_maximum = true,
                                         .minimum = real_value(0.0),
                                         .maximum = real_value(1.0),
                                         .exclusive_minimum = true,
                                         .exclusive_maximum = true};
```

The example leaves `fa_prob` unbounded in its schema and checks it in
`configure` instead, which is how a stage checks what a schema cannot express
(for example a relation between two fields). `configure` reads values with the
throwing accessors in `curf/simulator/config/params.hpp` (`get`, `find`, `find_present`,
which treats a null field as absent, `integer`, `number`, `text`, `list`,
`require`) inside `guarded_setup`:

```cpp
const Status read = guarded_setup([&] {
  options_.doppler_train = integer(get(params, "doppler_train"));
  ...
  options_.fa_prob = number(get(params, "fa_prob"));
});
if (!is_ok(read)) return read;
if (!(options_.fa_prob > 0 && options_.fa_prob < 1))
  return reject("fa_prob must be in (0, 1)");
```

## Output capacity (IStageCapacity)

The runtime owns every output tensor and allocates it before the first block, so
it needs each output's maximum dtype and shape at composition. A stage provides it
in one of two ways:

1. Implement `IStageCapacity::output_capacities` and register the stage with
   `derives_capacity` set to `true` (see [Registration](#registration)). The
   composer calls it in topological order, so the input capacities
   (`query.input(port)`) are already known. A config must then not carry
   `capacity.outputs` or `capacity.host_copies` for this stage
   (`$.stages.<name>.capacity: this stage derives its own capacities`); only
   `capacity.inputs`, for a Session input, is allowed.
2. Leave `IStageCapacity` out and `derives_capacity` `false`. Then every
   pipeline config that uses the stage
   must write `stages.<name>.capacity.outputs.<port>` for each output, or
   composition fails with `$.stages.<name>.capacity.outputs.<port>: output needs
   explicit capacity`.

Outputs that depend on the input's size (most processing stages) need option 1.
The detector's outputs have its input's shape:

```cpp
Status output_capacities(const CapacityQuery& query, PortCapacity* ports,
                         std::size_t count) noexcept override {
  const PortCapacity* upstream = query.input(0);
  if (!upstream) return reject("array_in is not connected");
  if (count != 1) return reject("the detector has one output port");
  const Status status =
      describe_maps(upstream->field(kMapOffsets[kRdmap]), capacity_fields_, shape_);
  if (!is_ok(status)) return status;
  // Bins are unchanged, so the axes pass through to downstream stages.
  ports[0] = {true, capacity_fields_.data(), capacity_fields_.size(), nullptr, upstream->axes};
  return success();
}
```

Rules:

- One `FieldCapacity{field_offset, TensorSpec}` per `TensorView` member the stage
  publishes. `field_offset` is `offsetof(Contract, member)`; `TensorSpec` is
  `{dtype, device, rank, shape}`. Each offset must name a distinct `TensorView` of
  the port's contract ("derived capacity names an unknown or repeated contract
  field").
- The field arrays stay owned by the stage until the next call; keep them in
  members, as the example does with `capacity_fields_`.
- Derived capacity works only for contracts whose layout the SDK knows ("derived
  capacity requires a known contract layout").
- A `PulseArrayBlock` or `DetectionMapBlock` port can carry the physical axes of
  its bins (`PortCapacity::axes`). A stage that keeps the bins must forward its
  input's `axes` pointer; a stage that changes them publishes new axes or none.
  The shipped cluster stage and detection writer read these axes. The detection
  writer refuses an input without axes at composition ("detection writer input
  has no range axis ..."), so a detector that drops them breaks every pipeline
  that writes detections.
- A `SignalBlock` port can carry its stream description (`PortCapacity::signal`).
- A `CarrierBatch` or `SignalBlock` port can carry the scattering mechanisms
  behind it (`PortCapacity::mechanisms`, a `MechanismList` of registry type
  names). The scatter stage publishes its bound mechanisms, synthesis the union
  of its inputs' lists, and the receive stage forwards its input's. A stage that
  passes a signal through without changing the scene should forward its input's
  `mechanisms` pointer; otherwise the block writer records the list as unknown
  (`null`).
- The call is a pure query: no device allocation and no kernel launch. It runs
  before `configure`, so the example stores the shape here and `configure` refuses
  to run without it.
- `host_copies` lists CUDA input fields a `kHostStage` reads on the host; the
  default lists none.

The four `DetectionMapBlock` maps, as the example and the shipped detector size
them for a `c64` `rdmap` of shape `[batch, Doppler, range]`:

| Field | dtype | Shape |
| --- | --- | --- |
| `rdmap` | `c64` (input dtype) | input shape |
| `power` | `f32` | input shape |
| `noise_estimate` | `f32` | input shape |
| `rdmap_detects` | `f32` | input shape |

The real maps use the real precision that matches `rdmap` (`f32` for `c64`,
`f64` for `c128` in the shipped detector). `rdmap_detects` is a floating-point
map, not a boolean: the shipped cluster stage counts a cell as a detection when
its value is greater than 0 (`src/simulator/plugins/dsp_cluster/src/stage_cluster.cu`). The
shipped cluster stage accepts only a `c64` `rdmap` with `f32` maps.

## Reading inputs and publishing outputs

`Inputs::at(port)` returns the port's `MessageView` (contract ID, pointer to the
contract POD, its size and an owner handle) or null when the port is absent this
block. Check the contract and size, copy the POD, and validate it with
`curf::validate` from `curf/simulation/validation.hpp`:

```cpp
inline curf::Status read_map_record(const curf::MessageView& message,
                                       curf::DetectionMapBlock& record) noexcept {
  if (message.contract != curf::kDetectionMapBlockId ||
      message.bytes != sizeof(curf::DetectionMapBlock))
    return reject("input is not a DetectionMapBlock");
  std::memcpy(&record, message.data, sizeof(record));
  return curf::validate(record);
}
```

To publish, build the output record, point its `TensorView`s at the runtime's
output tensors with `BlockContext::output_tensor(port, ordinal, view)`, enqueue the
kernel on `context.stream()` and call `Outputs::publish`:

```cpp
DetectionMapBlock result{};
result.header = *context.header;
result.header.contract = kDetectionMapBlockId;
result.header.presence = kDetectionMapsPresent;
result.policy = DetectionMapPolicy::strict;  // detections are power > threshold
result.tnow = input.tnow;
result.doppler_window = input.doppler_window;
result.range_taper = input.range_taper;
status = borrow_output_maps(context, result);
if (!is_ok(status)) return status;
status = launch(input, result, context.stream());
if (!is_ok(status)) return status;
return outputs.publish(0, kDetectionMapBlockId, &result, sizeof(result));
```

- The tensor ordinal of `output_tensor` counts the port's declared fields in the
  contract's field order (for `DetectionMapBlock`: `rdmap`, `power`,
  `noise_estimate`, `rdmap_detects`).
- The view `output_tensor` returns describes the capacity. The stage checks the
  shape it needs and writes only within it.
- Start the output header from `*context.header` and set `contract` and the
  contract's presence bits. A `DetectionMapBlock` with `presence == 0` carries only
  `rdmap` (the input envelope from range-Doppler); with `kDetectionMapsPresent` it
  carries all four maps.
- `publish` copies the POD and checks it against the declared capacity. An empty
  owner (the default last argument) is valid only when every tensor in the record
  is runtime-owned output storage. A record that points at the stage's private
  storage must pass a `ContractOwner` that keeps that storage alive.
- `publish` does not wait for the GPU. Readiness is ordered by the executor
  through the stream.

## Absent inputs

A producer may publish nothing on a block. A CPI that spans several blocks yields
one map, published on the block that ends it, so the range-Doppler stage publishes
no map on the earlier blocks. Rules:

- Declare such an input optional (`PortInfo::optional = true`). A required input
  whose producer published nothing fails the block ("required producer output was
  not published").
- `execute` is still called. `inputs.at(port)` returns null; publish nothing and
  return success:

  ```cpp
  const MessageView* message = inputs.at(0);
  if (!message) return success();  // no map this block: publish nothing
  ```

- A stage that publishes nothing on a block makes its consumers' inputs absent on
  that block in turn. The detection writer writes no frame for that block.

Exercise this path with `execution.memory_plan: {pulses_per_block: 16}` on a
32-pulse CPI, as `examples/simulation/plugins/custom-cfar/config/swap-gate-split.yaml` does: the CPI then spans two
blocks, the detector and the gate get no map on block 0 and publish on block 1,
and the writer writes only block 1.

## Device memory

| Storage | How the stage gets it | Lifetime |
| --- | --- | --- |
| Output tensors | `BlockContext::output_tensor(port, ordinal, view)`, sized by `output_capacities` | Runtime-owned. Write them on `context.stream()`. |
| Per-call scratch | `StageInfo::workspace.minimum_bytes` / `preferred_bytes`, delivered as `context.exec.workspace` | This call only, on this stream only. |
| Persistent stage storage | `StageInfo::workspace.persistent_bytes`, delivered as `context.persistent` | The run. |
| Private allocations | In `prepare`, with `prepare_tensor(run, dtype, device, shape, tensor)` (`curf/simulator/runtime/executor.hpp`), which draws from the run's budgeted pools; or through `run.alloc` | Until the stage releases them. Declare them in `PlanningStageInfo::private_allocations` when the stage supports memory planning. |
| Model scratch | `model_call_context(context, model, exec)` (`curf/simulator/runtime/planning.hpp`) | The model call. |

Rules:

- All device work goes on `context.stream()`. Do not synchronize the device or the
  stream in `execute`. The input tensors are ready on that stream when `execute`
  is called.
- Do not allocate in `output_capacities`, `planning_info` or `select_shape`.
- Kernels in the plug-in are compiled for the SDK's CUDA architectures by
  `curf_add_plugin`; see [Package and load a plug-in](package-a-plugin.md).
- Inside the process the GPU is logical device 0 (`run.device`).

## Memory planning (IStagePlanning)

With `execution.memory_plan` in the pipeline config, the runtime selects the block
size (`pulses_per_block`) and checks every stage's storage against the memory
budgets before allocation. Every stage in such a pipeline must implement
`IStagePlanning`. Composition refuses a stage without it, so `--validate`
reports it (exit 2), naming the stage and its type:

```text
$.stages.mti: stage mti (curf.dsp_mti.mti) has no memory planning contract and cannot be used with execution.memory_plan
```

Two shipped stages do not implement `IStagePlanning`: `curf.dsp_mti.mti` and
`curf.ocean_surface.probe`. A pipeline with `execution.memory_plan` cannot
contain them. The error above comes from
`examples/simulation/scenarios/pulse-doppler/point-target/config/pd.yaml` with an
`curf.dsp_mti.mti` stage named `mti` inserted between pulse compression and
range-Doppler and `--set "execution.memory_plan={pulses_per_block: 32}"`.

The three calls:

| Call | Purpose |
| --- | --- |
| `discover(run)` | Read anything from the run that the declaration needs. Allocations made here are charged as resident. |
| `planning_info(info)` | Fill `PlanningStageInfo`: `axes` (which output tensor axes scale per window or per transmission), `private_allocations` (each private pool allocation, fixed plus per-window and per-transmission bytes), `maximum_windows` (default 512, at most 512), `model_contexts` (set when bound models need scratch or persistent storage), ceilings and an optional `budget_message`. |
| `select_shape(shape)` | Accept the selected `PlanShape{windows, transmissions}`; record bounds, no allocation. |

A stage that has no private storage and whose outputs do not scale with the
number of windows in a block answers with the defaults. This is the example's
whole planning contract (`src/window_independent_planning.hpp`):

```cpp
class WindowIndependentPlanning : public curf::IStagePlanning {
 public:
  curf::Status discover(const curf::RunContext&) noexcept override {
    return curf::success();
  }
  curf::Status planning_info(curf::PlanningStageInfo& info) const noexcept override {
    info = {};
    return curf::success();
  }
  curf::Status select_shape(curf::PlanShape shape) noexcept override {
    if (shape.windows < 1 || shape.windows > 512)
      return curf::failure(curf::StatusCode::invalid_argument,
                              "planned block must have 1 to 512 windows");
    return curf::success();
  }
};
```

A memory-planned config needs only `memory_plan: {pulses_per_block: N}` under
`execution`; the other planning options have working defaults. `--memory-plan` on
the command line writes the selected plan, each stage's contribution and the block
mapping to stderr.

## Registration

The registration ties the `StageInfo`, the schema and a factory together:

```cpp
Status register_cell_averaging_cfar(Registry& registry) noexcept {
  return registry.add_stage(
      {kInfo, &kParams,
       {nullptr,
        [](void*, const Params&, IStage*& stage) noexcept {
          return create_stage<CellAveragingCfar>(stage);
        },
        delete_stage},
       {}, true});
}
```

`StageRegistration{info, schema, StageFactory{state, create, destroy}, owner,
derives_capacity}`. `create_stage<T>(out, args...)` constructs `T` inside
`guarded_setup`; `delete_stage` deletes it. The empty `RegistryOwner` (`{}`) is
valid because the metadata and schema are `constexpr` with process lifetime.
`derives_capacity` (default `false`) declares that the stage implements
`IStageCapacity`. It must agree with the created object: the composer refuses a
stage whose declaration disagrees with `$.stages.<name>.type: stage type <type>
implements IStageCapacity but its registration does not declare
derives_capacity` (or `declares derives_capacity but does not implement
IStageCapacity`). `--json-schema` uses the declaration: a deriving stage's
`capacity` offers only `inputs`; any other stage with outputs requires
`capacity.outputs`.
`needs_run_context` (default `false`, after `derives_capacity`) declares that
the stage's `prepare` refuses a run context without a scene snapshot and phase
references, as the shipped simulation stages do. A C++ host that prepares
without a run context can ask first: `Composition::check_without_run_context`
refuses such a pipeline before anything is prepared and names the stage.
`curf-run` always passes a run context. `prepare` must still make its own
check: a C++ host may prepare without asking.

One source file defines the plug-in's two C entry points with
`CURF_DEFINE_PLUGIN`, from the header that `curf_add_plugin` generates:

```cpp
#include "custom_cfar.hpp"
#include "curf_plugin_build.hpp"

namespace example::custom_cfar {
  curf::Status register_types(curf::Registry& registry) noexcept {
    curf::Status status = register_cell_averaging_cfar(registry);
#ifdef CUSTOM_CFAR_DETECTOR_ONLY
    return status;  // the override plugin registers only the detector
#else
    return curf::is_ok(status) ? register_detection_gate(registry) : status;
#endif
  }
}  // namespace example::custom_cfar

CURF_DEFINE_PLUGIN(example::custom_cfar::register_types)
```

Registration is one transaction: if any `add_stage` fails or the function returns
a failure, every type of that plug-in is rolled back. Building, the generated
header and the loader's checks are in [Package and load a plug-in](package-a-plugin.md).

## Replacing a shipped stage

Two ways, both shown by the example.

**Change the type name in the config.** Register the new stage under its own name
with the shipped stage's ports, and change one line of the pipeline config:

```diff
   cfar:
-    type: curf.dsp_cfar.cfar
+    type: example.cfar.cell_averaging
```

The shipped stage's plug-in then does not need to be loaded.

**Register under the shipped name (override).** Build the same class with the
shipped name and load it after the plug-in that registers that name, marked as an
override. The example's CMake builds a second plug-in,
`libcustom_cfar_override_plugin.so`, from the same source with
`CUSTOM_CFAR_STAGE_NAME="curf.dsp_cfar.cfar"`. The unchanged `baseline.yaml` then runs
the example detector:

```bash
<install-prefix>/bin/curf-run <repo>/examples/simulation/plugins/custom-cfar/config/baseline.yaml \
  --plugin <install-prefix>/lib/curf/plugins/libcurf_simulation_plugin.so \
  --plugin <install-prefix>/lib/curf/plugins/libcurf_dsp_pc_rd_plugin.so \
  --plugin <install-prefix>/lib/curf/plugins/libcurf_dsp_cluster_plugin.so \
  --plugin <install-prefix>/lib/curf/plugins/libcurf_signal_io_plugin.so \
  --plugin <install-prefix>/lib/curf/plugins/libcurf_dsp_cfar_plugin.so \
  --plugin <plugin-prefix>/lib/curf/plugins/libcustom_cfar_override_plugin.so --plugin-override \
  --set stages.pd_output.params.output_dir=<out>/override/raw \
  --set stages.detections.params.output_dir=<out>/override/detections
```

- `--plugin-override` applies to the `--plugin` before it. In a config the same is
  `plugins: [{path: <absolute path>, override: true}]`.
- Order matters. Loaded without the override flag, or before the shipped plug-in,
  the load fails with `$.plugins: registration rolled back: registered type name
  already exists; override was not authorized`.
- An override replaces every use of that name in the run.

## Adding a stage

A new stage is a new type name and a new node in the config, with flows that route
through it. `examples/simulation/plugins/custom-cfar/config/swap-gate.yaml` puts the gate between the detector and its two
consumers:

```yaml
  gate:
    type: example.detection.gate
    params: {range_bin_min: 18, range_bin_max: 57, doppler_bin_min: 14, doppler_bin_max: 28}
flows:
- [cfar.frame_out, gate.frame]
- [gate.frame_out, clusters.frame]
- [gate.frame_out, detections.frame]
```

A stage type from a plug-in is named in a pipeline config. A scenario file cannot
name a stage type (the scenario expander writes the shipped type names, for
example `curf.dsp_cfar.cfar` in `src/simulator/scenario/src/pd.cpp`). Expand the scenario to a
pipeline config and edit that, or load the replacement as an override. To expand,
from `<repo>`:

```bash
<install-prefix>/bin/curf-run examples/simulation/scenarios/fmcw/point-target/fmcw-scenario.yaml \
  --expand <out>/expanded.yaml
```

See [CLI reference](../../../reference/simulation/cli.md) for `--expand`.

The shipped `curf.dsp_cluster.detection_cluster` needs `max_detections` and
`cluster_extents` (see [Detection clustering](../../../reference/simulation/plugins/dsp_cluster.md)). Its
`clusters` output may be left unconnected.

## Testing a stage

All commands below run from `<repo>` with the SDK at `<install-prefix>` and the
example plug-in installed at `<plugin-prefix>`; build steps are in
[Package and load a plug-in](package-a-plugin.md).

**1. List and describe.** `--list` and `--describe` see only the plug-ins given on
the command line:

```bash
<install-prefix>/bin/curf-run --list \
  --plugin <plugin-prefix>/lib/curf/plugins/libcustom_cfar_plugin.so
```

```text
[{"name":"example.cfar.cell_averaging","kind":"stage"},{"name":"example.detection.gate","kind":"stage"}]
```

`--describe example.cfar.cell_averaging` prints the params as JSON Schema, the
ports with their contract IDs (`[10,1,0]` is `DetectionMapBlock` 1.0) and the model
slots.

**2. Validate.** `--validate` composes the whole pipeline, including
`output_capacities`, and calls every stage's `configure` on the host, without
preparing or running it. Load every plug-in the config uses:

```bash
<install-prefix>/bin/curf-run examples/simulation/plugins/custom-cfar/config/swap.yaml --validate \
  --plugin <install-prefix>/lib/curf/plugins/libcurf_simulation_plugin.so \
  --plugin <install-prefix>/lib/curf/plugins/libcurf_dsp_pc_rd_plugin.so \
  --plugin <install-prefix>/lib/curf/plugins/libcurf_dsp_cluster_plugin.so \
  --plugin <install-prefix>/lib/curf/plugins/libcurf_signal_io_plugin.so \
  --plugin <plugin-prefix>/lib/curf/plugins/libcustom_cfar_plugin.so
```

```text
{"valid":true}
```

**3. Run.** The same command without `--validate`, with the writers' output
directories set:

```bash
<install-prefix>/bin/curf-run examples/simulation/plugins/custom-cfar/config/swap.yaml \
  --plugin <install-prefix>/lib/curf/plugins/libcurf_simulation_plugin.so \
  --plugin <install-prefix>/lib/curf/plugins/libcurf_dsp_pc_rd_plugin.so \
  --plugin <install-prefix>/lib/curf/plugins/libcurf_dsp_cluster_plugin.so \
  --plugin <install-prefix>/lib/curf/plugins/libcurf_signal_io_plugin.so \
  --plugin <plugin-prefix>/lib/curf/plugins/libcustom_cfar_plugin.so \
  --set stages.pd_output.params.output_dir=<out>/swap/raw \
  --set stages.detections.params.output_dir=<out>/swap/detections
```

The example's seven runs are `baseline` (shipped detector; load
`libcurf_dsp_cfar_plugin.so` instead of the example plug-in), `swap`,
`swap-gate`, `swap-planned`, `swap-gate-split` and `noise-only` (each with its own
config and the example plug-in), and `override` (the command in
[Replacing a shipped stage](#replacing-a-shipped-stage)). Write each to
`<out>/<run>/`.

**4. Check the output.** The detection writer writes `frames.jsonl` and one raw
little-endian file per map and block, `block-<n>-<role>.<dtype>`; the format is
in [Signal and detection output](../../../reference/simulation/plugins/signal_io.md). The example's checker reads
them with Python 3 and numpy:

```bash
python3 -I examples/simulation/plugins/custom-cfar/check.py <out> --all
```

It checks target detection against cells computed from the scene geometry, the
false-alarm fraction of the noise-only run, the gate, the override, that the
memory-planned and split runs equal the unplanned ones exactly, and the peak
signal-to-noise ratio against the radar equation. All nine checks passed against
the installed SDK. The expected range bins follow the sampling convention in
[Conventions](../../../reference/simulation/conventions.md); the signal amplitude normalization is in
[Signal synthesis](../../../explanation/simulation/physics/signal-synthesis.md).

What to compare in your own tests:

- **Against the shipped stage.** Run the same config with the shipped type and with
  the replacement. The example's check 4 requires the shipped detector to find the
  same targets; check 6 requires the override run's `rdmap_detects` to equal the
  swap run's.
- **Planned against unplanned.** Add `execution.memory_plan` and require identical
  output (check 7).
- **Split CPI.** `pulses_per_block` smaller than the CPI exercises absent inputs
  (check 9).

## What a stage cannot do

- Signal synthesis is one closed stage, `curf.simulation.stage.synthesize`. A plug-in
  stage can replace it as a whole but cannot replace part of it; the plug points
  inside the simulation chain are models (see
  [Write a model](write-a-model.md)).
- A stage plug-in cannot add a new contract type that derives its capacity: only
  contracts whose layout the SDK knows can be sized by `IStageCapacity`.
- One registration gives one type name. Serving a class under two names, as the
  override example does, takes a second registration (the example uses a second
  plug-in target and a compile definition).
- Plug-in paths must be absolute (or basenames found in an absolute search
  directory), so a committed config cannot carry a portable `plugins:` list; pass
  the plug-ins on the command line. See [Package and load a plug-in](package-a-plugin.md).
