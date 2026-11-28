# Writing a model

A model is an object a stage (or another model) binds through a named slot and
calls through a fixed C++ interface: an antenna pattern, a waveform, a timeline,
a scene, an RCS model, a scattering mechanism, a propagation model, a receiver
effect, kinematics or an environment. A model from a plug-in replaces a shipped
model by appearing under a new type name in the config's `models:` section; the
stages that bind it do not change. Whole processing steps are stages; see
[stage-author-guide.md](stage-author-guide.md). Building and loading the plug-in
is in [plugin-packaging.md](plugin-packaging.md).

The worked example is `examples/plugins/radar-effects`, a plug-in built against
the installed SDK only. It registers eight models:

| Type name | Interface | What it does |
| --- | --- | --- |
| `example.receiver.adc` | `IReceiverEffect` | Uniform mid-rise IQ quantizer with clipping. |
| `example.antenna.cos_power` | `IAntennaPattern` | Scalar power pattern `G0 cos(theta)^n` in front of its boresight. |
| `example.propagation.range_loss` | `IPropagation` | One-way loss in dB/km on each leg. |
| `example.scattering.static_points` | `IScatteringMechanism` | Fixed points emitted as carriers. |
| `example.rcs.scaled` | `IRcsModel` | `factor` times the nominal RCS. |
| `example.waveform.nlfm` | `IWaveform` | Tangent-FM chirp delivered as a `sampled` form. |
| `example.waveform.sampled_code` | `IWaveform` | Real phase code delivered as a `sampled` form. |
| `example.timeline.staggered` | `ITimeline` | Fast-time pulses on a repeating staggered PRI. |

The shipped models in `src/simulator/plugins/simulation/radio/` (declared in
`radio_models.hpp`; implemented in `timeline.cpp`, `waveform.cpp`,
`fmcw_waveform.cpp`, `antenna.cpp`, `propagation.cu` and `platform.cpp`)
implement the same interfaces and are the reference for
timelines, waveforms, antennas, propagation and kinematics.

## The model interfaces

Every model derives from `IModel` (`curf/simulation/interfaces.hpp`):

```cpp
class IModel {
 public:
  virtual ModelInfo info() const noexcept = 0;
  virtual Status prepare(const RunContext& run) noexcept = 0;
  virtual WorkspaceRequirements workspace_requirements(std::int32_t pulses_per_block) const noexcept;
};
```

and from exactly one plug-point interface. `ModelInfo` names the type, the
interface it implements and its version:

```cpp
struct ModelInfo {
  const char* type_name;     // registry name, e.g. "example.receiver.adc"
  const char* interface_id;  // e.g. "IReceiverEffect"
  std::uint16_t interface_major, interface_minor;
  std::uint32_t capabilities;  // interface-specific bits
  ReusePolicy reuse = ReusePolicy::block_retired;
};
```

The interfaces a plug-in model can implement, with the version every shipped slot
asks for (a model must declare at least this minor version; see
[Version and capability matching](#version-and-capability-matching)):

| `interface_id` | Version | Main calls | Tensors |
| --- | --- | --- | --- |
| `IReceiverEffect` | 1.0 | `domains()`; `describe(in, out)` at composition; `apply(pulse, in, out, ctx)` per block | `SignalBlock` in and out on the device; `out` may alias `in` exactly. |
| `IAntennaPattern` | 1.0 | `capabilities()`; `field(directions, frequency_hz, beam_cmd_id, out, ctx)` | `directions` f64 `[T, C, 3]` unit vectors, platform body frame; `frequency_hz` f64 `[T]`; `beam_cmd_id` u32 `[T]`; `out` c64 `[T, C, 2]` (H, V), amplitude sqrt(power gain). CUDA tensors; `out` must not overlap the inputs. |
| `IPropagation` | 1.0 | `apply(pulse, batch, extra, ctx)` | Scales the carrier batch in place on the device; image carriers go to `extra` only with `kAddsCarriers`. |
| `IScatteringMechanism` | 1.1 | `capacity(out)` at composition; `prepare_collection(scene, lookahead, ctx)`; `evaluate(pulse, scene, sink, ctx)` per block; optional `truth`, `drained_status` | Reserves carrier storage from the sink, fills it on `ctx.stream`, submits it. Positions relative to the pulse block's anchor; amplitude in sqrt(m^2). |
| `IPointScene` | 1.1 | `target_capacity()`; `snapshot(epoch, t, output, count)` host; `evaluate(epoch, t_s, count, state, ctx)` device; `evaluate_workspace_bytes` | `state` f64 `[times, count, 6]` (position m, velocity m/s) in CUDA memory. |
| `IRcsModel` | 1.2 | `sample(queries, rcs_sqm)` host; `sample_device(targets, transmissions, geometry, rcs_sqm, ctx)`; `sample_workspace_bytes` | `rcs_sqm` f64 `[transmissions, targets]` in CUDA memory; `geometry` looks f64 `[T, N, 3]`, wavelengths f64 `[T]`. The host call is the reference for the device call. |
| `IWaveform` | 1.0 | `count()`; `describe(id)`; `form(id, out)` host; `samples(id, fs, out, ctx)`; `spectrum(id, f, out, ctx)`; `phase(id, t, out, ctx)` | `samples` c64 `[N]`; `spectrum` frequencies `f64 [K]`, out c64 `[K]`; `phase` `f64 [N]` in cycles. |
| `ITimeline` | 1.0 | `describe(out)`; `total_windows()`; `windows`, `transmissions`, `transmit_history`, `transmit_count`, `units` (host calls) | Fill caller-owned host tensors; `out.count` is the capacity on entry and the row count on return. `transmit_count` returns the row count of `transmit_history` without the rows; the default covers a timeline with no look-back, and a timeline with one must override it (`a timeline with a look-back must report its transmit counts`). |
| `IKinematics` | 1.0 | `entity_id()`; `pose(epoch, t_s, pos, vel, attitude, angular_velocity)`; optional `articulation` | f64 `[N]` times in, f64 `[N, 3]` position (m) and velocity (m/s), `[N, 4]` body-to-scene quaternion, `[N, 3]` angular velocity (rad/s) or an empty view. |
| `IArrayGeometry` | 1.0 | `elements()`; `element_layout`; `transmit_antennas()`; `transmit_layout`; `channel_weights` | f64 `[E, 3]` body-frame receive positions (m), u32 `[E]` pattern IDs, f64 `[A, 3]` body-frame transmit antenna positions (m; a transmission's `tx_config_id` is its row), c64 `[Ch, E]` weights. |
| `IEnvironmentModel` | 1.0 | `fields()`; `reserve_samples(capacity, ctx)`; `sample(...)`; `grid(...)`; `spectral_moments(band, out, ctx)` | `sample`: f32 `[N, 3]` points relative to an `f64 [3]` anchor, `f64 [M]` times, u32 `[N]` time indices, out f32 `[N, K]`, all on the device. `sample` never allocates, copies to or from the host, or synchronizes. A caller that samples outside the times it simulates (a time stencil, a breaker slot's start) declares that reach in `EnvSampleCapacity::time_before_s` and `time_after_s`; a model that answers in a bounded time window widens it by the largest reach declared. |

Units and frames follow [conventions.md](../conventions.md). The fields of
`SignalBlock`, `PulseBlock`, `CarrierBatch` and the other records are in
[contracts.md](../contracts.md).

### Rules for every model

- Every call is `noexcept`. Every fallible call returns `Status` (queries such as `info()`,
  `capabilities()`, `count()` or `workspace_requirements()` return their value directly); an
  unsupported operation returns
  `not_supported` (several interfaces have default methods that do so).
- Device calls take an `ExecCtx`: `stream`, logical `device` (0 inside the
  process), `alloc`, `workspace`, `rng` and `limits`. Enqueue all work on
  `ctx.stream` with no host wait. `ctx.workspace` is scratch leased to this call
  only; it must not be kept or used on another stream.
- A `TensorView` is a borrowed dense row-major view (`data`, `dtype`, `device`,
  `rank`, `device_id`, `shape`). CUDA data has 256-byte alignment. The caller
  keeps the storage alive until the queued work completes. Check dtype, device,
  rank and shape before launching, as the ADC does.
- `prepare(run)` is called once before the first block, after the models this
  model binds are prepared. It may allocate through `run.alloc` or
  `prepare_tensor(run, ...)` (`curf/simulator/runtime/executor.hpp`).
- `workspace_requirements(pulses_per_block)` declares per-call scratch and
  persistent bytes. A model that declares nonzero bytes runs only in a pipeline
  with `execution.memory_plan`: without one, the call context fails with "model
  workspace needs planned preparation" (`src/simulator/runtime/executor/planning.cpp`,
  `model_call_context`). The persistent store is borrowed in `prepare` with
  `prepare_model_persistent(run, *this, view)`.
- A model may also implement `IStagePlanning` (`curf/simulator/runtime/planning.hpp`) for
  memory it allocates itself. Its `planning_info` may set only
  `private_allocations` and `maximum_windows`. Such a model cannot be bound by
  another model: composition refuses it with "a model that implements
  IStagePlanning cannot be bound by another model".
- Reuse policy: `block_retired` (default), `gpu_complete` (after earlier GPU work
  completes) or `immutable_model` (any time; no per-call mutation). The ADC
  uses `immutable_model`.

### Waveforms: a closed family list

The synthesize stage reads the waveform through `form(id, out)` and evaluates the
returned `WaveformForm` in its own kernels. The family is one of `lfm`,
`gaussian`, `rectangular`, `ideal_fd`, `phase_code`, `stepped_fm`, `fmcw` and
`sampled`. Synthesis evaluates every family exactly except `sampled`, which it
interpolates (cubic) from a table the model fills at `prepare` and owns. A
waveform law that is not in the list is delivered as `sampled`, as
`example.waveform.nlfm` does; choose the table rate well above the bandwidth.
Signal synthesis itself is one closed stage, `curf.simulation.stage.synthesize`, and is
not a set of replaceable models; see
[physics/signal-synthesis.md](../physics/signal-synthesis.md).

## Registering a model

The ADC's metadata, schema and factory (`examples/plugins/radar-effects/src/adc_quantizer.cu`):

```cpp
constexpr ModelInfo metadata{"example.receiver.adc",
                             "IReceiverEffect",
                             1,
                             0,
                             0,
                             ReusePolicy::immutable_model};
...
Status create(void*, const Params& params, IModel*& out) noexcept {
  return create_model<AdcQuantizer>(out, params);
}
...
curf::Status register_adc_quantizer(curf::Registry& registry) noexcept {
  return registry.add_model({metadata, &schema, {nullptr, create, delete_model}, {}});
}
```

`ModelRegistration{info, schema, ModelFactory{state, create, destroy}, owner,
models, model_count}`. `create_model<T>(out, args...)` constructs `T` inside
`guarded_setup`, so the constructor may read params with the throwing accessors
of `curf/simulator/config/params.hpp` and throw `ParamError`:

```cpp
explicit AdcQuantizer(const Params& params) {
  const std::int64_t bits = integer(get(params, "bits"));
  const double full_scale = number(get(params, "full_scale"));
  require(bits >= 1 && bits <= 24 && full_scale > 0,
          "ADC needs 1..24 bits and a positive finite full_scale");
  ...
}
```

The schema is a `ParamSchema` exactly as for a stage
([stage-author-guide.md](stage-author-guide.md#parameters)); `curf-run
--describe TYPE` prints it with the interface:

```text
{"name":"example.receiver.adc","kind":"model","params":{...},"interface":{"id":"IReceiverEffect","major":1,"minor":0,"capabilities":0},"models":[]}
```

The plug-in's entry point registers every model in one function and defines the
two C entry points with `CURF_DEFINE_PLUGIN` (`src/plugin.cpp`):

```cpp
curf::Status register_types(curf::Registry& registry) noexcept {
  curf::Status status = register_adc_quantizer(registry);
  if (curf::is_ok(status)) status = register_cos_power_antenna(registry);
  ...
  return status;
}
...
CURF_DEFINE_PLUGIN(example::radar_effects::register_types)
```

### A model that binds other models

A model can declare its own slots in `ModelRegistration::models` and implement
`IModelBinder::bind(const ModelBindings&)` (`curf/simulator/stage.hpp`). The
composer creates the bound models first, calls `bind` once right after creating
this model and before any capacity query or `prepare`, prepares the bound models
before this one, and refuses cycles. In a config:

```yaml
models:
  pd_points:
    type: curf.simulation.scattering.points
    models: {scene: scene, rcs: rcs}
```

`curf-run --describe` prints a model's own slots under `models`, each with
its `optional` and `repeated` flags; the table below lists those of the shipped
models.

## How a stage binds a model

A stage declares its slots in `StageInfo::models`:

```cpp
struct ModelSlotInfo {
  const char* name;
  const char* interface_id;
  std::uint16_t interface_major, interface_minor;
  std::uint32_t required_capabilities;
  bool optional = false;
  bool repeated = false;
};
```

The config binds a model instance to each slot by name; a repeated slot takes a
list, kept in order:

```yaml
stages:
  pd_receive:
    type: curf.simulation.stage.receive
    models: {effects: [pd_noise, adc]}
```

In `configure(params, models)` (and in `output_capacities`, through
`query.models`) the stage finds each binding with `models.at(slot, index)` and
`models.size(slot)`, and casts it to the interface with `dynamic_cast`. The shipped
receive stage does:

```cpp
for (std::size_t i = 0; i < bindings.size(0); ++i) {
  auto* effect = dynamic_cast<IReceiverEffect*>(bindings.at(0, i));
  if (!effect) return invalid("receive effect binding is not an IReceiverEffect");
  out.push_back(effect);
}
```

In `execute` it gets the model's call context, which carries the model's planned
scratch, with `model_call_context(context, *model, exec)`
(`curf/simulator/runtime/planning.hpp`) and passes that `ExecCtx` to the model. A stage
that binds a model with nonzero scratch or persistent storage sets
`PlanningStageInfo::model_contexts` in its planning declaration.

### Version and capability matching

At composition each bound model must satisfy its slot: the same `interface_id`,
the same major version, a minor version at least the slot's, and every bit of the
slot's `required_capabilities` in `ModelInfo::capabilities`. Otherwise the
composer names what differs:

```text
$.stages.pd_scatter.models.tx_antenna: model example.receiver.adc implements IReceiverEffect; slot tx_antenna takes IAntennaPattern
```

(from binding `example.receiver.adc` to the scatter stage's antenna slot). A version
that differs gives both versions; missing capabilities are named as fields for an
`IEnvironmentModel` slot (`model curf.ocean_surface.components lacks fields that
slot sea needs: wind_velocity`) and as a hexadecimal mask otherwise. Other
composition errors: a required slot left unbound ("required model slot is
missing"), a list given to a single slot, and a model defined but bound nowhere
(`$.models.adc: named model is unused`).

## Model slots in shipped stages and models

Every slot below accepts any model that declares the interface and version,
except those in [Slots that accept only the shipped class](#slots-that-accept-only-the-shipped-class).
"opt" is an optional slot, "list" a repeated one. Each stage still checks what it
needs from the model at composition (for example PD range-Doppler requires a
timeline that reports `uniform_pri`); the plug-in pages state those checks.

Stage slots (names, interfaces, versions and the `optional` and `repeated`
flags from `curf-run --describe`):

| Stage | Slot: interface (version) |
| --- | --- |
| `curf.simulation.stage.schedule` | `timeline`: ITimeline (1.0); `platform`: IKinematics (1.0); `array`: IArrayGeometry (1.0), opt; `receiver_platform`: IKinematics (1.0), opt |
| `curf.simulation.stage.scatter` | `mechanism`: IScatteringMechanism (1.1), list; `tx_antenna`, `rx_antenna`: IAntennaPattern (1.0); `propagation`: IPropagation (1.0); `timeline`: ITimeline (1.0) |
| `curf.simulation.stage.synthesize` | `waveform`: IWaveform (1.0); `timeline`: ITimeline (1.0); `tx_pattern`, `rx_pattern`: IAntennaPattern (1.0), opt |
| `curf.simulation.stage.receive` | `effects`: IReceiverEffect (1.0), list |
| `curf.dsp_pc_rd.pulse_compression`, `curf.dsp_pc_rd.range_doppler` | `waveform`: IWaveform (1.0); `timeline`: ITimeline (1.0) |
| `curf.dsp_fmcw_fft.range_fft`, `curf.dsp_fmcw_fft.doppler_fft` | `timeline`: ITimeline (1.0), opt; `waveform`: IWaveform (1.0), opt |
| `curf.dsp_beamforming.beamforming` | `array`: IArrayGeometry (1.0); `timeline`: ITimeline (1.0) |
| `curf.ocean_surface.probe` | `sea`: IEnvironmentModel (1.0) with `kEnvElevation` |
| `curf.simulation.sar.image`, `curf.simulation.sar.image_td` | `timeline`: ITimeline (1.0); `waveform`: IWaveform (1.0); `reference`: ISarImageReference (1.0), shipped class only |
| `curf.simulation.io.block_writer` | `waveform`: IWaveform (1.0); `timeline`: ITimeline (1.0); `reference`: ISarImageReference (1.0), opt, shipped class only |

`curf.dsp_cfar.cfar`, `curf.dsp_cluster.detection_cluster`, `curf.dsp_mti.mti`,
`curf.dsp_fmcw_fft.rx_combine`, `curf.signal_io.signal_writer` and
`curf.signal_io.detection_writer` have no model slots.

Model slots (from `curf-run --describe`; "shipped class only" and the capability notes come from the binding code):

| Model | Slot: interface (version) |
| --- | --- |
| `curf.simulation.timeline` | `waveform`: IWaveform (1.0), opt (bound for a dechirped timeline) |
| `curf.simulation.platform.oscillation` | `base`: IKinematics (1.0) |
| `curf.simulation.platform.seakeeping` | `base`: IKinematics (1.0); `sea`: IEnvironmentModel (1.0), must also implement `IWaveComponents`; `timeline`: ITimeline (1.0) |
| `curf.simulation.scene.points` | `kinematics`: IKinematics (1.0), opt, list |
| `curf.simulation.rcs.forward_scatter` | `base`: IRcsModel (1.2) |
| `curf.simulation.scattering.points` | `scene`: IPointScene (1.1); `rcs`: IRcsModel (1.2) |
| `curf.land_clutter.clutter` | `timeline`: ITimeline (1.0); `waveform`: IWaveform (1.0) |
| `curf.terrain.clutter` | `terrain`: IEnvironmentModel (1.0), shipped class only; `timeline`: ITimeline (1.0); `waveform`: IWaveform (1.0); `platform`: IKinematics (1.0), opt; `objects`: IKinematics (1.0), opt, list, shipped class only; `meshes`: IComplexSceneMesh (1.0), opt, list |
| `curf.terrain.placement` | `terrain`: IEnvironmentModel (1.0) with `kEnvElevation`, shipped class only |
| `curf.sea_clutter.ocean` | `sea`: IEnvironmentModel (1.0) with the sea fields it samples; `hulls`: IComplexSceneMesh (1.0), opt, list |
| `curf.wake.vessels` | `sea`: IEnvironmentModel (1.0); `vessels`: IComplexSceneMesh (1.0), opt, list; `timeline`: ITimeline (1.0) |
| `curf.complex_scene.mesh` | `kinematics`: IKinematics (1.0), opt, list |
| `curf.complex_scene.points`, `curf.complex_scene.po` | `scene`: IComplexSceneMesh (1.0), shipped class only |
| `curf.complex_scene.sbr` | `scene`: IComplexSceneMesh (1.0), shipped class only; `timeline`: ITimeline (1.0); `platform`: IKinematics (1.0) |
| `curf.complex_scene.scene_sbr` | `meshes`: IComplexSceneMesh (1.0), list, shipped class only; `surface`: IEnvironmentModel (1.0), opt; `timeline`: ITimeline (1.0); `platform`: IKinematics (1.0) |

`IComplexSceneMesh` is an interface ID with no class of that name. Composition
checks the ID and version; the consuming model's `bind`, which also runs at
composition (so `--validate` reaches it), then casts each bound model to the
public `IRigidMesh` (`curf/simulation/interfaces.hpp`) and refuses one that does
not implement it. A plug-in model that declares `"IComplexSceneMesh"` 1.0 and
implements `IRigidMesh` passes that cast in the `hulls`, `vessels` and terrain
`meshes` slots. Each consumer then adds its own conditions:

| Slot | Conditions after the cast | Code |
| --- | --- | --- |
| `hulls` of `curf.sea_clutter.ocean` | The build has the complex-scene tracer (OptiX). The mesh has triangles and no open edges. If `mesh_kinematics()` implements `IEnvironmentSource`, its sea has the same root as the clutter's sea. | `src/simulation/sea_clutter/hulls/hull_masks.cpp`, `HullMasks::bind`, `HullMasks::prepare` |
| `vessels` of `curf.wake.vessels` | Each entry of the `vessels` parameter names, by `mesh_id`, exactly one bound mesh's `mesh_label()`. If `mesh_kinematics()` implements `IEnvironmentSource`, its sea has the same root as the wake's base sea. | `src/simulator/plugins/wake/model/wake_model.cpp`, `WakeModel::bind`, `WakeModel::check_vessel_seas` |
| `meshes` of `curf.terrain.clutter` | The build has the tracer. The mesh has triangles and no open edges. `mesh_kinematics()` is a shipped `curf.terrain.placement` model on the clutter's terrain that is also bound in the clutter's `objects` slot, so a plug-in mesh needs a kinematics slot of its own bound to such a placement. | `src/simulator/plugins/terrain/mechanism/mesh_shadows.cpp`, `MeshShadows::bind` |

The ctests `wake.model.*` (`tests/wake/model_test.cpp`) bind a test-only
`IRigidMesh` class (`FakeMesh`, `tests/wake/fakes.hpp`) to an
`curf.wake.vessels` model created from the shipped wake plug-in. No test binds a
non-shipped mesh in the `hulls` or terrain `meshes` slots.

### Slots that accept only the shipped class

These slots look like plug points but cast the bound model to a private shipped
class or interface and refuse anything else at setup:

| Slot | Accepts only | Refusal |
| --- | --- | --- |
| `reference` of `curf.simulation.sar.image`, `curf.simulation.sar.image_td` | `curf.simulation.sar.matched_fd`, `curf.simulation.sar.matched_td` | "SAR reference needs the installed reference model" (`bind_sar_reference`, `src/simulator/plugins/simulation/sar/matched_reference.cpp`). `ISarImageReference` has no public interface class. |
| `reference` of `curf.simulation.io.block_writer` | the same two models | "SAR reference is not sealed" (`match_sar_reference`, same file), on the first block rather than at setup |
| `scene` of `curf.complex_scene.points`, `.po`, `.sbr` | `curf.complex_scene.mesh` | "complex scene mechanism needs a complex_scene mesh model" (`src/simulator/plugins/complex_scene/stage/mechanism.cpp`) |
| `meshes` of `curf.complex_scene.scene_sbr` | `curf.complex_scene.mesh` | "complex scene scene_sbr meshes must be complex_scene meshes" (`src/simulator/plugins/complex_scene/stage/scene_mechanism.cpp`) |
| `terrain` of `curf.terrain.clutter` | `curf.terrain.surface` | "terrain clutter needs curf.terrain.surface in its terrain slot" (`src/simulator/plugins/terrain/mechanism/clutter_mechanism.cpp`) |
| `objects` of `curf.terrain.clutter` | `curf.terrain.placement` on the clutter's terrain | "terrain clutter objects must be curf.terrain.placement models on the clutter's terrain surface" (same file) |
| `terrain` of `curf.terrain.placement` | `curf.terrain.surface` | "placement terrain must be curf.terrain.surface" (`src/simulator/plugins/terrain/placement/placement_model.cpp`) |

The terrain slots cast to the plug-in's private interfaces `ITerrainLayers` and
`ITerrainObject` (`src/simulation/terrain/layers/terrain_layers.hpp`,
`src/simulation/terrain/mechanism/terrain_object.hpp`), which are not installed. This
list covers every cast of a bound model to a class or interface outside the public
headers in `plugins/`.

### Other limits of the shipped binders

- The receive stage refuses an effect whose `describe()` changes the domain or
  the dtype ("receive effects may not change the domain or dtype",
  `src/simulator/plugins/simulation/receiver/receive_stage.cpp`), although
  `IReceiverEffect` allows a dtype change.
- The scatter stage requires `IScatteringMechanism` 1.1; a 1.0 mechanism is
  refused at composition. A mechanism provides truth only when it sets
  `kMechanismProvidesTruth` in `ModelInfo::capabilities`. With truth enabled, a
  scatter stage needs at least one such mechanism, so a pipeline whose mechanisms
  provide no truth needs `execution.truth_enabled: false`
  (`src/simulator/plugins/simulation/synthesis/scatter_stage.cu`).

## Using a plug-in model

Load the plug-in with `--plugin`, define the model in `models:` and bind it in
the stage's slot. With `--set` on the shipped PD example, from `<repo>`:

```bash
<install-prefix>/bin/curf-run examples/pulse-doppler-radar/simulate-data/config/pd.yaml \
  --plugin <install-prefix>/lib/curf/plugins/libcurf_simulation_plugin.so \
  --plugin <install-prefix>/lib/curf/plugins/libcurf_dsp_pc_rd_plugin.so \
  --plugin <install-prefix>/lib/curf/plugins/libcurf_dsp_cluster_plugin.so \
  --plugin <install-prefix>/lib/curf/plugins/libcurf_signal_io_plugin.so \
  --plugin <install-prefix>/lib/curf/plugins/libcurf_dsp_cfar_plugin.so \
  --plugin <plugin-prefix>/lib/curf/plugins/libradar_effects_plugin.so \
  --set "models.adc={type: example.receiver.adc, params: {bits: 8, full_scale: 2.0e-5}}" \
  --set "stages.pd_receive.models.effects=[pd_noise, adc]" \
  --set stages.pd_output.params.output_dir=<out>/raw \
  --set stages.detections.params.output_dir=<out>/detections
```

Add `--validate` to check the composition without running it. Replacing an
existing model keeps its instance name, so its bindings stay:

```bash
  --set "models.pd_tx_pattern={type: example.antenna.cos_power, params: {peak_gain: 10.0, exponent: 4.0}}"
```

In a pipeline config the same binding is:

```yaml
models:
  adc:
    type: example.receiver.adc
    params: {bits: 8, full_scale: 2.0e-5}
stages:
  pd_receive:
    type: curf.simulation.stage.receive
    models: {effects: [pd_noise, adc]}
```

## Testing a model

1. `curf-run --list --plugin <plugin-prefix>/lib/curf/plugins/libradar_effects_plugin.so`
   lists the plug-in's types; `--describe TYPE` (with the same `--plugin`) prints
   the schema and the interface.
2. `--validate` on a config that binds the model checks the slot match and, for a
   receiver effect, its `describe()` against the stage's input.
3. A run exercises `prepare` and the device calls.
4. Compare against a closed-form expectation. The repository's physics tests for
   the radar-effects models live in `tests/physics_pipeline/`
   (`test_receiver.py`, `test_antenna_loss.py`, `test_scatter.py`,
   `test_waveform.py`, `test_timeline.py`, `test_bistatic.py`) and run as the ctests
   `physics.pipeline.receiver`, `physics.pipeline.antenna_loss`,
   `physics.pipeline.scatter`, `physics.pipeline.waveform`,
   `physics.pipeline.timeline` and `physics.pipeline.bistatic`. The fixture test
   `physics.pipeline.radar_effects_plugin` builds the example out of tree against the
   build's installed SDK first.
