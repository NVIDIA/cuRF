<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Configuring a pipeline from code

A C++ program can give `Composition` and `Session` the pipeline document as an
in-memory tree instead of YAML text, and build the run context the same way.
The tree path parses no pipeline text, converts no units and applies no
overrides; it builds the same sealed pipeline as YAML text with the same
values. Data files that a model reads itself are outside this guarantee: the
seakeeping model reads its RAO table (`rao_path`), a YAML file, with
`config::parse_yaml_tree` when it is created, on either path. Composition,
preparation and execution are those of [architecture.md](../architecture.md).

| Entry | Takes | Header |
|---|---|---|
| `Composition::configure(const Params&, config::Error&)` | The pipeline document as a tree | `<curf/simulator/runtime/composer.hpp>` |
| `Session::configure(const Params&, config::Error&)` | The same, for the queued Session | `<curf/simulator/runtime/session.hpp>` |
| `RunContextOwner::from_params(const Params&, RunContextOwner&, config::Error&, const config::Limits& = {})` | The run-context document as a tree | `<curf/simulator/runtime/run_context.hpp>` |
| `ParamTree` | An owning tree built in code; `view()` gives the `Params` the entries read | `<curf/simulator/config/tree.hpp>` |

Use the tree path when a program generates or edits its pipeline in code (a
parameter sweep, a closed loop that composes a new Session per case, an
application that embeds the simulator) or must not depend on YAML at run time.
Use YAML text (`configure_yaml`, `RunContextOwner::from_yaml`, `curf-run`)
for files a person writes and edits, for quantities with units, and for
`--set` overrides. Both entries accept the same document and give the same
pipeline: `session.tree_pd` runs a pulse-Doppler pipeline from text and from a
tree built in code and requires identical receive IQ bytes and block headers.

For a radar whose raw IQ a program needs dwell by dwell (pulse-Doppler, FMCW, SAR or
bistatic, with the scene kinds listed on its page), with targets and platform on trajectories
the program supplies, `curf::Simulator` builds and runs its pipeline itself from typed
structs and needs no tree, Session or run context
([embedding the simulator](embedded-interface.md)). Use the tree path for any other pipeline
or to see per-block outputs.

## The document

The tree has the shape of a pipeline config: a top-level object with
`curf: {schema: 1}`, `plugins`, `models`, `stages`, `flows` and
`execution`, with the keys, requirements and ranges of the
[pipeline config reference](../scenario-reference.md#pipeline-config) and the
per-type parameters of the plug-in pages. A run-context tree has the keys of
the [run-context file](../scenario-reference.md#run-context-file). Object
entries keep their insertion order, as YAML mappings keep theirs.

## Building a tree

`ParamTree` (`<curf/simulator/config/tree.hpp>`, header only) holds null,
boolean, integer, real, string, list and object values.

| Code | Kind |
|---|---|
| `ParamTree()` | null |
| `true`, `false` | boolean |
| A signed integer, or an unsigned type narrower than 64 bits (`32`, `0`, `1`, `std::int64_t{1400000000000000000}`) | integer |
| `double` or `float` (`20000.0`, `1.0e-08`) | real |
| `const char*`, `std::string_view`, `std::string` | string |
| `ParamTree::list({...})`, then `push(value)` | list |
| `ParamTree::object()`, then `set(key, value)` | object |

- Write an integer where the reference says integer: counts, IDs, indices,
  byte budgets, `epoch_gps_ns`, `run_id`, `schema`. The composer and the
  schemas refuse a real there (`32.0`), as they refuse `32.0` in YAML. Where a
  parameter is real, an integer is accepted and widened (`power_gain: 1000`).
- A 64-bit unsigned type, `std::size_t`, `nullptr` and character types do not
  compile. A word above `INT64_MAX` is written as text: each `execution.rng`
  word is an integer 0 to 2^63-1 or a string `"0x"` plus 16 hexadecimal
  digits, for example `ParamTree::list({"0x672fd13a5ac2114f", "0x08bb6c7399fc3bfd"})`.
- `set` replaces the value of an existing key in place, keeping its position;
  `find(key)` returns a pointer to a value for editing, or null. `set` on a
  non-object and `push` on a non-list first turn the value into an empty
  object or list.
- A nonfinite real can be stored; the configure entries refuse it.
- `ParamTree::from_params(params)` copies any `Params`, for example the
  `config::parse_yaml_tree` root of a file, into a tree that code can edit.
- Copies are deep. The only exceptions are those of the standard containers
  (`std::bad_alloc`, `std::length_error`), raised in the caller's code.

`view()` returns a borrowed `Params` over the whole tree. It stays valid until
the tree or any value in it is next modified, moved from or destroyed. A view
of a temporary, as in `session.configure(build().view(), error)`, lives to the
end of that statement, which is long enough. `view()` writes index arrays held
inside the tree, so it must not run concurrently with any other use of the
same tree.

## Values are SI

Every dimensioned value is a number in SI units: hertz, seconds, meters,
watts, radians, linear power and amplitude gains
([units](../conventions.md#units)). There is no unit conversion on this path.
A quantity string such as `"77 GHz"` or `"1 km"`, or a `{value, unit}` object,
where a number is expected is refused with `invalid_argument` at that field's
path, for example `$.models.timeline.params.carrier_hz` or
`$.frame.reference_anchor[0]`; a pipeline refusal has origin
`CompositionFailureOrigin::configuration`. Each model's and stage's `params`
are checked with `config::normalize_params`, which applies the schema's
defaults and ranges as `configure_yaml` does after converting units.

## Lifetimes

`configure` deep-copies the tree (`config::copy_params`) before it reads it,
and `from_params` reads its input only during the call. The tree may be
modified or destroyed as soon as the call returns; created stages and models
never borrow it. `composer.tree` destroys its tree before `prepare`.

`config::copy_params` is the copy step on its own: it makes an owned
`config::Document` from any `Params` without a schema, refusing what the
configure entries refuse as malformed. Release the result with
`config::destroy_document`.

## Configuring and its refusals

The lifecycle is that of `configure_yaml`: `load_plugin` (optional,
repeatable), one configuration, then `check` or `prepare`, then execution
(`step`/`poll`/`output` and `drain` for a `Composition`; `push`/`step`/`pull`,
`rearm` and `close` for a `Session`).

- A table antenna authored with `azimuth_count` and `elevation_count` takes its grid as
  arrays between `configure` and `prepare`: `load_antenna_table(model, grid)` on the
  `Composition` or the `Session`, with `AntennaTableGrid` of
  `<curf/simulation/interfaces.hpp>`. A large measured pattern then needs no tree nodes.
  `prepare` refuses the model while it has no grid
  ([table antennas](../physics/antenna-and-propagation.md#limits)).
- One owner accepts one configuration, from either entry. A second
  `configure` or `configure_yaml`, after a success or a failure, returns
  `invalid_argument` with origin `internal`.
- Any failure, a refused second configuration included, closes the owner and
  releases its state; every later setup call fails. Create a new
  `Composition` or `Session` to try again.
- `config::Error` names the location with the same paths as YAML text:
  `$.stages.<name>...`, `$.models.<name>.params.<key>`, `$.execution.<key>`,
  `$.plugins[<i>]`. `failure_origin()` gives the step (`configuration`,
  `plugin`, `factory`, `internal`) as for `configure_yaml`; plug-in, factory
  and stage refusals keep their `StatusCode`.

| Refusal | Code |
|---|---|
| A nonempty string, list or object without storage, invalid UTF-8, the key `"<<"`, a duplicate key in one object, a nonfinite real | `invalid_argument` |
| An unknown key, an unknown model or stage reference, a value of the wrong kind (including a quantity where a number is expected), a value outside its range | `invalid_argument` |
| `curf` without `schema`, or a `schema` that is not an integer | `invalid_argument` |
| `curf.schema` other than 1 | `not_supported` |
| A tree deeper than `config.max_depth`, with more than `config.max_nodes` nodes or a string or key longer than `config.max_string_bytes` (`ComposerOptions::config`), or beyond any other configured limit | `work_limit` |
| A second configuration, or a call on a closed owner | `invalid_argument` (origin `internal`) |

## Registering types without a plug-in file

The types a pipeline names come from the owner's registry, filled in either of
two ways, which can be combined:

- **Built-in registration.** `ComposerOptions::builtins` is a
  `curf_register_function` (`<curf/simulator/runtime/plugin.hpp>`) that
  the owner calls on its registry at construction, before any plug-in. A
  program that links `cuRF::simulator_models` registers the shipped
  simulation models and stages with `curf::scene::register_types`
  (`<curf/simulator/scene/models.hpp>`). A failed built-in registration
  makes every later setup call fail. A plug-in that registers a name the
  built-ins already registered is refused unless it is loaded with
  `override`.
- **Plug-in libraries.** `load_plugin` before configuring, or the tree's
  `plugins` list (`{path, sha256, override}`), load plug-in files exactly as
  for `configure_yaml`; the loader's checks apply
  ([plug-in packaging](../extending/plugin-packaging.md)). A bare `path` is
  resolved through `ComposerOptions::loader`.

## The run context

`RunContextOwner::from_params` builds the run identity, the empty-cloud scene
snapshot and the ideal clock and phase stores from a run-context tree, with
the schema (`RunContextOwner::schema()`) and the semantic checks of
`from_yaml`; for the same values the owner behaves as one from `from_yaml`.
The three `frame` lengths are numbers in meters. `limits.max_depth`,
`max_nodes` and `max_string_bytes` bound the tree; there is no text, so
`max_input_bytes` and the 128 KiB bound of `from_yaml` do not apply. A refusal
names its location in `config::Error`, and `output` is unchanged on failure.
`check_composition(composition, error)` compares the context with a
configured `Composition`; `prepare` checks the run identity and device either
way.

## Example: a pulse-Doppler simulation from code

A point-target pulse-Doppler simulation (schedule, scatter, synthesize,
receive) of 32 pulses of a 77 GHz Barker-13 waveform, run through a `Session`
in four planned blocks of eight pulses, with the receive IQ copied to the
host. It is the pipeline of `tests/session/tree_pd.cpp` with one target;
parameters are on the [simulation plug-in page](../plugins/simulation.md).
Link `cuRF::runtime` and `cuRF::simulator_models`.

```cpp
#include <cuda_runtime_api.h>

#include <cstdio>
#include <curf/core/completion.hpp>
#include <curf/signal/data.hpp>
#include <curf/simulator/config/tree.hpp>
#include <curf/simulator/runtime/run_context.hpp>
#include <curf/simulator/runtime/session.hpp>
#include <curf/simulator/scene/models.hpp>
#include <vector>

using namespace curf;

namespace {
  // The shipped simulation models and stages, registered without a plug-in file.
  int register_simulation(curf_registry* registry, const curf_host_info*) {
    return is_ok(scene::register_types(*registry)) ? 0 : 1;
  }

  ParamTree object(std::initializer_list<std::pair<std::string_view, ParamTree>> entries) {
    ParamTree result = ParamTree::object();
    for (const auto& [key, value] : entries) result.set(key, value);
    return result;
  }
  ParamTree typed(const char* type, ParamTree params) {
    return object({{"type", type}, {"params", std::move(params)}});
  }

  constexpr std::int64_t kEpoch = 1400000000000000000;  // GPS ns

  ParamTree pipeline() {
    ParamTree models = ParamTree::object();
    models.set("scene", typed("curf.simulation.scene.points",
        object({{"epoch_gps_ns", kEpoch},
                {"targets", ParamTree::list({object({{"id", 100},
                                                     {"position_m", ParamTree::list({30.0, 0.0, 0.0})},
                                                     {"velocity_m_s", ParamTree::list({-12.0, 0.0, 0.0})},
                                                     {"rcs_sqm", 1.0},
                                                     {"fluctuation_model", "swerling_0"}})})},
                {"target_capacity", 1}})));
    models.set("rcs", typed("curf.simulation.rcs.swerling", object({{"seed", 42}})));
    models.set("platform", typed("curf.simulation.platform.linear",
        object({{"entity_id", 1},
                {"reference_epoch_gps_ns", kEpoch},
                {"position_m", ParamTree::list({0.0, 0.0, 0.0})},
                {"velocity_m_s", ParamTree::list({0.0, 0.0, 0.0})},
                {"attitude", ParamTree::list({1.0, 0.0, 0.0, 0.0})}})));
    models.set("timeline", typed("curf.simulation.timeline",
        object({{"domain", "fast_time"}, {"collection_id", 1}, {"first_window", 0},
                {"epoch_gps_ns", kEpoch}, {"carrier_hz", 77.0e9}, {"peak_power_w", 1.0},
                {"sample_count", 128}, {"axis0", 0.0}, {"axis_step", 1.0e-8},
                {"receiver_id", 7}, {"transmitter_id", 7},
                {"tx_phase_ref_id", 1}, {"rx_phase_ref_id", 1},
                {"timing", object({{"mode", "fixed_prf"}, {"pulse_count", 32},
                                   {"start_time_s", 0.0}, {"prf_hz", 20000.0},
                                   {"first_transmission_id", 1}})}})));
    models.set("waveform", typed("curf.simulation.waveform.pulsed",
        object({{"family", "barker13"}, {"chip_duration", 1.0e-8}, {"support_origin", 0}})));
    models.set("tx_antenna", typed("curf.simulation.antenna.isotropic",
                                   object({{"power_gain", 1000}})));
    models.set("rx_antenna", typed("curf.simulation.antenna.isotropic",
                                   object({{"power_gain", 1000}})));
    models.set("points", object({{"type", "curf.simulation.scattering.points"},
                                 {"models", object({{"scene", "scene"}, {"rcs", "rcs"}})}}));
    models.set("propagation", typed("curf.simulation.propagation.vacuum", ParamTree::object()));

    ParamTree stages = ParamTree::object();
    stages.set("schedule", object({{"type", "curf.simulation.stage.schedule"},
        {"models", object({{"timeline", "timeline"}, {"platform", "platform"}})}}));
    stages.set("scatter", object({{"type", "curf.simulation.stage.scatter"},
        {"models", object({{"mechanism", ParamTree::list({"points"})},
                           {"tx_antenna", "tx_antenna"}, {"rx_antenna", "rx_antenna"},
                           {"propagation", "propagation"}, {"timeline", "timeline"}})}}));
    stages.set("synthesize", object({{"type", "curf.simulation.stage.synthesize"},
        {"models", object({{"waveform", "waveform"}, {"timeline", "timeline"}})},
        {"params", object({{"motion", "intra_pulse_velocity"}})}}));
    stages.set("receive", object({{"type", "curf.simulation.stage.receive"},
        {"models", object({{"effects", ParamTree::list()}})}}));

    ParamTree flows = ParamTree::list();
    for (auto [from, to] : {std::pair{"schedule.pulse", "scatter.pulse"},
                            std::pair{"schedule.pulse", "synthesize.pulse"},
                            std::pair{"scatter.carrier", "synthesize.carrier"},
                            std::pair{"schedule.pulse", "receive.pulse"},
                            std::pair{"synthesize.signal", "receive.signal"}})
      flows.push(ParamTree::list({from, to}));

    ParamTree execution = object(
        {{"run_id", 101}, {"devices", ParamTree::list({0})}, {"stream_capacity", 1},
         {"device_budget_bytes", 268435456}, {"pinned_budget_bytes", 33554432},
         {"host_budget_bytes", 33554432},
         {"work_limits", object({{"max_carriers", 4096}, {"max_paths", 100000000},
                                 {"max_bytes", 33554432}})},
         {"rng", ParamTree::list({"0x672fd13a5ac2114f", "0x08bb6c7399fc3bfd"})},
         {"truth_enabled", false},
         {"blocks", ParamTree::list({object({{"block_index", 0}, {"window_begin", 0},
                                             {"window_count", 32},
                                             {"epoch_gps_ns", kEpoch}, {"scenario_id", 202},
                                             {"receiver_id", 7}, {"scene_version", 3}})})},
         {"memory_plan", object({{"pulses_per_block", 8}, {"maximum_windows", 8}})},
         {"outputs", ParamTree::list({"receive.signal"})},
         {"blocks_in_flight", 2}, {"host_memory_budget", 1073741824}});

    return object({{"curf", object({{"schema", 1}})}, {"models", std::move(models)},
                   {"stages", std::move(stages)}, {"flows", std::move(flows)},
                   {"execution", std::move(execution)}});
  }

  ParamTree run_context() {
    return object(
        {{"curf_run_context", object({{"schema", 1}})}, {"run_id", 101}, {"device", 0},
         {"scenario_id", 202}, {"scene_version", 3},
         {"frame", object({{"crs", ""}, {"reference_anchor", ParamTree::list({0, 0, 0})},
                           {"recenter_origin", ParamTree::list({0, 0, 0})}})},
         {"clocks", ParamTree::list({object({{"id", 1}, {"origin_gps_ns", kEpoch}})})},
         {"phases", ParamTree::list({object({{"id", 1}, {"clock_id", 1},
                                             {"origin_gps_ns", kEpoch},
                                             {"phase_cycles", 0.0}})})}});
  }

  bool failed(Status status, const config::Error& error) {
    if (is_ok(status)) return false;
    std::fprintf(stderr, "%s: %s\n", error.path, error.message);
    return true;
  }

  // Take every completed block and copy its receive.signal IQ to the host.
  bool consume(Session& session, std::size_t node, std::size_t port, const Stream& stream,
               std::size_t& outstanding, std::vector<c64>& iq) {
    for (;;) {
      CompletedBlock block;
      const Status taken = session.pull(block);
      if (taken.code == StatusCode::work_limit) return true;  // none completed yet
      if (!is_ok(taken)) return false;
      --outstanding;
      OutputLease lease;
      if (!is_ok(block.output(node, port, lease))) return false;
      const auto& signal = *static_cast<const SignalBlock*>(lease.view().data);
      const std::size_t count = std::size_t(signal.header.n_ch) * std::size_t(signal.header.n_win) *
                                std::size_t(signal.header.n_samp);
      const std::size_t offset = iq.size();
      iq.resize(offset + count);
      if (!is_ok(lease.wait_ready(stream)) || !is_ok(lease.record_use(stream)) ||
          cudaMemcpyAsync(iq.data() + offset, signal.data.data, count * sizeof(c64),
                          cudaMemcpyDeviceToHost, stream.handle()) != cudaSuccess ||
          !is_ok(stream.synchronize()))
        return false;
    }  // the lease is released here, after the copy completed
  }
}  // namespace

int main() {
  Stream stream;                // outlives the Session and the run context's drain
  RunContextOwner context;      // outlives the Session
  if (!is_ok(Stream::create(0, stream))) return 1;
  std::vector<c64> iq;
  bool ok = true;
  {
    ComposerOptions options;
    options.builtins = register_simulation;
    Session session(options);
    config::Error error{};
    // Both trees are copied or read during the calls and may be dropped afterwards.
    if (failed(session.configure(pipeline().view(), error), error)) return 2;
    if (failed(RunContextOwner::from_params(run_context().view(), context, error), error)) return 2;
    if (!is_ok(session.set_consumer_streams({&stream, 1}))) return 1;
    RunContext run{};
    ok = is_ok(context.context(run)) && !failed(session.prepare(run, context.owner(), error), error);

    std::size_t node = 0, port = 0, outstanding = 0;
    ok = ok && is_ok(session.output_endpoint({"receive", 7}, {"signal", 6}, node, port));
    for (std::size_t i = 0; ok && i < session.block_count(); ++i) {
      BlockHeader header{};
      ok = is_ok(session.block_at(i, header));
      while (ok) {
        const StepResult pushed = session.push(header);
        if (pushed.state == StepState::accepted) { ++outstanding; break; }
        ok = pushed.state == StepState::back_pressure &&
             session.step().state != StepState::failed &&
             consume(session, node, port, stream, outstanding, iq);
      }
    }
    while (ok && outstanding)
      ok = session.step().state != StepState::failed &&
           consume(session, node, port, stream, outstanding, iq);

    ok = is_ok(session.close()) && ok;  // drains queued work, releases the consumer streams
    ok = is_ok(context.drain()) && ok;  // after close, before the Session is destroyed
  }
  std::printf("%zu IQ samples\n", iq.size());  // 32 windows x 128 samples
  return ok ? 0 : 1;
}
```

The order at the end matters. `Session::close` drains the queued work. The
run context's `drain` then waits for every stream that read its scene and
phase stores; it must run before the Session is destroyed, because the
Session destroys those streams, and a drain left to the context's destructor
would wait on destroyed streams. The consumer stream must outlive its
recorded uses and the context's drain. An `OutputLease` keeps its block's
storage alive even after the Session is closed or destroyed, so a lease may
be held past `close`.

A `Composition` runs the same tree with `blocks_in_flight: 1` and no
`host_memory_budget` (`step(header)`, `poll` until `completed`, `output`,
then `drain` before the run context's `drain`), as `composition_run` in
`tests/session/tree_pd.cpp` does. Between dwells a Session can be re-armed
as after `configure_yaml` ([collection and re-arm](../extending/collection-and-rearm.md)).

## Differences from YAML text

- **Error messages.** For the same mistake the code and the path are the
  same; the message can differ, because per-type parameters are checked by
  `config::normalize_params` instead of the YAML reader. An unknown key inside
  `params` or in a run context reads `unknown object key` instead of `unknown
  YAML key`, and a quantity where a number is expected reads `wrong scalar
  type` (YAML text converts it).
- **No units.** Quantity strings and `{value, unit}` objects are refused; see
  [values are SI](#values-are-si).
- **No overrides.** `configure` has no overrides argument; edit the tree with
  `set` and `find` instead of `--set` paths.
- **Limits.** `config::Limits::max_input_bytes` has no tree equivalent;
  `max_depth`, `max_nodes` and `max_string_bytes` bound the tree.
- **YAML anchors and merge keys** do not exist; share a subtree by copying
  the `ParamTree`. The key `"<<"` is refused.

## Checking that no YAML was processed

`config::detail::yaml_use_count()` (`<curf/simulator/config/schema.hpp>`)
counts calls since process start into the entry points that read YAML text or
build YAML nodes: `parse_yaml`, `parse_yaml_tree`, `normalize_authored_params`
and `override_yaml`. Each call counts once, whether or not it succeeds. Read
it before `configure` and after the run context's `drain`; an unchanged value
shows that the path made no YAML call. It is a diagnostic for tests, in a
`detail` namespace, and is not part of the reference API.

```cpp
const std::uint64_t before = config::detail::yaml_use_count();
// configure, from_params, prepare, run, close, drain
const bool yaml_free = config::detail::yaml_use_count() == before;
```

`load_plugin` makes no YAML call either (`composer.tree`). A pipeline with a
seakeeping model that reads an RAO table (`rao_path`) moves the count by that
file's parse.

## Tests

| Test | What it checks |
|---|---|
| `config.copy_params` | `copy_params` round trips of every kind and field order; equality with `parse_yaml_tree` for the same content; each refusal with its code and path; the depth, node and string limits; an untouched output on failure; `normalize_params` and `normalize_authored_params` agree on plain values and only the latter converts quantities; `yaml_use_count` moves only for the YAML entry points. |
| `config.param_tree` | The kind each `ParamTree` constructor gives, the conversions that do not compile, `set`, `push` and `find`, deep copies and moves, the conversion of a non-object or non-list, views with `copy_params`, `validate_params` and `normalize_params`, and `from_params`. |
| `composer.tree` | A fixture pipeline configured from YAML text, from its `parse_yaml_tree` tree and from a `ParamTree` destroyed before `prepare` gives identical block headers and output bytes. Refusals with code, path and origin (quantities in model and stage params, range, unknown keys, nonfinite reals, schema, duplicate key, node limit, factory and plug-in failures); a refused tree never reaches a factory; one configuration per owner from either entry; `check` after `configure`; `load_plugin` and `configure` make no YAML call. |
| `session.tree` | The Session pipelines of `session.public` (a source, an echo fed by external inputs, a sparse source with an optional relay) from text, parsed tree and built tree give identical headers, publication patterns and payloads; a built tree runs from `configure` to the run context's `drain` without a YAML call; one configuration per owner; a failed `configure` closes the Session. |
| `session.tree_pd` | The pulse-Doppler pipeline above (five targets) through a Session over two dwells and through a Composition, from text, parsed tree and built tree: identical receive IQ bytes and block headers, no YAML call on the built-tree path, and a moved target changes the bytes. Quantities in model params refused at their path; `from_params` equals `from_yaml` for the same values, with refusals by code and path, limits and an unchanged output on failure. |

Run one with `ctest --test-dir <build> -R '^session\.tree_pd$' --output-on-failure`.
The results are in [validation.md](../validation.md#runtime-contracts-and-scenarios).
