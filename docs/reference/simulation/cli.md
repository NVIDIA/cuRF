<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# curf-run

`curf-run` is the command-line driver of the SDK. It loads plug-ins, then
runs, validates or introspects one input file. The input is a pipeline config
(`curf: {schema: 1}`) or a scenario (`curf: {scenario: 1}`); see the
[scenario and pipeline reference](scenario.md). The program is
`tools/curf_run/main.cpp`; it is installed as
`<install-prefix>/bin/curf-run` with a `$ORIGIN/../lib` run path for the SDK
libraries. The CUDA runtime libraries and the dependency libraries must be
resolvable by the dynamic loader.

A build with OptiX also installs [`curf-bake-scatterers`](curf-bake-scatterers.md), which
bakes a mesh into a scatterer table.

In the examples, `curf-run` stands for `<install-prefix>/bin/curf-run`
and `$PLUGINS` for `<install-prefix>/lib/curf/plugins`. Paths in the
examples are relative to `<repo>`, the repository root, which is the working
directory.

## Synopsis

```text
curf-run FILE [--validate | --expand OUT] [--set PATH=VALUE]
curf-run --list | --describe TYPE | --json-schema
Options: --plugin PATH [--plugin-sha256 HEX] [--plugin-override]
         --plugin-dir ABSOLUTE_DIRECTORY --plugin-env-path
         --overlap --graph-stats --memory-plan --help
```

Exactly one action is selected. `FILE` selects the default action, a run.

| Action | Effect | Needs |
|---|---|---|
| (none) | Run every block of `FILE`. | `FILE` |
| `--validate` | Configure `FILE`, print `{"valid":true}`, exit. | `FILE` |
| `--expand OUT` | Write the pipeline config that `FILE` expands to, exit. | `FILE` |
| `--list` | Print every registered type as JSON. | `--plugin` for any type |
| `--describe TYPE` | Print the parameter schema and interface of one type. | `--plugin` |
| `--json-schema` | Print the JSON Schema of the pipeline config. | `--plugin` for types |
| `--help`, `-h` | Print the usage text, exit 0. | nothing |

Selecting a second action fails with `select one CLI action`.

## Argument rules

`main.cpp` (`arguments`) applies these rules before anything loads. Each
violation prints `$: <message>` on stderr and exits 2.

| Rule | Message |
|---|---|
| An argument that starts with `-` and is not an option. | `unknown option <arg>` |
| An option that needs a value is last. | `missing value for <option>` |
| A second positional argument. | `only one configuration file is accepted` |
| A run, `--validate` or `--expand` without `FILE`. | `configuration file is required` |
| `FILE` or `--set` with `--list`, `--describe` or `--json-schema`. | `introspection uses --plugin; files and overrides require execution or validation` |
| `--overlap` with an introspection action. | `--overlap requires execution or validation` |
| `--run-context` or `--run-context-schema` (removed). | `--run-context was removed: curf-run builds the run context from FILE` (same form for `--run-context-schema`) |
| `--plugin-dir` twice. | `--plugin-dir accepts one optional directory` |
| `--plugin-sha256` or `--plugin-override` before any `--plugin`. | `--plugin-sha256 needs a preceding --plugin` / `--plugin-override needs a preceding --plugin` |
| `--set` without `=`, with an empty path or with an empty value. | `--set requires PATH=VALUE` |
| `--expand` with an empty `OUT`. | `--expand requires a file` |

Every option that takes a value (`--describe`, `--expand`, `--plugin`,
`--plugin-sha256`, `--plugin-dir`, `--set`) consumes the next
argument as that value, even when it starts with `-`: `curf-run --describe
--list` looks up a type named `--list` and fails with `$: registered type was
not found`. `--graph-stats` and `--memory-plan` are accepted with every action
and have an effect only on a run.

Examples:

```text
$ curf-run
$: configuration file is required                         (exit 2)
$ curf-run --list --validate
$: select one CLI action                                  (exit 2)
$ curf-run --list --plugin-sha256 <hex>
$: --plugin-sha256 needs a preceding --plugin             (exit 2)
```

## Inputs and limits

`FILE` is read whole. A file over 1 MiB (`config::Limits::max_input_bytes`,
`include/curf/simulator/config/schema.hpp`) fails with `configuration file
exceeds input byte limit`. The same limits apply to the parsed document: at
most 65,536 nodes, nesting depth 64 and 65,536 bytes per string. A file that
cannot be opened fails with `cannot open configuration file <path>`, exit 2.

`curf-run` treats `FILE` as a scenario when its top-level `curf` mapping
has a `scenario` key, and as a pipeline config otherwise.

## Run context

`curf-run` builds the run context from `FILE` after configuring it, as the
embedded `curf::Simulator` does; there is no option to pass one.

- Identity: `run_id` is `execution.run_id`, and `scenario_id` and
  `scene_version` are the first block's (0 when absent). A scenario is
  expanded with 1 for all three.
- Logical device 0, a zero scene frame (no CRS, zero `reference_anchor` and
  `recenter_origin`), clock 1 and phase reference 1 (`phase_cycles: 0`), both
  with their origin at the first block's `epoch_gps_ns`. A timeline names phase
  reference 1 in `tx_phase_ref_id` and `rx_phase_ref_id`.
- Every block must carry the first block's identity; otherwise the run or
  `--validate` exits 2 with `$.execution.blocks[<i>]: block scenario_id <a>,
  scene_version <b> differ from the first block's <c>, <d>: every block of a
  run has one identity`.

A non-zero frame, a CRS, more clocks or a phase offset need the C++ API
(`RunContextOwner::from_yaml` or `from_params`, then
`Composition::prepare(run, owner, error)`): see
[pipeline from code](../../how-to/simulation/pipeline-from-code.md#the-run-context) and the
[run-context document](scenario.md#run-context-file).

## Exit codes

| Code | Meaning |
|---|---|
| 0 | Success. Also `--help` and a `--validate` that passed. |
| 1 | Runtime failure: plug-in load failure, `prepare` failure, a stage or writer failure during a block, a block that did not finish in 5 minutes, and a failed `--graph-stats` or `--memory-plan` report. |
| 2 | Usage error, configuration error or scenario error: the message `$.path: text` names the offending key. For a scenario, an error in its expanded pipeline names the scenario key and then the pipeline path, `$.radar.peak_power_w: value below minimum (pipeline path $.models.timeline.params.peak_power_w)` ([scenario reference](scenario.md#conventions-of-both-formats)). Also an unknown type for `--describe`, blocks whose identities differ (see [Run context](#run-context)), a failed `--expand` write, and any exception thrown while parsing. |
| 130 | A run that received SIGINT or SIGTERM, unless `prepare` or a block failed first. Stages that refuse the incomplete collection at close do not change it (see [Signals](#signals)). |

Failures while configuring `FILE` return 2 only when the composer reports the
failure origin as configuration (parsing, overrides, keys, references, flows).
Plug-in loads, including the config's `plugins` list, and the creation of
models and stages report other origins and return 1.

## Streams

**stdout** carries data only.

- A run prints one JSON object per reported output per block:

  ```text
  {"run_id":997016010,"block_index":0,"output":"schedule.pulse","contract":[1,1,0],"view_bytes":3904}
  ```

  `output` is `stage.port`. `contract` is `[id, major, minor]` of the contract
  record: id 1 is the pulse block, 2 the carrier batch, 3 the signal block, 4
  the truth record, 5 the scene snapshot, 6 the complex raster block, 9 the
  pulse array block, 10 the detection map block and 11 the detection clusters
  block (`include/curf/contracts/validation.hpp`; the fields
  are in [contracts](contracts.md)). `view_bytes` is the size of the
  contract record, not of the tensors it points to: device tensors are never
  read. Only the ports listed in `execution.outputs` are printed, in that list's
  order, for each block. A port a stage did not publish for a block is skipped
  for that block. A config without `execution.outputs` prints nothing. The
  scenario expander writes `execution.outputs` for FMCW and SAR and none for
  PD.
- `--validate` prints `{"valid":true}`.
- `--list`, `--describe` and `--json-schema` print one JSON value and a
  newline.

**stderr** carries diagnostics.

- Log lines from the runtime in the form `[<date>] [curf] [error] <text>`
  precede a failure.
- The last line of every failure is `<path>: <message>`. `<path>` is a key path
  such as `$.radar.pulses`, or `$` when none applies. When a stage or model
  refuses, `<message>` is its own text, at `$.execution` for a refusal at
  `prepare`.
- After SIGINT or SIGTERM, each close error is printed as
  `$: after interrupt: <message>` (see [Signals](#signals)).
- `--memory-plan` and `--graph-stats` each print one JSON line after
  preparation or after the last block.

The program writes no files except `--expand OUT` and what the pipeline's
writers produce.

## Signals

SIGINT and SIGTERM set a flag (`main.cpp`). A run stops admitting and polling
blocks at the next block boundary or poll (every 1 ms) and writes the
`--graph-stats` line if requested. It then calls `Composition::stop` (or
`Session::stop` with `--overlap`), so every stage that implements
`IRunFaultObserver` is told the run was stopped before its finish, drains the
pipeline and the run context, and exits 130. A stage that refuses the
incomplete collection at close does not change the exit code; each such close
error is printed as `$: after interrupt: <message>`.

What the shipped output stages leave after a signal:

| Stage | Output after a signal |
|---|---|
| `curf.signal_io.signal_writer`, `curf.signal_io.detection_writer` | `manifest.partial` with `"complete":false`, and no `manifest.json`, in each output directory. See [docs/reference/simulation/plugins/signal_io.md](plugins/signal_io.md). |
| `curf.simulation.io.block_writer` | `manifest.partial` with `"complete":false`; the stop is its close error. |

The ctest test `curf_run.interrupt` runs `--overlap` with `pacing:
real_time` at 0.5 blocks per second and sends the signal after the first
printed block. `pd.yaml` with its 32-window CPI in four blocks receives SIGINT
and must exit 130, print an `after interrupt: ` line and the range-Doppler
stage's refusal of the incomplete CPI (`CPI ended after`) on stderr, and leave
both writers with `manifest.partial` and no `manifest.json`.
`examples/simulation/scenarios/sar/spotlight/config/sar-fd.yaml` receives SIGTERM and must exit 130, print
the block writer's close error after `after interrupt: `, and leave its
`manifest.partial` incomplete.

A signal does not interrupt `prepare`: a signal received during `prepare`
takes effect after it, before the first block. `--validate`, `--expand` and
introspection ignore the signal.

Deadlines, from `main.cpp` and not exercised by a test: a block of a plain run
that does not complete within 5 minutes fails with `block polling deadline
exceeded` (exit 1). With `--overlap` the run fails with `Session polling
deadline exceeded` (exit 1) after 5 minutes without an admitted or completed
block, unless a later release time is still pending.

## Options

### `--help`, `-h`

Prints the usage text to stdout and exits 0.

```text
$ curf-run --help
Usage: curf-run FILE [--validate | --expand OUT] [--set PATH=VALUE]
       curf-run --list | --describe TYPE | --json-schema
Options: --plugin PATH [--plugin-sha256 HEX] [--plugin-override]
...                                                       (exit 0)
```

### `--plugin PATH`

Loads one plug-in library before anything else is read. Repeat the option for
each plug-in. Plug-ins are loaded in command-line order, then those named in
the config's `plugins` list. See [Plug-in loading](#plug-in-loading).

```text
$ curf-run --list --plugin $PLUGINS/libcurf_dsp_cfar_plugin.so
[{"name":"curf.dsp_cfar.cfar","kind":"stage"}]
```

Without `--plugin` the registry is empty:

```text
$ curf-run --list
[]
```

### `--plugin-sha256 HEX`

Pins the preceding `--plugin` to a SHA-256 digest of 64 hexadecimal digits,
upper or lower case. The loader hashes the bytes it loads, not the path, and
refuses a mismatch. A value of any other length is refused. Exit 1 in both
cases.

```text
$ curf-run --list --plugin $PLUGINS/libcurf_dsp_cfar_plugin.so \
    --plugin-sha256 9835ddc25a30f973e754bfbb69b66918f19981134eda0e2fabce973d663bbc51
[{"name":"curf.dsp_cfar.cfar","kind":"stage"}]
$ curf-run --list --plugin $PLUGINS/libcurf_dsp_cfar_plugin.so \
    --plugin-sha256 0000000000000000000000000000000000000000000000000000000000000000
$.plugins: SHA-256 pin differs from the sealed loaded-byte snapshot      (exit 1)
$ curf-run --list --plugin $PLUGINS/libcurf_dsp_cfar_plugin.so --plugin-sha256 abc
$.plugins: SHA-256 pin must have exactly 64 hexadecimal digits           (exit 1)
```

The digest above is an example; a plug-in's digest changes with every build.

### `--plugin-override`

Allows the preceding `--plugin` to replace type names that an earlier plug-in
already registered. Without it, a name registered twice fails the load and the
registration is rolled back. A plug-in that registers only names that are new
is unaffected by the flag.

```text
$ curf-run --list --plugin $PLUGINS/libcurf_dsp_cfar_plugin.so \
    --plugin $PLUGINS/libcurf_dsp_cfar_plugin.so
$.plugins: registration rolled back: registered type name already exists; override was not authorized   (exit 1)
$ curf-run --list --plugin $PLUGINS/libcurf_dsp_cfar_plugin.so \
    --plugin $PLUGINS/libcurf_dsp_cfar_plugin.so --plugin-override
[{"name":"curf.dsp_cfar.cfar","kind":"stage"}]
```

The [custom CFAR example](../../../examples/simulation/plugins/custom-cfar/README.md) uses this to replace
the shipped stage under its own name.

### `--plugin-dir ABSOLUTE_DIRECTORY`

Names one directory in which a `--plugin` given as a bare file name is
searched. The directory must be absolute and have no `.` or `..` component.
Accepted once.

```text
$ curf-run --list --plugin-dir $PLUGINS --plugin libcurf_dsp_cfar_plugin.so
[{"name":"curf.dsp_cfar.cfar","kind":"stage"}]
$ curf-run --list --plugin libcurf_dsp_cfar_plugin.so
$.plugins: plug-in basename was not found in an explicitly authorized search directory   (exit 1)
$ curf-run --list --plugin-dir relative/dir --plugin libcurf_dsp_cfar_plugin.so
$.plugins: installed plug-in directory must be absolute without dot components           (exit 1)
```

### `--plugin-env-path`

Adds the directories of the environment variable `CURF_PLUGIN_PATH` to the
search for bare-name plug-ins. The variable is a colon-separated list of at
most 64 absolute directories; an empty, relative or dot entry fails the load.
These directories are searched before `--plugin-dir`. Without the flag the
variable is ignored.

```text
$ CURF_PLUGIN_PATH=$PLUGINS curf-run --list --plugin-env-path --plugin libcurf_dsp_cfar_plugin.so
[{"name":"curf.dsp_cfar.cfar","kind":"stage"}]
$ CURF_PLUGIN_PATH=$PLUGINS curf-run --list --plugin libcurf_dsp_cfar_plugin.so
$.plugins: plug-in basename was not found in an explicitly authorized search directory   (exit 1)
```

### `--list`

Prints every registered type, in registration order, as a JSON array of
`{"name": ..., "kind": "stage" | "model"}`. With the 15 plug-ins of a full
build loaded it prints 65 entries: 19 stages and 46 models. A build without
the OptiX headers lists the same `complex_scene` types, of which only the mesh model and
`curf.complex_scene.table` can be created; one with
`CURF_BUILD_RECEIVER_HW=OFF` has no `receiver_hw` plug-in
([build reference](../build-options.md#optional-components)).

```text
$ curf-run --list $(for p in $PLUGINS/*.so; do echo --plugin $p; done)
[{"name":"curf.complex_scene.mesh","kind":"model"},{"name":"curf.complex_scene.points","kind":"model"},...
```

The installed SDK has no loadable plug-in for `radio` or `land_physics`
(`lib/curf/plugins` of a full build holds 15 libraries): both are
libraries that register no type. The timeline, waveform, antenna and
propagation models that use `radio` are registered by the `simulation`
plug-in. Nothing is created or prepared.

### `--describe TYPE`

Prints one JSON object for a registered type and exits 0. An unknown type
prints `$: registered type was not found` and exits 2.

| Key | Content |
|---|---|
| `name`, `kind` | The type name and `"stage"` or `"model"`. |
| `params` | The JSON Schema of the type's `params`, from the type's registered schema. |
| `interface` | Models only: `{"id", "major", "minor", "capabilities"}`, the interface the model implements and its capability bit mask. |
| `inputs`, `outputs` | Stages only: lists of `{"name", "contract": [id, major, minor], "optional"}`. |
| `models` | Stages and models: the model slots of the type, each `{"name", "interface", "major", "minor", "required_capabilities", "optional", "repeated"}`. `optional` is true when the slot may be left unbound; `repeated` is true when it takes a list of models. A type without slots prints `[]`. |

```text
$ curf-run --describe curf.dsp_cfar.cfar --plugin $PLUGINS/libcurf_dsp_cfar_plugin.so
{"name":"curf.dsp_cfar.cfar","kind":"stage","params":{"$schema":"https://json-schema.org/draft/2020-12/schema","type":"object","additionalProperties":false,"properties":{"doppler_train":{"type":"integer","minimum":0,"maximum":4294967295,...}, ...},"inputs":[{"name":"array_in","contract":[10,1,0],"optional":true}],"outputs":[{"name":"frame_out","contract":[10,1,0],"optional":false}],"models":[]}
$ curf-run --describe curf.simulation.antenna.isotropic --plugin $PLUGINS/libcurf_simulation_plugin.so
{"name":"curf.simulation.antenna.isotropic","kind":"model","params":{...},"interface":{"id":"IAntennaPattern","major":1,"minor":0,"capabilities":0},"models":[]}
$ curf-run --describe curf.simulation.rcs.forward_scatter --plugin $PLUGINS/libcurf_simulation_plugin.so
{"name":"curf.simulation.rcs.forward_scatter","kind":"model","params":{...},"interface":{...},"models":[{"name":"base","interface":"IRcsModel","major":1,"minor":2,"required_capabilities":0,"optional":false,"repeated":false}]}
```

The schema carries the keys `x-curf-dimension` and
`x-curf-normalized-unit` on every quantity. A real bound that excludes its
own value is printed as `exclusiveMinimum` or `exclusiveMaximum` (for example
`fa_prob` of `curf.dsp_cfar.cfar`: `"exclusiveMinimum":0,"exclusiveMaximum":1`);
a value equal to it fails with `value must be greater than the minimum` or
`value must be less than the maximum`. A quantity key accepts a bare
number in the normalized unit, a string with a unit, or `{value, unit}`; the
units are `m|km|cm|mm`, `s|ms|us|ns`, `Hz|kHz|MHz|GHz`, `rad|deg`,
`m/s|km/s|km/h`, `m/s^2`, `W|mW|kW|dBW|dBm` and `1|dB`, each for its own
dimension (`src/simulator/config/src/schema.cpp`, `units`). `dB` is 10 log10 for a power
gain and 20 log10 for an amplitude gain.

### `--json-schema`

Prints the JSON Schema (draft 2020-12) of the schema-one pipeline config for
the loaded plug-ins. Under `models` and `stages`, each registered type
contributes one `oneOf` alternative that fixes `type` and carries that type's
`params`, `models` slots and (stages) `stream` and `capacity`. For a stage
type registered with `derives_capacity` (every shipped stage except
`curf.ocean_surface.probe`, which has no ports), `capacity` offers only
`inputs` and is not required; for any other stage with outputs, `capacity` is
required and must hold `outputs` with every output port except a truth port,
and may hold `host_copies` (`capacity_schema` in
`src/simulator/runtime/composer/schema.cpp`). With no plug-in loaded the schema has no alternatives and every model or stage is rejected.
Ranges that apply after unit conversion, named references and graph rules are
not in the schema; the composer checks them.

```text
$ curf-run --json-schema | head -c 160
{"$schema":"https://json-schema.org/draft/2020-12/schema","title":"cuRF schema-one pipeline","description":"Authored pipeline configuration. ...
```

### `--set PATH=VALUE`

Edits `FILE` before anything else reads it. Repeat the option; edits apply in
command-line order. `PATH` and `VALUE` split at the first `=`.

- `VALUE` is parsed as YAML, so `7.7e10`, `[1, 2]`, `{a: 1}` and `77 GHz` (a
  string) are all values. Shell quoting is yours.
- `PATH` is a dot path. A map key must match `[A-Za-z_][A-Za-z0-9_-]*`. A list
  index is a decimal index of an element that exists.
- The leaf is replaced if it exists. A missing leaf of an existing map is
  added. A missing parent is an error. Nothing can be appended to a list.
- For a scenario, the edit applies to the scenario before parsing, defaults and
  expansion. For a pipeline config it applies to the config before
  validation. A key that is not allowed fails with the usual error
  (`$.radar.bogus: unknown scenario key`).
- `--expand` refuses `--set` for a pipeline config (`$: --expand applies --set
  to scenarios`, exit 2).

A failed edit names the edit by its index in command-line order and its path:
`$.overrides[<i>]["<PATH>"]: <message>`, for a scenario and a pipeline config
alike.

```text
$ curf-run examples/simulation/scenarios/pulse-doppler/point-target/config/pd-scenario.yaml --validate \
    --set scene.targets.0.rcs_sqm=4 --set radar.carrier_hz=7.7e10
{"valid":true}
$ curf-run .../pd-scenario.yaml --validate --set radar.pulses=0
$.radar.pulses: must be at least 1                                    (exit 2)
$ curf-run .../pd-scenario.yaml --validate --set "radar.carrier_hz=77 GHz"
$.radar.carrier_hz: expected a number                                 (exit 2)
$ curf-run .../pd-scenario.yaml --validate --set execution.pulses_per_block=16
$.overrides[0]["execution.pulses_per_block"]: override parent does not exist   (exit 2)
$ curf-run .../pd-scenario.yaml --validate \
    --set "execution={pulses_per_block: 16}"
{"valid":true}
$ curf-run examples/simulation/scenarios/pulse-doppler/point-target/config/pd.yaml --validate \
    --set models.platform.params.position_m="[1 km, 0 m, 20 cm]"
{"valid":true}
$ curf-run .../pd.yaml --validate --set models.scene.params.targets.9.rcs_sqm=4
$.overrides[0]["models.scene.params.targets.9.rcs_sqm"]: override list index is outside existing list   (exit 2)
```

The scenario's own keys take plain numbers, because the scenario reader reads
numbers and integers only; quantities with units work inside the pass-through
blocks that go to models and stages (`radar.waveform`, `radar.synthesis`, ...)
and in a pipeline config's `params`. `--set` is the way to set an output
directory without editing the file (see `output.dir` and the writers' `output_dir`
in [examples](../../how-to/examples/index.md)).

### `--validate`

Configures `FILE` as a run would and stops before `prepare`. It applies
`--set`, loads plug-ins, expands a scenario, parses the config, creates every
model and stage from its normalized `params`, binds model slots, connects flows,
derives port capacities and builds the [run context](#run-context). It then calls
every stage's `IStage::configure` on the host (`Composition::check`, or
`Session::check` with `--overlap`), with no CUDA device, no device memory and
no file or directory created. It prints `{"valid":true}` on success.

A stage that refuses its configuration is reported by name and type, exit 2:

```text
$ curf-run examples/simulation/scenarios/pulse-doppler/point-target/config/pd.yaml --validate \
    --set stages.pd_output.params.output_dir=relative/x ...
$.stages.pd_output: stage pd_output (curf.signal_io.signal_writer) refused its configuration: writer output path must be absolute and normalized   (exit 2)
```

The same check refuses an out-of-range `fa_prob` on the replacement CFAR
stage of `examples/simulation/plugins/custom-cfar` (ctest
`curf_run.validate_custom_cfar`: `$.stages.cfar: stage cfar
(example.cfar.cell_averaging) refused its configuration: fa_prob must be in
(0, 1)`).

What it does not check: memory planning, the pool budgets, model and stage
`prepare`, and anything a block does. It does not create or inspect output
directories: `--set output.dir=/proc/nope/x/y` on a scenario passes
`--validate` and fails the run. A scenario's relative `output.dir` is resolved
at expansion (see [`--expand OUT`](#--expand-out)). It runs no block. Model and
stage constructors do run, so a model that reads a file when it is created
fails `--validate` when the file is missing: a complex-scene boat config whose
mesh path does not exist fails with `$.models.complex_mesh: complex scene mesh
obj file cannot be read`, exit 1.

```text
$ curf-run examples/simulation/scenarios/pulse-doppler/point-target/config/pd-scenario.yaml --validate \
    --plugin $PLUGINS/libcurf_simulation_plugin.so ...
{"valid":true}
$ curf-run examples/simulation/scenarios/pulse-doppler/point-target/config/pd-scenario.yaml --validate
$.models.scene.type: registered type was not found                    (exit 2)
```

### `--expand OUT`

Writes the pipeline config that `FILE` expands to into `OUT` (created or
truncated) and exits 0. It loads no plug-in and needs no GPU.

- For a scenario, the run identity is 1, 1, 1 and `--set` edits the scenario
  first. A scenario error exits 2 with `<path>: <message>`.
  `--validate` and a run report an error in the expansion at the scenario key
  that fed it, with the pipeline path in `OUT` after it in parentheses.
- For a pipeline config, `OUT` is a byte-for-byte copy of `FILE`, and `--set` is
  refused.
- An `OUT` that cannot be opened fails with `$: cannot write <OUT>`, exit 2.

```text
$ curf-run examples/simulation/scenarios/pulse-doppler/point-target/config/pd-scenario.yaml \
    --expand <repo>/examples/simulation/scenarios/pulse-doppler/point-target/data/output/pd-expanded.yaml
$ head -4 .../pd-expanded.yaml
curf:
  schema: 1
models:
  scene:
```

The result is 190 lines for this scenario; an excerpt and what each part is
are in the [scenario reference](scenario.md#expansion-to-a-pipeline-config).

### `--overlap`

Runs the pipeline in a `Session` instead of a `Composition`: bounded slots hold
several blocks in flight, and blocks complete in admission order. The runner
pushes blocks until the Session reports back pressure, steps it, and prints each
completed block's outputs.

- The config must set `execution.host_memory_budget` (bytes, at least 1). It
  is the host byte budget of the Session's input and completion queues. Without
  `--overlap` that key, and `execution.host_queue_depth`,
  `execution.completed_queue_depth`, `execution.inputs` and
  `execution.pacing: real_time`, are rejected with `queued execution requires
  Session` or `real-time pacing requires Session`, and
  `execution.blocks_in_flight` must be 1.
- With `--overlap` the keys have these meanings and ranges:
  `blocks_in_flight` 1 to 64 (default 1), `host_queue_depth` 1 to 64 (default
  2), `completed_queue_depth` 1 to 64 (default the smaller of 2 and
  `blocks_in_flight`; with `execution.memory_plan` the upper bound is 64 instead
  of `blocks_in_flight`), `pacing` `offline` (default) or `real_time`.
  `real_time` needs exactly one of `release_offsets_ns` (one non-decreasing
  nanosecond offset per authored block) or `replay_rate_hz`; block *k* is then
  released at its offset or at *k* / `replay_rate_hz` seconds after pacing starts.
- A scenario passes `host_memory_budget` and the other Session keys of its
  `execution` section through to the pipeline config (see
  [scenario-reference.md](scenario.md)), so `--overlap` works with a
  scenario that sets it, for example `--set
  "execution={host_memory_budget: 1000000000, blocks_in_flight: 2}"` on
  `pd-scenario.yaml`. Without it, `--overlap` fails with
  `$.execution.host_memory_budget: required field is missing`.

```text
$ curf-run examples/simulation/scenarios/pulse-doppler/point-target/config/pd.yaml --validate --overlap
$.execution.host_memory_budget: required field is missing              (exit 2)
$ curf-run .../pd.yaml --overlap --graph-stats \
    --set execution.host_memory_budget=33554432 \
    --set stages.pd_output.params.output_dir=<repo>/.../ov-pd/raw \
    --set stages.detections.params.output_dir=<repo>/.../ov-pd/detections ...
{"graph_stats":{"warm_calls":0,"capture_attempts":0,"captures":0,"instantiations":0,"update_attempts":0,"updates":0,"launches":0,"evictions":0,"cached_graphs":0,"cached_nodes":0}}
```

The run prints nothing on stdout because `pd.yaml` has no
`execution.outputs`. Exit 0.

### `--graph-stats`

After the last block, writes one JSON line to stderr with the CUDA-graph
counters of the run:

```text
{"graph_stats":{"warm_calls":N,"capture_attempts":N,"captures":N,"instantiations":N,"update_attempts":N,"updates":N,"launches":N,"evictions":N,"cached_graphs":N,"cached_nodes":N}}
```

Graphs are used only when `execution.cuda_graphs` is true (default false;
`graph_cache_entries` 1 to 256, default 16, and `graph_max_nodes` 1 to 16384,
default 4096, bound the cache). The scenario expander always writes `false`, so
a scenario reports zeros. A run that fails in `prepare` or during a block prints
no counters; a run stopped by SIGINT or SIGTERM prints them before it drains.

```text
$ curf-run examples/simulation/scenarios/pulse-doppler/point-target/config/pd.yaml \
    --graph-stats --set execution.cuda_graphs=true --set stages.pd_output... --set stages.detections...
{"graph_stats":{"warm_calls":2,"capture_attempts":0,"captures":0,"instantiations":0,"update_attempts":0,"updates":0,"launches":0,"evictions":0,"cached_graphs":0,"cached_nodes":0}}
```

This output shows no captured graph: 2 warm calls, 0 captures, 0 launches.

### `--memory-plan`

After `prepare`, writes one JSON line to stderr with the planner's result: the
selected shape, budgets and per-participant memory, and the map from authored
blocks to selected blocks. It needs `execution.memory_plan` in the config;
without it the run fails after preparing with `$.execution.memory_plan:
--memory-plan needs execution.memory_plan in the pipeline config` (exit 1). If `prepare` itself fails, the report is still
attempted and the failure is printed after it.

Top-level fields of `memory_plan`:

| Field | Meaning |
|---|---|
| `windows`, `transmissions` | Windows per selected block, and transmissions per block (equal to `windows`: a planned block carries one transmission per window). |
| `slots` | Blocks in flight the planner chose. |
| `completed_queue_depth`, `host_queue_depth`, `host_queue_bytes` | Queue sizes: the authored `execution` depths, otherwise the smaller of 2 and `slots`. `host_queue_bytes` is `execution.host_memory_budget` with `--overlap` and 18446744073709551615 (the maximum value) without it. |
| `device_budget` | `memory_plan.memory_budget_bytes` less `external_device_live_bytes`, or 90 % of the free device memory when `memory_budget_bytes` is 0; then less `external_device_headroom_bytes`, at most the free device memory less that headroom, and at most `execution.device_budget_bytes` when that is above 0 (`execution.device_budget_bytes: 0` sets no cap under the planner). |
| `pinned_budget`, `host_budget` | `execution.pinned_budget_bytes` and `host_budget_bytes`; one that is 0 takes `memory_plan.host_memory_budget_bytes`. |
| `total_host_budget` | `pinned_budget + host_budget` less `external_host_headroom_bytes` when `memory_plan.host_memory_budget_bytes` is 0; otherwise `host_memory_budget_bytes` less `external_host_live_bytes` and the headroom. |
| `device_required`, `pinned_required`, `host_required` | Bytes the plan needs in each pool. |
| `total_host_required` | `host_required + pinned_required` plus the runtime's control heap. |
| `device_reserved`, `pinned_reserved`, `host_reserved` | Bytes reserved after a successful prepare. |
| `failure_resource`, `shortfall` | 0 on success. Otherwise the resource that ran out (1 device, 2 pinned, 3 host, 4 total host, 5 shared memory) and the missing bytes. |
| `largest_node`, `largest_model` | The participant (a stage index or a model index; the other field is 18446744073709551615) with the largest share of the resource that failed, or of the total when none failed. Both are 18446744073709551615 when the runtime's control heap is larger. |
| `shared_memory_required` | `total_host_required + device_required`. It is checked against a shared-memory limit only when `integrated_memory` is true. |
| `integrated_memory` | The device shares memory with the host. |
| `below_efficiency_floor` | The selected block has fewer windows than `efficiency_windows`. |
| `contributions` | One row per stage (`node`) and model (`model`; the other is `null`): `resident_*`, `selected_private_*` and `slot_*` bytes for `device`, `pinned` and `host`, `scratch_min`, `scratch_chosen`, `persistent`, `scratch_leases` and `scratch_policy` (`per_slot` or `shared_serialized`). |
| `window_mapping` | Rows `{authored_block_index, selected_block_index, first_window, window_count}`. |

```text
$ curf-run examples/simulation/scenarios/sar/spotlight/config/sar-fd-scenario.yaml ... --memory-plan
{"memory_plan":{"windows":2,"transmissions":2,"slots":1,"completed_queue_depth":1,"host_queue_depth":1,"host_queue_bytes":18446744073709551615,"device_budget":268435456,"device_required":190464,...,"window_mapping":[{"authored_block_index":0,"selected_block_index":0,"first_window":1000000,"window_count":2},...]}}
```

A config whose single authored 32-window block is repartitioned shows two
mapping rows for authored block 0:

```text
$ curf-run .../pd.yaml --memory-plan --set "execution.memory_plan={pulses_per_block: 16}" ...
"window_mapping":[{"authored_block_index":0,"selected_block_index":0,"first_window":0,"window_count":16},{"authored_block_index":0,"selected_block_index":1,"first_window":16,"window_count":16}]
```

The planner replaces the authored blocks with its own partition when they
differ; stdout then prints the selected block indices. A plan that does not fit
prints the report with `failure_resource` and `shortfall` set, then fails: with
`memory_budget_bytes: 2000000, external_device_live_bytes: 1000000` on
`pd.yaml` the report has `device_budget` 1000000, `failure_resource` 1 and
`shortfall` 439744 and the last line is `$.execution: minimum working set does
not fit the checked plan budgets: the device budget is 1000000 bytes and the
closest plan (32 windows per block, 1 in flight) needs 1439744 (439744 short);
raise execution.memory_plan.memory_budget_bytes (less
external_device_live_bytes) or execution.device_budget_bytes, whichever is
lower` (exit 1). Every budget refusal (this one, `cold setup allocation exceeds
the aggregate memory budget` and `model persistent storage exceeds the device
budget`) names the budget that binds (device, pinned, host, total host, host
queue or shared memory), its size, the bytes needed and the `execution` key that
raises it; a stage that cannot fit the device budget even alone names its own
need the same way. See [execution.memory_plan](scenario.md#memory_plan).

## Plug-in loading

Every plug-in is a shared library that exports `curf_plugin_manifest` and
`curf_plugin_register`. The loader (`src/simulator/runtime/loader/loader.cpp`):

1. Resolves the path. An absolute path must have no `.`, `..` or empty
   component. A bare name (no `/`) is searched in `CURF_PLUGIN_PATH`
   (`--plugin-env-path`), then in `--plugin-dir`. A relative path with a
   `/` is refused.
2. Opens every path component with symlinks refused. Every directory on the path
   must not be world-writable. The file must be a regular file, owned by the
   effective user, not world-writable, and at most 256 MiB.
3. Copies the file into a sealed in-memory file and hashes the copy. The load
   uses that copy, so the SHA-256 pin and the loaded code are the same bytes. A
   change of the source during the copy fails the load.
4. Checks the ELF: 64-bit, shared object, for the host machine; private
   dependencies must resolve through an absolute `RUNPATH` or already be loaded.
5. Checks the manifest against the SDK: plug-in ABI major, SDK version,
   configuration ID and source revision, CUDA toolkit and runtime major, MatX and
   CCCL versions, compiler family and major, libstdc++ ABI, MatX index width, and
   that the plug-in was built for every CUDA architecture of the SDK. A plug-in
   must be rebuilt when the SDK it was built against is rebuilt.
6. Calls the registration function. A registration failure is rolled back.

A process loads at most 64 libraries per composition (`plugins` entries and
`--plugin` options together) and 128 over its lifetime. Libraries stay loaded
until the process exits. Failures print `$.plugins: <detail>` and exit 1; a
path that does not exist prints `$.plugins: plug-in path does not exist:
<path>`.

The same load can be written in the config:

```yaml
plugins:
  - {path: /absolute/path/libcurf_dsp_cfar_plugin.so, sha256: <64 hex digits>, override: false}
```

`path` must be absolute or a bare name that the directories above resolve.

## Which plug-ins a file needs

`curf-run` loads nothing implicitly. List each plug-in that registers a type
the file uses. The shipped types and their plug-ins are on the
[plug-in pages](plugins/simulation.md); the per-stage list is in
[examples](../../how-to/examples/index.md). Loading all installed plug-ins is always valid:

```bash
curf-run FILE $(for p in <install-prefix>/lib/curf/plugins/*.so; do echo --plugin $p; done)
```

A missing plug-in appears as `$.stages.<name>.type: registered type was not
found` or `$.models.<name>.type: ...`, exit 2. A missing receiver-hardware
plug-in names `curf_receiver_hw_plugin` in the message.

## Execution device

A run uses logical CUDA device 0. `execution.devices` accepts only `[0]`.
Choose the physical GPU with `CUDA_VISIBLE_DEVICES` before starting the
process. Two runs on one GPU should not overlap.

## Output directories

The shipped writers take `output_dir` and refuse it in `configure`, so
`--validate` reports it, unless the path is absolute.
`curf.signal_io.signal_writer` and `curf.signal_io.detection_writer` also require it
normalized (no `.`, `..` or repeated separators); `curf.simulation.io.block_writer`
refuses a trailing separator.

| Writer type | Used by | Directory rule |
|---|---|---|
| `curf.signal_io.signal_writer`, `curf.signal_io.detection_writer` (plug-in `signal_io`) | `pd`, `fmcw` | The directory and its missing parents are created at `prepare`. The last component must not exist: `writer output directory already exists`. The writer writes `manifest.partial` (`{"format_version":1,"complete":false}`) there at `prepare` and replaces it with `manifest.json` (`"complete":true`) when the run closes with no fault and no stop. |
| `curf.simulation.io.block_writer` (plug-in `simulation`) | `sar` | Missing parent directories are created when the writer opens its output, after `prepare`. A parent that exists but is not a directory is refused at `prepare` (`raw writer output parent is not a directory`); the last component must not exist (`raw writer output leaf already exists`). |

A scenario's writers use `<output.dir>/raw`, `<output.dir>/detections` (`pd`,
`fmcw`) and `<output.dir>/incident`; `output.dir` need not exist. A second run
into the same `output.dir` fails because `raw` exists.

A relative `output.dir`, authored or set with `--set`, is resolved against the
working directory and normalized at expansion, so the writers receive an
absolute path; `--expand` shows it. The shipped scenarios write `output.dir`
relative to the repository root and their header commands are run from there:

```text
$ curf-run examples/simulation/scenarios/pulse-doppler/point-target/config/pd-scenario.yaml \
    --expand <repo>/examples/simulation/scenarios/pulse-doppler/point-target/data/output/pd-expanded.yaml
$ grep output_dir .../pd-expanded.yaml
      output_dir: "<repo>/examples/simulation/scenarios/pulse-doppler/point-target/data/output/pd-scenario/raw"
      output_dir: "<repo>/examples/simulation/scenarios/pulse-doppler/point-target/data/output/pd-scenario/detections"
```

A pipeline config's writer `output_dir` is not resolved: it must be absolute.
A path under a directory that cannot be written fails the run at `prepare`
(last line `$.execution: writer output file operation failed`, exit 1); `--validate` does not detect it. The
shipped pipeline configs hold the placeholder `/REPLACE_WITH_FRESH_OUTPUT_PATH`
(or `/REPLACE_WITH_FRESH_PD_OUTPUT_PATH`), which fails the same way for a user
who cannot create directories under `/`.
