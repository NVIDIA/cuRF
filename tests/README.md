<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Testing guide

This directory holds the SDK's tests. They are registered with CTest when the SDK is configured
with `-DCURF_BUILD_TESTS=ON -DCURF_BUILD_SIMULATOR=ON` ([getting started](../docs/how-to/install/build-and-install.md),
[build reference](../CONTRIBUTING.md#developer-targets)). This page says what they are, how to run them, which ones are quick, how they share the
GPU, and how to add one. What each test checks, and against which reference, is in
[validation](../docs/validation/simulation.md).

## What is here

The main SDK suite is registered through `tests/CMakeLists.txt`. The top-level build registers Processing tests separately. A test name starts with the prefix in
the third column, so `ctest -R '^<prefix>'` selects the group. The GPU column counts the tests
that use the GPU; each holds the CTest resource lock `curf_gpu` and carries the label `gpu`
(see [Labels](#labels) and [GPU use and locking](#gpu-use-and-locking)).

The times are coarse, from runs on one machine with a single NVIDIA H100. They depend on the GPU,
on the CPU (the FP64 host references are CPU-bound) and on other load on the GPU.

| Directory | What it tests | Test name prefix | GPU tests | Rough time |
|---|---|---|---|---|
| `sdk_smoke` | Build metadata; a plug-in built with `curf_add_plugin` loads and runs CUDA | `sdk.` | 1 of 2 | seconds |
| `core_layout`, `core` | Public type layout, checked tensors, CUDA object lifetime, the MatX bridge, registration failure, stream capture, the strict floating-point environment of FD SAR (`core.fd_sar_*`) | `core.` | 4 of 8 | seconds |
| `io` | Input checks of the raw writer | `io.` | 0 of 1 | seconds |
| `rng` | The keyed Philox generator ([rng/README.md](rng/README.md)) | `rng.` | 2 of 4 | seconds |
| `oracle_harness` | Metrics of the validation library | `oracle_harness.` | 0 of 1 | seconds |
| `config` | The configuration library ([config/README.md](config/README.md)), including the schema-free copy (`config.copy_params`) and `ParamTree` (`config.param_tree`) | `config.` | 0 of 3 | seconds |
| `plugin_loader` | Registry ownership; the runtime library does not require the NVIDIA driver library | `registry_ownership` | 0 of 2 | seconds |
| `executor` | The executor, carrier sink and model planning | `executor.` | 3 of 3 | seconds |
| `session` | The public Session and its stop request; Session configured from a pipeline tree (`session.tree`) and a pulse-Doppler pipeline and run context from trees (`session.tree_pd`); positional aggregate initializers of the re-arm types without `-Wmissing-field-initializers` warnings (`session.aggregates`, compiled with that warning as an error); `Session::restage` of the configured dwell against pipelines configured for it, and its refusals (`session.restage.*`, on `simulator/reference_pd.yaml`); new model parameters (an antenna mounting, a receiver gain, the timeline's carrier, peak power and transmit loss) applied in place by `Session::rearm` and `Session::restage` against pipelines configured with them, their refusals and restores, a receiver phase error re-armed and restaged, and an effect that refuses a second `describe()` (`session.params.*`, on the same file, with the test effects of `session/test_effects.hpp`); the timeline's PRF, PRI pattern, jitter, range gate start, pulse count (with the memory plan's blocks re-planned) and transmission IDs applied in place against pipelines configured for each dwell, the running transmission-ID offset, and the refusals and restores (`session.timing.*`); the pulsed waveform's parameters of every family and phase codes of other lengths within its `chip_capacity` applied in place, against pipelines configured for each dwell, `DwellChips` against the same chips as parameters, the refusals and restores, and the look-back form checks (`session.waveform.*`) | `session.` | 25 of 26 | seconds |
| `simulator` | `curf::Simulator` ([embedding the simulator](../docs/how-to/simulation/embed-the-simulator.md)): dwells byte for byte against the YAML path of `simulator/reference_pd.yaml` (first dwell, block partitions and partition invariance, receive array, `first_window` with several channels and blocks, later dwells after updates and against `Session::rearm` with history pulses, jitter and staggered PRI, platform and receiver updates, slow changes, zero targets, jitter, a receiver phase error over two dwells (`simulator.dwell.phase_error`), the update paths and a refused re-arm falling back to a rebuild (`simulator.dwell.paths`)), the first dwell's targets and beam given in the configuration against the same dwell from the update calls, the YAML path and the scenario in every mode, with the first dwell run as prepared, later dwells after a configuration start, and each `setup()` refusal they add (`simulator.<unit>.initial`, `simulator.motion.initial_refusals`) and of the scenario file `simulator/scenario_pd.yaml` (`simulator.mapping.scenario`, and its tolerance comparison with negative controls, `simulator.mapping.scenario_tolerance`), in-place updates against forced rebuilds over a scripted sequence (`simulator.dwell.equivalence`), the same sequence on the route that rebuilds every dwell of a pipeline that cannot be re-armed (`simulator.dwell.rebuild_route`), in-place radar parameter changes against the same dwells rebuilt and against references, with the reasons for the rebuilds that remain: updates pending at the first dwell applied by a restage (`simulator.dwell.first_updates`), rebuilt dwells that take their targets as arrays (`simulator.dwell.rebuilt_targets`), `last_dwell()` and its reasons (`simulator.dwell.routes`), fields the pipeline does not read (`simulator.dwell.unread`), the carrier, peak power and transmit loss (`simulator.dwell.transmit`), changes with a receiver phase error (`simulator.dwell.phase_changes`), the bistatic geometry, SAR's time domain and land clutter (`simulator.dwell.route_bistatic`, `simulator.dwell.route_sar`, `simulator.dwell.route_clutter`), the timing within `capacity.max_pulses` (`simulator.timing.*`), the waveform within its family and `capacity.max_chips` (`simulator.waveform.*`), antenna updates (`simulator.antenna.*`), the capacity's defaults and refusals (`simulator.refusal.capacity`), and the beam and the receiver gain (`simulator.mapping.steering`, `simulator.mapping.gain`), noise and transmission IDs that never repeat, knot coverage from `next_dwell`, capacities, refusals (including the ID range, `simulator.refusal.identity`, and the update calls' trajectory rules, `simulator.refusal.updates`, and the mode and domain, `simulator.refusal.mode`), runtime failures, setup on working and broken objects, a CUDA error the caller left pending (`simulator.state.pending_error`), no write after a failed dwell (`simulator.state.late_writes`), overlapping and concurrent calls, the caller's CUDA device, moves (also of broken objects, `simulator.state.move_broken`), output storage, no YAML work, the beam convention, the generated pipeline against the scenario expansion (`simulator.mapping.*`), a table antenna whose grid goes to the model as arrays, against the same grid inline (`simulator.mapping.antenna_table`), repository examples reduced to their simulation stages against the Simulator through the example-comparison harness `simulator/example.hpp` (`simulator.example.pd_ideal`, the receiver-hardware example `ideal.yaml`; `simulator.example.pipeline_file`, its pipeline-file route), the SAR mode (`simulator.sar.*`: the spotlight example through the harness, an image formed from the output and the collection description with the processing library, the SAR refusals and the description's lifetime, several dwells; `simulator.sar_fd.*`, SAR in the frequency domain: the stepped-frequency spotlight example and its pipeline file through the harness, an image formed from the output and the description, rebuilt dwells against the scenario configured for each, a curved platform path, `ideal_fd`, the delay support and geometry pre-checks, explicit times and the refusals; `simulator.mapping.sar_fd_trees`, the generated frequency-domain pipelines against the scenario expansion), the FMCW mode (`simulator.fmcw.*`: the plug-in point-target and TDM-MIMO examples through the harness, sweep variants, several dwells against the scenario configured for each with no repeated ID or sample value, Swerling redraws, the dwell timing and knot coverage, every update call by a rebuild, the refusals, `pulse_info()` in pulse-Doppler, and the measured cost of a dwell; `simulator.mapping.fmcw_trees`, the generated FMCW pipelines against the scenario expansion), the bistatic geometry (`simulator.bistatic.*`: the bistatic examples through the harness, several dwells re-armed in place with both platforms' knots and against forced rebuilds, the per-platform and per-side update calls, jitter, a staggered PRI, a receive array under a receiver attitude and a receiver update adding attitudes, the knot coverage of both platforms and the refusals; `simulator.mapping.bistatic_trees`, the generated bistatic pipelines against the scenario expansion), land clutter (`simulator.clutter.*`: the three ground-clutter examples through the harness, several pulse-Doppler and FMCW dwells against the scenario configured for each with the clutter's motion reference, the clutter's repeating draws, the refusals, the motion reference over `execute(start)`, a second `setup()` and a retried rebuild, and the measured cost; `simulator.mapping.clutter_trees`, the generated pipelines with clutter against the scenario expansion), the motion models and explicit pulse times (`simulator.motion.*`: typed linear platforms against the SAR spotlight and bistatic examples, every model kind as a body and as a platform against its scenario, plain targets against `ideal.yaml`, the two scene forms' trees, several dwells with the motion reference at the first dwell's start, the update calls, the explicit-time pipelines `pd.yaml` and `pd-array.yaml`, the refusals, and the bounds on positions and velocities, `simulator.motion.bounds`), terrain in the SAR mode (the rural-scene example at test size from `simulator/terrain_rural_64m.yaml`, variants, rebuilt dwells with the vegetation motion reference pinned, the refusals: `simulator.terrain.*`, `simulator.mapping.terrain_trees`), programs built against a copy of the installed SDK without its plug-ins and run (`simulator.installed.consumer`, which checks the shipped library's output, a land clutter, a terrain, a sea, a wake without vessels and (with OptiX) a mesh and a vessel wake dwell included, and the twelve programs of `examples/simulation/embedded`, each checking its own dwells: the closed loop as `simulator.installed.example` and one per kind of scenario as `simulator.installed.example.<program>` (pulse-Doppler processing, SAR in both domains, FMCW TDM-MIMO, bistatic, land clutter, motion models, terrain, sea, meshes, a vessel wake, ship motion; without OptiX the meshes and vessel-wake programs must print their skip line); all need the `physics_sdk` fixture) and the shipped library's exported symbols (`simulator.exports`) and needed libraries (`simulator.needed_libraries`); the ocean surface and sea clutter (`simulator.sea.*`, `simulator.mapping.sea_trees`): the sea-clutter SAR example at test size and at its documented size, variants (a receive array, a staggered PRI and explicit pulse times among them), rebuilt dwells with the sea's time origin pinned, a carrier update, refusals; meshes in a build with OptiX (`simulator.meshes.*`, `simulator.mapping.mesh_trees`): the complex-scene examples (the diffuse yard at full size and as `simulator/mesh_yard_16.yaml`, the point-parity pipelines, the boat-and-reflectors pipelines with the tug), procedural variants in every mode, terrain objects with mesh shadows, a sea hull, rebuilt dwells with a mesh's motion continued and a changed file refused, refusals, meshes with land clutter, a receive array, SBR in FMCW and TDM-MIMO (`simulator.meshes.combinations`), scattering-center tables in pulse-Doppler (`simulator.meshes.tables`), their dwells re-armed in place across bins against the same dwells rebuilt, with one table upload per Simulator (`simulator.meshes.table_routes`), a look outside a table refused in place as when rebuilt (`simulator.meshes.table_coverage`), a table beside a PO mesh rebuilt (`simulator.meshes.table_mixed`), and the typed checks of what the meshes' models query (`simulator.meshes.checks`) (without OptiX, `simulator.meshes.refusals` alone: the `not_supported` refusals); vessel wakes over the sea (`simulator.wakes.*`, `simulator.mapping.wake_trees`): a wake without vessels against the plain sea, the procedural-box references `simulator/wake_box_32m.yaml` and `simulator/wake_kelvin_32m.yaml`, variants in both SAR domains and pulse-Doppler, rebuilt dwells against the scenario configured for each with what continues and restarts, refusals, and the wake-sar example's own pipeline of case `fdr7-u7-xvv30` at a 96 m region (`simulator.wakes.example`; without OptiX, `simulator.wakes.none` and `simulator.wakes.refusals` alone); ship motion (`simulator.seakeeping.*`, `simulator.mapping.seakeeping_trees`): `simulator/seakeeping_pd.yaml` (targets on the seakeeping tug over a sea without clutter), a shipborne radar, the RAO method, explicit pulse times against the response table's lead (`simulator.seakeeping.explicit`), rebuilt dwells against the scenario configured for each with what continues, refusals, a hull on the ship that is a sea hull, a PO scatterer and a wake vessel (with OptiX), the ship-sea example's pose run with a 20 s record and at its documented size, and its SAR run `c-ss3-30-up-rest` at a 128 m region with the container feeder's mesh as a sea hull (`simulator.seakeeping.example`, exit 77 without OptiX) | `simulator.` | 190 of 203 | seconds |
| `composer` | Composition through a fixture plug-in, also configured from a pipeline tree (`composer.tree`); capacity declarations | `composer.` | 2 of 3 | seconds |
| `physics_pipeline` | Example pipelines run end to end with `curf-run`, against closed-form radar physics (pytest); scattering-center tables: the checked-in truck in any build (`physics.pipeline.scatterer_table`) and a baked aircraft against SBR (`physics.pipeline.scatterer_table_validation`, needs OptiX) | `physics.pipeline.` | 23 of 26 | several minutes; `physics.pipeline.scatterer_table_validation` is slow (runs 166 curf-run dwells) |
| `ship_sea` | Ships on the sea: `scene_sbr`, seakeeping, hull masking of sea clutter, generic surfaces, terrain bounces (pytest and one C++ executable) | `ship_sea.`, `wake.seakeeping.`, `wake.one_sea.`, `wake.kelvin_consumers.` | 67 of 76 | several minutes; `ship_sea.sea.montecarlo` is the longest |
| `scenario` | Scenario expansion (the `meshes`, `mesh_scene`, `terrain.objects`, `sea.hulls` and `wakes` sections and `seakeeping` kinematics included, the ship-sea example's runs written by the fixture `scenario.ship_sea_cases`, and the complex-scene examples' pipelines against the expansion of the scenario of the same case); every example scenario through `curf-run --validate`; the `sea` section's expansion against the sea-clutter SAR example's own pipeline at test size and at its documented size (`scenario.sea_example`, `scenario.sea_example_full`, cases written by the fixture `scenario.sea_example_cases` with the example's `sar_case.py` steps); the `wakes` section's expansion against the wake-sar example's own pipeline of case `fdr7-u7-xvv30` at a 96 m region and at its documented size (`scenario.wake_example.*`, cases written by the fixture `scenario.wake_example_cases` with the example's `w5.py`) | `scenario.` | 2 of 10 | seconds |
| `curf_run` | `curf-run` seen from the command line, one test per case of `check.cmake` | `curf_run.` | 6 of 17 | seconds |
| `map_axes` | Map axes forwarded by stages and checked at composition | `map_axes.` | 2 of 3 | seconds |
| `mti` | MTI window, coefficients and pipeline behavior | `mti.` | See CTest | Varies |
| `processing` | Checked C/C++ API, numerical and installed-consumer validation with `CURF_BUILD_CORE_TESTS=ON` | `curf.` | See CTest labels | Varies |
| `cfar` | CFAR false-alarm range and a map smaller than its window | `cfar.` | 1 of 2 | seconds |
| `detection_cluster` | Detection clustering on a CPI cut into blocks | `detection_cluster.` | 1 of 1 | seconds |
| `absent_outputs` | Stages downstream of a source that publishes on some blocks only | `absent_outputs.` | 1 of 1 | seconds |
| `cpi_blocks` | One CPI spanning several blocks | `cpi_blocks.` | 3 of 3 | under a minute |
| `cpi_windows` | Doppler windows and range tapers against SciPy | `cpi_windows.` | 4 of 5 | under a minute |
| `session_rearm` | Closed-loop dwells through one prepared Session, including replaced motion knots (`session_rearm.motions`), replaced trajectory targets (`session_rearm.trajectories`, and its sampled-body comparison under the tolerance with negative controls, `session_rearm.trajectories_tolerance`), transmission-ID offsets (`session_rearm.id_offset`), targets, motion knots and chips replaced in one re-arm (`session_rearm.combined`), and parameter entries refused past the simulation stages and a new carrier, range gate and waveform support refused by land clutter (`session_rearm.params`) | `session_rearm.` | 12 of 12 | under a minute |
| `timeline_ids` | Transmission IDs as rules, and `transmission_id_offset` (`timeline_ids.id_offset`) | `timeline_ids.` | 2 of 5 | seconds |
| `schedule_antennas` | The schedule stage's transmit position per ramp with several transmit antennas | `schedule_antennas.` | 2 of 2 | seconds |
| `schema_bounds` | Schema bounds of the simulation types | `schema_bounds.` | 0 of 1 | seconds |
| `conformance_acceptance` | The plug-in conformance checker of `support/conformance` and its command-line tool | `independent.conformance.` | 10 of 10 | under a minute |
| `complex_scene` | Mesh ingest, OptiX tracing, PO, SBR, diffuse scattering, surfaces, mesh occlusion | `complex_scene.` | 68 of 101 | one to two minutes |
| `scatterer_table` | Scattering-center table files: round trips, refusals of malformed files, grid lookup, polarization basis changes; the baker's voxel merge, and bakes of a plate and a trihedral against closed forms (`scatterer_table.bake`, needs OptiX) | `scatterer_table.` | 1 of 3 | under a minute |
| `kinematics` | Motion laws; knot replacement of the sampled model (`kinematics.knots_*`) | `kinematics.` | 2 of 13 | seconds |
| `point_legs` | Point-target kernels, the forward-scatter RCS law, batched body poses of the point scene (`point_legs.scene_batching`) and its trajectory targets (`point_legs.trajectory_states_match_host`, `point_legs.scene_trajectory`, `point_legs.scene_trajectory_limits`, and the tolerance comparison of the sampled-body route with negative controls, `point_legs.scene_trajectory_tolerance`) | `point_legs.` | 9 of 17 | seconds |
| `ocean_surface` | The sea model: spectrum, cascade, evolution, surface, second-order terms, sampling | `ocean_surface.` | 70 of 138 | several minutes |
| `sea_clutter` | The FP64 sigma0 reference, the GPU sigma0 tables and the sea-clutter mechanism | `sea_clutter.` | 44 of 72 | about 20 minutes; `sea_clutter.mechanism.doppler_centroid_cdop` alone takes about four minutes |
| `wake` | Vessel wakes: contract, model, Kelvin waves, film, shared sea-surface physics, calibration | `wake.` | 82 of 97 | several minutes |
| `source_rules` | A source rule checked on the tree by a script | `source_rules.` | 0 of 1 | seconds |
| `land_clutter` | Land-clutter tables and mechanism; two pipeline tests | `land_clutter.`, `physics.pipeline.land_clutter`, `physics.pipeline.ground_clutter_examples` | 18 of 42 | under a minute |
| `terrain` | The terrain plug-in: host references, surface model, generator, mechanism, placement, objects | `terrain.` | 93 of 123 | a few minutes |
| `receiver_hw` | Receiver hardware effects; one pipeline test | `receiver_hw.`, `physics.pipeline.receiver_hw` | 24 of 24 | seconds |
| `custom_cfar` | The `custom-cfar` example plug-in built against the installed SDK, then run | `custom_cfar.` | 1 of 2 | seconds |
| `skills` | The `curf-plugin` agent skill run from the installed SDK: each template (two scatterer tracks, one receiver track) is created, built and checked unmodified; then an edited locked file, a stale build, a replayed case value, a host-only call in GPU code and a wrong port must each be refused | `skills.` | 3 of 3 | under a minute |
| `dsp_unification` | DSP code shared by the domains: windows, SAR and FMCW checks, and a source rule against duplicate window formulas and FFT planners. Added by the top-level `CMakeLists.txt`, also in a build without the simulator. | `dsp_unification.` | 2 of 4 | seconds |

`support/` holds no tests. It builds the test-only library `cuRF::testing` and the
`curf-conformance` tool. The Python helper the pipeline tests
share, `examples/common/pipeline/curf_pipeline.py`, lives with the example scripts that
also use it.

A run of all tests takes on the order of an hour on that machine. Most of the time goes to
`sea_clutter.`, `ship_sea.`, `physics.pipeline.`, `ocean_surface.` and `wake.`.

## Prerequisites

- A complete build configured with `-DCURF_BUILD_TESTS=ON`. CTest does not build anything:
  run `cmake --build <build-dir>` first.
- A writable `CMAKE_INSTALL_PREFIX`, set at configure time. 133 tests run `curf-run`, load
  plug-ins from the installed SDK or build against it. They require the CTest fixture `physics_sdk`, whose setup test
  `physics.pipeline.install` runs `cmake --install <build-dir>`. CTest adds that test to any
  selection that needs it. With the default prefix (`/usr/local`) it fails without write access.
- A CUDA GPU of an architecture the SDK was built for.
- The toolchain the SDK was built with, and Ninja. Installed-consumer tests configure and build a small
  project against the installed SDK: four plug-ins (`physics.pipeline.radar_effects_plugin`,
  `physics.pipeline.sea_clutter_carriers_plugin`, `ship_sea.surfaces.surface_plugin`,
  `custom_cfar.build`) and thirteen programs that embed `curf::Simulator`
  (`simulator.installed.consumer`, and the programs of `examples/simulation/embedded` in
  `simulator.installed.example` and `simulator.installed.example.<program>`). They pass the
  CMake variable `CMAKE_PREFIX_PATH` of the SDK configure on to that build and replace the
  environment variable of the same name. Give the dependency prefix as
  `-DCMAKE_PREFIX_PATH=<deps-prefix>` when you configure the SDK; with the environment variable
  alone the nested CMake builds cannot find the dependencies.
- Python 3 with NumPy, SciPy, PyYAML and pytest. No other third-party package is imported by a
  registered test.
- Optional: the OptiX 9.0 headers (see [Optional components](#optional-components)).

The Python tests write their runs beneath the owning example's `data/output/` directory in the
source tree, for example `examples/simulation/scenarios/pulse-doppler/point-target/data/output/physics/`. The
out-of-tree plug-in builds go to `examples/simulation/plugins/<example>/data/output/ctest-<build-name>/` or
to the build directory. `data/` is ignored by Git. The complex-scene checks alone write tens of
gigabytes, so a pytest session in which every test passed removes the run directories it
created (`tests/conftest.py`); after a failure they stay for inspection. Set
`CURF_KEEP_RUNS=1` to keep them after a passing session too.

## Running tests

```bash
ctest --test-dir <build-dir> -N                          # list every test
ctest --test-dir <build-dir> --output-on-failure         # run all
ctest --test-dir <build-dir> -R '^terrain\.' --output-on-failure            # one group by name
ctest --test-dir <build-dir> -L '^land_clutter$' --output-on-failure        # one group by label
ctest --test-dir <build-dir> -R '^cfar\.pfa_range$' --output-on-failure     # one test
ctest --test-dir <build-dir> -R '^cfar\.pfa_range$' -V                      # one test, all output
ctest --test-dir <build-dir> --rerun-failed --output-on-failure             # failures of the last run
```

- `-R` and `-E` take regular expressions on the test name. Anchor them with `^`, and with `$` for
  one test: `-R session` also selects `session_rearm.*`.
- The output of every test of the last run is in `<build-dir>/Testing/Temporary/LastTest.log`.
- Add `-FS physics_sdk` to skip the install step when the installed SDK is current. `-FS .` skips
  every fixture setup, including the out-of-tree plug-in builds.
- Run without `-j`. With `-j`, CTest still runs the tests that hold `curf_gpu` one at a time,
  but the host tests then compete with them for the CPU.
- Timeouts are set per test, from 30 s to 5400 s (`ship_sea.sea.montecarlo`). A test without one
  gets CTest's default of 1500 s.

### Labels

`-L` takes a regular expression on the label. Anchor it: `-L physics` also matches
`wake_shared_physics`, and `-L wake` also matches `sea_clutter_wake_film`. Like any selection, it
also runs the fixture setup tests that the selected tests require (`physics.pipeline.install` and
the out-of-tree plug-in builds); `-N` lists them too. Add `-FA '.*'` to list the selection alone.

Every test carries three kinds of label, set in `tests/CMakeLists.txt` after all directories
are added:

- **Its component**: the first segment of its name, such as `core`, `wake`, `ship_sea`,
  `physics` or `registry_ownership`. So `wake.seakeeping.*`, which `ship_sea/` registers, carries
  `wake`, and `independent.conformance.*` carries `independent`.
- **`host` or `gpu`**, exactly one of them. `gpu` marks a test that uses CUDA at run time; every
  such test holds the CTest resource lock `curf_gpu`, and the label follows from that lock.
  `host` marks the others, including the fixture setup tests.
- **`slow`** when a typical run takes more than about two minutes: `physics.pipeline.complex_scene`,
  `physics.pipeline.scatterer_table_validation`,
  `ship_sea.sea.montecarlo`, `sea_clutter.mechanism.doppler_centroid_cdop`,
  `sea_clutter.mechanism.doppler_spectrum`, `sea_clutter.wake_film.axis`,
  `wake.kelvin.upstream`, `simulator.wakes.dwells`, and `simulator.wakes.variants`.

```bash
ctest --test-dir <build-dir> -L '^host$' --output-on-failure                # every host test
ctest --test-dir <build-dir> -L '^gpu$' -LE '^slow$' --output-on-failure    # GPU tests, not slow
ctest --test-dir <build-dir> -N -L '^gpu$' -FA '.*'                         # count the GPU tests
```

Several directories add labels of their own:

| Label | Tests |
|---|---|
| `physics` | 84: every `physics.*` test, and the pytest pipeline groups of `ship_sea.*`, `wake.one_sea.*` and `wake.kelvin_consumers.*` |
| `cpi` | 25: `cpi_blocks.*`, `cpi_windows.*` except `records`, `session_rearm.*`, `timeline_ids.*`, `physics.pipeline.cpi_end_to_end` |
| `receiver_hw` | `receiver_hw.*` and `physics.pipeline.receiver_hw` |
| `complex_scene_sea_face`, `sea_clutter_wake_film`, `sea_clutter_ambient_slope`, `sea_clutter_clean_sea_x`, `wake_kelvin`, `wake_kelvin_extended`, `wake_shared_physics`, `wake_calibration`, `wake_ambient_slope` | Subgroups of the group named first |
| `report` | `sea_clutter.sigma0_reference.khcc_published_report`, `.calibration_report`, `.calibration_fallback_report`, `sea_clutter.clean_sea_x.dark_wake_report`, `sea_clutter.wake_film.published_contrasts`: checks that print validation tables and assert nothing. The full CI tier leaves them out (`-LE '^report$'`). |
| `cuda`, `schema` | `sdk.plugin_build_load_cuda`; `schema_bounds.simulation` |
| `session`, `timeline` | `session.*` and `session_rearm.*`; `timeline_ids.*` |

The five `wake.kelvin.convergence_extended.*` tests carry `wake_kelvin_extended` in place of
`wake_kelvin`. They are slower than the rest of the Kelvin group; exclude them with
`-LE wake_kelvin_extended`.

### Running a pytest file directly

The pipeline tests are ordinary pytest files. Run one by hand to see what it prints or to select
one function:

```bash
CURF_SDK=<install-prefix> python -m pytest -s -p no:cacheprovider \
  tests/physics_pipeline/test_pd.py -k test_raw_echo_matches_radar_equation
```

Run it from the repository root. Outside CTest the variables of
[Environment variables](#environment-variables) are not set for you, and a missing one skips
tests instead of failing them.

## A quick set

This selection runs the tests of the runtime, the command-line runner, land clutter, receiver
hardware and scatterer tables, by component label: 194 tests (114 of them on the GPU), plus the install step and the
build of the `custom-cfar` example plug-in that some of them require. It takes about a minute and
a half. The `session` label brings in `session_rearm.*`, and `receiver_hw` brings in
`physics.pipeline.receiver_hw`.

```bash
ctest --test-dir <build-dir> --output-on-failure \
  -L '^(core|sdk|rng|config|registry_ownership|executor|session|composer|scenario|schema_bounds|timeline_ids|kinematics|point_legs|cfar|map_axes|detection_cluster|absent_outputs|curf_run|source_rules|oracle_harness|land_clutter|receiver_hw|scatterer_table)$'
```

It does not run a physics pipeline. For one pipeline file of each radar mode add
`physics.pipeline.pd`, `physics.pipeline.fmcw` and `physics.pipeline.sar` (about a minute more).
`-L '^host$'` is not a quick set: it takes about eleven minutes, most of it in the FP64 references of
`sea_clutter.sigma0_reference.*`.

CI runs this set and the three pipelines on every change. Every test runs only in the full tier:
nightly on `main` and on every tag. A test outside the quick set can fail on `main` until the next
full run, so run the tests a change touches before review.

## GPU use and locking

Two tests must not use one GPU at the same time: several checks measure device memory or compare
timing-sensitive outputs, and large cases can exhaust device memory. Tests that use the
GPU carry `RESOURCE_LOCK curf_gpu`, so `ctest` runs them one at a time, also with `-j`.

To choose the GPU, set `CUDA_DEVICE_ORDER=PCI_BUS_ID` and `CUDA_VISIBLE_DEVICES=<index>` in the
environment of `ctest`, so that CUDA exposes only that device to the tests.

## Environment variables

CTest sets the variables marked "set by CTest" on the tests that read them. Set them yourself only
when you run a pytest file or a test executable by hand.

| Variable | Read by | Effect, and what happens when it is unset |
|---|---|---|
| `CURF_SDK` (set by CTest to `CMAKE_INSTALL_PREFIX`) | Every pytest pipeline test | Install prefix of the SDK under test: `bin/curf-run` and every plug-in in `lib/curf/plugins`. Unset: the tests **skip** ("set CURF_SDK to the installed SDK"), unless `CURF_RUN` is set. |
| `CURF_RUN`, `CURF_PLUGINS` | `physics_pipeline/conftest.py` | Alternative to `CURF_SDK`: the path of `curf-run` and a `:`-separated list of plug-in files. Used only when `CURF_SDK` is unset. |
| `CURF_EXAMPLE_PLUGINS` (set by CTest) | `physics_pipeline/conftest.py` | Directory of the built `libradar_effects_plugin.so` (the `radar-effects` example). Unset: the tests that load it **skip**. |
| `CURF_SEA_CLUTTER_TEST_PLUGINS` (set by CTest) | `physics_pipeline/test_diagonal_carriers.py`, used by `test_scatter_mechanisms.py` | Directory of the test plug-in `libcurf_sea_clutter_test_carriers.so`. Unset: the tests that load it **skip**. |
| `CURF_TEST_SURFACE_PLUGINS` (set by CTest) | `ship_sea/test_surfaces.py`, used by `test_terrain.py` | Directory of the test surface plug-in built by `ship_sea.surfaces.surface_plugin`. Unset: the tests that load it **skip**. |
| `CURF_KEEP_RUNS` | `tests/conftest.py` | Any value keeps the pipeline run directories after a passing pytest session. Unset: they are removed when every test of the session passed and kept after a failure. |
| `CURF_KELVIN_BUDGET_S`, `CURF_CALIBRATION_BUDGET_S`, `CURF_AMBIENT_SLOPE_BUDGET_S`, `CURF_SHARED_PHYSICS_BUDGET_S` (set by CTest per test) | The `wake.kelvin.*`, `wake.calibration.*`, `wake.ambient_slope.*`, `sea_clutter.ambient_slope.*` and `sea_clutter.wake_film.*` executables | An expected run time in seconds. The test prints its wall time beside it. Nothing is asserted: exceeding the budget does not fail the test, and an unset variable prints `?` or `unset`. The CTest `TIMEOUT` is the only enforced limit. |
| `CUDA_VISIBLE_DEVICES`, `CUDA_DEVICE_ORDER` | CUDA; `physics_pipeline/complex_scene/test_mesh_scale.py` | Select the GPU. `test_mesh_scale.py` also uses them to sample that GPU's memory with `nvidia-smi`: it needs a UUID entry, or a numeric entry with `CUDA_DEVICE_ORDER=PCI_BUS_ID`. Otherwise the peak device memory it prints with each run is `None`; no test asserts on it. |

`CURF_OPTIX_INCLUDE_DIR` is a CMake cache variable, not an environment variable of the tests
([build reference](../docs/reference/build-options.md#optional-components)).

## Skipped tests

A skip is not a pass. A CTest entry never reports `Passed` for a case it did not run: an entry
whose cases can all be skipped exits 77, is registered with `SKIP_RETURN_CODE 77`, and CTest
reports it as `Skipped` (not counted as failed).

**pytest entries.** `physics_pipeline/conftest.py`, which `ship_sea/conftest.py` reuses, makes
pytest exit 77 instead of 0 when it collected tests and none of them ran (every one skipped).
No `physics.pipeline.*` entry needs an input the repository does not hold: the mesh cases of
`physics.pipeline.complex_scene` read the tug
(`examples/simulation/assets/boat/boat.obj`) and assert that the file is there.

**Mesh coverage.** In an OptiX-enabled build, the repository supplies these checks:

| Path | Geometry and checks |
|---|---|
| OBJ loading and materials | `complex_scene.mesh.*`: procedural box/plate/corner/sphere geometry, OBJ round trips and malformed-input/material checks. |
| OptiX tracing | `complex_scene.trace.*`: analytic first hits, including boxes, occlusion, poses and stream handling. |
| PO and SBR solvers | `complex_scene.po.*`, `complex_scene.sbr.*`, `complex_scene.sbr_discovery.*`: closed-form plate/corner returns, host-reference comparisons, material response and tessellation invariance. |
| Installed simulation and SAR pipeline | `physics.pipeline.complex_scene`: procedural plates/spheres/corners and generated OBJ fixtures; signal/image amplitudes, phase, motion, FD/TD agreement, diffuse scattering and shadowing. |
| Generated OBJ example | The diffuse-yard example contains generated container boxes and a ground mesh with material assignments; its installed SBR pipeline is exercised by `test_diffuse_example_runs_and_matches_the_concrete_model`. |
| Ship mesh | `complex_scene/test_mesh_scale.py` on the tug (16,000 triangles, 71,760 tiles): work chunking and block size change no written carrier, a device budget below the declared allocations is refused at planning, and a mesh that straddles the TOA support is refused. `test_composite_scene.py` images the tug with three point reflectors. |

No test runs a mesh of more than 16,000 triangles, and none reads the material map of a ship
asset: the tug has one material and is a perfect conductor. `physics.pipeline.*` therefore
does not cover block-by-block runs of a 100,000-triangle mesh inside declared budgets, the
comparison of measured peak device memory with the memory plan, or a ship's material map
through the installed pipeline (its materials against a perfect conductor, and a map without
one of the OBJ's labels refused).

Some skips cannot occur under CTest:

- `CURF_SDK` unset (and no `CURF_RUN`), `CURF_EXAMPLE_PLUGINS`,
  `CURF_SEA_CLUTTER_TEST_PLUGINS` or `CURF_TEST_SURFACE_PLUGINS` unset. CTest sets each of
  them on the tests that read it, so these skips occur only when you run pytest by hand.
- `test_steering_at_target_maximizes_beam_with_coherent_gain` in `test_fmcw.py` skips when it is
  selected without the tests that produce its inputs. Under CTest the whole file runs; when one of
  those tests fails, the entry fails.

**C++ entries.** No C++ test skips for a missing mesh. The `wake.kelvin.*` and
`wake.calibration.*` checks that read a hull mesh (`wake.kelvin.real_hulls`,
`wake.kelvin.convergence.tug_6`, `wake.kelvin.convergence_extended.tug_4` and
`wake.calibration.real_hulls`) load the tug from `examples/simulation/assets/boat`
of the checkout; they are not registered with `SKIP_RETURN_CODE` and fail when the file does
not load. `simulator.wakes.example` runs the wake-sar example's pipeline of case
`fdr7-u7-xvv30` that the fixture `scenario.wake_example_cases` writes with the example's own
`w5.py`, and `simulator.seakeeping.example` the ship-sea SAR run `c-ss3-30-up-rest` that the
fixture `scenario.ship_sea_cases` writes with the example's own `ss5.py` (which also writes the
pose runs of `simulator.seakeeping.pose` and `pose_full`). Both read the container feeder
(`examples/simulation/assets/feeder`) in place. The
`simulator.*` entries registered with `SKIP_RETURN_CODE 77` exit 77 only in a build without
OptiX ([optional components](#optional-components)).

## Optional components

A build without an optional component registers none of the tests that need it, and the
configure prints a `-- Tests: ...` status line naming what is missing and which tests are left out:

| Component | Missing when | Tests not registered |
|---|---|---|
| The complex scene's tracer and solvers (`cuRF::complex_scene_core`) | The OptiX 9.0 headers were not found at configure time ([build reference](../docs/reference/build-options.md#optional-components)) | All 101 `complex_scene.*` tests; every `simulator.meshes.*` test but `simulator.meshes.refusals` (which then checks the `not_supported` refusals) `simulator.meshes.tables`, `simulator.meshes.table_routes` and `simulator.meshes.table_coverage` (scatterer tables run without OptiX), and `simulator.mapping.mesh_trees`; every `simulator.wakes.*` test but `simulator.wakes.none` and `simulator.wakes.refusals` (`simulator.seakeeping.meshes` and `simulator.seakeeping.example` stay registered and exit 77) |
| The `receiver_hw` plug-in | `-DCURF_BUILD_RECEIVER_HW=OFF` | All `receiver_hw.*` tests; `physics.pipeline.receiver_hw` |

Without the OptiX headers the `complex_scene` plug-in is still built, for scatterer tables, and
`curf_run.meshes_without_solvers` checks that it refuses an SBR mesh. The tests of other
directories that run its solvers from the installed SDK (for example
`physics.pipeline.complex_scene` and the `ship_sea.scene_sbr.*` groups) are still registered; they
need an OptiX build. A build without the headers runs the
`scatterer_table.*`, `simulator.meshes.refusals`, `simulator.meshes.tables`,
`simulator.meshes.table_routes`, `simulator.meshes.table_coverage`,
`curf_run.meshes_without_solvers` and `physics.pipeline.scatterer_table` tests.

## How the tests are written

The tests use no test framework. There is no GoogleTest or Catch2.

**C++ tests.** Each area has a few executables with a `main`. Most take the name of a check as the
first argument, look it up in a table of functions and return that function's exit code; an unknown
name prints a usage line and exits nonzero. `CMakeLists.txt` registers one CTest test per check
(list shortened here):

```cmake
foreach(check IN ITEMS far_targets_clear coincident_rejected)
  add_test(NAME point_legs.${check} COMMAND curf_point_legs_test ${check})
  set_tests_properties(point_legs.${check} PROPERTIES TIMEOUT 60 LABELS point_legs)
endforeach()
```

So `ctest -R '^point_legs\.coincident_rejected$' -V` runs one check, and so does the executable
with that argument. The small tests of the core and runtime (`core`, `rng`, `executor`,
`session`, ...) are one executable per test with no argument.

**Shared helpers.** There is no single support header; each area has its own.

- `CheckLog` collects the results of one check. Every comparison (`near_abs`, `near_rel`,
  `at_most`, `at_least`, `equal`, `is_true`, `status_ok`, ...) prints one line with the measured
  value, the expected value, the error and the tolerance, ending in `ok` or `FAIL`. `finish()`
  prints `passed` or `FAILED` and returns the exit code. The class is defined per area:
  `terrain/check_log.hpp`, `sea_clutter/test_support.hpp`, `ocean_surface/test_support.hpp`,
  `complex_scene/test_support.hpp` and `land_clutter/reference.hpp`. The wake tests reuse the
  ocean-surface one.
- `core/test_support.hpp` has `test::require`, `test::ok` and `test::cuda_ok` for the small tests that
  throw on failure.
- `<area>/*_support.hpp` files hold the fixtures of one area: loading a built plug-in, creating a
  model through its registered factory, device queries, test seas.
- `wake/fakes.hpp` holds test models.

**Check labels.** Many messages start with a short label such as `E1`, `K3` or `G12`. It names the
check in the area's list, which is in the comments of the area's `CMakeLists.txt`, `.cmake`
fragments and test sources. Search the test source for the label to find the assertion. The
“Validated range and results” sections of the [simulation physics guides](../docs/explanation/index.md#physics) describe those checks by test name.

**References.** An expected value never comes from the code under test. It comes from one of:

- A closed form written in the test.
- An independent FP64 host implementation in the test sources: `*_reference.hpp` and
  `reference/*_host_reference.cpp` for C++ (`land_clutter/reference.hpp`,
  `sea_clutter/sigma0_reference.hpp`, `terrain/sigma0_reference.hpp`, `wake/kelvin_reference.hpp`,
  ...), `*_reference.py` for Python (`ship_sea/sea_reference.py`, ...), SciPy or NumPy. The
  references are tested themselves, by the host-only groups whose names contain `reference`
  (`sea_clutter.sigma0_reference.*`, `terrain.physics_reference.*`, `wake.kelvin.reference`, ...).
- Stored data: see [Reference data](#reference-data).

**Python tests.** A pipeline test is a pytest file that CTest runs through the interpreter
(simplified from `physics_pipeline/CMakeLists.txt`):

```cmake
add_test(NAME physics.pipeline.pd
  COMMAND ${Python3_EXECUTABLE} -m pytest -q -p no:cacheprovider
    ${CMAKE_CURRENT_SOURCE_DIR}/test_pd.py)
set_tests_properties(physics.pipeline.pd PROPERTIES
  ENVIRONMENT "CURF_SDK=${CMAKE_INSTALL_PREFIX}"
  FIXTURES_REQUIRED physics_sdk RESOURCE_LOCK curf_gpu TIMEOUT 1200 LABELS physics)
```

`physics_pipeline/conftest.py` provides the fixtures `run_pipeline` and `rejected_pipeline`. They
copy an example config into a new directory under the example's `data/output/`, apply
`--set` overrides, run `curf-run` through
`examples/common/pipeline/curf_pipeline.py`, and return the written tensors as NumPy arrays. The test
then compares them with closed-form radar physics (`physics_pipeline/radar_physics.py`).
`ship_sea/conftest.py` reuses the same fixtures. In `physics_pipeline` one CTest test is one file,
except the `complex_scene/` directory, which is one test (`physics.pipeline.complex_scene`).
In `ship_sea` one file is split into several CTest tests by `pytest -k test_<check>_`, so the
function names carry the check name as a prefix.

The other Python tests (`cpi_blocks/check_cpi.py`, `cpi_windows/check_windows.py`,
`session_rearm/check_rearm.py`, `curf_run/*.py`, `custom_cfar/run_example.py`,
`absent_outputs/check_run.py`) are plain scripts with a mode argument. Several tests are CMake
scripts run with `cmake -P` (`curf_run/check.cmake`, `scenario/compose.cmake`, ...).

**Plug-ins under test.** Unit tests load a plug-in from the build tree and create models through
its registered factory. Tests that need the sealed loader (`curf-run`, a Session) use the
installed SDK, because the loader requires the absolute `RUNPATH` of an installed plug-in. Test
tools that must run beside the installed SDK are installed to `lib/curf/test-bin`, test
plug-ins to `lib/curf/test-plugins`.

## Adding a test

To add a check to an existing C++ executable:

1. Write the check as a function that returns the exit code, using the area's `CheckLog` and
   reference. Compute the expected value independently of the code under test.
2. Add it to the table of checks in `main`.
3. Add its name to the `foreach` list in the area's `CMakeLists.txt` (or `.cmake` fragment). The
   name there is the argument and the last part of the CTest name.
4. Keep the properties of the group: `LABELS`, a `TIMEOUT` a few times the expected run time, and
   `RESOURCE_LOCK curf_gpu` if the check uses CUDA in any way; that lock also gives the test
   the label `gpu` ([Labels](#labels)). A check whose typical run exceeds about two minutes goes
   into the `slow` list of `tests/CMakeLists.txt`.
5. Reconfigure, build, and run `ctest --test-dir <build-dir> -R '^<name>$' -V`.

To add a new executable or a new area, copy the pattern of a small directory such as
`point_legs/` (host and device checks) or `kinematics/` (host only), and add the directory to
the list in `tests/CMakeLists.txt`. Guard tests only on a component that a build can leave out
([Optional components](#optional-components)): then register nothing and print a
`message(STATUS "Tests: ...")` that names what is missing and which tests are left out.

To add a pipeline test:

1. Add a `test_*` function to the pytest file of the pipeline, or a new file beside it. Use
   `run_pipeline` and place targets with `--set` overrides so that the expected value is a closed
   form.
2. A new function in a file of `physics_pipeline/` needs no CMake change. In `ship_sea/`, name it
   `test_<check>_...`; a new `<check>` must also be added to the `foreach` list, and a `-k`
   selection that matches no function makes pytest exit nonzero.
3. A new file needs an `add_test` like the one above, with `CURF_SDK` in `ENVIRONMENT`,
   `FIXTURES_REQUIRED physics_sdk`, `RESOURCE_LOCK curf_gpu`, a `TIMEOUT` and `LABELS physics`.
4. A case that needs an input the repository does not hold gets a pytest marker and runs in its
   own CTest entry (`pytest -m <marker>`) with `SKIP_RETURN_CODE 77`, so that a missing input
   shows as `Skipped` and never as `Passed` ([Skipped tests](#skipped-tests)).

Add the new check to the table of its subsystem in [validation](../docs/validation/simulation.md).

## Reference data

Stored reference data lives beside the tests that read it. Each file records where its numbers
come from.

| Location | Contents | Provenance |
|---|---|---|
| `complex_scene/reference/*_host_reference.*`, `diffuse_reference.*` | Independent FP64 host implementations | Comments in the sources |
| `terrain/references/` | Frozen inputs of the terrain sigma0 reference (CSV and JSON) | The comment header of each CSV file; the `_header` object of each JSON file |
| `sea_clutter/published_references.hpp` | Published model coefficients and values read from figures | Comments beside each table: paper, table or figure, validity range, reading error |
| `wake/kelvin_data/kelvin_cuts.csv` | Kelvin wave cuts | `kelvin_cuts.provenance.json` beside it; written by `wake/make_kelvin_reference.py` |
| `terrain/elevation_reference.hpp`, `wake/film_support.hpp` and other `*_reference.hpp` | Stored FP64 values of a study | Comments in the header |

The scripts that write reference files (`make_*_reference.py`) are not run by CTest and need
packages and inputs beyond those listed under [Prerequisites](#prerequisites). Change a stored
reference only together with the record of where the new numbers come from.

## Files that CTest does not run

- `terrain_clutter_bench`: a benchmark built in `terrain/`. Only its smoke case is a test
  (`terrain.bench.smoke`).

The only outside projects that a test builds against the installed SDK are the six projects
named under [Prerequisites](#prerequisites). What no test covers is listed in
[validation](../docs/validation/simulation.md#not-covered-by-any-test).

For the embedded Simulation, tree configuration, and collection re-arm cases, see
the [Simulator guide](../docs/how-to/simulation/embed-the-simulator.md).
Use `ctest --test-dir <build> --output-on-failure -R '^simulator\.'` for
embedded cases or select a single case by name. Run GPU cases on the documented
Simulation build profile.

For one test, use `ctest --test-dir <build> -R '^<name>$' --output-on-failure`.
Skip the `physics_sdk` setup with `-FS physics_sdk` when the install is already current.
