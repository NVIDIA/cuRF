# Examples

This page lists every shipped example that runs through the C++ SDK, what it
shows, its files, and the exact commands to validate and run it. An example
counts when its configs carry the `curf:` key, when it calls `curf-run`, or when it
is a program built against the installed SDK.

The run times on this page are quick references from local runs on one NVIDIA H100, not
benchmarks. Expect them to vary with the GPU, the CPU and other load on the machine.

| Example | Shows | Approximate time of one run | Assets outside the repo |
|---|---|---|---|
| [fmcw-radar/plugin-point-target](#fmcw-radarplugin-point-target) | FMCW point targets: raw dechirped IQ and the full range-Doppler chain | under 1 s | none |
| [fmcw-radar/ground-clutter](#fmcw-radarground-clutter) | Land clutter and four targets for a 77 GHz FMCW radar | under 1 s | none |
| [fmcw-radar/tdm-mimo](#fmcw-radartdm-mimo) | TDM-MIMO FMCW: two transmit antennas taking turns ramp by ramp, four receive elements | under 1 s | none |
| [pulse-doppler-radar/simulate-data](#pulse-doppler-radarsimulate-data) | PD, array PD, polarized, PD and FMCW on one scene | under 1 s | none |
| [pulse-doppler-radar/receiver-hardware](#pulse-doppler-radarreceiver-hardware) | STC, filter and ADC effects | under 1 s | none |
| [pulse-doppler-radar/bistatic](#pulse-doppler-radarbistatic) | Bistatic PD, moving receiver, direct path, forward scatter | under 1 s | none |
| [pulse-doppler-radar/ground-clutter](#pulse-doppler-radarground-clutter) | Land clutter under surveillance and airborne PD radars | under 1 s | none |
| [pulse-doppler-radar/dwell-timing](#pulse-doppler-radardwell-timing) | How much PD simulation fits in one second | 2 s per probe point | none |
| [embedded-simulator](#embedded-simulator) | C++ programs around `curf::Simulator`: a closed loop (moving targets and platform, code, beam and PRF changes) and one program per kind of scenario (SAR, FMCW TDM-MIMO, bistatic, land clutter, motion models, terrain, sea, meshes, a wake, ship motion), each checking its raw IQ | build once; run 0.4 s to about 30 s per program | none (meshes and the wake need an SDK built with OptiX) |
| [synthetic-aperture-radar/image_formation](#synthetic-aperture-radarimage_formation) | CPHD to curved-grid image, slant-plane SICD, or midpoint autofocus | see the example guide | CPHD collection |
| [synthetic-aperture-radar/spotlight-sar](#synthetic-aperture-radarspotlight-sar) | FD and TD spotlight SAR of a point target | under 1 s | none |
| [synthetic-aperture-radar/complex-scene-cpp](#synthetic-aperture-radarcomplex-scene-cpp) | Mesh scattering: PO, SBR, diffuse | 0.5 s to 8 s | none |
| [synthetic-aperture-radar/rural-scene-sar](#synthetic-aperture-radarrural-scene-sar) | Procedural terrain, canopy, trunks and shadows in SAR | about 3 s for the smoke case | none |
| [maritime/ocean-surface-cpp](#maritimeocean-surface-cpp) | The ocean surface: stills, animations, statistics | about 2.4 s for a small raster | none; uses a tool of the build tree |
| [maritime/sea-clutter-sar](#maritimesea-clutter-sar) | Sea clutter in SAR, calibrated sigma0 | 10 s per case | none |
| [maritime/ship-sea-sar](#maritimeship-sea-sar) | Ships on a moving sea in SAR | about 2 s for a calibration run | none |
| [maritime/wake-sar](#maritimewake-sar) | Ship wakes in SAR | varies | none |
| [examples/plugins/custom-cfar](#examplespluginscustom-cfar) | An out-of-tree stage replacing the shipped CFAR | build once; each run under 1 s | none |
| [examples/plugins/radar-effects](#examplespluginsradar-effects) | An out-of-tree plug-in with eight models | build once; run under 1 s | none |

Times are approximate: the wall time of the `curf-run` process (or the
script) on one data-center GPU. They
exclude the build of out-of-tree plug-ins. A Python driver's time includes its
analysis.

## synthetic-aperture-radar/image_formation

The [CPHD image formation guide](../examples/synthetic-aperture-radar/image_formation/README.md)
covers both executables, building from the installed SDK, and obtaining a public collection.
Standalone formation defaults to curved WGS84 NPY. When the SDK includes SICD, it also offers
slant-plane backprojection and NITF output.

## Common setup

Run everything from `<repo>`. These names are used in the commands:

```bash
SDK=<install-prefix>                                    # the installed SDK
RUN=$SDK/bin/curf-run
ALL=$(for p in $SDK/lib/curf/plugins/*.so; do printf -- '--plugin %s ' "$p"; done)
```

- **Plug-ins.** `$ALL` loads every installed plug-in, which is always valid.
  Each example below also names the smallest set that validates.
- **Run context.** `curf-run` builds it from the config (see
  [run context](cli-reference.md#run-context)); no example needs a context
  file.
- **Output directories.** Every example writes under its own
  `data/output/<run-name>/`; the writers create missing parent directories.
  A scenario's `output.dir` may be relative: it is resolved against the
  working directory at expansion, so the shipped scenarios run as written from
  `<repo>`, and `--set output.dir=...` picks another directory. A pipeline
  config's writers need an absolute path: the shipped pipeline configs hold a
  placeholder (`/REPLACE_WITH_FRESH_OUTPUT_PATH`), so each needs `--set
  stages.<writer>.params.output_dir=...` to run (see
  [output directories](cli-reference.md#output-directories)). `--validate`
  needs neither.
- **One run per GPU.** Two runs must not share a GPU at once.
- **Validate every config of an example.** `--validate` runs no simulation:

  ```bash
  $RUN examples/pulse-doppler-radar/simulate-data/config/pd.yaml --validate $ALL
  ```

  prints `{"valid":true}` and exits 0. Every `curf-run` config listed below
  validates this way with the plug-in set its section names (the custom-CFAR
  configs with the example plug-in loaded). `--validate` creates the models,
  so a mesh model reads its mesh file: the configs with a mesh validate only
  from `<repo>`, where their relative mesh paths resolve.

Config file names are shown relative to the example directory.

## What a clean checkout needs

Run from `<repo>`: relative paths in the configs (the diffuse-yard
mesh, the wake hull list) resolve against the working directory.

| What | Affects | What to change |
|---|---|---|
| Placeholder writer paths `/REPLACE_WITH_FRESH_OUTPUT_PATH/...` in the pipeline configs (`/REPLACE_WITH_FRESH_PD_OUTPUT_PATH/...` in `pd.yaml`, `pd-array.yaml` and the custom-CFAR configs) | every pipeline config | `--set stages.<writer>.params.output_dir=<absolute path>` for each writer |
| `data/output/` is not in the repository; the writers create it, but `--expand OUT` does not (`$: cannot write <OUT>`, exit 2) | `--expand` into an example's `data/output/` | `mkdir -p` the directory that will hold `OUT` |
| The ship meshes are in the repository; the configs name them by repository-relative paths: the tug `examples/maritime/assets/boat/boat.obj` and the container feeder `examples/maritime/assets/feeder/feeder.obj` | the complex-scene boat configs (the tug); the sea-clutter ship case, every ship-sea run, every wake case (the feeder) | run from the repository root, or point a config at the file, for example `--set models.complex_mesh.params.mesh.obj=<path>` for a boat config; when the file is not found `--validate` fails with `$.models.complex_mesh: complex scene mesh obj file cannot be read` (exit 1) |
| The review scripts require `CURF_SDK`; some Python drivers and `OCEAN_DUMP` still default to a local build directory under `build/` | `run_review.sh` scripts, the Python drivers | set `CURF_SDK` (or `--sdk`) and `OCEAN_DUMP` explicitly |
| `ocean_dump` is a build-tree program and is not installed | ocean-surface-cpp | use `<build-tree>/tools/ocean_surface/ocean_dump` from the SDK's build tree (always built, never installed) |
| Out-of-tree plug-ins and programs must be built against the installed SDK | custom-cfar, radar-effects, dwell-timing, embedded-simulator | build them as shown in their sections |

## fmcw-radar/plugin-point-target

FMCW uses the same scene and point pipeline as PD and SAR; only the timeline
(`dechirped` domain) and the waveform (`curf.simulation.waveform.fmcw`) differ.
Five Swerling targets and an eight-element receive array.

| File | Content |
|---|---|
| `pipeline-physical.yaml` | Received dechirped IQ of the array, written as `[element, chirp, ADC]` complex64. Plug-ins: `simulation`, `signal_io`. |
| `pipeline-rdm.yaml` | The same scene with receiver effects and noise, range FFT, one beam, Doppler FFT, CFAR and detections. Plug-ins: `simulation`, `signal_io`, `dsp_fmcw_fft`, `dsp_beamforming`, `dsp_cfar`. |
| `fmcw-scenario.yaml` | The `pipeline-rdm.yaml` collection as a scenario; expands to the same pipeline. Same plug-ins. |

```bash
E=examples/fmcw-radar/plugin-point-target
OUT=<repo>/$E/data/output/run-1
$RUN $E/fmcw-scenario.yaml $ALL \
  --set output.dir=$OUT/scenario
$RUN $E/pipeline-rdm.yaml $ALL \
  --set stages.raw.params.output_dir=$OUT/rdm/raw \
  --set stages.detections.params.output_dir=$OUT/rdm/detections \
  --set stages.incident.params.output_dir=$OUT/rdm/incident
$RUN $E/pipeline-physical.yaml $ALL \
  --set stages.raw.params.output_dir=$OUT/physical/raw
```

Expected (each exits 0 in about 0.5 s):

- `fmcw-scenario.yaml` and `pipeline-rdm.yaml` print two lines:
  `{"run_id":101,"block_index":0,"output":"range.array","contract":[9,1,0],"view_bytes":256}`
  and the same for `beam.array_out`. They write `raw/`, `detections/` and
  `incident/` (12 files, a `manifest.json` in each).
- `pipeline-physical.yaml` prints one line for `synthesize.signal` (contract
  `[3,1,0]`) and writes `raw/` (3 files: `block-0.c64`, `frames.jsonl` and
  `manifest.json`).

Each command writes under its own directory and the next run needs a new `OUT`: a
writer refuses an existing directory. Physics:
[signal synthesis](physics/signal-synthesis.md),
[waveforms and processing](physics/waveforms-and-processing.md). Plug-ins:
[simulation](plugins/simulation.md), [dsp_fmcw_fft](plugins/dsp_fmcw_fft.md),
[dsp_beamforming](plugins/dsp_beamforming.md), [dsp_cfar](plugins/dsp_cfar.md),
[signal_io](plugins/signal_io.md).

## fmcw-radar/ground-clutter

One scenario, `fmcw-ground-clutter.yaml`: a 77 GHz FMCW radar 0.5 m above a road
with log-normal land clutter (`curf.land_clutter.clutter`) and four point targets,
processed by range FFT, Doppler FFT and CFAR. Plug-ins: `simulation`,
`land_clutter`, `dsp_fmcw_fft`, `dsp_cfar`, `signal_io`. The Python driver
`fmcw_ground_clutter.py` runs the scenario and writes metrics and SVG figures.

```bash
$RUN examples/fmcw-radar/ground-clutter/fmcw-ground-clutter.yaml $ALL \
  --set output.dir=<repo>/examples/fmcw-radar/ground-clutter/data/output/run-1
python examples/fmcw-radar/ground-clutter/fmcw_ground_clutter.py --sdk $SDK --run run-2
```

The first command exits 0 in about 0.5 s and prints one line, `range.array`. The driver
writes `data/output/<run>/` with `raw/`,
`detections/`, `metrics.json` and SVG figures, and prints the metrics as JSON
(64 lines, per-target detection flags and clutter statistics); the whole script
takes about 1 s. Each driver creates `data/output/<run>/` itself and fails if it
exists, so give it a run name the `curf-run` command did not use.
`--analyze-only` analyzes an existing run again. See
[land clutter](physics/land-clutter.md) and [land_clutter](plugins/land_clutter.md).

## fmcw-radar/tdm-mimo

One scenario, `tdm-mimo-scenario.yaml`: an FMCW radar with two transmit antennas
that take turns ramp by ramp (`radar.ramp.tx_sequence: [0, 1]`), four receive
elements and three point targets. Plug-ins: `simulation`, `dsp_fmcw_fft`,
`signal_io`.

```bash
$RUN examples/fmcw-radar/tdm-mimo/tdm-mimo-scenario.yaml $ALL \
  --set output.dir=<repo>/examples/fmcw-radar/tdm-mimo/data/output/run-1
```

It exits 0, logs `array: 4 receive elements, 2 transmit antennas, order 0,1` and
prints one line, `range.array`. `raw/block-0.c64` is the dechirped signal as c64
`[element, chirp, ADC]` = `[4, 16, 64]`; chirp `k` was transmitted by antenna
`tx_sequence[k mod 2]`. With several transmit antennas a scenario has no
beamformer, Doppler FFT or CFAR; the example's README shows how to regroup the
chirps into the eight-element virtual array. See
[scenario reference](scenario-reference.md#processing) and
[simulation](plugins/simulation.md#curfsimulationstageschedule).

## pulse-doppler-radar/simulate-data

The configs are in `config/`.

| File | Content | Plug-ins besides `simulation`, `signal_io` |
|---|---|---|
| `pd.yaml` | Barker-13 PD on five Swerling targets: compression, range-Doppler, CFAR, detections | `dsp_pc_rd`, `dsp_cfar` |
| `pd-scenario.yaml` | The same collection as a scenario | same |
| `pd-array.yaml` | Eight-element receive array and one steered beam | plus `dsp_beamforming` |
| `pd-array-scenario.yaml` | The array case as a scenario | same |
| `pd-polarized.yaml` | Circularly polarized (`RHC` and `LHC`) TX and RX antennas on a sampled platform; writes the raw block record only | `simulation` only |
| `pd-fmcw-shared-scene.yaml` | A PD array chain and an FMCW chain on one scene | `dsp_pc_rd`, `dsp_cfar`, `dsp_beamforming`, `dsp_fmcw_fft` |
| `pd-fmcw-shared-scene-receiver.yaml` | The same with a receiver-effect chain | same |

`pd.yaml`'s writers are `pd_output` and
`detections`; `pd-polarized.yaml`'s is `write`; `pd-fmcw-shared-scene*.yaml`'s
are `pd_output`, `pd_detections`, `pd_incident`, `fm_raw`, `fm_detections`,
`fm_incident`.

```bash
E=examples/pulse-doppler-radar/simulate-data
OUT=<repo>/$E/data/output/run-1
$RUN $E/config/pd-scenario.yaml $ALL --set output.dir=$OUT/scenario
$RUN $E/config/pd.yaml $ALL \
  --set stages.pd_output.params.output_dir=$OUT/pd/raw \
  --set stages.detections.params.output_dir=$OUT/pd/detections
$RUN $E/config/pd-polarized.yaml $ALL \
  --set stages.write.params.output_dir=$OUT/polarized/raw
```

Expected (each exits 0 in about 0.5 s):

- `pd.yaml`, `pd-array.yaml` and the two PD scenarios print nothing: they have
  no `execution.outputs`. They write `raw/` (`block-0.c64`, `frames.jsonl`,
  `manifest.json`) and `detections/` (`block-0-rdmap.c64`, `block-0-power.f32`,
  `block-0-noise_estimate.f32`, `block-0-rdmap_detects.f32`, `frames.jsonl`,
  `manifest.json`).
- `pd-polarized.yaml` prints 8 lines (`schedule.pulse` and `receive.signal` for
  4 blocks) and writes `raw/` (220 files).
- `pd-fmcw-shared-scene.yaml` and the `-receiver` variant print 4 lines:
  `pd_compress.array_out`, `pd_beamform.array_out`, `fm_range.array` and
  `fm_beam.array_out`, and write 24 files under `pd/` and `fmcw/` (six writer
  directories, each with its `manifest.json`).

A `frames.jsonl` row for `detections/` carries `shape`, the axes
(`range_m`, `doppler_hz`, `velocity_mps`), the block header and the file names.
`manifest.json` (`{"format_version":1,"complete":true}`) marks a directory
whose run closed cleanly; a run that faulted or was stopped leaves
`manifest.partial` with `"complete":false` instead
([signal_io](plugins/signal_io.md)). See [dsp_pc_rd](plugins/dsp_pc_rd.md) and
[waveforms and processing](physics/waveforms-and-processing.md).

## pulse-doppler-radar/receiver-hardware

Three scenarios with one near and one far target, differing only in the receiver
chain: `ideal.yaml` (thermal noise only), `adc.yaml` (`adc: {}`, which clips the
near target and spreads its power into Doppler lines) and `hardware.yaml`
(`stc: {range_m: 1500}`, `filter: {}`, `adc: {}`). `adc.yaml` and `hardware.yaml`
need the `receiver_hw` plug-in; all three need `simulation`, `dsp_pc_rd`,
`dsp_cfar`, `signal_io`. `receiver_hardware.py` runs the three and prints a
metrics table.

```bash
E=examples/pulse-doppler-radar/receiver-hardware
$RUN $E/adc.yaml $ALL --set output.dir=<repo>/$E/data/output/adc-1
python $E/receiver_hardware.py --sdk $SDK --run run-1
```

`curf-run` prints nothing and writes `raw/` and `detections/` (about 0.5 s).
The script takes about 2 s, writes `data/output/<run>/<variant>/`, `metrics.json`
and one range-Doppler SVG per variant, and prints a table of four lines: a
header and `ideal`, `adc`, `hardware` with the near-target level over noise, the
worst Doppler spur, the far-target level and the clipped I/Q sample counts.
See [receiver hardware](physics/receiver-hardware.md) and
[receiver_hw](plugins/receiver_hw.md).

## pulse-doppler-radar/bistatic

Four PD scenarios with a transmitter and a receiver on separate platforms,
three Swerling-0 targets on the bistatic grid: `static-receiver.yaml`,
`moving-receiver.yaml` (receiver flying at 20 m/s), `moving-direct-path.yaml`
(adds `radar.synthesis: {direct_path: true}`) and `forward-scatter.yaml` (targets
with a forward-scatter lobe). The maps are range sum by range-rate sum.
Plug-ins: `simulation`, `dsp_pc_rd`, `dsp_cfar`, `signal_io`. `bistatic.py` runs
the four plus a `forward-scatter-off` variant it writes itself, and compares each
detection with FP64 truth.

```bash
E=examples/pulse-doppler-radar/bistatic
$RUN $E/moving-receiver.yaml $ALL --set output.dir=<repo>/$E/data/output/mr-1
python $E/bistatic.py --sdk $SDK --run run-1
```

Each `curf-run` exits 0 in about 0.4 s with no stdout and writes `raw/` and
`detections/`. The script takes about 3 s, writes
`data/output/<run>/<variant>/`, `metrics.json` and one range-sum/Doppler SVG per
variant, and prints a table with a row per target (and one for the direct path):
bistatic angle, range sum and range-rate sum as truth and as measured, errors in
bins, relative power and peak over noise. See [bistatic](physics/bistatic.md).

## pulse-doppler-radar/ground-clutter

Two PD scenarios with statistical land clutter (`curf.land_clutter.clutter`):
`surveillance-pd.yaml` (a stationary X-band mast radar, 20 degree sector) and
`airborne-pd.yaml` (a look-down radar with an eight-element array and
`history_pulses: 1`). `benchmark/` holds `stationary-pd.yaml` and
`airborne-pd.yaml`, the design-point benchmark scenarios. Plug-ins: `simulation`,
`land_clutter`, `dsp_pc_rd`, `dsp_cfar`, `signal_io`; `airborne-pd.yaml` also
`dsp_beamforming`.

```bash
E=examples/pulse-doppler-radar/ground-clutter
$RUN $E/surveillance-pd.yaml $ALL --set output.dir=<repo>/$E/data/output/s-1
python $E/ground_clutter.py surveillance --sdk $SDK --run run-1
python $E/ground_clutter.py airborne --sdk $SDK --run run-2
```

`curf-run` exits 0 in about 0.4 s, prints nothing and writes `raw/`, `incident/`
(the clutter before receiver noise) and `detections/`. Each script call takes 1
to 2 s, writes `data/output/<run>/` with `metrics.json` and SVG figures and
prints the metrics as JSON. `benchmark/benchmark.py` times the mechanism at
about 25,000, 100,000 and 400,000 patches per transmission; it needs exclusive use of a GPU and `ncu`. Its two scenarios
validate. See [land clutter](physics/land-clutter.md).

## pulse-doppler-radar/dwell-timing

A benchmark of how much pulse-Doppler simulation (schedule, scatter, synthesize,
receive; no DSP, no writers) fits in one second. `scenarios.py` builds PD
scenarios with Barker-13, P4 or LFM waveforms, point targets and land clutter;
`sweep.py` expands each, strips the DSP and writer stages and runs it through
`bench/dwell_bench.cpp`, a program built against the installed SDK that drives a
`Session` and copies each dwell's IQ to another buffer. `rdm_gallery.py` renders
range-Doppler maps and `make_report.py` builds a PDF (it needs reportlab and
matplotlib). The measured tables are in the example's README.

Build the driver once and run the smallest probe points:

```bash
cmake -S examples/pulse-doppler-radar/dwell-timing/bench -B build/dt-bench -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER=g++-13 \
  -DCMAKE_PREFIX_PATH="$SDK;<deps-prefix>"
cmake --build build/dt-bench
python examples/pulse-doppler-radar/dwell-timing/sweep.py --sdk $SDK \
  --bench build/dt-bench/dwell_bench --run probe-1 --plan cpi-probe
python examples/pulse-doppler-radar/dwell-timing/sweep.py --sdk $SDK \
  --bench build/dt-bench/dwell_bench --run probe-2 --plan closed-loop-probe
```

Each probe takes about
2 s. The first prints one line for its point (`cpi1024-b64-c25ns-t10-k0: CPI
... ms GPU (... ms wall), map delay ..., synthesis ...%, real time ...x`) and
writes `data/output/<run>/results.jsonl` and the point's files. Plans `axes`,
`chips`, `overlap`, `grid`, `retry`, `targets`, `cpi`, `cpi-open`, `closed-loop`
and `verify` are the full measurements; the example's README records their
results and the limits the study found.

## embedded-simulator

C++ programs that embed `curf::Simulator`
([embedding the simulator](simulator/embedded-interface.md)) and link only
`cuRF::simulator` (the CUDA runtime the closed loop calls for its own caller storage comes
through that target); they use no YAML, plug-in file or run context. One CMake project builds
them all:

| Program | Scenario |
|---|---|
| `embedded_simulator` ([closed-loop](../examples/embedded-simulator/closed-loop/README.md)) | an X-band radar with a four-channel array on a moving ship tracks two aircraft over eight dwells: knots from `next_dwell()`, code, beam and PRF changes, caller device storage |
| `pulse_doppler` ([pulse-doppler](../examples/embedded-simulator/pulse-doppler/README.md)) | Barker-13 samples through the public compression, Doppler and axis APIs |
| `sar` ([sar](../examples/embedded-simulator/sar/README.md)) | SAR in fast time and in stepped frequency over three corner reflectors; an image backprojected from the collection description |
| `fmcw_mimo` ([fmcw-mimo](../examples/embedded-simulator/fmcw-mimo/README.md)) | 77 GHz FMCW TDM-MIMO: range, velocity and angle of a car and a pedestrian |
| `bistatic` ([bistatic](../examples/embedded-simulator/bistatic/README.md)) | a tower transmitter and an airborne receiver whose knots change each dwell |
| `land_clutter` ([land-clutter](../examples/embedded-simulator/land-clutter/README.md)) | land clutter under a moving helicopter; the Doppler centroid as the beam turns |
| `motion_models` ([motion-models](../examples/embedded-simulator/motion-models/README.md)) | targets on linear, track, oscillation and sampled models; explicit staggered pulse times |
| `terrain_sar` ([terrain-sar](../examples/embedded-simulator/terrain-sar/README.md)) | stepped-frequency SAR over generated terrain and vegetation |
| `sea_clutter` ([sea-clutter](../examples/embedded-simulator/sea-clutter/README.md)) | sea clutter seen by a coastal pulse-Doppler radar (and a buoy) and by an airborne SAR |
| `meshes` ([meshes](../examples/embedded-simulator/meshes/README.md)) | a PO plate and a traced scene; measured RCS against theory (needs OptiX) |
| `vessel_wake` ([vessel-wake](../examples/embedded-simulator/vessel-wake/README.md)) | a vessel's wake darkening the sea in SAR (needs OptiX) |
| `ship_motion` ([ship-motion](../examples/embedded-simulator/ship-motion/README.md)) | a radar on one ship's mast and a reflector on another, both riding the sea |

```bash
cmake -S examples/embedded-simulator -B build/example-embedded -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER=g++-13 \
  -DCMAKE_PREFIX_PATH="$SDK;<deps-prefix>"
cmake --build build/example-embedded
build/example-embedded/embedded_simulator      # or sar, fmcw_mimo, ...
```

Each prints a table, one line per dwell, checks its dwells and exits 0 (0.4 s for the closed
loop; under 2 s for most programs; about 7 s for the meshes, 20 s for the wake and the ships, 25
to 35 s for the sea). A refused call or a failed check prints what failed and exits 1; without
OptiX the meshes and vessel-wake programs print `skipped: built without the complex scene` and
exit 0. `simulator.installed.example` and `simulator.installed.example.<program>` build each
against the installed SDK and run it. The expected outputs and what to change are in the
[examples' index](../examples/embedded-simulator/README.md) and each program's README.

## synthetic-aperture-radar/spotlight-sar

Four configs for one stepped-frequency or fast-time
spotlight collection: a straight 50 m/s pass, eight pulses, one point target at
the scene reference point, a 3 x 3 matched image.

| File | Content |
|---|---|
| `sar-fd-scenario.yaml`, `sar-fd.yaml` | Frequency-domain (`curf.simulation.sar.image`, matched FD reference): the scenario and its expanded pipeline config. |
| `sar-td-scenario.yaml`, `sar-td.yaml` | Fast-time (`curf.simulation.sar.image_td`, matched TD reference). |

All need only the `simulation` plug-in. The pipeline configs have one writer, the stage `write`; the scenarios use
`output.dir`. The SAR writer creates the missing parents of its `raw`
directory.

```bash
E=examples/synthetic-aperture-radar/spotlight-sar
$RUN $E/config/sar-td-scenario.yaml \
  --plugin $SDK/lib/curf/plugins/libcurf_simulation_plugin.so \
  --set output.dir=<repo>/$E/data/output/run-1
$RUN $E/config/sar-fd.yaml $ALL \
  --set stages.write.params.output_dir=<repo>/$E/data/output/run-2/raw
```

Each exits 0 in about 0.5 s and prints 12 lines (`schedule.pulse`, `receive.signal`
and `process.product` for each of 4 blocks). `raw/` holds the per-block records
(291 files for the FD configs, 271 for the TD scenario);
`block-3-product-data.c64le` is the image. [Getting started](getting-started.md)
walks through `sar-fd-scenario.yaml`. See [SAR imaging](physics/sar-imaging.md).

## synthetic-aperture-radar/complex-scene-cpp

Pipeline configs for the `complex_scene` plug-in, which turns a mesh scene into
carriers for the synthesize stage: single-bounce physical optics (`po`) or
shooting and bouncing rays (`sbr`, up to `max_bounces` bounces, 2 to 8, default 3), and diffuse scattering.
Plug-ins: `simulation`, `complex_scene` (built only with OptiX).

| File | Scene | Needs |
|---|---|---|
| `sar-fd-points.yaml`, `sar-td-points.yaml` | The spotlight example with its scatter stage bound to `curf.complex_scene.points` | nothing |
| `diffuse-yard-fd-sbr.yaml`, `diffuse-yard-fd-sbr-off.yaml` | Steel containers on a concrete yard, SBR, diffuse scattering on or off | `assets/diffuse-yard/` (committed) |
| `boat-and-reflectors-{fd,td}-{po,sbr}.yaml` | The 16,000-face PEC tug plus three point reflectors, FD or TD, PO or SBR | `examples/maritime/assets/boat/` (committed) |

The boat configs name the tug,
`examples/maritime/assets/boat/boat.obj`
(`models.complex_mesh.params.mesh.obj`), and the diffuse-yard configs name
their mesh, both by a path relative to `<repo>`. The configs are generated by
`build_composite_config`, `build_variant` and `diffuse_yard_config` in
`tests/physics_pipeline/complex_scene/`; edit those, not the files.
`assets/diffuse-yard/` holds the mesh, the materials catalog and the material
map of the yard.

```bash
E=examples/synthetic-aperture-radar/complex-scene-cpp
$RUN $E/config/sar-fd-points.yaml $ALL \
  --set stages.write.params.output_dir=<repo>/$E/data/output/run-1/raw
$RUN $E/config/diffuse-yard-fd-sbr.yaml $ALL \
  --set stages.write.params.output_dir=<repo>/$E/data/output/run-2/raw
```

The points configs exit 0 in about 0.5 s and print 12 lines. The diffuse yard
exits 0 in about 8 s, prints 81 lines and logs one `[info] complex_scene SBR discovery {...}`
line on stderr; `raw/` holds 1,924 files. The ctest
`physics.pipeline.complex_scene` runs these
scenes and checks them against the radar equation; see
[complex-scene scattering](physics/complex-scene-scattering.md) and
[complex_scene](plugins/complex_scene.md).

## synthetic-aperture-radar/rural-scene-sar

A stepped-frequency spotlight SAR of procedurally generated rural terrain
(`curf.terrain.surface`) and its land clutter (`curf.terrain.clutter`). The Python
driver builds each case from `config/<case>.yaml` merged with
`config/common.yaml`, expands a point-target scenario, adds the terrain, runs it
with every installed plug-in and builds a review page of calibrated sigma0
images. `config/smoke/` holds a small case.

```bash
E=examples/synthetic-aperture-radar/rural-scene-sar
CURF_SDK=$SDK REVIEW_PAGE=0 \
  $E/run_review.sh run-1 smoke
```

The command runs a calibration case and the smoke case in
about 3 s and writes `data/output/run-1/` (`cal-x-1m-45-320m/`, `smoke/`,
`status.txt`, `run.txt`, `*.prepare.log`); `status.txt` lists `name exit seconds`
for each case, with exit 0 for a case that succeeds. The full review
(`run_review.sh RUN_NAME` with no case names) runs every case file in `config/`
in the order the README gives, exports each terrain's layers and builds the
review page. Needs Python 3.10 or newer with numpy, scipy and PyYAML.
See [terrain](physics/terrain.md), [terrain](plugins/terrain.md).

## maritime/ocean-surface-cpp

Renders the realistic open-ocean surface of the `ocean_surface` plug-in (JONSWAP
spectrum, choppiness, second-order bound waves, cascade of FFT tiles) as stills,
GIF animations and statistics for a set of sea states. It does not run
`curf-run`: `run_review.sh` calls the `ocean_dump` program, which is built with
the SDK (`tools/ocean_surface/ocean_dump` of the build tree) and is not installed.
`OCEAN_DUMP` names the binary. `ocean_dump --help` lists every option.

```bash
E=examples/maritime/ocean-surface-cpp
OCEAN_DUMP=<build-tree>/tools/ocean_surface/ocean_dump
$OCEAN_DUMP --sea-state 3 --seed 7 --extent-m 2000,2000 --spacing-m 1 \
  --origin-m -128,-128 --nx 256 --ny 256 --raster-spacing-m 1 --count 1 \
  --fields elevation --output-dir <repo>/$E/data/output/run-1
OCEAN_DUMP=$OCEAN_DUMP $E/run_review.sh review-1        # the full review
```

The first command (about 2 s) writes `elevation_0000.f32` (a 256 x 256 float32
raster, little-endian) and `meta.json`, and refuses a non-empty directory
without `--overwrite`. The review script (header comment: about 6 GB) writes
`data/output/<run>/` with `review/`, `review-overview/` and `review-repetition/`:
stills, animations (GIF), spectra against JONSWAP theory, histograms and a
summary; it needs Python 3.10 or newer with numpy 2.0 or newer. See
[ocean surface](physics/ocean-surface.md) and
[ocean_surface](plugins/ocean_surface.md).

## maritime/sea-clutter-sar

Images the sea clutter of `curf.sea_clutter.ocean` with a stepped-frequency
spotlight SAR: X and C band, upwind and crosswind, VV and HH, two sea states, a
swell, three incidence angles, component switches (`no-bragg`, `no-specular`,
`no-breaking`, `no-modulation`, `no-speckle`) and one ship case. Each case file
in `config/` (30 cases) is a few keys over `examples/maritime/sea-clutter-sar/config/common.yaml`; `scripts/sar_case.py`
expands a point-target scenario with `curf-run --expand` and adds the sea, the
clutter mechanism and polarized antennas. The case YAML files are inputs of the
Python driver, not of `curf-run`; the pipeline it writes is.

```bash
E=examples/maritime/sea-clutter-sar
CURF_SDK=$SDK $E/run_review.sh run-1 x-ss3-upwind-vv
```

One case plus its calibration run takes about 19 s of wall
time (calibration 2 s, the case 10 s, the rest Python and the review page).
`data/output/run-1/` holds `x-ss3-upwind-vv/` (`scenario.yaml`, `pipeline.yaml`,
`case.json`, `stdout.log`, `stderr.log`, `image/`), `cal-x-35/`, `status.txt`,
`run.txt` and `review/index.html` with `summary.md` and `summary.json`; the
raw per-pulse and per-carrier records are deleted after each case
(`REVIEW_KEEP_RAW=1` keeps them). A run without case names runs all 30 cases and their calibrations. The ship case `x-ss3-upwind-vv-ship` reads the container feeder
(`examples/maritime/assets/feeder/feeder.obj`). Needs Python 3.10 or newer
with numpy, scipy and PyYAML. See [sea clutter](physics/sea-clutter.md) and
[sea_clutter](plugins/sea_clutter.md).

## maritime/ship-sea-sar

Ships on a moving sea in the same SAR collection: ship-sea ray tracing
(`curf.complex_scene.scene_sbr` with its `surface` slot bound to the sea),
heave, roll and pitch (`curf.simulation.platform.seakeeping`) and sea clutter that knows
where the hulls are. The case matrix is 78 runs defined in `scripts/ss5.py`:
32 ship, 31 clutter, 10 pose, 4 calibration and 1 combined run.
`scripts/build_run.py` writes one run's `pipeline.yaml`; `run_review.sh` runs the
matrix in order and builds the review page. `examples/maritime/ship-sea-sar/config/common.yaml` is the shared
settings file, not an `curf-run` input.

```bash
E=examples/maritime/ship-sea-sar
mkdir -p $E/data/output/run-1
python $E/scripts/build_run.py cal5-30 $E/data/output/run-1/cal5-30 \
  --runner $SDK/bin/curf-run --run-dir $E/data/output/run-1
$RUN $E/data/output/run-1/cal5-30/pipeline.yaml --validate $ALL
```

Before `build_run.py` writes any run, calibration included, it
reads the hull mesh, the container feeder
(`examples/maritime/assets/feeder/feeder.obj`, the one hull of every
case; the alongside scene is two feeders), and caches its tile
count in `<run-dir>/mesh_stats.json`. The mesh is in the repository, so the
example runs from a clean checkout.
The pipeline validates, and a run
(`$RUN <pipeline> $ALL`) exits 0 in about 2 s and prints
189 lines; this is the five-point calibration of the 30 degree grazing
collection. The full command is `CURF_SDK=$SDK
$E/run_review.sh RUN_NAME [RUN...]`; `RESUME=1`, `REDUCE=0..3`, `REVIEW=0` and
`BASE_RUN=<old run>` change what it runs. A run whose block does not fit the
device budget is rerun with half the rows per block. See
[ship motion and ship-sea interaction](physics/ship-motion-and-ship-sea.md).

## maritime/wake-sar

Images the wakes of a 90 m container feeder at 7 and 9 m/s: Kelvin waves from thin-ship
theory on the hull's mesh (`curf.wake.vessels`), a surfactant film, bubbles and stern foam, damped sea
clutter, and the ship with its near wake in one scatter stage. `examples/maritime/wake-sar/config/cases.yaml`
(39 runs in four batches) and `examples/maritime/wake-sar/config/review.yaml` generate one config per run in
`examples/maritime/wake-sar/config/cases/` with `scripts/make_configs.py`; `run_review.sh` refuses stale
ones.

```bash
E=examples/maritime/wake-sar
CURF_SDK=$SDK CURF_REVIEW_GPU=<index> CUDA_DEVICE_ORDER=PCI_BUS_ID \
  CUDA_VISIBLE_DEVICES=<index> VALIDATE_ONLY=1 REVIEW=0 \
  $E/run_review.sh run-1 @4-closeup
```

`CURF_REVIEW_GPU` must equal `CUDA_VISIBLE_DEVICES` (the script checks) and has
no default. With `VALIDATE_ONLY=1` the script builds each case and runs
`curf-run --validate` instead of running it. The command above
prints `39 configs current` and then one line per case:
`cal-near-x30`, `near-fdr7-u7-xvv30` and `near-fdr7-u7-xvv30-nowake` validate
(exit 0) and `near-refused` exits 2, which is the expected refusal (the case
omits `foam_void_fraction`). Batch `@1-core` to `@4-closeup`, or case names,
select what runs; without `VALIDATE_ONLY` each case is stopped after `CASE_TIMEOUT_S` (900 s default). All cases, and the
`VALIDATE_ONLY` run above, read the feeder's mesh in place
(`examples/maritime/assets/feeder/feeder.obj`). The feeder is a fictional, slender
hull (block coefficient 0.60, waterline 6.5 beams long), so its wake demonstrates the models on
a realistic hull and is not a prediction for a particular ship ([limitations](limitations.md#wake)). See [wake](physics/wake.md) and [wake](plugins/wake.md).

## examples/plugins/custom-cfar

An out-of-tree plug-in that replaces a whole pipeline stage: the stage
`example.cfar.cell_averaging` stands in for `curf.dsp_cfar.cfar` by changing one
`type:` line, and `example.detection.gate` is a new stage after it. It builds
against an installed SDK only. It is the model for
[writing a stage](extending/stage-author-guide.md) and for
[packaging a plug-in](extending/plugin-packaging.md).

| File | Content |
|---|---|
| `CMakeLists.txt`, `src/` | Two plug-ins: `libcustom_cfar_plugin.so` (detector and gate) and `libcustom_cfar_override_plugin.so` (the detector registered as `curf.dsp_cfar.cfar`) |
| `examples/plugins/custom-cfar/config/baseline.yaml` | The shipped CFAR, with all five targets at equal power and a `curf.dsp_cluster.detection_cluster` stage |
| `examples/plugins/custom-cfar/config/swap.yaml` | `baseline.yaml` with `type: example.cfar.cell_averaging` |
| `examples/plugins/custom-cfar/config/swap-gate.yaml` | Swap plus `example.detection.gate`, which keeps detections inside a window of bins |
| `examples/plugins/custom-cfar/config/noise-only.yaml` | The swap with every RCS at 1e-12 m^2 and `fa_prob: 0.01` |
| `examples/plugins/custom-cfar/config/swap-planned.yaml` | The swap with `execution.memory_plan: {pulses_per_block: 32}` (no cluster stage) |
| `examples/plugins/custom-cfar/config/swap-gate-split.yaml` | `swap-gate.yaml` planned with 16 pulses per block, so block 0 has no map (no cluster stage) |
| `check.py` | Nine checks of the runs against the scene's geometry (needs only numpy) |

Build against the installed SDK, then validate and run:

```bash
cmake -S examples/plugins/custom-cfar -B build/custom-cfar -G Ninja \
  -DCMAKE_PREFIX_PATH="$SDK;<deps-prefix>" -DCMAKE_INSTALL_PREFIX=<plugin-prefix>
cmake --build build/custom-cfar
cmake --install build/custom-cfar
E=examples/plugins/custom-cfar
OUT=<repo>/$E/data/output/run-1
$RUN $E/config/swap.yaml --validate $ALL \
  --plugin <plugin-prefix>/lib/curf/plugins/libcustom_cfar_plugin.so
$RUN $E/config/swap.yaml $ALL \
  --plugin <plugin-prefix>/lib/curf/plugins/libcustom_cfar_plugin.so \
  --set stages.pd_output.params.output_dir=$OUT/swap/raw \
  --set stages.detections.params.output_dir=$OUT/swap/detections
```

The build installs `<plugin-prefix>/lib/curf/plugins/libcustom_cfar_plugin.so`
and `libcustom_cfar_override_plugin.so`. Rebuild after any reinstall of the SDK:
the loader checks the SDK build ID. The plug-in loads next to the shipped plug-ins.
The run exits 0 in about 0.5 s and prints nothing; `swap/detections/` holds the four
maps, `frames.jsonl` and `manifest.json`.

The other runs use the same command with the config name and a writer directory
named `baseline`, `swap-gate`, `swap-planned`, `swap-gate-split` and
`noise-only` (the writers are `pd_output` and `detections`). The `baseline` run
needs no example plug-in. The override run loads the shipped CFAR plug-in first
(it is in `$ALL`), then the override plug-in:

```bash
$RUN $E/config/baseline.yaml $ALL \
  --plugin <plugin-prefix>/lib/curf/plugins/libcustom_cfar_override_plugin.so --plugin-override \
  --set stages.pd_output.params.output_dir=$OUT/override/raw \
  --set stages.detections.params.output_dir=$OUT/override/detections
```

Check the seven run directories (`baseline`, `swap`, `swap-gate`,
`swap-planned`, `swap-gate-split`, `override`, `noise-only`):

```bash
python $E/check.py $OUT --all
```

It prints nine checks and a summary with `pass` or `FAIL` for each: every
target of `swap` and `baseline`
detected within one bin of its geometric cell; no false alarms beyond the
exclusion regions; the `noise-only` false-alarm fraction inside the allowed
band; the gate keeps only its window and leaves the other maps identical; the
override and the planned run reproduce `swap` exactly; the measured
signal-to-noise ratios fall in the required band; and the split run writes only
block 1. The ctests `custom_cfar.build` and `custom_cfar.runs` do the same in
the build tree.

The cluster stage of `baseline.yaml` implements stage planning:
`--set "execution.memory_plan={pulses_per_block: 32}"` on `baseline.yaml`
passes `--validate`. See [dsp_cfar](plugins/dsp_cfar.md),
[dsp_cluster](plugins/dsp_cluster.md).

## examples/plugins/radar-effects

An out-of-tree plug-in with eight models, one for each plug point: an ADC
quantizer (`example.receiver.adc`, `IReceiverEffect`), a cosine-power antenna
(`example.antenna.cos_power`), a range-loss propagation
(`example.propagation.range_loss`), a static-point scattering mechanism
(`example.scattering.static_points`), a scaled RCS (`example.rcs.scaled`), two
sampled waveforms (`example.waveform.nlfm`, `example.waveform.sampled_code`) and a
staggered-PRI timeline (`example.timeline.staggered`). It builds against an
installed SDK only and is the reference for [writing a
model](extending/model-author-guide.md). It has no config of its own; its models
replace models of the shipped PD configs through `--set`.

```bash
cmake -S examples/plugins/radar-effects -B build/radar-effects -G Ninja \
  -DCMAKE_PREFIX_PATH="$SDK;<deps-prefix>" -DCMAKE_INSTALL_PREFIX=<plugin-prefix>
cmake --build build/radar-effects
cmake --install build/radar-effects
E=examples/pulse-doppler-radar/simulate-data
OUT=<repo>/examples/plugins/radar-effects/data/output/run-1
$RUN $E/config/pd.yaml $ALL \
  --plugin <plugin-prefix>/lib/curf/plugins/libradar_effects_plugin.so \
  --set "models.pd_noise={type: curf.simulation.receiver.thermal_noise, params: {noise: {mode: hardware, temperature_k: 290, noise_factor: 2, noise_bandwidth_hz: 1.0e8}}}" \
  --set "models.adc={type: example.receiver.adc, params: {bits: 8, full_scale: 2.0e-5}}" \
  --set "stages.pd_receive.models.effects=[pd_noise, adc]" \
  --set stages.pd_output.params.output_dir=$OUT/raw \
  --set stages.detections.params.output_dir=$OUT/detections
```

The build installs `<plugin-prefix>/lib/curf/plugins/libradar_effects_plugin.so`.
The run replaces the PD example's noise with hardware noise and adds the 8-bit ADC
after it: it exits 0 in about 0.5 s, prints nothing and writes `raw/` and
`detections/`. Adding `--validate` and dropping the two output overrides checks the
composition only. The same flags show the pattern for the other models: define the
model with `--set "models.<name>={type: ..., params: {...}}"` and either add its
name to a stage's slot list or replace an existing model's definition; a
scenario file accepts the dotted type names `example.antenna.cos_power` and
`example.propagation.range_loss` in `radar.antenna` and `radar.propagation`.
The ctests `physics.pipeline.radar_effects_plugin` and the physics tests it
names check the models.
