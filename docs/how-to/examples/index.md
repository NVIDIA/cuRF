<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Examples

## Start here

| I want to | First run | What it checks |
| --- | --- | --- |
| Process my data | [Process a GPU buffer](../core/pass-your-own-data.md) | Compute power from two caller-owned GPU samples through the checked C API. |
| Simulate a scene | [Run a first scenario](../../tutorials/simulation/first-scenario.md) | Expand YAML and read the resulting Simulation output. |

## Core SDK

| Example | cuRF workflow | Additional prerequisites |
| --- | --- | --- |
| [Pulse-Doppler](../../../examples/core/pulse-doppler/README.md) | Compress a generated pulse train, transform Doppler, and check the physical peak. | None (generates input) |
| [FMCW range–Doppler](../../../examples/core/fmcw-range-doppler/README.md) | Transform generated dechirped IQ and recover range and signed velocity. | None (generates input) |
| [SAR image formation and autofocus](../../../examples/core/sar/README.md) | Form an image, apply PGA, or write a slant-plane product. | CPHD and MatX. The slant-plane path also requires SICD. |
| [SICD inspection and cropping](../../../examples/core/sicd/README.md) | Inspect metadata and write a bounded crop. | SICD-enabled SDK and a compatible or generated product |

## Simulation

Times are approximate on one NVIDIA H100 and exclude SDK and plug-in builds.

| Example | What it teaches | Run time | Additional prerequisites |
| --- | --- | --- | --- |
| [FMCW point target](../../../examples/simulation/scenarios/fmcw/point-target/README.md) | Inspect dechirped IQ and the range–Doppler chain. | Under 1 s | FMCW FFT, beamforming and CFAR plug-ins |
| [FMCW TDM-MIMO](../../../examples/simulation/scenarios/fmcw/tdm-mimo/README.md) | Set a transmit firing schedule and inspect array IQ. | Under 1 s | FMCW FFT and signal I/O plug-ins |
| [Pulse-Doppler point target](../../../examples/simulation/scenarios/pulse-doppler/point-target/README.md) | Expand YAML into compression, Doppler and CFAR stages. | Under 1 s | Pulse-Doppler and detection plug-ins |
| [Bistatic pulse-Doppler](../../../examples/simulation/scenarios/pulse-doppler/bistatic/README.md) | Compare moving receivers, direct path and forward scatter. | Seconds | Python, NumPy and PyYAML |
| [Receiver hardware](../../../examples/simulation/scenarios/pulse-doppler/receiver-hardware/README.md) | Compare gain, filtering and ADC clipping. | Seconds | Receiver hardware plug-in, Python and NumPy |
| [Scatterer tables](../../../examples/simulation/scenarios/pulse-doppler/scatterer-table/README.md) | Run a truck from a baked table and compare a baked aircraft with SBR. | Under 1 s (truck); tens of minutes (comparison) | Truck: any build. Comparison: OptiX build, Python and NumPy |
| [Land clutter in pulse-Doppler](../../../examples/simulation/scenarios/land-clutter/pulse-doppler/README.md) | Compare surveillance and airborne clutter returns. | Seconds | Land clutter plug-in, Python, NumPy and SciPy |
| [Land clutter in FMCW](../../../examples/simulation/scenarios/land-clutter/fmcw/README.md) | Inspect the clutter ridge and target detections. | Seconds | Land clutter plug-in, Python and NumPy |
| [Spotlight SAR](../../../examples/simulation/scenarios/sar/spotlight/README.md) | Form a point-target image in frequency or fast time. | Under 1 s | Simulation plug-in |
| [Complex-scene SAR](../../../examples/simulation/scenarios/sar/complex-scene/README.md) | Compare mesh scattering and diffuse returns. | Seconds | OptiX and included meshes |
| [Rural terrain SAR](../../../examples/simulation/scenarios/sar/rural-scene/README.md) | Compare terrain returns with and without shadows. | About 20 s | Terrain plug-in, Python, NumPy, SciPy and PyYAML |
| [Calibrated sea clutter](../../../examples/simulation/scenarios/maritime/sea-clutter-sar/README.md) | Estimate sea backscatter from a calibrated image. | About 35 s plus review | Ocean surface and sea clutter plug-ins, Python, NumPy, SciPy and PyYAML |
| [Ship–sea scattering](../../../examples/simulation/scenarios/maritime/ship-sea-sar/README.md) | Trace ship–sea interactions with a moving hull. | About 8 min on an H100 | OptiX, a GPU with well over 24 GB of memory, ocean surface plug-in, included mesh and Python analysis dependencies |
| [Wake comparison](../../../examples/simulation/scenarios/maritime/wake-sar/README.md) | Compare simulated sea clutter with and without a vessel wake. | About 2½ min on an H100; longer on smaller GPUs | OptiX, wake and sea clutter plug-ins, included mesh and Python analysis dependencies |
| [Session rearm](../../../examples/simulation/pipelines/dwell-timing/README.md) | Reuse a prepared pipeline and hand off device output. | Seconds after build | Runtime, C++20 and Python |
| [Ocean surface raster](../../../examples/simulation/tools/ocean-surface/README.md) | Sample a generated ocean surface. | A few seconds | Build-tree `ocean_dump` |
| [Custom CFAR stage](../../../examples/simulation/plugins/custom-cfar/README.md) | Replace a Simulation detection stage. | Seconds after build | Native build dependencies and NumPy for checks |
| [Custom receiver model](../../../examples/simulation/plugins/radar-effects/README.md) | Bind a receiver effect from an out-of-tree plug-in. | Seconds after build | Native build dependencies |


The [embedded C++ examples](../../../examples/simulation/embedded/README.md)
list every Simulator program with its run time and optional features.

## Simulation-to-Processing

- [Embedded pulse-Doppler](../../../examples/simulation-to-processing/pulse-doppler/README.md)
  passes a borrowed simulator dwell into checked pulse compression and Doppler.
- [FMCW DDM replay](../../../examples/simulation-to-processing/ddm-mimo/README.md)
  uses authored code metadata to demultiplex a generated capture and assemble a
  virtual array.

## Common setup for curf-run YAML examples

Run everything from `<repo>`. These names are used in the commands:

```bash
SDK="$PWD/build/install"
RUN="$SDK/bin/curf-run"
plugins=()
for plugin in "$SDK"/lib/curf/plugins/*.so; do plugins+=(--plugin "$plugin"); done
```

- **Plug-ins.** Use an SDK prefix whose directory chain has no symbolic links
  or world-writable components. The loader requires the plug-in files to be
  owned by the current user. Example READMEs name the required plug-ins.
- **Run context.** `curf-run` builds it from the config (see
  [run context](../../reference/simulation/cli.md#run-context)); no example needs a context
  file.
- **Output directories.** Use the fresh destination in each README. Some
  commands write under `build/` and others under the example's `data/output/`.
  A scenario's `output.dir` is resolved against the working directory. A
  pipeline writer needs an absolute path. Replace placeholders such as
  `/REPLACE_WITH_FRESH_OUTPUT_PATH` and `/REPLACE_WITH_FRESH_PD_OUTPUT_PATH`
  with `--set stages.<writer>.params.output_dir=...`. Writers create parent
  directories. When using `--expand OUT`, create OUT's parent with `mkdir -p`
  before running the command. See the [output directory reference](../../reference/simulation/cli.md#output-directories).
- **One run per GPU.** Two runs must not share a GPU at once.
- **Validate every config of an example.** `--validate` runs no simulation:

  ```bash
  "$RUN" examples/simulation/scenarios/pulse-doppler/point-target/config/pd-scenario.yaml \
    --validate "${plugins[@]}"
  ```

  prints `{"valid":true}` and exits 0. Use each example's documented plug-ins. Run from the checkout root when the
  configuration refers to mesh assets by repository-relative path.
