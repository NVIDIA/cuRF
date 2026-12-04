<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Run your first scenario

In this tutorial you build cuRF, simulate a short spotlight SAR collection of one point
target, and look at the image it forms. Along the way you see the pieces every cuRF run has:
a scenario file, the plug-ins that provide the models, the pipeline the scenario becomes, and
the files the run writes.

You use the development container, which holds every tool and library the build needs, so the
only things to install are Docker and the GPU driver. It takes about half an hour, most of it
building the container image once.

## Before you start

You need:

- Linux x86-64 with an NVIDIA GPU of compute capability 8.0 or newer (for example A100, L40S,
  H100 or newer) and its driver, R580 or newer.
- Docker with the NVIDIA Container Toolkit.
- Network access, to build the image.
- Git.

On ARM, or to build without Docker, follow [Install the dependencies](../../how-to/install/build-and-install.md#requirements)
and [Build and install cuRF](../../how-to/install/build-and-install.md) instead, then continue
here at [Look at the scenario](#look-at-the-scenario).

## Get the source

```bash
git clone <cuRF repository URL> curf
cd curf
```

Every command on this page runs from this directory, the repository root.

## Build the container image

```bash
mkdir -p build
docker build --platform linux/amd64 \
  --file container/Dockerfile \
  --tag curf-dev:latest \
  --build-arg BUILD_JOBS=4 \
  --build-arg 'CUDA_ARCHITECTURES=80;86;87;89;90;100;120' \
  --iidfile build/image.id \
  container
```

The image builds the pinned versions of CUDA's libraries, MatX, CCCL and the other
dependencies, checking every download against its recorded checksum. This is the slow step,
and you do it once.

## Start the container

Pick the GPU to use; `nvidia-smi` lists them, and index 0 is the first. Start a container on
your checkout:

```bash
gpu=0  # Set the physical GPU index for this tutorial.
bash container/launch.sh --checkout "$PWD" --name curf-dev \
  --image "$(cat build/image.id)" --gpu "$gpu"
```

and open a shell in it:

```bash
docker exec -it --user dev --workdir /workspace/curf \
  --env CUDA_DEVICE_ORDER=PCI_BUS_ID --env "CUDA_VISIBLE_DEVICES=$gpu" \
  curf-dev bash
```

The rest of the tutorial runs in this shell. `/workspace/curf` is your checkout: what you
write here appears on your machine too.

## Build and install cuRF

Configure for your GPU's architecture: `90` for Hopper (H100), `80` for A100, `89` for L40S
and Ada, `100` or `120` for Blackwell. One architecture builds faster than several.

```bash
gpu_arch=90
deps_prefix=/opt/curf/deps
revision=$(git rev-parse HEAD 2>/dev/null || printf unknown)
cmake -S . -B build/sdk -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCURF_CUDA_ARCHITECTURES="$gpu_arch" -DCURF_BUILD_TESTS=OFF \
  -DCMAKE_PREFIX_PATH="$deps_prefix" -DCURF_BUILD_REVISION="$revision" \
  -DCMAKE_INSTALL_PREFIX="$PWD/build/install"
cmake --build build/sdk
cmake --install build/sdk
```

The build takes a few minutes. The install puts the `curf-run` command in
`build/install/bin` and the plug-ins in `build/install/lib/curf/plugins`. Give them short
names for the rest of the tutorial:

```bash
RUN=$PWD/build/install/bin/curf-run
SIM=$PWD/build/install/lib/curf/plugins/libcurf_simulation_plugin.so
```

`curf-run` loads no models of its own: every radar, scene and processing model comes from a
plug-in that you name with `--plugin`. Ask the simulation plug-in what it provides:

```bash
$RUN --list --plugin $SIM
```

It prints one JSON array of the 36 model and stage types it registers, such as the stage
`curf.simulation.stage.scatter` and the model `curf.simulation.scattering.points`.

## Look at the scenario

A scenario is a short YAML description of one collection. The one you run is
`examples/simulation/scenarios/sar/spotlight/config/sar-fd-scenario.yaml`: a
stepped-frequency spotlight SAR collection of eight LFM pulses from a platform moving at
50 m/s, with one point target at the center of the scene, imaged on a 3 x 3 grid of 1 m pixels.
Without its comment header:

```yaml
curf: {scenario: 1}
mode: sar
domain: fd
epoch_gps_ns: 1300000000000000000
scene:
  rcs_seed: 1
  targets:
    - {id: 1, position_m: [0, 1000, 0], coefficient: [1, 0]}
platform: {entity_id: 7, velocity_m_s: [50, 0, 0]}
radar:
  collection_id: 282195190
  first_window: 1000000
  transmission_ids: [7000000001, 7000000012, 7000000023, 7000000034, 7000000045, 7000000056, 7000000067, 7000000078]
  carrier_hz: 10.0e9
  pulses: 8
  prf_hz: 3000
  samples: 33
  frequency_step_hz: 6.25e6
  waveform: {family: lfm, duration: 2.0e-6, bandwidth: 2.0e8, phase_policy: reset}
processing:
  image: {center_m: [0, 1000, 0], nx: 3, ny: 3, dx_m: 1, dy_m: 1, normalization_id: phy00_physical_image, method: exact}
output: {dir: examples/simulation/scenarios/sar/spotlight/data/output/sar-fd-scenario}
execution:
  pulses_per_block: 2
  rng: ['0xc5d8c32abc74eca3', '0xfbf577f43cf3541c']
  provenance_hash: 9007199254740993
```

- `mode` and `domain` select the kind of collection: SAR, simulated in the frequency domain.
- `scene` holds the target, 1000 m from the platform along *y*.
- `platform` and `radar` describe the moving radar: an X-band carrier (10 GHz), eight pulses at
  3 kHz, and the waveform.
- `processing.image` asks for the image: its center, size and pixel spacing.
- `execution.pulses_per_block: 2` makes the run process the eight pulses in four blocks of two.

## Validate it

```bash
$RUN examples/simulation/scenarios/sar/spotlight/config/sar-fd-scenario.yaml \
  --plugin $SIM --validate
```

```text
{"valid":true}
```

`--validate` reads the scenario, loads the plug-in and sets up every model and stage, but runs
nothing on the GPU. Use it after every edit to a scenario: a mistake is reported here, with the
key that caused it, instead of partway through a run.

## See the pipeline it becomes

`curf-run` turns the scenario into a pipeline: models, stages and the flows of data between
them. Write that expansion to a file and look at it:

```bash
mkdir -p examples/simulation/scenarios/sar/spotlight/data/output
$RUN examples/simulation/scenarios/sar/spotlight/config/sar-fd-scenario.yaml \
  --expand examples/simulation/scenarios/sar/spotlight/data/output/expanded.yaml
```

The file, about 200 lines, holds the `models` (the scene, its point targets and their radar
cross section, the platform, the timeline, the waveform, the two antennas, propagation and the
image `reference`), the `stages` `schedule`, `scatter`, `synthesize`, `receive`, `process` and
`raw`, the `flows` between them, and the `execution` section with four blocks of two pulses.
Each block, the
`schedule` stage plans the pulses, `scatter` finds what the target returns, `synthesize` turns
that into received samples, `receive` applies the receiver, `process` adds the pulses to the
image, and `raw` writes everything to disk. The
[architecture](../../explanation/simulation/architecture.md) page explains these parts.

## Run it

```bash
$RUN examples/simulation/scenarios/sar/spotlight/config/sar-fd-scenario.yaml \
  --plugin $SIM \
  --set output.dir=examples/simulation/scenarios/sar/spotlight/data/output/first-run
```

The run takes about half a second. `--set` changes one key of the scenario without editing
the file: here the output directory.

## Read what it prints

The run prints one JSON line per reported output per block. This scenario reports three outputs
per block, so its four blocks print twelve lines. The first three:

```text
{"run_id":1,"block_index":0,"output":"schedule.pulse","contract":[1,1,0],"view_bytes":4032}
{"run_id":1,"block_index":0,"output":"receive.signal","contract":[3,1,0],"view_bytes":192}
{"run_id":1,"block_index":0,"output":"process.product","contract":[6,1,0],"view_bytes":1216}
```

| Field | Meaning |
|---|---|
| `run_id` | The run's ID, 1 for a scenario. |
| `block_index` | The block that finished. Blocks run in order. |
| `output` | `stage.port`: the `schedule` stage's `pulse` port, the `receive` stage's `signal` port, the `process` stage's `product` port. |
| `contract` | `[id, major, minor]` of the data block on that port: pulse block (1), signal block (3), complex raster (6). The [contracts](../../reference/simulation/contracts.md) page lists their fields. |
| `view_bytes` | Size of the record that describes the data, not of the data itself. |

Exit status 0 means success. The runner may log informational messages on stderr,
including which SAR formation method it selected. On failure, check stderr for the
reported configuration path and cause. The exit status is 1 or 2.

## Read what it writes

The `raw` writer saved every block's data under `first-run/raw/`, as raw little-endian arrays,
each with a JSON description:

| Files | Content |
|---|---|
| `block-N-pulse-*` | The schedule: transmit and receive positions, velocities, times and the scene reference point for each pulse of block N. |
| `block-N-carrier-*` | What the scatter stage handed to synthesis: here, the one point target. |
| `block-N-signal-data.c64le`, `block-N-signal-metadata.json` | The received signal of block N, complex64, with axes and units in the JSON. |
| `block-N-product-*` | The image. Only the block that completes the collection carries the final image. |
| `collection-timeline-*` | The pulse times, transmission IDs and reference point of the whole collection. |
| `manifest.json` | Every file with its size and SHA-256, and `"complete"`. |

The final image is in block 3. Read it with NumPy, which the container has, and print its
magnitude relative to the brightest pixel:

```bash
python3 - <<'EOF'
import json
import numpy as np

raw = "examples/simulation/scenarios/sar/spotlight/data/output/first-run/raw"
meta = json.load(open(f"{raw}/block-3-product-metadata.json"))
image = np.fromfile(f"{raw}/block-3-product-data.c64le", dtype="<c8").reshape(meta["shape"])
print(meta["complete"], meta["contributing_windows"], image.shape)
magnitude = np.abs(image[0])
print((magnitude / magnitude.max()).round(2))
EOF
```

```text
True 8 (1, 3, 3)
[[0.19 0.19 0.19]
 [1.   1.   1.  ]
 [0.19 0.19 0.19]]
```

The first line says the image is complete, that all 8 pulses contributed to it, and that it is
one 3 x 3 image. In the image, rows are range (*y*, away from the radar) and columns are
along-track position (*x*). The middle row, at the target's range of 1000 m, is five times
brighter than its neighbors 1 m away: the 200 MHz bandwidth resolves the target in range to
under a meter. Across the row the image is flat. Eight pulses at 50 m/s cover only 13 cm of
flight, much too short a synthetic aperture to separate points 1 m apart along the track; a
real SAR collection uses hundreds or thousands of pulses.

The earlier blocks are partial: their product metadata records 2, 4 and 6 contributing pulses
for blocks 0, 1 and 2, and the image data file is written only for block 3, which completes the
image. [SAR imaging](../../explanation/simulation/physics/sar-imaging.md) explains how the
image is formed and normalized.

## What you did

You built cuRF in the development container, gave `curf-run` a scenario and the plug-in
that provides its models, checked the scenario with `--validate`, saw the pipeline it expands
to, ran it, and read the image it wrote.

To run it again into the same directory, delete `first-run` first: a writer refuses to write
over an earlier run.

## Next steps

- Change the scenario: move the target 1 m farther away with
  `--set 'scene.targets.0.position_m=[0, 1001, 0]'` (and a new `output.dir`) and the bright row
  moves to the last row of the image. Or copy the file and edit it, and check each change with
  `--validate`. The
  [scenario reference](../../reference/simulation/scenario.md) lists every key.
- Run other radars and scenes, such as pulse-Doppler, FMCW, clutter, the sea and ship wakes:
  use the [example catalog](../../how-to/examples/index.md).
- Drive the simulator from your own C++ program, dwell by dwell, without YAML:
  [Embed the simulator](../../how-to/simulation/embed-the-simulator.md).
- Add your own stage or model: [Write a stage](../../how-to/simulation/plugins/write-a-stage.md).
- [Process a GPU buffer](../../how-to/core/pass-your-own-data.md) with the Core SDK.
