# Getting started

This page builds and installs the C++ SDK, runs one shipped scenario end to
end with `curf-run`, and explains what the run prints and writes. Later pages
cover the [scenario format](scenario-reference.md), the [command
line](cli-reference.md) and the [shipped examples](examples.md).

In commands, `<repo>` is the repository root, `<deps-prefix>` the directory that
holds the third-party packages (see below) and `<install-prefix>` the SDK
install directory.

## Prerequisites

| Requirement | Version | Where it is checked |
|---|---|---|
| Operating system | Linux, x86-64 or aarch64 | `src/simulator/runtime/loader/loader.cpp` (the loader rejects other machines) |
| NVIDIA GPU and driver | compute capability 8.0 or newer | `cmake/cuRFToolchain.cmake` rejects any architecture below `80` |
| CUDA Toolkit | 13.x, at least 13.0 | `CMakeLists.txt` (`find_package(CUDAToolkit 13.0)`, major must be 13) |
| C++ compiler | GCC 13.x, also as the nvcc host compiler | `cuRFToolchain.cmake` (compiler probe) |
| CMake | 3.30 or newer | `cmake_minimum_required(VERSION 3.30)` in `CMakeLists.txt` for the SDK configure; `cuRFToolchain.cmake` for a project that consumes the installed package |
| CCCL | exactly 3.3.4 | `find_package(CCCL 3.3.4 EXACT)` |
| MatX | exactly 1.1.0, 64-bit indices, `MATX_DISABLE_CUB_CACHE` enabled | `find_package(MatX 1.1.0 EXACT)` and the dependency header probe |
| spdlog | Distribution development package | `core` |
| yaml-cpp and OpenSSL Crypto | yaml-cpp 0.8 or newer, OpenSSL 3 or newer | Simulator configuration and runtime |
| tinyxml2 | Exactly 11.0.0 when CPHD or SICD is enabled | `CURF_BUILD_CPHD` and `CURF_BUILD_SICD` |
| OptiX 9.0 headers | optional | `src/simulator/plugins/complex_scene/CMakeLists.txt` (`CURF_OPTIX_INCLUDE_DIR`) |

CMake finds CCCL and MatX through their package configurations; both must come
from the same CCCL 3.3.4 installation, and a header probe at configure time
rejects any mismatched CCCL headers earlier on the include path, including
ones supplied by the CUDA Toolkit. The locked development image sets up the
qualified dependency combination. The SDK build does not
download anything and does not need Python. Python 3 (NumPy, SciPy, PyYAML, pytest) is needed
only to run the SDK's own tests.

The probe also requires MatX's exported target to enable `MATX_DISABLE_CUB_CACHE`;
the imported normalization capture qualification depends on that setting.

`<deps-prefix>` is the directory that holds those packages (CCCL, MatX and
whatever else is not in a system location). **Configure needs it on
`CMAKE_PREFIX_PATH`.** The cache variable or the environment variable of that name both work; with
neither, `find_package(CCCL ...)` fails.

OptiX 9.0 requires an R570 or newer driver, including the R580 stack shipped on DGX Spark.
See [NVIDIA's OptiX 9.0 release](https://github.com/NVIDIA/optix-dev/releases/tag/v9.0.0).
The development container below remains x86-64; build directly from source on ARM.
FD SAR checks the host's strict binary64 environment on both x86-64 (MXCSR) and
ARM64 (FPCR). Round to nearest and gradual underflow are required; the library
refuses incompatible settings rather than changing them. See the
[ARM SAR qualification](validation.md#arm64-sar-compatibility) for evidence and limits.

### Getting the dependencies

spdlog, yaml-cpp and OpenSSL come from the distribution's development packages (on Ubuntu 24.04:
`libspdlog-dev`, `libyaml-cpp-dev`, `libssl-dev`), as do GCC 13 and Ninja. CCCL and MatX are
built from their public sources and installed into one prefix, which becomes `<deps-prefix>`:

| Package | Source | Notes |
|---|---|---|
| CCCL 3.3.4 | <https://github.com/NVIDIA/cccl>, tag `v3.3.4` | Header-only. Install it first. |
| MatX 1.1.0 | <https://github.com/NVIDIA/MatX>, tag `v1.1.0` | Needs 64-bit indices and the CCCL above in place of the CCCL version it fetches by default. Its configure downloads rapids-cmake. |
| OptiX 9.0 headers (optional) | <https://github.com/NVIDIA/optix-dev>, tag `v9.0.0` | Headers only; point `CURF_OPTIX_INCLUDE_DIR` at the `include` directory. |

With the CCCL and MatX sources unpacked in `cccl/` and `MatX/` and GCC 13 as the compiler:

```bash
cmake -S cccl -B build-cccl -G Ninja \
  -DCMAKE_INSTALL_PREFIX=<deps-prefix> -DCMAKE_INSTALL_LIBDIR=lib \
  -DCCCL_ENABLE_INSTALL_RULES=ON -DCCCL_ENABLE_TESTING=OFF
cmake --install build-cccl

cat > cccl-override.json <<'JSON'
{"packages": {"CCCL": {"version": "3.3.4", "git_shallow": false,
  "git_url": "https://github.com/NVIDIA/cccl.git", "git_tag": "v3.3.4"}}}
JSON
cmake -S MatX -B build-matx -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_INSTALL_PREFIX=<deps-prefix> -DCMAKE_INSTALL_LIBDIR=lib \
  -DCMAKE_PREFIX_PATH=<deps-prefix> -DCMAKE_CUDA_ARCHITECTURES=90 \
  -DMATX_BUILD_32_BIT=OFF -DMATX_DISABLE_CUB_CACHE=ON -DMATX_NVTX_FLAGS=ON \
  -DMATX_BUILD_EXAMPLES=OFF -DMATX_BUILD_TESTS=OFF \
  -DMATX_BUILD_BENCHMARKS=OFF -DMATX_BUILD_DOCS=OFF \
  -DRAPIDS_CMAKE_CPM_OVERRIDE_VERSION_FILE=$PWD/cccl-override.json
cmake --install build-matx
```

Without the OptiX 9.0 headers (the default search location, the default of
`CURF_OPTIX_INCLUDE_DIR`, is `/opt/nvidia/OptiX-9.0.0/include`) the configure continues but the
`complex_scene` plug-in is not built, and the mesh occlusion that the
`sea_clutter` and `terrain` plug-ins link is a stand-in whose device calls
report "not supported": binding a mesh in the `hulls` slot of
`curf.sea_clutter.ocean` or the `meshes` slot of `curf.terrain.clutter`
is then refused. Set
`CURF_OPTIX_INCLUDE_DIR` to the OptiX `include` directory to build the
plug-in.

## Configure, build and install

From `<repo>`:

```bash
cmake -S . -B build/sdk -G Ninja \
  -DCURF_CUDA_ARCHITECTURES=90 \
  -DCURF_BUILD_TESTS=OFF \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_PREFIX_PATH=<deps-prefix> \
  -DCMAKE_INSTALL_PREFIX=<install-prefix> \
  -DCURF_BUILD_REVISION=$(git rev-parse HEAD)
cmake --build build/sdk
cmake --install build/sdk
```

| Option | Meaning |
|---|---|
| `CURF_CUDA_ARCHITECTURES` | Explicit list of numeric architectures, each 80 or higher, optionally with `-real` or `-virtual`. Default: the value of `CMAKE_CUDA_ARCHITECTURES` when that is set, otherwise `80;86;87;89;90;100;120` (`CMakeLists.txt`). `native`, `all`, `all-major` and `OFF` are rejected. The configure never queries the GPU. Pick the architecture of the GPU you will run on, for example `90` for Hopper. |
| `CURF_BUILD_TESTS` | Builds the SDK's tests, which need Python 3 ([testing guide](../tests/README.md)). Default is the value of `BUILD_TESTING`. With tests built, the install also holds test fixtures. Leave it off for a first build. |
| `CURF_BUILD_REVISION` | A string of letters, digits, `.`, `_`, `+`, `-` recorded in the build metadata. Plug-ins must be built against the same revision as the SDK that loads them. |
| `CURF_BUILD_RECEIVER_HW` | Default `ON`: builds the receiver-hardware plug-in. |
| `CMAKE_CXX_COMPILER`, `CMAKE_CUDA_HOST_COMPILER` | Not needed when the default compiler is GCC 13. Otherwise set both, for example `-DCMAKE_CXX_COMPILER=g++-13 -DCMAKE_CUDA_HOST_COMPILER=g++-13`: the configure compiles a probe with nvcc and fails unless nvcc's actual host compiler is GCC 13 (`curf_validate_cuda_toolchain` in `cmake/cuRFToolchain.cmake`). |

The configure fails, with a message naming the cause, for `CMAKE_CXX_STANDARD`
or `CMAKE_CUDA_STANDARD` below 20, a libstdc++ old ABI flag, a 32-bit MatX index
flag (`MATX_INDEX_32_BIT`), a fast-math flag (`-ffast-math`, `-Ofast`, `-use_fast_math`), a
non-GCC-13 host compiler, an architecture below 80, or an
`CURF_BUILD_REVISION` with a character outside the set above
([build reference](build-reference.md)). Use a separate
build directory for each configuration.

The SDK version is 0.1.0. The SDK ABI major is 1 and the plug-in manifest ABI major is 2. A plug-in built against
another SDK build is refused at load time.

### Installed layout

```text
<install-prefix>/
  bin/curf-run                               the driver (RUNPATH $ORIGIN/../lib)
  lib/libcurf_*.so                           SDK libraries: core, config, scenario,
                                                contracts, validation, runtime, the
                                                libraries plug-ins and applications link
                                                (radio, taper, simulation), and the shipped
                                                plug-ins' runtime libraries (dsp, ...)
  lib/curf/plugins/libcurf_<name>_plugin.so   the loadable plug-ins (15 in a full build)
  lib/cmake/cuRF/                            CMake package for out-of-tree plug-ins
  lib/acceptance/libacceptance_*.so             test fixture libraries, only with CURF_BUILD_TESTS=ON
  lib/curf/test-plugins/, lib/curf/test-bin/  test plug-ins and tools, only with CURF_BUILD_TESTS=ON
  include/curf/                              public headers
  share/curf/licenses/                       third-party license files (backend/, dlpack/)
  share/licenses/cuRF/                       license of the private DSP kernels (dsp/)
```

The configure above sets `CURF_BUILD_TESTS=OFF`. With `-DCURF_BUILD_TESTS=ON` the install
also holds the six `lib/acceptance` libraries and the test plug-ins and tools.

A full build installs 15 plug-ins in `lib/curf/plugins`; `complex_scene` is built only with the OptiX headers and `receiver_hw` only with `CURF_BUILD_RECEIVER_HW=ON` (the default), so a build can install 14 or 13: `complex_scene`, `dsp_beamforming`,
`dsp_cfar`, `dsp_cluster`, `dsp_fmcw_fft`, `dsp_mti`, `dsp_pc_rd`,
`land_clutter`, `ocean_surface`, `receiver_hw`, `sea_clutter`, `signal_io`,
`simulation`, `terrain` and `wake`. See [the plug-in pages](plugins/simulation.md).

`curf-run` finds the SDK libraries through its run path. The CUDA runtime
libraries and the dependency libraries (`<deps-prefix>/lib`, and the system
libraries for spdlog and yaml-cpp) must be on the dynamic loader's search path,
for example through `LD_LIBRARY_PATH`.

The runner uses CUDA logical device 0. Select the physical GPU before the
process starts, for example with `CUDA_VISIBLE_DEVICES`.

## Check the install

```bash
<install-prefix>/bin/curf-run --list \
  --plugin <install-prefix>/lib/curf/plugins/libcurf_simulation_plugin.so
```

prints one JSON array of every model and stage type that plug-in registers.
Without `--plugin` it prints `[]`, because `curf-run` loads nothing on its
own.

## Run one scenario

The scenario `examples/synthetic-aperture-radar/spotlight-sar/config/sar-fd-scenario.yaml`
is a stepped-frequency spotlight SAR collection: eight LFM pulses from a
platform moving at 50 m/s, one point target at the scene reference point,
imaged on a 3 x 3 grid of 1 m pixels. It needs only the `simulation` plug-in. A
run takes about half a second.

The file, without its comment header:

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
output: {dir: examples/synthetic-aperture-radar/spotlight-sar/data/output/sar-fd-scenario}
execution:
  pulses_per_block: 2
  rng: ['0xc5d8c32abc74eca3', '0xfbf577f43cf3541c']
  provenance_hash: 9007199254740993
```

`curf-run` builds the run context (run identity, scene frame, clock and
phase reference) from the expanded pipeline; a scenario gets run, scenario and
scene-version IDs 1. See [run context](cli-reference.md#run-context).

Run each command below from `<repo>`. Set `SIM` to the simulation plug-in first:

```bash
SIM=<install-prefix>/lib/curf/plugins/libcurf_simulation_plugin.so
```

**1. Validate.** This parses the scenario, expands it, loads the plug-in and
configures the pipeline, without running a block:

```bash
<install-prefix>/bin/curf-run \
  examples/synthetic-aperture-radar/spotlight-sar/config/sar-fd-scenario.yaml \
  --plugin $SIM --validate
```

```text
{"valid":true}
```

**2. Look at the expansion.** The scenario is a short description; the runner
turns it into a pipeline config of 203 lines first. `data/output/` is not in
the repository, so create it before writing into it (`--expand` fails with
`$: cannot write <OUT>`, exit 2, when the directory is missing):

```bash
mkdir -p <repo>/examples/synthetic-aperture-radar/spotlight-sar/data/output
<install-prefix>/bin/curf-run \
  examples/synthetic-aperture-radar/spotlight-sar/config/sar-fd-scenario.yaml \
  --expand <repo>/examples/synthetic-aperture-radar/spotlight-sar/data/output/expanded.yaml
```

The file holds the `models` (scene, platform, timeline, waveform, antennas,
`reference`), the `stages` `schedule`, `scatter`, `synthesize`, `receive`,
`process` and `raw`, the `flows` between them, and the `execution` section with
four blocks of two pulses. [Scenario reference](scenario-reference.md#expansion-to-a-pipeline-config)
explains each part.

**3. Run.** The writers create the output directory and its missing parents;
the `raw` directory under it must not exist yet:

```bash
<install-prefix>/bin/curf-run \
  examples/synthetic-aperture-radar/spotlight-sar/config/sar-fd-scenario.yaml \
  --plugin $SIM \
  --set output.dir=examples/synthetic-aperture-radar/spotlight-sar/data/output/first-run
```

A relative `output.dir`, the scenario's own or one given with `--set`, is
resolved against the working directory (here `<repo>`) when the scenario is
expanded, so the writer receives an absolute path; `--set` replaces the
scenario's directory without editing the file. The exit status is 0.

## Read what it prints

stdout has one JSON line per reported output per block. This scenario reports
three outputs per block, so four blocks give twelve lines; the first three:

```text
{"run_id":1,"block_index":0,"output":"schedule.pulse","contract":[1,1,0],"view_bytes":3904}
{"run_id":1,"block_index":0,"output":"receive.signal","contract":[3,1,0],"view_bytes":192}
{"run_id":1,"block_index":0,"output":"process.product","contract":[6,1,0],"view_bytes":1216}
```

| Field | Meaning |
|---|---|
| `run_id` | `execution.run_id`, which the scenario expander sets to 1. |
| `block_index` | The block that finished. Blocks run in order. |
| `output` | `stage.port`: the `schedule` stage's `pulse` port, the `receive` stage's `signal` port, the `process` stage's `product` port. |
| `contract` | `[id, major, minor]` of the data block on that port: pulse block (1), signal block (3), complex raster (6). The [contracts page](contracts.md) lists the fields. |
| `view_bytes` | Size of the contract record, not of the tensors it references. Device data is never read. |

The listed outputs come from `execution.outputs`, which the scenario expander
fills per mode (SAR: those three ports; FMCW: the range and beam outputs; PD:
none). A pulse-Doppler scenario therefore prints nothing, and its results are
only in the output files. Nothing on stderr means success; on failure stderr
ends with a line `$.path: message` and the exit status is 1 or 2
([exit codes](cli-reference.md#exit-codes)).

## Read what it writes

`first-run/raw/` holds the `block_writer` output, 291 entries for this run, as
raw little-endian tensors with a JSON description each:

| Files | Content |
|---|---|
| `block-N-pulse-*` | The schedule: transmit and receive positions, velocities, times and the scene reference point for each pulse of block N. |
| `block-N-carrier-*` | The scatterers the scatter stage handed to synthesis (here the one point target). |
| `block-N-signal-data.c64le`, `block-N-signal-metadata.json` | The received signal of block N, complex64, with axes and units in the JSON. |
| `block-N-product-*` | The image product. `block-3-product-data.c64le` is the final image, and only the block that completes the collection carries `data`. |
| `collection-timeline-*` | The pulse times, transmission IDs and reference point of the whole collection. |
| `manifest.json` | Every file with its size and SHA-256, and `"complete"`. |

The image is complex64, `[1, 3, 3]`. Read it and its description with NumPy:

```python
import json
import numpy as np

raw = "<repo>/examples/synthetic-aperture-radar/spotlight-sar/data/output/first-run/raw"
meta = json.load(open(f"{raw}/block-3-product-metadata.json"))
image = np.fromfile(f"{raw}/block-3-product-data.c64le", dtype="<c8").reshape(meta["shape"])
print(meta["complete"], meta["contributing_windows"], image.shape)
print(np.abs(image))
```

The metadata says `complete: true` and `contributing_windows: 8` (all pulses)
for block 3, and `complete: false` with 2, 4 and 6 windows for blocks 0 to 2.
The magnitude is largest at index `(1, 1)` of the 3 x 3 grid, the image
center, where the single target sits. How the image is formed and normalized
is in [SAR imaging](physics/sar-imaging.md); the file layouts follow
[the contracts](contracts.md).

PD and FMCW scenarios write `raw/` (the signal), `detections/` (the
range-Doppler map and CFAR tensors, with `frames.jsonl`, one line per block with
shape, axes and file names) and, with `output.incident`, `incident/`. Each of
these directories holds `manifest.json` with `"complete":true` after a clean
run, and `manifest.partial` with `"complete":false` after a run that faulted
or was stopped. The [examples page](examples.md) shows them.

## Next steps

- Change the scenario: copy the file, edit keys, and re-run `--validate`;
  `--set PATH=VALUE` edits a key from the command line.
- Run the other shipped scenarios: [examples](examples.md).
- Understand the chain from scenario to detections:
  [architecture](architecture.md).
- Drive a pulse-Doppler radar dwell by dwell from your own C++ program, without YAML:
  [embedding the simulator](simulator/embedded-interface.md).
- Write your own stage or model: [stage author guide](extending/stage-author-guide.md),
  [model author guide](extending/model-author-guide.md),
  [plug-in packaging](extending/plugin-packaging.md).
- Delete a run's output before re-running into the same directory: a writer
  refuses an existing `raw` directory.
