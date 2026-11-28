<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# cuRF C++ SDK

cuRF 0.1.0 is a C++20/CUDA radar simulation and processing SDK. The SDK ABI major
is 1, and the plug-in manifest ABI major is 2. A scenario or pipeline file is composed into a chain of stages
and models, loaded from plug-ins, and run on the GPU by the `curf-run` command. Pulse-Doppler
(PD), FMCW and SAR scenarios run through the same stages. The build requires CMake 3.30 or newer,
GCC 13, CUDA Toolkit 13, MatX 1.1.0 and CCCL 3.3.4.

## Layout

- `include/curf/`: installed headers for coordinates, signal, I/O, simulation, and optional simulator interfaces; shared infrastructure remains under `core/` and `sdk/`.
- `src/common/`: storage, streams, status, RNG, SDK metadata and validation infrastructure.
- `src/coordinates/`: phase/time calculations and coordinate relationships.
- `src/signal/`: DSP, tapers, FMCW packing/combining, and SAR image/transform math.
- `src/io/`: record serialization and directory/raw/product writers.
- `src/simulation/`: scenes, motion, waveform/antenna/propagation calculations, synthesis, receiver effects, land/sea/terrain/wake and mesh physics.
- `src/simulator/{config,scenario,runtime,plugins}/`: optional configuration, scenario expansion, execution, registration and stage/model adapters.
- `tools/curf_run/`: the thin `curf-run` command, built directly.
- `cmake/`: toolchain checks, package exports and `curf_add_plugin`.
- `tests/`: unit and integration checks ([testing guide](tests/README.md)).
- `examples/`: scenarios, pipelines and external plug-ins ([examples guide](docs/examples.md)).
- `container/`: development image and helper ([container guide](container/README.md)).
- `skills/`: skills for coding agents that work with the simulator, installed under `share/curf/skills/` ([skills index](skills/README.md)).
- `docs/`: [callable architecture](docs/architecture/native-domains.md), API, simulator and physics documentation.

Callable libraries build with `-DCURF_BUILD_SIMULATOR=OFF -DCURF_BUILD_TESTS=OFF`.
The bounded C11/DLPack SAR and CPHD additions are described in [callable SAR](docs/processing/sar.md).
The [processing guide](docs/processing/README.md) maps the checked APIs and their
numerical contracts. The [bounded SAR source profile](docs/processing/source-release.md)
describes the build inputs, supported workloads, and qualification limits.

## Documentation

- [Documentation index](docs/README.md)
- [Getting started](docs/getting-started.md): build, install and run one scenario.
- [Architecture](docs/architecture.md)
- [Conventions](docs/conventions.md)
- [Scenario and pipeline reference](docs/scenario-reference.md)
- [Command-line reference](docs/cli-reference.md)
- [Plug-in packaging](docs/extending/plugin-packaging.md)

## Build and test

In the development container (see [container/README.md](container/README.md)):

```bash
cmake -S . -B build/dev -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_PREFIX_PATH=/opt/curf/deps -DCMAKE_INSTALL_PREFIX="$PWD/build/install" \
  -DCURF_CUDA_ARCHITECTURES=90
cmake --build build/dev
cmake --install build/dev
ctest --test-dir build/dev -R '^core\.' --output-on-failure
```

Set `CURF_CUDA_ARCHITECTURES` to the GPU you run on. [Getting started](docs/getting-started.md)
covers a build outside the container and the first scenario run.

## License

cuRF is licensed under [Apache 2.0](LICENSE). Required dependency notices are retained
in [NOTICE](NOTICE) and `third_party/`.

Additional license disclosures:

- DLPack is distributed under Apache 2.0; see [the DLPack license](third_party/dlpack/LICENSE).
- SAR backprojection originated in an NVIDIA-owned project that used CuPy for
  GPU computation. NVIDIA authored the backprojection code independently of
  CuPy's open-source implementation.
- The FMCW [complex product](src/signal/fmcw/privatekernels.cuh) and shared
  [scaled complex quotient](src/signal/detail/curf_internal/spectrum_output.cuh)
  adapt CuPy 13.6.0 source under [Apache 2.0](LICENSE). Both files retain the
  upstream attribution.
- The SARkit CPHD test fixture is distributed under the MIT License; see
  [the SARkit fixture license](tests/processing/fixtures/cphd/LICENSE.txt).
- The ship-wake reference imagery retains CC BY 4.0 attribution and modification
  records in [its source inventory](examples/maritime/wake-sar/reference_imagery/sources.json).
