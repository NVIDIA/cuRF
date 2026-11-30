<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# cuRF

cuRF is a CUDA library and simulator for radar signal processing and data generation.

- **Core SDK** provides GPU-accelerated radar operations on application-owned data,
  including pulse compression, range–Doppler processing, beamforming, detection, and SAR
  imaging. Use the checked C11/DLPack API or its C++20 wrappers.
- **Simulation** provides callable physics for radar scenes, waveforms, and returns. Run a scenario with
  `curf-run`, embed the C++20 simulator, or extend the runtime with plug-ins. The
  simulator calls Core SDK operations internally where it uses the same algorithms.

## Build and start

Build on Linux with CUDA Toolkit 13.x, GCC 13, CMake 3.30 or newer, and a supported
NVIDIA GPU. The [development container](docs/how-to/install/use-the-container.md)
provides the pinned source dependencies. Every source build requires MatX 1.1.0
(64-bit indices and `MATX_DISABLE_CUB_CACHE=ON`), CCCL 3.3.4, and spdlog,
including with Simulation disabled. CMake consumers of an installed
`cuRF::core`-only SDK need the CUDA Toolkit.

Build Simulation with `CURF_BUILD_SIMULATOR=ON` (the default). Set the option to `OFF`
for a build without the simulator runtime, CLI, and plug-ins. The callable simulation
libraries still build in that configuration. Use a separate build directory for each
configuration. The [build and install guide](docs/how-to/install/build-and-install.md)
covers both, including dependencies and GPU architecture selection.

- **Process data** with [your first GPU buffer](docs/how-to/core/pass-your-own-data.md).
- **Simulate a collection** with [your first scenario](docs/tutorials/simulation/first-scenario.md).

Browse the [documentation](docs/index.md) for tutorials, how-to guides, reference,
and explanations, or see the [component architecture](docs/explanation/components.md)
for the repository layout and build boundaries.

## Repository guides

- [Examples](examples/README.md)
- [Development container](container/README.md)
- [Testing](tests/README.md)
- [Contributing](CONTRIBUTING.md)

## Related projects

Interested in 5G/6G/RAN/Telecommunications simulation? Check out [Aerial Omniverse Digital Twin](https://github.com/NVIDIA/aerial-omniverse-digital-twin).

Looking for GPU-accelerated 5G RAN software? Check out [Aerial CUDA-Accelerated RAN](https://github.com/NVIDIA/aerial-cuda-accelerated-ran).

Need open-source, GPU-accelerated link-level simulation of wireless systems? Check out [Sionna](https://github.com/NVlabs/sionna).

Building real-time GPU signal processing for 5G/6G RAN? Check out [Aerial Framework](https://github.com/NVIDIA/aerial-framework).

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
  records in [its source inventory](examples/simulation/scenarios/maritime/wake-sar/study/reference_imagery/sources.json).
