<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Native callable domains

The native implementation separates reusable calculations and formats from the optional
simulator. Stage 1 changes ownership and dependency boundaries; scenario syntax, registration
names, scientific formulas, record layouts and command-line workflows retain their meaning.

| Ownership | Public headers | Implementation |
| --- | --- | --- |
| Shared storage, streams, completion, status, RNG and SDK metadata | `curf/core`, `curf/sdk`, shared contract identity | `src/common` |
| Epochs, frames, axes, grids, arrays and phase/time relationships | `curf/coordinates` | `src/coordinates` |
| DSP, windows, FMCW packing/combining and SAR formation/transform math | `curf/signal` | `src/signal` |
| Record metadata, raw directory format, signal and detection products | `curf/io` | `src/io` |
| Physical records/interfaces, waveforms, antennas, motion, propagation, synthesis, receiver and environment physics | `curf/simulation` | `src/simulation` |
| Configuration, schemas, scenarios, registration, scheduling, stage publication, loading and application lifecycle | `curf/simulator` | `src/simulator` |

```mermaid
flowchart TB
  CLI[tools/curf_run] --> Simulator[Optional simulator: config, scenario, runtime, adapters]
  Simulator --> Signal[Signal]
  Simulator --> IO[I/O]
  Simulator --> Simulation[Simulation]
  Signal --> Coordinates[Coordinates]
  IO --> Signal
  IO --> Simulation
  Simulation --> Coordinates
  Coordinates --> Shared[Shared storage and contract infrastructure]
  Signal --> Shared
  Simulation --> Shared
```

The diagram describes source ownership, not a requirement for one binary per box. The
`cuRF::coordinates`, `cuRF::signal` and `cuRF::simulation` targets are convenient
facades. Existing binary names and useful fine-grained targets remain. In particular,
phase/time definitions live in the shared contracts binary, and `coordinates` propagates
that dependency so installed consumers can link these helpers with just its target.
The contracts binary also retains shared interface anchors and domain record validators.

Callable headers and numerical sources do not include simulator headers. Simulator adapters
name their callable implementation include roots explicitly; there is no global helper that
adds a reverse include path. Private numerical kernel headers remain private implementation
interfaces. Their adapter translation units retain the original CUDA arithmetic flags and
launch order. Moving a kernel does not imply a new installed model factory or scientific
profile.

Mixed units are split by responsibility. Land-clutter configuration parsing lives in the
simulator; shape validation, geometry and lattice enumeration live in simulation. Wake value
records are separate from the wake parameter schema. Antenna field evaluation, RCS geometry,
waveform/receiver/synthesis kernels, cache geometry and hardware kernels live with simulation;
resource preparation, registration and scheduling remain adapters. SAR ZOH mapping and image
formation belong to signal. Raw and product serializers own format operations in I/O; stages
adapt exact input contracts and supply upstream descriptions, host copies and publication
policy. Scenario keys such as `file_limit_bytes` and `metadata_limit_bytes` remain unchanged.

Build callable libraries without orchestration using:

```sh
cmake -S . -B build/callable \
  -DCURF_BUILD_SIMULATOR=OFF -DCURF_BUILD_TESTS=OFF \
  -DCURF_CUDA_ARCHITECTURES='<explicit architectures>' \
  -DCMAKE_PREFIX_PATH='<dependency prefixes>'
cmake --build build/callable --parallel 2
cmake --install build/callable --prefix '<SDK prefix>'
```

CUDA and the pinned dependency versions remain required. The native simulator regression suites need
the simulator; focused processing tests can run with it disabled. See [callable SAR](../processing/sar.md); standalone installed-domain consumers are under `tests/processing/consumers`.
The installed callable package does not export a runtime target. See the
[migration guide](../extending/stage-1-migration.md), [callable API map](../api/callable-domains.md)
and [simulator guide](../simulator/README.md).
