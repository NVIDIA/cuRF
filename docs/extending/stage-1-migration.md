<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Stage 1 source and build migration

Stage 1 reorganizes the native SDK. Scenario syntax, CLI options, registration identities,
record layouts, units and scientific operations are preserved. No standalone C11/DLPack API,
new algorithm, new scientific profile or Stage 2 capability is introduced.

## Includes and implementation ownership

The SDK now installs from one `include/curf` tree, including CUDA `.cuh` headers. Most old
include families move to their owning domain. Existing `contracts` compatibility includes and
aggregates remain; prefer the owning headers in new code. Rebuild external model
and stage plug-ins against the same installed SDK as the runner.

The table preserves the Stage 1 moves. A later cleanup removes the preliminary
DSP forwarding/algorithm headers and native SAR launch header from the installed SDK.
Use [checked processing or supported stage contracts](../api/callable-domains.md);
private algorithm headers live beside signal capability implementations.

| Previous include family | New include family |
| --- | --- |
| `curf/core/math.hpp` | `curf/coordinates/math.hpp` |
| `curf/core/sea_surface/*` | `curf/simulation/environment/sea_surface/*` |
| `curf/core/fd_sar_support.hpp` | `curf/simulation/sar/fd_sar_support.hpp` |
| `curf/contracts/interfaces.hpp`, `conventions.hpp`, `timeline_span.hpp` | `curf/simulation/interfaces.hpp`, `conventions.hpp`, `timeline_span.hpp` |
| `curf/contracts/stage.hpp` | `curf/simulator/stage.hpp` |
| `curf/radio/*` | `curf/simulation/radio/*`, with the individual exceptions below |
| `curf/radio/taper.hpp` | `curf/signal/taper.hpp` |
| `curf/radio/taper_schema.hpp` | `curf/simulator/config/taper_schema.hpp` |
| `curf/radio/record_json.hpp` | `curf/io/record_json.hpp` |
| `curf/dsp/*` | `curf/signal/dsp/*` |
| `curf/land_physics/*`, `curf/complex_scene/*` | `curf/simulation/land/*`, `curf/simulation/complex_scene/*` |
| `curf/config/*`, `curf/scenario/*`, `curf/runtime/*` | `curf/simulator/config/*`, `curf/simulator/scenario/*`, `curf/simulator/runtime/*` |
| `curf/scene/models.hpp` | `curf/simulator/scene/models.hpp` |

Shared contract identity, infrastructure and aggregation headers remain under `curf/contracts`.
Domain records and validation declarations are also available under their owning domain.
Namespaces are retained for compatibility even where their historic spelling differs from the
new directory. The exact per-file map is
[`stage-1-relocations.json`](stage-1-relocations.json). A string maps a direct move, a list records a split, and null records removed forwarding.
Mixed files are split:
land-clutter regions retain geometry in simulation and parse `Params` in a simulator adapter;
wake parameter values are separate from schemas; raw/product serialization and numerical
CUDA helpers are separate from lifecycle, binding and stage publication code.

The callable `curf/simulation/radio/receiver_effect.hpp` supplies checks. External effects
using the simulator's `ReceiverEffectBase` or `check_run_context` must additionally include
`curf/simulator/receiver_effect.hpp`. The model `RunContext`, `ExecCtx`, allocation leases,
stream ordering and prepared-resource ownership guarantees keep their meaning.

## CMake and installed extensions

`cuRF::coordinates`, `cuRF::signal`, `cuRF::io` and `cuRF::simulation` select callable
domains. `coordinates` propagates the shared contracts binary containing its phase/time
symbols. Existing `core`, `contracts`, `radio`, `dsp`, `taper`, `sar`, `validation`, `config`,
`scenario` and `runtime` targets retain their roles where applicable. `cuRF::simulation`
now names the callable domain facade; clients explicitly using the shipped model/stage
registration library use `cuRF::simulator_models` and its simulator header instead.

The simulator remains enabled by default. Disable it with
`-DCURF_BUILD_SIMULATOR=OFF -DCURF_BUILD_TESTS=OFF` for callable builds. The callable-only
package does not export runtime targets or the plug-in helper. Test external consumers using
`find_package` against the installed prefix; do not add build-tree include paths or rely on
private source headers. Keep an explicit CUDA architecture list and the pinned dependency,
compiler and ABI settings. Library/manifest ABI version numbers retain their established
meaning; this source migration does not promise compatibility with previously compiled
external plug-ins. Rebuild and validate each plug-in with the new SDK build identity.

The CLI is built directly from `tools/curf_run`; remove automation that configures or
addresses an `apps` forwarding target. The non-installed ocean diagnostic tools build under `tools/ocean_surface` instead of
`plugins/ocean_surface`; their example scripts follow that path. Installed execution remains
`bin/curf-run`, with
plug-ins under the installed `lib/curf/plugins` directory and the existing sealed loader
rules. Do not mix libraries from baseline and refactored installs.

See [native domains](../architecture/native-domains.md), [callable APIs](../api/callable-domains.md)
and [simulator workflows](../simulator/README.md). Validation and any remaining restrictions
are recorded separately; relocation alone does not qualify a scientific profile.
