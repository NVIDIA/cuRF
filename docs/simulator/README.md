<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Optional native simulator

`CURF_BUILD_SIMULATOR=ON` builds configuration, scenario expansion, runtime composition and
execution, plug-in registration/adapters, and the thin `tools/curf_run` command. It is the
default configuration. `apps` no longer forwards application builds.

Scenario YAML, pipeline YAML, command options, model/stage registration IDs
and installed plug-in discovery retain their existing workflows. Schemas and factories live
in `src/simulator/plugins`; they call numerical code from the callable domains. The loader's
manifest, ownership, sealed discovery and library-loading checks remain in effect.

A C++ program can also give the pipeline and run-context documents as in-memory trees of SI
values (`ParamTree`, `Composition::configure`, `Session::configure`,
`RunContextOwner::from_params`), with no YAML processing, and register the simulation types
without a plug-in file through `ComposerOptions::builtins`.

A program that drives one radar dwell by dwell can instead link `cuRF::simulator` and use
`curf::Simulator` (`<curf/simulator/simulator.hpp>`): typed structs of SI values, updates
between dwells applied in place or by a rebuild, and each dwell's raw receive IQ in one buffer,
with no pipeline, Session or run-context code. It runs pulse-Doppler (monostatic or bistatic),
SAR in fast time or stepped frequency and FMCW, over point targets, land clutter, terrain, the
sea, meshes, vessel wakes and ships riding the sea, on logical CUDA device 0 (the
[interface](embedded-interface.md#what-it-is-for) gives each combination it supports); the
[embedded-simulator examples](../../examples/embedded-simulator/README.md) are complete
programs, one per kind of scenario, built against the installed SDK and run by
`simulator.installed.example` and `simulator.installed.example.<program>`.

- [Simulator architecture and execution](../architecture.md)
- [CLI reference](../cli-reference.md)
- [Scenario and pipeline reference](../scenario-reference.md)
- [Configuring a pipeline from code](pipeline-from-code.md)
- [Embedding the simulator (`curf::Simulator`)](embedded-interface.md)
- [Configuring curf::Simulator: every input explained](config-guide.md)
- [Model extensions](../extending/model-author-guide.md)
- [Stage extensions](../extending/stage-author-guide.md)
- [Installed plug-in packaging](../extending/plugin-packaging.md)
- [Stage 1 migration](../extending/stage-1-migration.md)

External plug-ins still use `curf_add_plugin` from the installed package, with their
existing registration names and scientific interfaces. Rebuild them against the reorganized
SDK and migrate include paths as documented. The callable-only package omits the runtime,
plug-in helper and CLI; it is not an execution environment for stage plug-ins.
