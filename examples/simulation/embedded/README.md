<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Embedded simulator examples

C++ programs that embed `curf::Simulator`
([interface](../../../docs/how-to/simulation/embed-the-simulator.md)) and run one kind of scenario each,
with no YAML, no plug-in file and no `Session` code. Each program fills one
`sim::SimulatorConfig` in plain view in its `main.cpp`, calls `setup()`, runs two or three dwells
with `next_dwell()` and `execute()` (changing something between them where the scenario allows
it), prints a short table, checks its own output against physics it can compute by hand, and
exits with 1 when a check fails or a call is refused (printing the call, the status message and
`last_error()`). Every program links `cuRF::simulator` and uses logical CUDA device 0. The pulse-Doppler processing example also links `cuRF::core`.
`common/example.hpp` holds what they share, none of it configuration: reporting a refused call,
timing, reading a dwell back, and a host matched filter.

Every field these programs set is explained in the [configuration guide](../../../docs/reference/simulation/simulator-config.md).

| Example | What it covers | Run time | Needs OptiX |
|---|---|---|---|
| [closed-loop](closed-loop/README.md) | Pulse-Doppler closed loop: a ship's radar with a four-channel array tracks two aircraft on knots; phase code, beam, PRF and caller storage change between dwells | about 0.4 s | no |
| [sar](sar/README.md) | SAR in fast time and in stepped frequency, the collection description (`collection()`), and a backprojected image of three corner reflectors formed from it | about 1 s | no |
| [fmcw-mimo](fmcw-mimo/README.md) | 77 GHz FMCW with TDM-MIMO (two transmit antennas, four receive elements); range, velocity and angle of two targets | about 1 s | no |
| [bistatic](bistatic/README.md) | Bistatic pulse-Doppler: a tower transmitter, an airborne receiver whose knots are updated each dwell, per-side beams; range sum and bistatic Doppler | about 1 s | no |
| [land-clutter](land-clutter/README.md) | Land clutter under a moving helicopter, pulse-Doppler; clutter-to-noise ratio and the Doppler centroid as the beam turns | about 1 s | no |
| [motion-models](motion-models/README.md) | The built-in motion models (linear, constant-velocity and turning tracks, oscillation, sampled) with plain targets, and explicit staggered pulse times | about 1 s | no |
| [terrain-sar](terrain-sar/README.md) | Stepped-frequency SAR over generated terrain and vegetation | about 2 s | no |
| [sea-clutter](sea-clutter/README.md) | The ocean surface and sea clutter in pulse-Doppler (a coastal radar, a buoy) and in SAR | about 25 to 35 s | no |
| [meshes](meshes/README.md) | A physical-optics plate and a traced scene (a corner reflector, a car on the ground); measured RCS against theory | about 2 to 7 s | yes |
| [vessel-wake](vessel-wake/README.md) | A vessel's wake (film, bubbles, foam) darkening sea clutter in SAR, against the same sea without it | about 20 s | yes |
| [ship-motion](ship-motion/README.md) | A radar on a ship's mast and a reflector on another ship, both riding a sea-state-4 sea (seakeeping) | about 20 s | no |

Use the same CMake project for the [embedded pulse-Doppler Processing example](../../simulation-to-processing/pulse-doppler/README.md).
It shows how to pass a borrowed dwell to the checked API.

The run times are quick references from local runs on one NVIDIA H100, not benchmarks; expect
them to vary with the GPU, the CPU and other load on the machine. The sea, the wake and the seakeeping models are prepared again for every dwell after
the first (none of them can restart for a next collection), which costs seconds per dwell.

Most programs put the first dwell's world in the configuration (`SimulatorConfig::targets`,
`SimulatorConfig::beam` and the platforms' knots), so `setup()` prepares the dwell they run first
and the first `execute()` runs that pipeline as prepared; the update calls then change the scene
from the second dwell on ([the first dwell's targets and beam](../../../docs/reference/simulation/simulator-config.md#the-first-dwells-targets-and-beam)).

The programs that need OptiX (meshes, vessel wake) print a line that starts with
`skipped: built without the complex scene` and exit 0 when the SDK was built without it.

## Build and run

One CMake project builds every program. From the checkout root, set `SDK`
to the install prefix and `DEPS` to the dependency prefix. In the development
container, use `DEPS=/opt/curf/deps`. CMake needs both prefixes
([interface: building and linking](../../../docs/reference/simulation/embedded-dwells.md#building-and-linking)):

```bash
cmake -S examples/simulation/embedded -B build/example-embedded -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER=g++-13 \
  -DCMAKE_PREFIX_PATH="$SDK;$DEPS"
cmake --build build/example-embedded            # every program, or --target sar for one
build/example-embedded/sar
```

The program names are `embedded_simulator` (the closed loop), `pulse_doppler`, `sar`,
`fmcw_mimo`, `bistatic`, `land_clutter`, `motion_models`, `terrain_sar`, `sea_clutter`,
`meshes`, `vessel_wake` and `ship_motion`. Each uses logical CUDA device 0 in
the caller's current CUDA device mask. To select a different physical GPU,
set `CUDA_VISIBLE_DEVICES` before running the program. The
library prints `[curf] [info]` lines on stderr (one per pipeline build, for example); the
expected outputs in the READMEs leave them out.

## Tests

`simulator.installed.example` (the closed loop) and `simulator.installed.example.<program>` for
the other programs each build this project's one program against a copy of the installed SDK
without its plug-in directory and run it with `LD_LIBRARY_PATH` unset; a test fails when the
program exits nonzero. In a build without OptiX the tests of `meshes` and `vessel_wake` require
the skip line, and in a build with OptiX they reject it.
