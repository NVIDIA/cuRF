<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Meshes: a physical-optics plate and a traced scene

An X-band instrumentation radar on a 10 m mast looks at a calibration range: a flat plate
scattered by physical optics (`MeshMethod::po`) and one traced scene
(`SimulatorConfig::mesh_scene`) of a corner reflector and a car driving over a strip of ground,
traced together with up to three bounces. The program measures the plate's and the corner's RCS
from the IQ and compares them with their textbook values. Every mesh is a procedural shape: no
file is read. One of the [embedded simulator examples](../README.md) (program `meshes`).

**Needs a build with the complex scene (OptiX).** Without it `setup()` refuses the meshes with
`not_supported` at `meshes`; the program then prints a line that starts with
`skipped: built without the complex scene` and exits 0.

## What it shows

- **The radar.** 10 GHz, 10 W peak, an LFM pulse of 1 µs and 50 MHz (3 m in range) sampled at
  200 MHz (0.75 m per sample), 32 pulses at 10 kHz, 680 samples from 0.8 µs (echoes starting from
  120 to 630 m). A wide horn: an isotropic pattern with a gain of 100 (20 dB) on transmit and
  receive, so the radar equation needs no beam pattern. The mast is a linear motion model without
  velocity at (0, 0, 10) m.
- **The plate** (`meshes[0]`): a 1 m square on a pole at (−20, 200, 10) m, turned to face the
  radar (`attitude`), physical optics with tiles of 0.25 m.
- **The traced scene** (`MeshMethod::scene` on three meshes, `mesh_scene` with tiles of 0.5 m,
  three bounces, 16,384 path slots per pulse and 65,536 launch nodes):
  - a square trihedral of 0.5 m edges, its apex on a 1 m post at (20, 300, 1) m, its boresight
    (1, 1, 1)/√3 turned to the radar;
  - a car, a 4.5 × 1.8 × 1.5 m box sitting on the ground, driving toward the radar at 10 m/s from
    420 m (its own linear motion, `velocity_m_s`);
  - the ground under the car, a 20 × 60 m plate at z = 0.
- **Dwells.** The radar looks every second (`execute(start)`); every dwell is a pipeline built
  for it (no complex-scene model can restart), and the car's motion continues from the first
  dwell's start.
- **What the program measures.** The RCS from the matched-filter peak at each reflector's range:
  echo power = |peak|² / E² − noise / E (E the replica's energy), σ = echo power × (4π)³ R⁴ /
  (P G² λ²). The theory: a plate at normal incidence 4π A² / λ² (41.5 dBsm), a square trihedral
  on its boresight 12π a⁴ / λ² (34.2 dBsm). And the range of the car's strongest echo next to the
  range of its front face at mid-dwell.
- **Self-check.** In every dwell the plate's RCS within 1 dB of theory, the corner's within
  2 dB, and the car's echo within 1.5 m (two samples) of its front face. A failed check prints
  what failed, and the program exits 1.

## Run

```bash
build/example-embedded/meshes
```

(Building: see the [index](../README.md#build-and-run).) It takes about 6 s.

## Expected output

From a Release build with OptiX; times vary,
the other values are the same on every run.

```text
setup: 1299.3 ms
dwell  start_ms  shape           execute_ms  mean_power_W  noise_W   plate_RCS_dBsm (theory)  corner_RCS_dBsm (theory)  car_range_m (front face)
    0       0.0  [1, 32, 680]       163.3     1.978e-07  2.40e-12            41.3 (  41.5)             34.3 (  34.2)        418.2 (  417.8)
    1    1000.0  [1, 32, 680]       197.5     1.702e-07  2.40e-12            41.3 (  41.5)             34.3 (  34.2)        407.7 (  407.8)
    2    2000.0  [1, 32, 680]       407.2     1.458e-07  2.40e-12            41.3 (  41.5)             34.3 (  34.2)        398.0 (  397.8)
every dwell passed its checks
```

In a build without OptiX:

```text
skipped: built without the complex scene (meshes: meshes need the complex scene, which this build lacks (it was built without the OptiX headers))
```

How to read it:

- **`execute_ms`.** The first dwell runs the pipeline `setup()` prepared; the later ones are
  rebuilt, which tiles the meshes, builds the ray tracer and discovers the scene's paths again
  (0.2 to 2 s here, depending on what else the GPU ran; mostly the ground plate's discovery).
- **RCS.** The plate comes out 0.2 dB under 4π A² / λ² and the corner within 0.1 dB of its
  boresight value: the PO plate and the traced triple bounce are what the formulas assume.
- **The car.** It closes 10 m per second; its strongest echo is the front face and its bounce off
  the ground, at the front face's range.

## What to change first

- **Your own geometry.** `MeshSource::obj` names a Wavefront OBJ file (with `materials` and a
  `material_map` for non-metallic faces); the file must stay unchanged while the Simulator uses it.
- **Mechanisms.** `MeshMethod::sbr` traces one mesh by itself; `mesh_scene` traces several
  together, and with `MeshSurface::terrain` or `sea` bounces off the terrain or the sea.
- **Diffuse scattering.** `MeshScattering::diffuse` adds rough-surface points to every tile.
- **Device memory.** The tracer, tiles and path slots count against
  `advanced.device_memory_budget_bytes` (2 GiB here).
