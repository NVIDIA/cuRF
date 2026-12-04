<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Generic box truck

![Front and starboard view of the generic box truck](preview.png)

This fictional medium box truck is a ground-vehicle target for scatterer tables and mesh runs.
It does not reproduce any real vehicle. It is detailed where radar returns come from: corners,
cavities, periodic structure and small protrusions.

- **Cargo box:** side posts every 0.37 m, top and bottom rails, corner posts, roof bows, a front
  cap, floor cross-members every 0.3 m, two rear doors with a centre seam, hinges, lock rods and
  handles, tail and marker lights, and a rear underride bar.
- **Cab:** sloped windscreen with A-pillars and a visor, window and door frames, door handles,
  two steps per side, mirrors on arms, a slatted grille, headlight housings, a bumper with a
  step, a roof wind deflector and marker bar, and an exhaust stack with a heat shield.
- **Chassis:** C-channel frame rails with cross-members, axles, leaf springs, two differentials, a
  drive shaft, a strapped fuel tank, air tanks, battery and tool boxes, side underrun guards,
  wheel-well fenders and mudflaps.
- **Wheels:** six, each with tread grooves, sidewalls, a rim lip, a recessed hub dish with lug
  nuts and a bore.

| Particular | Value |
|---|---:|
| Overall length | 8.43 m |
| Overall width (over mirrors) | 3.12 m |
| Body width (over the side posts) | 2.58 m |
| Overall height | 3.63 m |
| Cargo box (length × width × height) | 5.55 m × 2.44 m × 2.50 m |
| Wheel diameter | 1.00 m |

The origin is on the ground under the middle of the truck. The front points along +X, left is
+Y and up is +Z; the wheels touch the plane z = 0. Every part is a closed shell, so the mesh has
no open edges; parts that touch overlap slightly instead of sharing faces. The 20,468 triangles
(0.57 MB) fall in four groups:

| Group | Triangles | Contents |
|---|---:|---|
| `body` | 1,696 | cargo box and its fittings, underride bar |
| `cab` | 756 | cab and its fittings, bumper, exhaust stack |
| `chassis` | 2,464 | frame, running gear, tanks and boxes, guards, fenders, mudflaps |
| `wheels` | 15,552 | six wheels |

Use the [Wavefront OBJ](generic-box-truck.obj) directly. From the repository root, set
`mesh.obj` to `examples/simulation/assets/generic-box-truck/generic-box-truck.obj`. Keep the
[MTL file](generic-box-truck.mtl) beside the OBJ for colour in a mesh viewer. cuRF treats every
group as a perfect electrical conductor unless the scene gives a material catalog.

## Scatterer table

[generic-box-truck-x-band-5deg.curfsct](generic-box-truck-x-band-5deg.curfsct) is a small
scatterer table of this truck for tests and the
[scatterer-table example](../../scenarios/pulse-doppler/scatterer-table/README.md). It was baked
at 10 GHz for bandwidths up to 20 MHz, over the full azimuth circle and elevations 0° to 60° in
5° bins, with three bounces, 0.5 m voxels and a −40 dB pruning floor (716 bins, 113,900
centers, 4.2 MB; about half the centers come from two- and three-bounce paths). Set `SDK` to
the installed Simulation SDK prefix:

```bash
"$SDK/bin/curf-bake-scatterers" --obj examples/simulation/assets/generic-box-truck/generic-box-truck.obj \
  --frequency-hz 1.0e10 --max-bandwidth-hz 2.0e7 --step-deg 5 \
  --azimuth-min-deg -180 --azimuth-span-deg 360 --elevation-min-deg 0 --elevation-max-deg 60 \
  --max-bounces 3 --voxel-size-m 0.5 --prune-floor-db -40 \
  --output examples/simulation/assets/generic-box-truck/generic-box-truck-x-band-5deg.curfsct
```

The voxels are far coarser than the default for 5° bins (about 4 cm), so the table keeps the
truck's extent and range profile but not its fluctuation within a bin. Bake a finer table for
studies.

A new bake gives the same bins and the same power in each bin (to about 1e-6 dB) but not the
same bytes: amplitudes differ at rounding level, a few centers settle in a neighbouring voxel,
and the file's metadata records the baker's settings.
