<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Container feeder

![Bow and starboard view of the container feeder](preview.png)

This fictional ship is a small gearless container feeder with its accommodation and bridge aft. It
does not reproduce any real ship. The hull is analytic: its waterline, section shapes and profile
were tuned to the form coefficients of the Series 60 hull family at a block coefficient of 0.60, with
a raked stem, no bulbous bow and a small transom above the water. The superstructure, hatch covers,
containers and fittings are simple solids.

| Particular | Value |
|---|---:|
| Overall length | 90.00 m |
| Waterline length | 86.03 m |
| Waterline beam | 13.20 m |
| Draft | 5.00 m |
| Moulded depth | 7.20 m |
| Height above the waterline (mast top) | 26.30 m |
| Displaced volume | 3405 m³ |
| Displacement in sea water | 3490 t |
| Block coefficient | 0.600 |
| Midship coefficient | 0.982 |
| Prismatic coefficient | 0.611 |
| Waterplane coefficient | 0.695 |
| Longitudinal centre of buoyancy | 1.5 % of the waterline length aft of its middle |
| KB, BM<sub>T</sub>, KM<sub>T</sub> | 2.73 m, 2.36 m, 5.09 m |

Its waterline is 6.5 beams long, a slender hull for which linear thin-ship (Michell) theory of the
Kelvin wake is a fair model. At 7 m/s and 9 m/s its Froude number is 0.24 and 0.31.

The origin is amidships on the rest waterline. The bow points along +X, port is +Y and up is +Z.
Only the hull crosses the waterline. Every part is a closed shell, so the mesh has no open edges;
parts that touch overlap slightly instead of sharing faces. The 37,398 triangles fall in six groups:

| Group | Triangles | Contents |
|---|---:|---|
| `hull` | 11,494 | hull, deck, bulwarks |
| `superstructure` | 336 | deckhouse, wheelhouse, bridge wings, funnel |
| `glass` | 1,140 | window panes, 25 mm proud of their walls |
| `deck_gear` | 660 | hatch covers, breakwater, windlasses, winches, lifeboat and its ramp |
| `mast` | 152 | masts, radar scanners, yard |
| `cargo` | 23,616 | containers and their corrugation |

The deck carries four bays of 40 ft containers and one bay of 20 ft containers, one, two or three
high, at ISO sizes (12.192 m or 6.058 m long, 2.438 m wide, 2.591 m standard or 2.896 m high cube).
Each container is its own box on 35 mm twistlocks. The walls a radar can see carry trapezoidal
corrugation, about 278 mm in pitch and 36 mm deep: the sides of the outer stacks, both ends of
every container, and the parts of inner sides that stand above a lower neighbour.

Use the [Wavefront OBJ](feeder.obj) directly. From the repository root, set `mesh.obj` to
`examples/simulation/assets/feeder/feeder.obj`. Keep the [MTL file](feeder.mtl) beside the OBJ for
colour in a mesh viewer. cuRF treats every group as a perfect electrical conductor unless the
scene gives a material catalog.
