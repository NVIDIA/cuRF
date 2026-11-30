<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Tug

![Bow and starboard view of the tug](preview.png)

This small, stylised 30 m harbor tug is the light ship mesh of the examples and tests. It is a
simpler and less realistic ship than the [container feeder](../feeder/README.md): a round, beamy
hull under a large wheelhouse and funnel, with few fittings and no glass or cargo. Its 16,000
triangles make scenes quick to build and trace, so it suits fast runs, small scenes and tests. For
realistic maritime scenes, use the feeder.

| Particular | Value |
|---|---:|
| Overall length | 30.00 m |
| Overall beam | 15.50 m |
| Waterline length | 24.36 m |
| Waterline beam | 12.14 m |
| Draft | 3.00 m |
| Height above the waterline (funnel top) | 21.00 m |
| Displaced volume | 551 m³ |
| Displacement in sea water | 565 t |

Its waterline is only twice as long as it is wide, so linear thin-ship (Michell) theory of the
Kelvin wake describes it less well than it describes the slender feeder.

The origin is amidships on the rest waterline. The bow points along +X, port is +Y and up is +Z.
The mesh is one closed shell with no open edges, in one group, `hull`.

The complex-scene examples, their ship-motion review and the tests sized for a 30 m ship
use this mesh. Use the [Wavefront OBJ](boat.obj) directly. From the repository root, set
`mesh.obj` to `examples/simulation/assets/boat/boat.obj`. Keep the [MTL file](boat.mtl) beside the
OBJ for colour in a mesh viewer. cuRF treats the hull as a perfect electrical conductor unless
the scene gives a material catalog.
