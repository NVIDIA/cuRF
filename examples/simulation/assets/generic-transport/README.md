<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Generic transport

![Nose and starboard view of the generic transport](preview.png)

This fictional twin-engine transport is an aircraft target for scatterer tables and mesh runs.
It does not reproduce any real aircraft. It is detailed where radar returns come from: cavities,
slots, corners and small protrusions on smooth curved skin.

- **Fuselage:** a fine lofted section (96 × 96) with an upswept tail, raised frames around the
  cabin windows and three doors per side, cockpit windscreen posts and header, pitot probes and
  blade antennas above and below.
- **Wing:** straight and shoulder-mounted, with a wing-body fairing, flaps and ailerons behind
  slots, three flap-track fairings per side and tip fittings.
- **Engines:** each nacelle opens into a 1.6 m inlet cavity ending in a fan face with a spinner
  and 18 blades, and into a 1.0 m exhaust cavity ending in a turbine face; pylons hold them
  under the wing.
- **Tail:** fin with a rudder behind a slot and a dorsal fillet, tailplane with elevators behind
  slots, and an APU exhaust cavity in the tail cone.
- **Underside:** main-gear sponsons with door seams, nose-gear doors and a ramp hinge line.

| Particular | Value |
|---|---:|
| Overall length (with pitot probes) | 31.10 m |
| Wing span | 29.12 m |
| Fuselage diameter | 3.90 m |
| Height (fuselage bottom to fin tip) | 9.19 m |
| Nacelle inlet diameter (inner) | 1.32 m |
| Inlet cavity depth (lip to fan face) | 1.58 m |
| Exhaust cavity (diameter × depth) | 0.90 m × 1.00 m |

The origin is on the fuselage axis, near mid-length. The nose points along +X, port is +Y and up
is +Z. Every part is a closed shell, so the mesh has no open edges; parts that touch overlap
slightly instead of sharing faces, and each cavity is part of its nacelle's closed shell. The
33,776 triangles (1.0 MB) fall in five groups:

| Group | Triangles | Contents |
|---|---:|---|
| `fuselage` | 25,520 | fuselage, window and door frames, windscreen posts, probes, antennas |
| `wing` | 2,248 | wing, flaps, ailerons, flap-track fairings, wing-body fairing |
| `tail` | 872 | fin, rudder, dorsal fillet, tailplane, elevators, APU exhaust |
| `nacelle` | 4,608 | two nacelles with inlet and exhaust cavities, fan faces, spinners, blades, pylons |
| `gear` | 528 | main-gear sponsons, door seams, nose-gear doors, ramp hinge line |

Use the [Wavefront OBJ](generic-transport.obj) directly. From the repository root, set
`mesh.obj` to `examples/simulation/assets/generic-transport/generic-transport.obj`. Keep the
[MTL file](generic-transport.mtl) beside the OBJ for colour in a mesh viewer. cuRF treats every
group as a perfect electrical conductor unless the scene gives a material catalog.
