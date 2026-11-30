<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Simulation source

The exported `cuRF::simulation` facade links `cuRF::radio` and
`cuRF::coordinates`. Use the [callable API map](../../docs/reference/api/callable-domains.md)
to select installed targets and headers, and the [component architecture](../../docs/explanation/components.md)
to choose an entry point.

| Source area | Responsibility |
| --- | --- |
| `radio`, `environment`, `contracts` | Radio math, environment interfaces, and shared Simulation contracts |
| `land`, `land_clutter`, `terrain` | Land reflectivity, statistical clutter, and procedural terrain |
| `ocean_surface`, `sea_clutter`, `wake` | Water surfaces, sea clutter, and vessel wake physics |
| `complex_scene`, `receiver_hw` | Mesh scattering and receiver effects |
| `builtin`, `detail` | Built-in integration and implementation support |

The internal physics cores back the [simulator runtime and plug-ins](../simulator).
The facade exposes the installed target and header boundary described in the API map.
