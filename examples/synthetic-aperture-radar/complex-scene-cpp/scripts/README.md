<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Scripts

## `ship_motion_review.py`: a ship-motion review scene

Writes a scene with the tug, a static
copy and a moving copy, and renders the finished run:

```bash
python examples/synthetic-aperture-radar/complex-scene-cpp/scripts/ship_motion_review.py \
  write <run-dir> <config-out> [<obj> [<material-map> <materials>]]
python examples/synthetic-aperture-radar/complex-scene-cpp/scripts/ship_motion_review.py \
  render <run-dir> <config>
```

`<obj>` defaults to the tug's OBJ file. Without a material map and a material catalog the mesh
is a perfect conductor. Run the written config with `curf-run` from the repository root
between the two steps, as the
[example](../README.md) runs its configs. The geometry and the outputs are described in the
script's docstring.
