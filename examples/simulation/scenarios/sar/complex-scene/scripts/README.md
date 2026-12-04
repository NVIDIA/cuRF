<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Scripts

## `ship_motion_review.py`: a ship-motion review scene

Writes a scene with the tug, a static copy and a moving copy, runs it, and renders the finished
run. Set `SDK` to the installed Simulation SDK prefix and run from the checkout root:

```bash
S=examples/simulation/scenarios/sar/complex-scene
run=$S/data/output/ship-motion-$(date +%Y%m%dT%H%M%S)
python3 $S/scripts/ship_motion_review.py write "$run" "$run/scene.yaml"
plugins=()
for plugin in "$SDK"/lib/curf/plugins/*.so; do plugins+=(--plugin "$plugin"); done
"$SDK/bin/curf-run" "$run/scene.yaml" "${plugins[@]}" > "$run/stdout.log" 2> "$run/stderr.log"
python3 $S/scripts/ship_motion_review.py render "$run" "$run/scene.yaml"
```

`write` creates the run directory and takes an optional OBJ file, then a material map and a
material catalog: `write <run-dir> <config-out> [<obj> [<material-map> <materials>]]`. `<obj>`
defaults to the tug's OBJ file. Without a material map and a material catalog the mesh is a
perfect conductor. The written config holds the absolute path of `<run-dir>/image`, where the
run writes its image, so do not override the writer's output directory. `render` writes
`<run-dir>/review.png`. The geometry and the outputs are described in the script's docstring.
