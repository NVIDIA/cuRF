<!--
SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Simulate point targets with pulse-Doppler

Run `pd-scenario.yaml` to see how cuRF expands a Barker-13 point-target scene
into compression, range–Doppler, and CFAR stages. The scene is generated.

## Run the example

Set `SDK` to a Simulation-enabled install. From the checkout root:

```bash
E=examples/simulation/scenarios/pulse-doppler/point-target
OUT="$PWD/build/pd-point-target"
mkdir -p "$OUT"
plugins=()
for plugin in "$SDK"/lib/curf/plugins/*.so; do plugins+=(--plugin "$plugin"); done
"$SDK/bin/curf-run" "$E/config/pd-scenario.yaml" "${plugins[@]}" \
  --set "output.dir=$OUT/run"
"$SDK/bin/curf-run" "$E/config/pd-scenario.yaml" "${plugins[@]}" \
  --set "output.dir=$OUT/run" --expand "$OUT/pipeline.yaml"
```

Expect complex IQ in `run/raw/` and a range–Doppler map with detections in
`run/detections/`. Both output manifests should have `"complete": true`.
Open `pipeline.yaml` to see which models and ports the scenario selected.
Change one target's velocity and use a fresh output path to see its Doppler
coordinate change.

## Variations

| File | Study |
| --- | --- |
| [Array scenario](config/pd-array-scenario.yaml) | Add an eight-element receive array and a steered beam. Run with the same command and a fresh output path. |
| [Polarized pipeline](config/pd-polarized.yaml) | Bind circularly polarized TX and RX models and write raw IQ. |
| [Shared-scene pipeline](config/pd-fmcw-shared-scene.yaml) | Bind PD and FMCW chains to one scene. The [receiver variant](config/pd-fmcw-shared-scene-receiver.yaml) adds a receive-effect chain. |

For an authored pipeline, set each writer's absolute output path as described
in the [example catalog](../../../../../docs/how-to/examples/index.md#common-setup-for-curf-run-yaml-examples).
The [PD plug-in reference](../../../../../docs/reference/simulation/plugins/dsp_pc_rd.md)
describes the stages. Use the [embedded pulse-Doppler example](../../../../simulation-to-processing/pulse-doppler/README.md)
to pass simulator output to checked Processing calls.
