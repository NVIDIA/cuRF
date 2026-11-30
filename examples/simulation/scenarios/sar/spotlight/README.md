<!--
SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Spotlight SAR

See [SAR imaging models](../../../../../docs/explanation/simulation/physics/sar-imaging.md) for the formation models used here.

This example simulates and images spotlight SAR collections modeled on the [GOTCHA](https://www.sdms.afrl.af.mil/index.php?collection=gotcha) data collection performed by AFRL.

## Run the example

Set `SDK` to your Simulation install. From the checkout root:

```bash
E=examples/simulation/scenarios/sar/spotlight
OUT="$PWD/build/spotlight"
mkdir -p "$OUT"
plugin="$SDK/lib/curf/plugins/libcurf_simulation_plugin.so"
"$SDK/bin/curf-run" "$E/config/sar-fd-scenario.yaml" --plugin "$plugin" \
  --set "output.dir=$OUT/fd"
"$SDK/bin/curf-run" "$E/config/sar-fd-scenario.yaml" --plugin "$plugin" \
  --set "output.dir=$OUT/fd" --expand "$OUT/fd-pipeline.yaml"
```

The FD scenario uses `curf.simulation.sar.image` and writes a small complex
image through the Simulation block writer. Expect its peak at the scene
reference point. The [first scenario tutorial](../../../../../docs/tutorials/simulation/first-scenario.md)
shows how to inspect the image and metadata.

To compare with fast time, run `sar-td-scenario.yaml` into `$OUT/td`. Its expanded
pipeline uses `curf.simulation.sar.image_td` and a time-domain matched reference.
