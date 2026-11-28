<!--
 SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 SPDX-License-Identifier: Apache-2.0

 -->

# Overview

This example simulates and images spotlight SAR collections modeled on the [GOTCHA](https://www.sdms.afrl.af.mil/index.php?collection=gotcha) data collection performed by AFRL.

The configs run with `curf-run` on the shared plugins:

| Config | Content |
| --- | --- |
| [`sar-fd.yaml`](config/sar-fd.yaml) | Stepped-frequency spotlight SAR from a generated linear path: LFM pulse, shared scene, receiver effects and the matched `curf.simulation.sar.image` raster. |
| [`sar-td.yaml`](config/sar-td.yaml) | The same collection in fast time, imaged by `curf.simulation.sar.image_td` with the TD matched reference. |
| [`sar-fd-scenario.yaml`](config/sar-fd-scenario.yaml), [`sar-td-scenario.yaml`](config/sar-td-scenario.yaml) | The two collections as short scenario files with one point target; each expands to the pipeline of the config above it. |

Both write every block's tensors, the final image and the matched reference through
`curf.simulation.io.block_writer` with its `reference` slot bound.
Replace `/REPLACE_WITH_FRESH_OUTPUT_PATH` with a new directory beneath
`data/output/` before running.
