<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# dsp_cluster

This directory contains the detection clustering stage `curf.dsp_cluster.detection_cluster`. It groups
the detections of one CFAR output with checked GPU DBSCAN and reports each cluster's members and
physical coordinates. It builds
the plug-in `curf_dsp_cluster_plugin`
(`<install-prefix>/lib/curf/plugins/libcurf_dsp_cluster_plugin.so`, plug-in name
`curf.dsp_cluster`).

## Layout

- `src/`: the stage (`stage_cluster.cu`).
- `plugin_entry.cpp`: the plug-in entry point.

## Documentation

- [Plug-in page](../../../../docs/reference/simulation/plugins/dsp_cluster.md)
- [Waveforms and processing](../../../../docs/explanation/simulation/physics/waveforms-and-processing.md)
- [Contracts](../../../../docs/reference/simulation/contracts.md)
