<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# signal_io

This directory contains the two sink stages that write run data to disk:
`curf.signal_io.signal_writer` (received IQ and block metadata) and `curf.signal_io.detection_writer`
(range-Doppler map, power, noise estimate and detections with the map's physical axes). It builds
the plug-in `curf_signal_io_plugin`
(`<install-prefix>/lib/curf/plugins/libcurf_signal_io_plugin.so`, plug-in name
`curf.signal_io`). It builds no other library.

## Layout

- `src/`: the two stages (`signal_writer.cpp`, `detection_writer.cpp`) and the output-directory and
  file handling they share (`writer_support.hpp`).
- `plugin_entry.cpp`: the plug-in entry point.

## Documentation

- [Plug-in page](../../../../docs/reference/simulation/plugins/signal_io.md)
- [Contracts](../../../../docs/reference/simulation/contracts.md)
- [Getting started](../../../../docs/tutorials/simulation/first-scenario.md#read-what-it-writes): reading the output files.
