<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# receiver_hw

This directory contains the optional receiver hardware models for the time-domain receive chain:
`curf.receiver_hw.stc` (sensitivity time control), `curf.receiver_hw.filter` and
`curf.receiver_hw.adc`. It builds the plug-in `curf_receiver_hw_plugin`
(`<install-prefix>/lib/curf/plugins/libcurf_receiver_hw_plugin.so`, plug-in name
`curf.receiver_hw`) and the static library `curf_receiver_hw_core`. The build option
`CURF_BUILD_RECEIVER_HW` defaults to `ON`.

## Layout

- `src/`: the three models, their schemas, the filter design and their registration.
- `plugin_entry.cpp`: the plug-in entry point.

## Documentation

- [Plug-in page](../../../../docs/reference/simulation/plugins/receiver_hw.md)
- [Receiver hardware](../../../../docs/explanation/simulation/physics/receiver-hardware.md)
- [Model author guide](../../../../docs/how-to/simulation/plugins/write-a-model.md)
