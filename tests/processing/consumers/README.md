<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# cuRF SDK regression consumers

These sources retain the C11, C++20 and CUDA-host integration checks and six synthetic SAR numerical workflow compositions formerly under examples. They are test fixtures, not installed public examples. The public example is now [CPHD image formation with autofocus](../../../examples/core/sar/README.md).

CURF_BUILD_CORE_TESTS builds these consumers under sdk-consumers and registers their existing CTest cases. Installed-SDK checks copy the sources to an independent directory and build/run against a relocated installation, preserving language, numerical and dependency-isolation coverage. The C/C++ CPHD consumers retain their explicit common-axis/midpoint policy for regression comparison; that legacy command-line spelling is not the public application interface.

The [SAR regression guide](sar/README.md) describes the six mathematical compositions, caller-owned state and bounded physical autofocus fixture. Data, buffers and graphs belong to each regression consumer. No Holoscan or private MatX development header is required.

The spectral consumers add rank-one real-range sizing/execution in strict C11 and an
independent-stage composition in ordinary C++20 and CUDA-host compilation, using
both precisions. They include public installed headers only and link the processing
target. Exhaustive DFT/physical-sign fixtures stay in the source test suite.
The optional MatX consumer separately covers native/mixed producers and changing
borrowed coefficients during fixed-signature spectral replay.
