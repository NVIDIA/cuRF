<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Independent CPHD metadata fixture

example-1.1.0.xml is the synthetic CPHD metadata example from
[Valkyrie Systems SARkit](https://github.com/ValkyrieSystems/sarkit/blob/main/data/example-cphd-1.1.0.xml),
retrieved 2026-11-17. Its MIT notice is retained in LICENSE.txt. It is test input only, never a
runtime dependency or scientific template used to manufacture real product metadata.

cphd_authoring_fixture.py reduces the array extents and generates independent native payloads.
Schema and cross-reader checks validate format interoperability, not physical consistency of
those synthetic zero-valued trajectory/timing fields.
