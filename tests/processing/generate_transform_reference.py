# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Regenerate independent WGS84 reference triples and ENU axes using SARkit 1.12.0."""

from pathlib import Path

import sarkit.wgs84 as wgs84

rows = []
for latitude, longitude, height in [(0, 0, 0), (37, -122, 100), (-45, 180, -500), (90, 73, 0)]:
    anchor = [latitude, longitude, height]
    values = anchor + list(wgs84.geodetic_to_cartesian(anchor))
    for axis in [wgs84.east, wgs84.north, wgs84.up]:
        values.extend(axis(anchor))
    rows.append(" ".join(format(float(value), ".17g") for value in values))
Path(__file__).with_name("transform_reference.txt").write_text("\n".join(rows) + "\n")
