# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Summarize one native image-formation process from an Nsight Systems SQLite export."""

import argparse
import csv
import pathlib
import sqlite3
import sys

STAGES = (
    "CPHD metadata",
    "Image setup and geometry",
    "CPHD signal read",
    "Range compression",
    "Auxiliary formation",
    "PGA",
    "Phase transfer and application",
    "Product formation",
    "Export",
)


def summarize(database):
    """Attribute kernels by launch correlation, rather than projected range duration.

    Kernel sums exclude copies, allocation, host gaps and GPU work launched outside a named stage.
    Host times include any incidental waits and first-use initialization inside that stage.
    Allocation counts are API requests, not backing allocation counts or retained bytes.
    """
    if not database.is_file():
        raise ValueError(f"Missing Nsight Systems SQLite export: {database}")
    with sqlite3.connect(database.resolve().as_uri() + "?mode=ro", uri=True) as connection:
        processes = connection.execute(
            "SELECT COUNT(DISTINCT globalPid) FROM CUPTI_ACTIVITY_KIND_KERNEL"
        ).fetchone()[0]
        if processes != 1:
            raise ValueError("Expected one GPU process in the workflow report")
        unmatched = connection.execute(
            "SELECT COUNT(*) FROM CUPTI_ACTIVITY_KIND_KERNEL k WHERE NOT EXISTS "
            "(SELECT 1 FROM CUPTI_ACTIVITY_KIND_RUNTIME r "
            "WHERE r.correlationId = k.correlationId)"
        ).fetchone()[0]
        if unmatched:
            raise ValueError("Missing kernel launch correlations; use --cuda-trace-all-apis=true")
        ranges = connection.execute(
            "SELECT text, start, end, globalTid FROM NVTX_EVENTS "
            "WHERE end IS NOT NULL ORDER BY start"
        )
        writer = csv.writer(sys.stdout)
        writer.writerow(("stage", "host_ms", "kernels", "kernel_sum_ms", "allocation_requests"))
        seen = set()
        for label, start, end, thread in ranges:
            if label not in STAGES:
                continue
            kernels, duration = connection.execute(
                "SELECT COUNT(*), COALESCE(SUM(k.end - k.start), 0) "
                "FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN CUPTI_ACTIVITY_KIND_RUNTIME r "
                "USING(correlationId) WHERE r.start >= ? AND r.start < ? AND r.globalTid = ?",
                (start, end, thread),
            ).fetchone()
            allocations = connection.execute(
                "SELECT COUNT(*) FROM CUPTI_ACTIVITY_KIND_RUNTIME r JOIN StringIds s "
                "ON s.id = r.nameId WHERE r.start >= ? AND r.start < ? AND r.globalTid = ? "
                "AND (s.value LIKE 'cudaMalloc%' OR s.value LIKE 'cuMemAlloc%')",
                (start, end, thread),
            ).fetchone()[0]
            writer.writerow((label, (end - start) / 1e6, kernels, duration / 1e6, allocations))
            seen.add(label)
        if seen != set(STAGES):
            raise ValueError(f"Missing workflow stages: {sorted(set(STAGES) - seen)}")


def main():
    """Run the workflow profile qualification."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("database", type=pathlib.Path)
    args = parser.parse_args()
    summarize(args.database)


if __name__ == "__main__":
    main()
