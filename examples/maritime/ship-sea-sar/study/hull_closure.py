# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The hull closure table, recomputed.

1. Parse v and f as load_obj does (fan-split polygons, negative indices resolved).
2. Weld vertices whose parsed double coordinates are bitwise equal.
3. Drop degenerate triangles (two welded indices equal) and count them.
4. An edge is an unordered pair of welded indices; open edges are used by exactly one
   triangle; edges used by more than two triangles are counted and reported.
Also reported: the unwelded, index-based count, the keel (minimum z of the vertices the
triangles use) and the triangle count after fan-splitting. The meshes are read in place.

    python hull_closure.py --output-dir DIR
    python hull_closure.py --smoke        # a closed and an open toy mesh, no assets
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
from ships import ObjMesh, load_obj
from ss0_common import ASSET_DIR, REFERENCE_DIR, Checks, markdown_table, write_outputs


def edge_counts(triangles: np.ndarray, vertex_count: int):
    """Open edges, edges used more than twice, and the edge count, of index triangles."""
    edges = np.concatenate([triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [2, 0]]])
    edges.sort(axis=1)
    keys = edges[:, 0].astype(np.int64) * np.int64(vertex_count) + edges[:, 1]
    _, counts = np.unique(keys, return_counts=True)
    return int(np.sum(counts == 1)), int(np.sum(counts > 2)), int(counts.size)


def closure(mesh: ObjMesh) -> dict:
    vertices, triangles = mesh.vertices, mesh.triangles
    bits = np.ascontiguousarray(vertices).view(np.uint64).reshape(-1, 3)
    _, first, welded_index = np.unique(bits, axis=0, return_index=True, return_inverse=True)
    welded = welded_index.ravel()[triangles]
    degenerate = (welded[:, 0] == welded[:, 1]) | (welded[:, 1] == welded[:, 2]) | (welded[:, 2] == welded[:, 0])
    open_edges, multiple, edges = edge_counts(welded[~degenerate], len(first))
    raw_degenerate = ((triangles[:, 0] == triangles[:, 1]) | (triangles[:, 1] == triangles[:, 2])
                      | (triangles[:, 2] == triangles[:, 0]))
    raw_open, raw_multiple, _ = edge_counts(triangles[~raw_degenerate], len(vertices))
    used = np.unique(triangles)
    return {"triangles": int(len(triangles)), "polygon_faces": mesh.polygon_faces, "vertices": int(len(vertices)),
            "welded_vertices": int(len(first)), "degenerate_triangles": int(degenerate.sum()),
            "open_edges": open_edges, "edges_used_more_than_twice": multiple, "edges": edges,
            "open_edges_unwelded": raw_open, "edges_used_more_than_twice_unwelded": raw_multiple,
            "keel_z_m": float(vertices[used, 2].min()), "top_z_m": float(vertices[used, 2].max())}


def expected_rows():
    with (REFERENCE_DIR / "hull_closure_expected.csv").open() as handle:
        return list(csv.DictReader(line for line in handle if not line.startswith("#")))


def evaluate(checks: Checks) -> list:
    results = []
    for row in expected_rows():
        path = ASSET_DIR / row["mesh"]
        measured = closure(load_obj(path))
        measured["mesh"] = row["mesh"]
        name = Path(row["mesh"]).stem
        expected = row["expected_open_edges"]
        if expected == "0":
            checks.check(f"{name}: 0 open edges (welded)", measured["open_edges"] == 0,
                         f"{measured['open_edges']}")
            checks.check(f"{name}: both definitions agree on 0", measured["open_edges_unwelded"] == 0,
                         f"unwelded {measured['open_edges_unwelded']}")
        elif expected == ">0":
            checks.check(f"{name}: open edges > 0 (refused)", measured["open_edges"] > 0, f"{measured['open_edges']}")
        if row["plan_keel_z_m"]:
            keel = float(row["plan_keel_z_m"])
            checks.check(f"{name}: keel {keel} +- {row['keel_tolerance_m']} m",
                         abs(measured["keel_z_m"] - keel) <= float(row["keel_tolerance_m"]),
                         f"{measured['keel_z_m']:.4f} m")
        if row["plan_open_edges"] or row["plan_triangles"]:
            checks.report(f"{name}: against the expected counts",
                          f"open {measured['open_edges']} (expected {row['plan_open_edges']}), "
                          f"unwelded {measured['open_edges_unwelded']}, triangles {measured['triangles']} "
                          f"(expected {row['plan_triangles']})")
        measured.update({"plan_open_edges": row["plan_open_edges"], "plan_triangles": row["plan_triangles"],
                         "plan_keel_z_m": row["plan_keel_z_m"], "role": row["role"]})
        results.append(measured)
    return results


def markdown(results) -> str:
    rows = [[Path(r["mesh"]).stem, f"{r['open_edges']:,}", f"{r['open_edges_unwelded']:,}", r["plan_open_edges"] or "-",
             f"{r['edges_used_more_than_twice']:,}", f"{r['degenerate_triangles']:,}", f"{r['keel_z_m']:.3f}",
             f"{r['triangles']:,}", r["plan_triangles"] or "-", f"{r['vertices']:,} / {r['welded_vertices']:,}"]
            for r in results]
    return "# Hull closure\n\n" + markdown_table(
        ["mesh", "open (welded)", "open (unwelded)", "expected open", "edges > 2 faces", "degenerate", "keel z (m)",
         "triangles", "expected triangles", "vertices / welded"], rows)


def smoke() -> int:
    checks = Checks("hull_closure")
    tetra = ObjMesh(np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1.0]]),
                    np.array([[0, 2, 1], [0, 1, 3], [1, 2, 3], [0, 3, 2]]), 4, [])
    checks.check("closed tetrahedron: 0 open edges", closure(tetra)["open_edges"] == 0)
    split = ObjMesh(np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1.0], [0, 0, 0]]),
                    np.array([[4, 2, 1], [0, 1, 3], [1, 2, 3], [0, 3, 2]]), 4, [])
    result = closure(split)
    checks.check("duplicated vertex: welded 0 open, unwelded 4 open",
                 result["open_edges"] == 0 and result["open_edges_unwelded"] == 4)
    open_mesh = ObjMesh(tetra.vertices, tetra.triangles[:3], 3, [])
    checks.check("one face removed: 3 open edges", closure(open_mesh)["open_edges"] == 3)
    return checks.finish()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--smoke", action="store_true")
    arguments = parser.parse_args()
    if arguments.smoke:
        return smoke()
    if arguments.output_dir is None:
        parser.error("--output-dir is required without --smoke")
    checks = Checks("hull_closure")
    results = evaluate(checks)
    status = checks.finish()
    write_outputs(arguments.output_dir, "hull_closure", markdown(results), results)
    return status


if __name__ == "__main__":
    sys.exit(main())
