# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Collect the Kelvin study's JSON results into markdown tables (report.md in the run directory).

    python kelvin_report.py --run RUN
"""

from __future__ import annotations

import argparse
import json
import math

import w0_common as wc

f = wc.fmt


def load(d, name):
    p = d / f"{name}.json"
    return json.loads(p.read_text()) if p.exists() else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    d = wc.OUTPUT_ROOT / ap.parse_args().run
    out = []
    prot = load(d, "protocol")
    a4 = load(d, "a4") or {}
    if prot:
        rows = []
        for k, v in prot.items():
            e = v["error_vs_reference"]
            last = v["history"][-2:] if v["history"] else []
            rows.append([k.replace("|", " "), f"{v['Fn']:.3f}", f"{v['chosen'][0]} x {v['chosen'][1]}",
                         "yes" if v["capped"] else "", f(e.get("A1", e.get("A1_vs_finest")), 2),
                         f(e.get("A2"), 2), f(e.get("A3", e.get("A3_vs_finest")), 2), f(v["f_drop"], 3),
                         f(a4.get(k, {}).get("chosen_dt"), 3), f(a4.get(k, {}).get("err_vs_steady"), 2),
                         f(a4.get(k, {}).get("alias_free_dt"), 3)])
        out.append("## Panel and time-step convergence\n")
        out.append(wc.markdown_table(["case (hull U k_max)", "Fn", "Nx x Nz", "capped", "A1 err", "A2 err",
                                      "A3 err (deg)", "f_drop", "dt (s)", "A4 err", "alias-free dt"], rows))
    for name in ("k1", "k2", "k3", "k5", "k6", "k8", "k4", "spectral_validate", "frozen", "rule"):
        v = load(d, name)
        if v is not None:
            out.append(f"\n## {name}\n\n```json\n{json.dumps(v, indent=1, default=str)[:6000]}\n```")
    (d / "report.md").write_text("\n".join(out) + "\n")
    print("\n".join(out)[:20000])


if __name__ == "__main__":
    main()
