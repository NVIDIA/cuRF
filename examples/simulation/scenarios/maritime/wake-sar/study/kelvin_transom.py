# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Report only: how the transom (the stern step in half-breadth) enters the panel sources, and
whether it drives the N_x convergence. No method or fixed number changes.

For the parabolic Wigley (control), the Wigley truncated at x = -L/4 (a hull with a transom,
reference/transom_wigley_michell.json) and the review hull (the feeder):
 (a) stern geometry from the half-breadth: Y at the grid edge x_min and just inside it, the
     transom beam, draft and area; the panel set's net source sum_ij m_ij against sum |m_ij|
     (the panel differences telescope to Y(x_max) - Y(x_min) per section, so a step that the edge
     sample does not see becomes a net source or sink), and the first panels' strengths;
 (b) R (unlimited band and k_max = pi/2, N_z = 128; the step diagnostic at pi/2) against N_x with the observed order
     p = log2(d_n / d_{n+1}); the far-field amplitude |A| at theta = 0 and theta_c against N_x;
     the protocol's A2 change for each x-halving; and a diagnostic: R with the step represented
     as a line source at x_min (the step's own Kochin term, (U / 2 pi) int Y_T exp(K z) dz
     exp(-i K x_min cos theta), added to the panels), to separate the step from the smooth hull;
 (c) the transom Froude number Fn_T = U / sqrt(g T_transom) at the review speeds.

 (d) the validity rule's transom (kelvin_a8.validity_of): A_T / A_M of the section just forward
     of the aftmost waterline point, a transom when it is at least 0.05.

The feeder has no transom by (d): its waterline closes on a narrow sternpost and its transom lies
above the waterline. For it (a)-(c) describe the
aft end of the panel grid, and (b) is reported as a second control. The transom findings quoted
for three earlier review hulls came from meshes that are not distributed.

    python kelvin_transom.py --run RUN
"""

from __future__ import annotations

import argparse
import json
import math

import kelvin_a8 as ka8
import kelvin_steady as ks
import numpy as np
import w0_common as wc

_WIGLEY_SPEEDS = [fn * math.sqrt(wc.G * 100.0) for fn in (0.2, 0.3)]
HULLS = {"wigley": _WIGLEY_SPEEDS, "wigley_trunc": _WIGLEY_SPEEDS,
         **{name: list(speeds) for name, speeds in wc.REVIEW_SPEEDS.items()}}
NX = (16, 32, 64, 128, 256, 512)


def stern_geometry(h):
    z = -(np.arange(400) + 0.5) * h.T / 400
    eps = 1e-3 * h.L
    y_edge = h.half_breadth(np.full_like(z, h.x_min), z)
    y_in = h.half_breadth(np.full_like(z, h.x_min + eps), z)
    y_in2 = h.half_breadth(np.full_like(z, h.x_min + 0.01 * h.L), z)
    wet = y_in > 1e-3 * h.B
    T_T = float(-z[wet].min()) if np.any(wet) else 0.0
    return {"Y_edge_max_m": float(y_edge.max()), "Y_inside_max_m": float(y_in.max()),
            "transom_beam_m": float(2 * y_in.max()), "transom_draft_m": T_T,
            "transom_area_m2": float(np.sum(2 * y_in) * h.T / 400),
            "beam_at_1pct_L_m": float(2 * y_in2.max()), "B_m": h.B, "T_m": h.T}, z, y_in


def step_kochin(h, z, yT, U, K, q):
    """(U / 2 pi) int Y_T(z) exp(K z) dz exp(-i q x_min): the step as a line source at x_min."""
    dz = h.T / z.size
    zint = (np.exp(np.outer(K, z)) * yT[None, :]).sum(1) * dz
    return U / (2 * math.pi) * zint * np.exp(-1j * q * h.x_min)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    out_dir = wc.OUTPUT_ROOT / ap.parse_args().run
    far = json.loads((out_dir / "farfield.json").read_text())
    prot = json.loads((out_dir / "protocol.json").read_text())
    data = {}
    th_c = math.atan(1 / math.sqrt(2))
    for name, speeds in HULLS.items():
        h = wc.wigley_truncated() if name == "wigley_trunc" else ks.hull_of(name)
        geo, z, yT = stern_geometry(h)
        rule = ka8.validity_of(h, speeds)
        geo["A_T_over_A_M"] = rule["A_T_over_A_M"]
        geo["has_transom"] = bool(rule["A_T_over_A_M"] >= 0.05)
        if name in wc.REVIEW_SPEEDS and not geo["has_transom"]:
            print(f"{name}: no transom (A_T / A_M = {rule['A_T_over_A_M']:.3f} < 0.05); the step "
                  "diagnostic below is a control, not transom evidence", flush=True)
        p = wc.panels(h, 512, 128)
        net = float(p.m.sum() / np.abs(p.m).sum())
        first = float(np.abs(p.m[0]).sum() / np.abs(p.m).sum())
        row = {"geometry": geo, "net_source_over_abs_512x128": net, "first_panel_share_512x128": first,
               "speeds": {}}
        for U in speeds:
            k0 = wc.k0_of(U)
            r = {"Fn": U / math.sqrt(wc.G * h.L),
                 "Fn_T": U / math.sqrt(wc.G * geo["transom_draft_m"]) if geo["transom_draft_m"] > 0 else None}
            for kname in ("unlimited", "pi/2"):
                key = ks.case_key(name, U, kname)
                if key in far:
                    Rs = [far[key]["levels"][f"{nx}x128"]["R"] for nx in NX]
                    dR = np.abs(np.diff(Rs))
                    r[f"R_{kname}"] = Rs
                    r[f"order_{kname}"] = [float(math.log2(a / b)) if b > 0 else None for a, b in zip(dR[:-1], dR[1:])]
                    hist = prot.get(key, {}).get("history", [])
                    r[f"A2_x_changes_{kname}"] = [(x["from"], x["to"], x["change"].get("A2")) for x in hist
                                                  if x["to"][0] == 2 * x["from"][0]]
            # far-field amplitude at theta = 0 and theta_c, and R with the step as a line source
            amps, Rstep = [], []
            for nx in NX:
                pn = wc.panels(h, nx, 128)
                Ks = k0 / np.cos(np.array([0.0, th_c])) ** 2
                H = wc.kochin_panels(pn, Ks, Ks * np.cos([0.0, th_c]), U)
                amps.append(np.abs(4 * k0 / U * H / np.cos([0.0, th_c]) ** 3).tolist())
                ff = wc.far_field(pn, U, math.pi / 2, n_panels=800)
                Kf = ff.k0 / np.cos(ff.theta) ** 2
                ff.H = ff.H + step_kochin(h, z, yT, U, Kf, Kf * np.cos(ff.theta))
                Rstep.append(wc.resistance_theta(ff))
            dS = np.abs(np.diff(Rstep))
            r["A_theta0_thetac"] = amps
            r["R_pi2_with_step_line_source"] = Rstep
            r["order_with_step"] = [float(math.log2(a / b)) if b > 0 else None for a, b in zip(dS[:-1], dS[1:])]
            row["speeds"][f"{U:.3f}"] = r
            print(name, U, r["Fn_T"], r.get("order_unlimited"), r["order_with_step"], flush=True)
        data[name] = row
        print(name, geo, net, first, flush=True)
    wc.write_json(out_dir / "transom.json", data)


if __name__ == "__main__":
    main()
