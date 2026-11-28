# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Transcribe the retrieved DTMB 5415 (INSEAN model 2340) files into the tables of dtmb5415/.

The raw files are untrusted data: this script only parses numbers from them. Run inside the
development container with ``python -I``:

    python -I derive_5415.py BENCHMARK_DIR RAW_DIR

RAW_DIR holds the Gothenburg 2000 downloads in their own subdirectories (dtmb5415/README.md gives
the URLs and SHA-256): ``g2000_5415_net/5415_static.net``, ``g2000_5415_cut/0172cut.dat``,
``g2000_5415_wprof/wpro2340.dat`` and, optionally, ``g2000_5415_global/028isope.dat``.
Every number written is a transcription or a closed-form integral of the published surface grid;
nothing comes from a wave model.
"""

import csv
import json
import sys
from pathlib import Path

import numpy as np

T_MODEL = 0.248  # design draft, model scale (m), Gothenburg 2000 geometry page
L_PP = 5.72  # model L_pp (m), Gothenburg 2000 geometry page
SCALE = 24.824  # INSEAN model 2340 (wpro2340.dat title; SIMMAN 2008 prints 24.830)
REPORT_ROWS = (0.082, 0.124, 0.172, 0.250, 0.324, 0.433)  # y/L rows kept from the global field


def read_net(path):
    tok = open(path).read().split()
    if int(tok[0]) != 1:
        raise ValueError("expected one block")
    ni, nj, nk = int(tok[1]), int(tok[2]), int(tok[3])
    n = ni * nj * nk
    v = np.array(tok[4:4 + 3 * n], float)
    if len(tok) != 4 + 3 * n:
        raise ValueError("trailing tokens in the grid file")
    return [a.reshape(nj, ni) for a in (v[:n], v[n:2 * n], v[2 * n:])]


def clip_tri(p, zw):
    inside = p[:, 2] <= zw
    if inside.all():
        return [p]
    if not inside.any():
        return []
    poly = []
    for k in range(3):
        a, b = p[k], p[(k + 1) % 3]
        if a[2] <= zw:
            poly.append(a)
        if (a[2] <= zw) != (b[2] <= zw):
            poly.append(a + (zw - a[2]) / (b[2] - a[2]) * (b - a))
    return [np.array([poly[0], poly[k], poly[k + 1]]) for k in range(1, len(poly) - 1)]


def hydrostatics(X, Y, Z, zw):
    """Half-grid (y >= 0) mirrored: volume, wetted area, LCB, waterline extent and beam, waterplane."""
    nj, ni = X.shape
    area = vz = mx = 0.0
    wl = []
    for j in range(nj - 1):
        for i in range(ni - 1):
            a = np.array([X[j, i], Y[j, i], Z[j, i]])
            b = np.array([X[j, i + 1], Y[j, i + 1], Z[j, i + 1]])
            c = np.array([X[j + 1, i + 1], Y[j + 1, i + 1], Z[j + 1, i + 1]])
            d = np.array([X[j + 1, i], Y[j + 1, i], Z[j + 1, i]])
            for tri in (np.array([a, b, c]), np.array([a, c, d])):
                for q in clip_tri(tri, zw):
                    n = 0.5 * np.cross(q[1] - q[0], q[2] - q[0])
                    s = np.linalg.norm(n)
                    if s < 1e-14:
                        continue
                    area += s
                    cz = q.mean(0)
                    vz += (cz[2] - zw) * n[2]
                    mx += cz[0] * (cz[2] - zw) * n[2]
                    on = np.abs(q[:, 2] - zw) < 1e-12
                    wl.extend(q[on])
    wl = np.array(wl)
    order = np.argsort(wl[:, 0])
    xs, ys = wl[order, 0], wl[order, 1]
    # waterplane half-area: trapezoid over the waterline polyline sorted in x (single wet interval)
    awp = 2 * np.trapezoid(ys, xs)
    return {
        "volume_m3": 2 * abs(vz),
        "wetted_area_m2": 2 * area,
        "lcb_x_from_fp_m": mx / vz,
        "waterline_fwd_x_m": float(xs.min()),
        "waterline_aft_x_m": float(xs.max()),
        "waterline_length_m": float(xs.max() - xs.min()),
        "waterline_beam_m": float(2 * ys.max()),
        "waterplane_area_m2": float(awp),
    }


def read_block_zone(path, ni, nj, nvar):
    t = open(path).read()
    body = t[t.index(")", t.index("DT=(")) + 1:]
    v = np.array(body.split(), float)
    if v.size != ni * nj * nvar:
        raise ValueError(f"{path}: {v.size} values, expected {ni * nj * nvar}")
    return [v[k * ni * nj:(k + 1) * ni * nj].reshape(nj, ni) for k in range(nvar)]


def main():
    out = Path(sys.argv[1]) / "dtmb5415"
    raw = Path(sys.argv[2])
    out.mkdir(exist_ok=True)

    # Surface grid (static orientation, origin at FP, x aft, z up from the baseline).
    X, Y, Z = read_net(raw / "g2000_5415_net/5415_static.net")
    with open(out / "dtmb5415_surface_grid.csv", "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["i_girth_column", "j_row", "x_from_FP_aft_m", "y_port_m", "z_from_baseline_m"])
        for j in range(X.shape[0]):
            for i in range(X.shape[1]):
                w.writerow([i, j, f"{X[j, i]:.6f}", f"{Y[j, i]:.6f}", f"{Z[j, i]:.6f}"])
    h = hydrostatics(X, Y, Z, T_MODEL)
    stern = Z[:, -1].min()
    h.update({
        "draft_m": T_MODEL,
        "keel_min_z_m": float(Z.min()),
        "transom_centerline_bottom_z_m": float(stern),
        "transom_immersion_T_T_m": float(T_MODEL - stern),
        "transom_T_T_over_T": float((T_MODEL - stern) / T_MODEL),
        "lcb_percent_Lpp_fwd_positive": float(100 * (L_PP / 2 - h["lcb_x_from_fp_m"]) / L_PP),
        "full_scale_factor_lambda": SCALE,
        "method": "half-grid quads split into two triangles, clipped at z = T, mirrored; volume by the "
                  "divergence theorem with the waterplane lid; waterplane from the sorted waterline polyline",
    })
    for Fn in (0.28, 0.41):
        U = Fn * np.sqrt(9.81 * L_PP)
        h[f"Fn_T_at_Fn_{Fn}"] = float(U / np.sqrt(9.81 * (T_MODEL - stern)))

    # Longitudinal wave cut y/L = 0.172, Fn 0.28 (x/L aft positive, FP at -0.5).
    c = np.loadtxt(raw / "g2000_5415_cut/0172cut.dat", skiprows=3)
    with open(out / "dtmb5415_wave_cut_fr028.csv", "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["x_over_L_aft_positive", "X_ship_over_L_bow_positive", "y_over_L", "zeta_over_L", "UD_over_L"])
        for x, z, u in c:
            w.writerow([f"{x:.6f}", f"{-x:.6f}", "0.172", f"{z:.4e}", f"{u:.4e}"])

    # Hull wave profiles, Fn 0.28 and 0.41 (two BLOCK zones: x, z, Uz; 40 points each).
    zones = open(raw / "g2000_5415_wprof/wpro2340.dat").read().split("ZONE T=")[1:]
    prof = {}
    for zt in zones:
        fn = zt.split('"')[1].split("Fr=")[1]
        v = np.array(zt[zt.index(")", zt.index("DT=(")) + 1:].split(), float)
        if v.size != 120:
            raise ValueError("expected 40 x 3 values per profile zone")
        prof[fn] = v.reshape(3, 40)
    with open(out / "dtmb5415_hull_wave_profile.csv", "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["x_over_L_aft_positive", "X_ship_over_L_bow_positive"]
                   + [c for fn in prof for c in (f"zeta_over_L_Fn_{fn}", f"Uz_over_L_Fn_{fn}")])
        first = next(iter(prof.values()))
        for k in range(40):
            w.writerow([f"{first[0, k]:.4f}", f"{-first[0, k]:.4f}"]
                       + [s for v in prof.values() for s in (f"{v[1, k]:.4e}", f"{v[2, k]:.4e}")])

    report = {"hydrostatics_model_scale": h}
    g = raw / "g2000_5415_global/028isope.dat"
    if g.exists():
        yy, xx, zz = read_block_zone(g, 363, 136, 3)
        rows = [int(np.argmin(np.abs(yy[:, 0] - r))) for r in REPORT_ROWS]
        with open(out / "dtmb5415_global_field_rows_fr028.csv", "w", newline="") as f:
            w = csv.writer(f, lineterminator="\n")
            w.writerow(["x_over_L_aft_positive", "X_ship_over_L_bow_positive"]
                       + [f"zeta_over_L_at_y_{yy[r, 0]:.3f}" for r in rows])
            for i in range(xx.shape[1]):
                w.writerow([f"{xx[0, i]:.6f}", f"{-xx[0, i]:.6f}"] + [f"{zz[r, i]:.4e}" for r in rows])
        r = int(np.argmin(np.abs(yy[:, 0] - 0.172)))
        m = (c[:, 0] >= xx[r].min()) & (c[:, 0] <= xx[r].max())
        zi = np.interp(c[m, 0], xx[r], zz[r])
        report["global_vs_cut_y0172"] = {
            "rms_diff_over_rms_cut": float(np.sqrt(np.mean((zi - c[m, 1]) ** 2)) / np.sqrt(np.mean(c[m, 1] ** 2))),
            "max_abs_diff_over_ptp_cut": float(np.max(np.abs(zi - c[m, 1])) / np.ptp(c[:, 1])),
        }
    stats = {}
    for name, lo, hi in (("W_h", -0.6, 0.5), ("W_w", 0.5, 2.5)):
        m = (c[:, 0] >= lo) & (c[:, 0] <= hi) if name == "W_h" else (c[:, 0] > lo) & (c[:, 0] <= hi)
        z = c[m, 1] - c[m, 1].mean()
        stats[name] = {"n": int(m.sum()), "mean_over_L": float(c[m, 1].mean()),
                       "rms_over_L": float(np.sqrt(np.mean(z ** 2))),
                       "rms_UD_over_rms": float(np.sqrt(np.mean(c[m, 2] ** 2)) / np.sqrt(np.mean(z ** 2)))}
    report["cut_window_stats"] = stats
    with open(out / "dtmb5415_checks.json", "w") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
