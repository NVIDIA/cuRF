# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Transcribe the benchmark downloads into the tables of series60/, jbc/ and nm_published/.

The raw files are untrusted data: this script only parses numbers from them (zip members are read
in memory, never extracted; no code from a download is run). Run inside the development container:

    python -I derive_w9.py BENCHMARK_DIR RAW_DIR

RAW_DIR holds each download in its own subdirectory (the READMEs give URLs and SHA-256):
``s60_steady/S60_steady.ZIP``, ``jbc_case13a_cuts/Case_1.3a-6and7.zip``,
``jbc_case13a_profile/Case_1.3a-5.zip`` and ``nm_fig4/nm_stream4.bin`` (the inflated content stream
of Fig. 4 of Huang et al. 2013, see nm_published/README.md). The Kim and Jenkins (1981) tables were
typed from the report's printed tables (checked against the page images) and are constants below.
Every number written is a transcription, a closed-form integral of a published grid, or a
statistic of a published record; nothing comes from a wave model.
"""

import csv
import json
import math
import re
import sys
import zipfile
from pathlib import Path

import numpy as np

# ---------------------------------------------------------------------------------------------
# Kim and Jenkins (1981), DTNSRDC/SPD-1013-01, Series 60 C_B = 0.60 (model 4210W, L_pp 6.1 m,
# L_WL 6.2 m). Fn = U / sqrt(g L_WL); coefficients on the wetted surface (at rest for "fixed").
# Columns: Fn, C_T, C_F, C_R, C_W (wave-pattern, longitudinal cut 2.3 m off the centerplane), Re.
# None = not printed ("-"). Tables 6 and 7, pages 29-30.
KJ_FIXED = [
    (0.22, 3.399, 2.945, 0.454, 0.176, 1.113), (0.23, 3.505, 2.922, 0.583, None, 1.164),
    (0.24, 3.475, 2.901, 0.574, None, 1.214), (0.25, 3.511, 2.881, 0.630, 0.230, 1.265),
    (0.26, 3.688, 2.862, 0.826, 0.495, 1.316), (0.27, 4.014, 2.844, 1.170, 0.716, 1.366),
    (0.28, 4.191, 2.826, 1.365, 1.011, 1.417), (0.29, 4.490, 2.808, 1.682, 1.249, 1.474),
    (0.30, 4.605, 2.794, 1.811, 1.375, 1.518), (0.31, 4.610, 2.778, 1.832, 1.355, 1.569),
    (0.32, 4.614, 2.764, 1.850, 1.316, 1.619), (0.33, 4.649, 2.749, 1.900, 1.357, 1.672),
    (0.34, 4.787, 2.736, 2.051, 1.455, 1.721), (0.35, 5.078, 2.723, 2.355, 1.780, 1.771),
]
KJ_FREE = [
    (0.22, 3.639, 2.945, 0.694, 0.170, 1.113), (0.23, None, 2.922, None, None, 1.164),
    (0.24, None, 2.901, None, None, 1.214), (0.25, 3.679, 2.881, 0.798, 0.229, 1.265),
    (0.26, 3.869, 2.862, 1.007, None, 1.316), (0.27, 4.229, 2.844, 1.385, 0.749, 1.366),
    (0.28, 4.499, 2.826, 1.673, 1.106, 1.417), (0.29, 4.832, 2.808, 2.024, 1.343, 1.474),
    (0.30, 4.970, 2.794, 2.176, 1.491, 1.518), (0.31, 4.981, 2.778, 2.203, 1.539, 1.569),
    (0.32, 5.008, 2.764, 2.244, 1.495, 1.619), (0.33, 5.027, 2.749, 2.278, 1.561, 1.672),
    (0.34, 5.138, 2.736, 2.402, 1.551, 1.721), (0.35, 5.54, 2.723, 2.817, 1.930, 1.771),
]
# Table 5: Fn, dZ_bow (cm), dZ_stern (cm), sinkage -(dZb+dZs)/2/(U^2/2g)... as printed, trim as printed.
KJ_SINK_TRIM = [
    (0.22, -1.402, -0.587, 0.0663, 0.0540), (0.25, -1.882, -0.757, 0.0681, 0.0580),
    (0.265, -2.131, -0.980, 0.0715, 0.0529), (0.27, -2.187, -1.107, 0.0719, 0.0471),
    (0.28, -2.245, -1.252, 0.0720, 0.0410), (0.29, -2.360, -1.463, 0.0727, 0.0341),
    (0.30, -2.530, -1.504, 0.0723, 0.0370), (0.31, -2.736, -1.539, 0.0711, 0.0398),
    (0.32, -3.076, -1.582, 0.0734, 0.0470), (0.33, -3.183, -1.605, 0.0711, 0.0468),
    (0.337, -3.312, -1.712, 0.0714, 0.0455), (0.343, -3.500, -2.007, 0.0753, 0.0408),
    (0.35, -3.574, -2.388, 0.0785, 0.0310),
]
# Table 2 (Todd 1953): half-breadth as a fraction of the maximum half-breadth on each waterline;
# waterlines as fractions of the design draft above the base ("Tan." = the base tangent line);
# the last row gives each waterline's maximum half-breadth as a fraction of the load-waterline half beam.
TODD_WL = ("Tan", 0.075, 0.25, 0.50, 0.75, 1.00, 1.25, 1.50)
TODD_ROWS = [
    ("FP", 0.0, (0.000, 0.000, 0.000, 0.000, 0.000, 0.000, 0.020, 0.042), 0.000),
    ("1/2", 0.5, (0.009, 0.032, 0.042, 0.041, 0.043, 0.051, 0.076, 0.120), 0.042),
    ("1", 1.0, (0.013, 0.064, 0.082, 0.087, 0.090, 0.102, 0.133, 0.198), 0.085),
    ("1 1/2", 1.5, (0.019, 0.095, 0.126, 0.141, 0.148, 0.160, 0.195, 0.278), 0.135),
    ("2", 2.0, (0.024, 0.127, 0.178, 0.204, 0.213, 0.228, 0.270, 0.360), 0.192),
    ("3", 3.0, (0.055, 0.196, 0.294, 0.346, 0.368, 0.391, 0.440, 0.531), 0.323),
    ("4", 4.0, (0.134, 0.314, 0.436, 0.502, 0.535, 0.562, 0.607, 0.683), 0.475),
    ("5", 5.0, (0.275, 0.466, 0.589, 0.660, 0.691, 0.718, 0.754, 0.804), 0.630),
    ("6", 6.0, (0.469, 0.630, 0.733, 0.802, 0.824, 0.841, 0.862, 0.889), 0.771),
    ("7", 7.0, (0.666, 0.779, 0.854, 0.906, 0.917, 0.926, 0.936, 0.946), 0.880),
    ("8", 8.0, (0.831, 0.898, 0.935, 0.971, 0.977, 0.979, 0.981, 0.982), 0.955),
    ("9", 9.0, (0.945, 0.964, 0.979, 0.996, 1.000, 1.000, 1.000, 1.000), 0.990),
    ("10", 10.0, (1.000, 1.000, 1.000, 1.000, 1.000, 1.000, 1.000, 1.000), 1.000),
    ("11", 11.0, (0.965, 0.982, 0.990, 1.000, 1.000, 1.000, 1.000, 1.000), 0.996),
    ("12", 12.0, (0.882, 0.922, 0.958, 0.994, 1.000, 1.000, 1.000, 1.000), 0.977),
    ("13", 13.0, (0.767, 0.826, 0.892, 0.962, 0.987, 0.994, 0.997, 1.000), 0.938),
    ("14", 14.0, (0.622, 0.701, 0.781, 0.884, 0.943, 0.975, 0.990, 0.999), 0.863),
    ("15", 15.0, (0.463, 0.560, 0.639, 0.754, 0.857, 0.937, 0.977, 0.994), 0.750),
    ("16", 16.0, (0.309, 0.413, 0.483, 0.592, 0.728, 0.857, 0.933, 0.975), 0.609),
    ("17", 17.0, (0.168, 0.267, 0.330, 0.413, 0.541, 0.725, 0.844, 0.924), 0.445),
    ("18", 18.0, (0.065, 0.152, 0.193, 0.236, 0.321, 0.536, 0.709, 0.834), 0.268),
    ("18 1/2", 18.5, (0.032, 0.102, 0.130, 0.156, 0.216, 0.425, 0.626, 0.769), 0.187),
    ("19", 19.0, (0.014, 0.058, 0.076, 0.085, 0.116, 0.308, 0.530, 0.686), 0.109),
    ("19 1/2", 19.5, (0.010, 0.020, 0.020, 0.022, 0.033, 0.193, 0.418, 0.579), 0.040),
    ("AP", 20.0, (0.000, 0.000, 0.000, 0.000, 0.000, 0.082, 0.270, 0.420), 0.004),
]
TODD_MAXHALF = (0.710, 0.866, 0.985, 1.000, 1.000, 1.000, 1.000, 1.000)

# IIHR Series 60 model: L = 3.048 m (Fn on this length), B/L = 1/7.5, T/L = 1/18.75 (Todd 1953 ratios)
S60_FN_IIHR = 0.316
S60_PRIMARY = (0.07546, 0.15420, 0.20669)   # y/L of the three primary far-field cuts
S60_REPORT = (0.10827, 0.25262)
TANK_HALF_WIDTH_OVER_L = {"iihr": 0.5, "nmri_jbc": 9.0 / 7.0}   # IIHR 3.048 m wide; NMRI 400 m tank 18 m wide
TAN_KELVIN = math.tan(math.asin(1.0 / 3.0))  # tan 19.47 deg

# JBC (Tokyo 2015 Case 1.3a, NMRI): L_pp 7.0 m, Fn 0.142, Re 7.46e6, free to sink and trim
JBC_FN = 0.142
JBC_CUTS = (0.1043, 0.1900)
JBC_CT = 4.289      # Case 1.1a V&V sheet, x 1e-3, S0/Lpp^2 = 0.2494, U_D 1.0 %
JBC_RE = 7.46e6
JBC_SINK_PCT_LPP, JBC_TRIM_PCT_LPP = -0.086, -0.18   # upward positive; bow-up positive (as printed)


def tec_zones(text):
    """Tecplot ASCII zones (POINT or BLOCK) -> list of (title, dims, {var: array})."""
    lines = text.splitlines()
    names, out, i = [], [], 0
    while i < len(lines):
        u = lines[i].upper().lstrip()
        if u.startswith("VARIABLES"):
            buf, j = lines[i].split("=", 1)[1], i
            while j + 1 < len(lines) and lines[j + 1].lstrip().startswith('"'):
                j += 1
                buf += " " + lines[j]
            names = [v.strip().strip('"') for v in re.split(r"[,\s]+", buf.strip()) if v.strip()]
            i = j + 1
            continue
        if u.startswith("ZONE"):
            hdr, j = lines[i], i
            while j + 1 < len(lines) and re.search(r"[A-Za-z]=", lines[j + 1]) and not re.match(r"\s*[-+.\d]", lines[j + 1]):
                j += 1
                hdr += " " + lines[j]
            t = re.search(r'T\s*=\s*"([^"]*)"', hdr)
            dims = {k.upper(): int(v) for k, v in re.findall(r"\b([IJK])\s*=\s*(\d+)", hdr, flags=re.I)}
            npts = dims.get("I", 1) * dims.get("J", 1) * dims.get("K", 1)
            need, vals, j = npts * len(names), [], j + 1
            while len(vals) < need and j < len(lines):
                s = lines[j].strip()
                if s:
                    vals.extend(float(x) for x in s.split())
                j += 1
            a = np.array(vals[:need])
            if "BLOCK" in hdr.upper():
                data = {v: a[k * npts:(k + 1) * npts] for k, v in enumerate(names)}
            else:
                a = a.reshape(npts, len(names))
                data = {v: a[:, k] for k, v in enumerate(names)}
            out.append((t.group(1) if t else "", dims, data))
            i = j
            continue
        i += 1
    return out


def write_csv(path, header, rows, comment=None):
    with open(path, "w", newline="") as f:
        if comment:
            for c in comment:
                f.write("# " + c + "\n")
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def clip_below(tri, z0=0.0):
    """Part of a triangle (3x3) with z <= z0, as a polygon (list of points)."""
    out = []
    for k in range(3):
        a, b = tri[k], tri[(k + 1) % 3]
        ina, inb = a[2] <= z0, b[2] <= z0
        if ina:
            out.append(a)
        if ina != inb:
            t = (z0 - a[2]) / (b[2] - a[2])
            out.append(a + t * (b - a))
    return out


def plane_segments(tris, z0):
    """Segments where triangles cross z = z0."""
    segs = []
    for tri in tris:
        pts = []
        for k in range(3):
            a, b = tri[k], tri[(k + 1) % 3]
            if (a[2] - z0) * (b[2] - z0) < 0:
                t = (z0 - a[2]) / (b[2] - a[2])
                pts.append(a + t * (b - a))
        if len(pts) == 2:
            segs.append(pts)
    return segs


def grid_hydrostatics(X, Y, Z):
    """Half-hull structured grid (J stations x I girth points), L-normalized, z = 0 the waterline."""
    J, I = X.shape
    P = np.stack([X, Y, Z], -1)
    tris = []
    for j in range(J - 1):
        for i in range(I - 1):
            a, b, c, d = P[j, i], P[j + 1, i], P[j + 1, i + 1], P[j, i + 1]
            tris.append(np.array([a, b, c]))
            tris.append(np.array([a, c, d]))
    vol_z = vol_x = area = mx = 0.0
    for tri in tris:
        poly = clip_below(tri)
        for k in range(1, len(poly) - 1):
            t = np.array([poly[0], poly[k], poly[k + 1]])
            nA = 0.5 * np.cross(t[1] - t[0], t[2] - t[0])
            cen = t.mean(0)
            vol_z += cen[2] * nA[2]
            vol_x += cen[0] * nA[0]
            area += np.linalg.norm(nA)
            mx += 0.5 * cen[0] ** 2 * nA[0]
    vol = abs(vol_z)
    segs = plane_segments(tris, -1e-12)
    pts = np.array([p for s in segs for p in s])
    wp = 0.0
    for p, q in segs:
        wp += 0.5 * (p[1] + q[1]) * abs(q[0] - p[0])
    return {
        "volume_half_over_L3": vol, "volume_x_form_half_over_L3": abs(vol_x),
        "wetted_area_half_over_L2": area, "lcb_from_FP_over_L": abs(mx) / vol,
        "x_wl_min_over_L": float(pts[:, 0].min()), "x_wl_max_over_L": float(pts[:, 0].max()),
        "B_wl_half_over_L": float(pts[:, 1].max()), "waterplane_area_half_over_L2": wp,
        "keel_z_min_over_L": float(Z.min()),
    }, tris


def halfbreadth_at(tris, z0, xq):
    """Largest half-breadth of the z = z0 section at stations xq (linear in x along the section)."""
    segs = plane_segments(tris, z0)
    y = np.full(len(xq), np.nan)
    for p, q in segs:
        x0, x1 = sorted((p[0], q[0]))
        for k, x in enumerate(xq):
            if x0 <= x <= x1 and x1 > x0:
                t = (x - p[0]) / (q[0] - p[0])
                yy = p[1] + t * (q[1] - p[1])
                y[k] = yy if np.isnan(y[k]) else max(y[k], yy)
    return y


def series60(bench, raw):
    out = bench / "series60"
    out.mkdir(exist_ok=True)
    z = zipfile.ZipFile(raw / "s60_steady" / "S60_steady.ZIP")
    rd = lambda n: z.read(n).decode("latin-1")
    checks = {}

    # hull grid
    title, dims, d = tec_zones(rd("S60_offsets.tec"))[0]
    J, I = dims["J"], dims["I"]
    X, Y, Z = (d[k].reshape(J, I) for k in ("X", "Y", "Z"))
    write_csv(out / "s60_iihr_surface_grid.csv", ["j_station", "i_girth", "x_over_L_from_FP_aft", "y_over_L", "z_over_L_from_WL"],
              [(j, i, f"{X[j, i]:.9e}", f"{Y[j, i]:.9e}", f"{Z[j, i]:.9e}") for j in range(J) for i in range(I)])
    hs, tris = grid_hydrostatics(X, Y, Z)
    pub = {"C_B": 0.60, "B_over_L": 1 / 7.5, "T_over_L": 1 / 18.75, "S_over_Lpp2": 2534.40 / 121.92 ** 2,
           "Lwl_over_Lpp": 123.96 / 121.92, "C_WP": 0.706}
    V = 2 * hs["volume_half_over_L3"]
    S = 2 * hs["wetted_area_half_over_L2"]
    L_wl = hs["x_wl_max_over_L"] - hs["x_wl_min_over_L"]
    B = 2 * hs["B_wl_half_over_L"]
    T = -hs["keel_z_min_over_L"]
    checks["grid"] = {
        "size_J_by_I": [J, I], "volume_over_L3": V, "volume_x_form_over_L3": 2 * hs["volume_x_form_half_over_L3"],
        "C_B_on_L_B_T_published": V / (pub["B_over_L"] * pub["T_over_L"]),
        "C_B_published": pub["C_B"],
        "wetted_area_over_L2": S, "wetted_area_published_Todd_over_L2": pub["S_over_Lpp2"],
        "L_wl_over_L": L_wl, "L_wl_published_over_Lpp": pub["Lwl_over_Lpp"],
        "B_wl_over_L": B, "B_published_over_L": pub["B_over_L"],
        "T_keel_over_L": T, "T_published_over_L": pub["T_over_L"],
        "waterplane_C_WP": 2 * hs["waterplane_area_half_over_L2"] / (1.0 * pub["B_over_L"]), "C_WP_published": pub["C_WP"],
        "lcb_from_midship_pct_L_fwd_positive": (0.5 - hs["lcb_from_FP_over_L"]) * 100.0,
        "x_wl_range_over_L": [hs["x_wl_min_over_L"], hs["x_wl_max_over_L"]],
    }
    # Todd offsets against the grid (waterlines 0.25 ... 1.00 of the draft, stations 1 ... 19 1/2)
    rows, diffs = [], []
    for name, st, offs, area in TODD_ROWS:
        for h, o, mh in zip(TODD_WL, offs, TODD_MAXHALF):
            rows.append((name, st, h, o, mh, area))
    write_csv(out / "s60_todd1953_offsets.csv", ["station", "station_number_FP0_AP20", "waterline_fraction_of_draft", "halfbreadth_fraction_of_waterline_max", "waterline_max_halfbreadth_fraction_of_B_half", "section_area_fraction_of_max"], rows,
              comment=["Todd (1953) Series 60 C_B = 0.60 (model 4210W), as reprinted in Kim and Jenkins (1981) Table 2. 'Tan' = base tangent line.",
                       "y/(B/2) = halfbreadth_fraction_of_waterline_max * waterline_max_halfbreadth_fraction_of_B_half; x/L_pp = station/20 from the FP; z above base = fraction * T."])
    for h_idx, h in enumerate(TODD_WL):
        if h in ("Tan", 0.075, 1.25, 1.50):
            continue
        z0 = (h - 1.0) * pub["T_over_L"] - (1e-9 if h == 1.0 else 0.0)
        st = np.array([r[1] for r in TODD_ROWS if 0.5 <= r[1] <= 19.5])
        todd = np.array([r[2][h_idx] for r in TODD_ROWS if 0.5 <= r[1] <= 19.5]) * TODD_MAXHALF[h_idx]
        grid = halfbreadth_at(tris, z0, st / 20.0) / (0.5 * pub["B_over_L"])
        ok = ~np.isnan(grid)
        diffs.append({"waterline": h, "n": int(ok.sum()), "max_abs_diff_over_B_half": float(np.max(np.abs(grid[ok] - todd[ok]))),
                      "rms_diff_over_B_half": float(np.sqrt(np.mean((grid[ok] - todd[ok]) ** 2))),
                      "station_of_max": float(st[ok][np.argmax(np.abs(grid[ok] - todd[ok]))])})
    checks["todd_vs_grid"] = diffs

    # far-field cuts
    _, dims, d = tec_zones(rd("S60b_ffelevations.tec"))[0]
    Jf, If = dims["J"], dims["I"]
    xf, yf, ef = (d[k].reshape(Jf, If) for k in ("x", "y", "z"))
    ycuts = yf[:, 0]
    keep = [int(np.argmin(np.abs(ycuts - y))) for y in S60_PRIMARY + S60_REPORT]
    write_csv(out / "s60_iihr_wave_cuts_fr0316.csv",
              ["cut_role", "x_over_L_from_FP_aft", "x_over_L_midship_aft", "X_ship_over_L_bow_positive", "y_over_L", "zeta_over_L"],
              [("primary" if k < 3 else "report", f"{xf[j, i]:.6f}", f"{xf[j, i] - 0.5:.6f}", f"{0.5 - xf[j, i]:.6f}", f"{ycuts[j]:.5f}", f"{ef[j, i]:.5e}")
               for k, j in enumerate(keep) for i in range(If)])
    checks["far_field_all_cut_y_over_L"] = [round(float(v), 5) for v in ycuts]
    b = TANK_HALF_WIDTH_OVER_L["iihr"]
    win = {}
    for j in keep:
        y = float(ycuts[j])
        xr = (2 * b - y) / TAN_KELVIN            # from the FP (the bow wave's reflection reaches the cut)
        hi = min(3.0, xr - 0.10)
        m_w = (xf[j] > 1.0) & (xf[j] <= hi)
        m_n = xf[j] <= -0.15
        e_w = ef[j][m_w] - ef[j][m_w].mean()
        e_n = ef[j][m_n] - ef[j][m_n].mean()
        win[f"{y:.5f}"] = {"reflection_x_from_FP": xr, "W_w_from_FP": [1.0, hi], "n_W_w": int(m_w.sum()),
                           "rms_W_w": float(np.sqrt(np.mean(e_w ** 2))), "pre_bow_rms": float(np.sqrt(np.mean(e_n ** 2))),
                           "pre_bow_mean": float(ef[j][m_n].mean()), "noise_ratio": float(np.sqrt(np.mean(e_n ** 2)) / np.sqrt(np.mean(e_w ** 2)))}
    prim = [win[f"{float(ycuts[j]):.5f}"] for j in keep[:3]]
    pooled_noise = math.sqrt(sum(p["pre_bow_rms"] ** 2 * p["n_W_w"] for p in prim) / sum(p["n_W_w"] for p in prim))
    pooled_sig = math.sqrt(sum(p["rms_W_w"] ** 2 * p["n_W_w"] for p in prim) / sum(p["n_W_w"] for p in prim))
    checks["far_field_windows"] = win
    checks["U_A_pooled_primary_noise_over_signal"] = pooled_noise / pooled_sig

    # near field and its overlap with the nearest far-field cut (y/L 0.075 against 0.07546)
    nf = tec_zones(rd("S60b_nfelevations.tec"))
    rows = []
    for title, dims, d in nf:
        zone = "bow" if "bow" in title else "stern_wake"
        for x, y, e in zip(d["x"], d["y"], d["z"]):
            rows.append((zone, f"{x:.6f}", f"{y:.6f}", f"{e:.5e}"))
    write_csv(out / "s60_iihr_nearfield_fr0316.csv", ["zone", "x_over_L_from_FP_aft", "y_over_L", "zeta_over_L"], rows)
    title, dims, d = [z_ for z_ in nf if "stern" in z_[0]][0]
    xs, ys, es = (d[k].reshape(dims["J"], dims["I"]) for k in ("x", "y", "z"))
    jn = int(np.argmin(np.abs(ys[:, 0] - 0.075)))
    j0 = keep[0]
    eff = np.interp(xs[jn], xf[j0], ef[j0])
    checks["nearfield_vs_farfield_overlap"] = {
        "nearfield_y": float(ys[jn].mean()), "farfield_y": float(ycuts[j0]), "x_range": [float(xs[jn].min()), float(xs[jn].max())],
        "n": int(xs.shape[1]), "rms_diff": float(np.sqrt(np.mean((es[jn] - eff) ** 2))),
        "rms_nearfield": float(np.sqrt(np.mean(es[jn] ** 2))),
        "rel_rms_diff": float(np.sqrt(np.mean((es[jn] - eff) ** 2)) / np.sqrt(np.mean(es[jn] ** 2)))}

    # wave profiles and resistance
    rows = []
    for title, dims, d in tec_zones(rd("S60b_waveprofile.tec")):
        fr = float(re.search(r"Fr=([\d.]+)", title).group(1))
        for x, e in zip(d["x"], d["zeta"]):
            rows.append((fr, f"{x:.3f}", f"{e / 1000.0:.6e}"))
    write_csv(out / "s60_iihr_hull_wave_profiles.csv", ["Fn_L", "x_over_L_from_FP_aft", "zeta_over_L"], rows)
    title, dims, d = tec_zones(rd("S60b_resistance.tec"))[0]
    o = np.argsort(d["Fr"])
    write_csv(out / "s60_iihr_resistance.csv", ["Uc_mps", "Mx", "Fn_L", "Re_e6", "CT_e3", "CF_e3_ITTC1957", "CR_e3"],
              [tuple(f"{d[k][i]:.4f}" for k in ("Uc", "Mx", "Fr", "Re", "CT", "CF", "CR")) for i in o])
    cf = [0.075 / (math.log10(d["Re"][i] * 1e6) - 2.0) ** 2 * 1e3 - d["CF"][i] for i in range(len(o))]
    checks["iihr_CF_vs_ITTC1957_max_abs_e3"] = float(np.max(np.abs(cf)))

    # Kim and Jenkins (1981)
    rows = []
    for cond, tab in (("fixed", KJ_FIXED), ("free", KJ_FREE)):
        for r in tab:
            rows.append((cond,) + tuple("" if v is None else v for v in r))
    write_csv(out / "s60_kj1981_resistance.csv", ["condition", "Fn_Lwl", "CT_e3", "CF_e3", "CR_e3", "CW_wave_pattern_e3", "Re_e7"], rows,
              comment=["Kim and Jenkins (1981), DTNSRDC/SPD-1013-01, Tables 6 (fixed at zero sinkage and trim) and 7 (free to trim and sink).",
                       "Fn = U/sqrt(g L_WL), L_WL = 6.2 m (L_pp 6.1 m); C = R/(0.5 rho U^2 S); C_W from a longitudinal wave cut 2.3 m off the centerplane (Eggers method, Reed 1979)."])
    write_csv(out / "s60_kj1981_sinkage_trim.csv", ["Fn_Lwl", "dZ_bow_cm", "dZ_stern_cm", "sinkage_over_U2_2g", "trim_over_U2_2g"], KJ_SINK_TRIM,
              comment=["Kim and Jenkins (1981) Table 5, model free to trim and sink; dZ positive above the calm water; sinkage -(dZb+dZs)/2 and trim as printed (nondimensional)."])
    chk = []
    for cond, tab in (("fixed", KJ_FIXED), ("free", KJ_FREE)):
        for fn, ct, cfv, cr, cw, re_ in tab:
            itt = 0.075 / (math.log10(re_ * 1e7) - 2.0) ** 2 * 1e3
            chk.append({"cond": cond, "Fn": fn, "CT_minus_CF_minus_CR": None if ct is None else round(ct - cfv - cr, 4),
                        "CF_minus_ITTC1957_at_Re": round(cfv - itt, 4)})
    checks["kj1981_internal"] = {"max_abs_CT_CF_CR": max(abs(c["CT_minus_CF_minus_CR"]) for c in chk if c["CT_minus_CF_minus_CR"] is not None),
                                 "max_abs_CF_minus_ITTC": max(abs(c["CF_minus_ITTC1957_at_Re"]) for c in chk)}
    rows = []
    for fn, ct, cfv, cr, cw, re_ in KJ_FIXED:
        if cw is None:
            continue
        rows.append((fn, cw, round(0.8 * cw, 4), round(1.2 * cw, 4), cr))
    write_csv(out / "s60_cw_measured.csv", ["Fn_Lwl", "CW_wave_pattern_e3", "CW_band_lo_e3", "CW_band_hi_e3", "CR_e3_bound_k0"], rows,
              comment=["Kim and Jenkins (1981) fixed model. Band = +-2 sigma with sigma = 10 % of the wave-pattern C_W (checker assumption): no uncertainty is printed."])
    (out / "s60_checks.json").write_text(json.dumps(checks, indent=1) + "\n")
    return checks


def jbc(bench, raw):
    out = bench / "jbc"
    out.mkdir(exist_ok=True)
    checks = {}
    z = zipfile.ZipFile(raw / "jbc_case13a_cuts" / "Case_1.3a-6and7.zip")
    rows, win = [], {}
    b = TANK_HALF_WIDTH_OVER_L["nmri_jbc"]
    for y in JBC_CUTS:
        a = np.array([[float(v) for v in ln.split()] for ln in z.read(f"exp_y-{y:.4f}.dat").decode("latin-1").splitlines() if ln.strip()])
        x, e = a[:, 0], a[:, 1]
        for xi, ei in zip(x, e):
            rows.append((f"{xi:.6f}", f"{xi - 0.5:.6f}", f"{0.5 - xi:.6f}", y, f"{ei:.5e}"))
        xr = (2 * b - y) / TAN_KELVIN
        hi = min(3.0, xr - 0.10)
        m_w = (x > 1.0) & (x <= hi)
        m_n = x <= -0.30
        e_w = e[m_w] - e[m_w].mean()
        e_n = e[m_n] - e[m_n].mean()
        win[f"{y:.4f}"] = {"reflection_x_from_FP": xr, "W_w_from_FP": [1.0, hi], "n_W_w": int(m_w.sum()),
                           "dx_over_L": float(np.mean(np.diff(x))), "x_range": [float(x.min()), float(x.max())],
                           "rms_W_w": float(np.sqrt(np.mean(e_w ** 2))), "pre_bow_rms": float(np.sqrt(np.mean(e_n ** 2))),
                           "pre_bow_mean": float(e[m_n].mean()), "noise_ratio": float(np.sqrt(np.mean(e_n ** 2)) / np.sqrt(np.mean(e_w ** 2)))}
    write_csv(out / "jbc_wave_cuts_fr0142.csv", ["x_over_Lpp_from_FP_aft", "x_over_Lpp_midship_aft", "X_ship_over_Lpp_bow_positive", "abs_y_over_Lpp", "zeta_over_Lpp"], rows,
              comment=["Tokyo 2015 JBC Case 1.3a (NMRI), EFD files exp_y-0.1043.dat and exp_y-0.1900.dat (starboard cuts, stored as |y|); Fn 0.142 on L_pp 7.0 m; free to sink and trim."])
    checks["windows"] = win
    n = sum(w["n_W_w"] for w in win.values())
    checks["U_A_pooled_noise_over_signal"] = math.sqrt(sum(w["pre_bow_rms"] ** 2 * w["n_W_w"] for w in win.values()) / n) / \
        math.sqrt(sum(w["rms_W_w"] ** 2 * w["n_W_w"] for w in win.values()) / n)
    zp = zipfile.ZipFile(raw / "jbc_case13a_profile" / "Case_1.3a-5.zip")
    prof = [ln.split() for ln in zp.read("exp_wave_profile.dat").decode("latin-1").splitlines() if ln.strip() and not ln.startswith("#")]
    write_csv(out / "jbc_hull_wave_profile_fr0142.csv", ["x_over_Lpp_from_FP_aft", "h_over_Lpp"], prof)
    cf = 0.075 / (math.log10(JBC_RE) - 2.0) ** 2 * 1e3
    write_csv(out / "jbc_resistance.csv", ["Fn_Lpp", "Re", "S0_over_Lpp2", "CT_e3", "UD_CT_pct", "CF_e3_ITTC1957", "CR_e3_bound_k0", "sinkage_pct_Lpp_up_positive", "trim_pct_Lpp_bow_up_positive"],
              [(JBC_FN, JBC_RE, 0.2494, JBC_CT, 1.0, round(cf, 4), round(JBC_CT - cf, 4), JBC_SINK_PCT_LPP, JBC_TRIM_PCT_LPP)],
              comment=["Tokyo 2015 JBC Case 1.1a V&V sheet (NMRI EFD): towed, without rudder, propeller and ESD, free to heave and pitch. C_F is ITTC 1957 at the printed Re (checker)."])
    (out / "jbc_checks.json").write_text(json.dumps(checks, indent=1) + "\n")
    return checks


def nm_curves(bench, raw):
    """Fig. 4 of Huang, Li, Noblesse, Yang and Duan (2013): the vector polylines of the near-field and far-field C_W."""
    out = bench / "nm_published"
    out.mkdir(exist_ok=True)
    d = (raw / "nm_fig4" / "nm_stream4.bin").read_bytes().decode("latin-1")
    tok = re.findall(r"\(([^)]*)\)\s*Tj|([-\d.]+)|([A-Za-z]+)", d)
    color, nums, cur, segs, labels, tm = "k", [], [], [], [], None
    for text, num, op in tok:
        if text:
            if tm is not None:
                labels.append((tm[0] * 10, tm[1] * 10, text))
            nums = []
            continue
        if num:
            nums.append(float(num))
            continue
        if op == "Tm":
            tm = (nums[-2], nums[-1])
        elif op == "RG":
            color = {(0.0, 0.0, 0.0): "k", (1.0, 0.0, 0.0): "r", (0.0, 0.0, 1.0): "b"}.get(tuple(nums[-3:]), "?")
        elif op == "m":
            if len(cur) > 1:
                segs.append((color, cur))
            cur = [(nums[-2], nums[-1])]
        elif op == "l":
            cur.append((nums[-2], nums[-1]))
        elif op in ("S", "s"):
            if len(cur) > 1:
                segs.append((color, cur))
            cur = []
        nums = []
    panels, p, seen = [], {"h": [], "v": [], "r": [], "b": []}, False
    for col, pts in segs:
        if col == "k":
            if seen and p["b"]:
                panels.append(p)
                p, seen = {"h": [], "v": [], "r": [], "b": []}, False
            if len(pts) == 2:
                (x0, y0), (x1, y1) = pts
                if abs(y0 - y1) < 1e-9 and abs(abs(x1 - x0) - 31.5) < 1e-6:
                    p["h"].append((min(x0, x1), y0))
                if abs(x0 - x1) < 1e-9 and abs(abs(y1 - y0) - 31.5) < 1e-6:
                    p["v"].append((x0, min(y0, y1)))
        elif col in ("r", "b"):
            seen = True
            p[col].extend(pts)
    panels.append(p)
    numlab = [(x, y, float(s)) for x, y, s in labels if re.fullmatch(r"[-\d.]+", s)]
    names = ("Wigley", "Series60", "DTMB5415", "KCS")
    rows, cal = [], {}
    for name, p in zip(names, panels):
        hx = min(x for x, _ in p["h"])
        hy = sorted({y for x, y in p["h"] if abs(x - hx) < 1e-6})
        vy = min(y for _, y in p["v"])
        vx = sorted({x for x, y in p["v"] if abs(y - vy) < 1e-6})
        ylab = [v for _, v in sorted([(y, v) for x, y, v in numlab if hx - 400 < x < hx and min(abs(y - h) for h in hy) < 60])][: len(hy)]
        xlab = [v for _, v in sorted([(x, v) for x, y, v in numlab if vy - 200 < y < vy and min(vx) - 200 < x < max(vx) + 200])][: len(vx)]
        ay, ax = np.polyfit(hy[: len(ylab)], ylab, 1), np.polyfit(vx[: len(xlab)], xlab, 1)
        cal[name] = {"y_ticks": list(zip(hy, ylab)), "x_ticks": list(zip(vx, xlab)),
                     "max_tick_residual_CW": float(np.max(np.abs(np.polyval(ay, hy[: len(ylab)]) - ylab))),
                     "max_tick_residual_F": float(np.max(np.abs(np.polyval(ax, vx[: len(xlab)]) - xlab)))}
        for c, nm in (("r", "near"), ("b", "far")):
            pts = np.array(p[c])
            F, C = np.polyval(ax, pts[:, 0]), np.polyval(ay, pts[:, 1])
            for f, cw in sorted(zip(F, C)):
                rows.append((name, nm, f"{f:.5f}", f"{cw:.6e}"))
    write_csv(out / "nm_huang2013_fig4_cw.csv", ["hull", "estimate", "F", "C_W"], rows,
              comment=["Huang, Li, Noblesse, Yang and Duan (2013), IWWWFB 28, Fig. 4: Neumann-Michell C_W, 'near' (hull pressure) and 'far' (Havelock formula), hull fixed.",
                       "Extracted from the vector polylines of the PDF figure; axis calibration from the tick marks (see nm_published/README.md)."])
    (out / "nm_fig4_calibration.json").write_text(json.dumps(cal, indent=1) + "\n")
    return cal


def main():
    bench, raw = Path(sys.argv[1]), Path(sys.argv[2])
    c1 = series60(bench, raw)
    c2 = jbc(bench, raw)
    c3 = nm_curves(bench, raw)
    print(json.dumps({"series60": c1, "jbc": c2, "nm": c3}, indent=1))


if __name__ == "__main__":
    main()
