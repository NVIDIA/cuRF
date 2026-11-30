# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Transcribe the retrieved KCS and KVLCC2 benchmark files into the CSV and JSON tables of this directory.

The raw files are untrusted data: this script only parses numbers from them (zip members are read in
memory, never extracted or executed). Run inside the development container with ``python -I``:

    python -I derive_tables.py BENCHMARK_DIR [WAVE_GLOBAL_DAT]

WAVE_GLOBAL_DAT is the Gothenburg 2000 KCS file ``wave_global.dat`` (1.45 MB, kept outside the
repository; README.md gives its URL and SHA-256). Without it, the multi-cut table is not rewritten.
Every number written is a transcription or a closed-form integral of the published offsets; nothing
comes from a wave model.
"""

import csv
import json
import math
import re
import sys
import zipfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from xls_cells import cells  # noqa: E402


def read_offsets(zip_path: Path):
    """Stations [(x_ap, y[], z_base[])] and the centerline profile (x_ap[], z_base[]) of a .fix/.prf pair."""
    zf = zipfile.ZipFile(zip_path)
    fix = next(n for n in zf.namelist() if n.lower().endswith(".fix"))
    prf = next(n for n in zf.namelist() if n.lower().endswith(".prf"))
    head, body = zf.read(fix).decode("latin-1").split("\n", 1)
    tok = body.split()
    count, p, stations = int(tok[0]), 1, []
    for _ in range(count):
        x, m = float(tok[p]), int(tok[p + 1])
        p += 2
        y = np.array(tok[p:p + m], float)
        p += m
        z = np.array(tok[p:p + m], float)
        p += m
        stations.append((x, y, z))
    if p != len(tok):
        raise ValueError("trailing tokens in the body plan")
    ptok = zf.read(prf).decode("latin-1").split()
    n = int(ptok[0])
    xp = np.array(ptok[1:1 + n], float)
    zp = np.array(ptok[1 + n:1 + 2 * n], float)
    if 1 + 2 * n != len(ptok):
        raise ValueError("trailing tokens in the profile")
    return head.strip(), stations, (xp, zp)


def station_profile(y, z, zq):
    """Half-breadth of one station at heights zq: linear in z, the largest y where z repeats (flat bottom)."""
    zu = np.unique(z)
    yu = np.array([y[z == v].max() for v in zu])
    return np.interp(zq, zu, yu, left=0.0, right=0.0)


def profile_crossings(xp, zp, level):
    """x where the centerline profile polyline crosses the height `level`."""
    out = []
    for i in range(len(xp) - 1):
        z0, z1 = zp[i] - level, zp[i + 1] - level
        if z0 == 0.0:
            out.append(xp[i])
        elif z0 * z1 < 0.0:
            out.append(xp[i] + (xp[i + 1] - xp[i]) * z0 / (z0 - z1))
    return sorted(out)


def offsets_checks(stations, profile, T, n_z=2000):
    """Closed-form integrals of the published offsets at the draft T (trapezoid in z per station and in x)."""
    xs = np.array([s[0] for s in stations])
    zq = np.linspace(0.0, T, n_z + 1)
    area = np.array([2.0 * np.trapezoid(station_profile(y, z, zq), zq) for _, y, z in stations])
    bwl = np.array([2.0 * station_profile(y, z, np.array([T]))[0] for _, y, z in stations])
    vol = float(np.trapezoid(area, xs))
    lcb = float(np.trapezoid(area * xs, xs) / vol)
    cross = profile_crossings(*profile, T)
    return {
        "draft_m": T,
        "displacement_m3": round(vol, 1),
        "lcb_from_ap_m": round(lcb, 3),
        "max_section_area_m2": round(float(area.max()), 2),
        "waterline_breadth_max_m": round(float(bwl.max()), 3),
        "waterline_ends_from_profile_m": [round(cross[0], 3), round(cross[-1], 3)],
        "waterline_length_m": round(cross[-1] - cross[0], 3),
        "method": "station areas 2*int_0^T y dz (2000 trapezoids, y linear in z, largest y where z repeats), "
                  "trapezoid in x over the stations; waterline ends where the centerline profile crosses z = T",
    }


def write_offsets(stations, profile, out_dir: Path, stem: str):
    with open(out_dir / f"{stem}_offsets_stations.csv", "w", newline="") as handle:
        w = csv.writer(handle, lineterminator="\n")
        w.writerow(["station", "x_from_ap_m", "point", "half_breadth_m", "z_from_base_m"])
        for i, (x, y, z) in enumerate(stations):
            for j in range(len(y)):
                w.writerow([i, f"{x:.4f}", j, f"{y[j]:.4f}", f"{z[j]:.4f}"])
    with open(out_dir / f"{stem}_centerline_profile.csv", "w", newline="") as handle:
        w = csv.writer(handle, lineterminator="\n")
        w.writerow(["point", "x_from_ap_m", "z_from_base_m"])
        for i, (x, z) in enumerate(zip(*profile)):
            w.writerow([i, f"{x:.4f}", f"{z:.4f}"])


def read_tecplot_zones(path: Path):
    lines = path.read_text(encoding="latin-1").splitlines()
    heads = [i for i, line in enumerate(lines) if line.startswith("ZONE")] + [len(lines)]
    zones = []
    for a, b in zip(heads[:-1], heads[1:]):
        spec = dict(re.findall(r"(\w+)=(\w+)", lines[a + 1]))
        vals = np.array(" ".join(lines[a + 3:b]).split(), float)
        if "N" in spec:
            n = int(spec["N"])
            zones.append({"title": lines[a], "xyz": vals[:3 * n].reshape(3, n), "fe": True})
        else:
            i, j = int(spec["I"]), int(spec["J"])
            zones.append({"title": lines[a], "xyz": vals[:3 * i * j].reshape(3, j, i), "fe": False})
    return zones


def kcs(bench: Path, wave_global: Path | None):
    raw = bench / "kcs" / "raw"
    out = bench / "kcs"
    name, stations, profile = read_offsets(raw / "g2000_offsets" / "kcs_offsets.ZIP")
    write_offsets(stations, profile, out, "kcs")
    checks = offsets_checks(stations, profile, 10.8)

    # Single cut y/L = 0.1509 (G2000 wave_cut.dat), columns x/L, y/L, z/L.
    cut = np.array([list(map(float, l.split())) for l in
                    (raw / "g2000_wave_cut" / "wave_cut.dat").read_text().splitlines()[4:] if l.strip()])
    # Hull wave profile (G2000 waveprof.dat), columns x/L, h (cm), h/L.
    prof = np.array([list(map(float, l.split())) for l in
                     (raw / "g2000_wave_profile" / "waveprof.dat").read_text().splitlines()[3:] if l.strip()])
    with open(out / "kcs_hull_wave_profile_fr026.csv", "w", newline="") as handle:
        w = csv.writer(handle, lineterminator="\n")
        w.writerow(["x_over_Lpp_aft_positive", "X_ship_over_Lpp_bow_positive", "h_cm_model", "h_over_Lpp"])
        for x, h, hl in prof:
            w.writerow([f"{x:.4f}", f"{-x:.4f}", f"{h:.3f}", f"{hl:.6f}"])

    cut_check = None
    if wave_global is not None:
        zones = read_tecplot_zones(wave_global)
        grid = next(z for z in zones if not z["fe"] and z["xyz"].shape[1] == 36)["xyz"]
        X, Y, Z = grid
        ys = -Y[:, 0]
        if np.ptp(X, axis=0).max() > 1e-6 or np.ptp(Y, axis=1).max() > 1e-6:
            raise ValueError("the cut grid is not rectilinear")
        row = int(np.argmin(np.abs(ys - 0.1509)))
        inside = (cut[:, 0] >= X[row, 0]) & (cut[:, 0] <= X[row, -1])
        diff = np.interp(cut[inside, 0], X[row], Z[row]) - cut[inside, 2]
        cut_check = {"max_abs_diff_over_max_abs_cut": float(np.max(np.abs(diff)) / np.max(np.abs(cut[:, 2]))),
                     "rms_diff_over_rms_cut": float(np.sqrt(np.mean(diff ** 2) / np.mean(cut[inside, 2] ** 2)))}
        with open(out / "kcs_wave_cuts_fr026.csv", "w", newline="") as handle:
            w = csv.writer(handle, lineterminator="\n")
            w.writerow(["x_over_Lpp_aft_positive", "X_ship_over_Lpp_bow_positive"]
                       + [f"zeta_over_Lpp_at_y_{v:.4f}" for v in ys])
            for k in range(X.shape[1]):
                w.writerow([f"{X[0, k]:.6f}", f"{-X[0, k]:.6f}"] + [f"{Z[j, k]:.4e}" for j in range(len(ys))])

    # Tokyo 2015 Case 2.1 resistance, sinkage and trim (NMRI EFD).
    sheet = [c for c in cells(raw / "t2015_case21_resistance" / "vary_Fr_2-1.xls") if c[0] == "Sheet1"]
    rows = {}
    for _, r, c, v in sheet:
        if isinstance(v, float) and 4 <= r <= 9:
            rows.setdefault(r, {})[c] = v
    re_by_fn = {0.108: 5.23e6, 0.152: 7.33e6, 0.195: 9.42e6, 0.227: 1.10e7, 0.260: 1.26e7, 0.282: 1.36e7}
    with open(out / "kcs_resistance.csv", "w", newline="") as handle:
        w = csv.writer(handle, lineterminator="\n")
        w.writerow(["source", "condition", "Fn_Lpp", "Re_Lpp", "CT_e3", "UD_CT_percent", "S_over_Lpp2",
                    "sinkage_mean_cm_model", "trim_deg_bow_up", "CF_ITTC1957_e3"])
        for r in sorted(rows):
            d = rows[r]
            fn = round(d[2], 3)
            rey = re_by_fn[fn]
            cf = 0.075 / (math.log10(rey) - 2.0) ** 2
            w.writerow(["T2015 Case 2.1 (NMRI)", "free sinkage and trim, with rudder, no propeller", f"{fn:.3f}",
                        f"{rey:.3e}", f"{d[3]:.3f}", "1.0", "0.1803", f"{d[6]:.3f}", f"{d[7]:.3f}",
                        f"{1e3 * cf:.4f}"])
        cf = 0.075 / (math.log10(1.4e7) - 2.0) ** 2
        w.writerow(["G2000/T2005 (KRISO)", "fixed (static orientation), bare hull, no rudder, no propeller",
                    "0.260", "1.400e+07", "3.560", "0.64 (G2000) / 1.00 (T2005)", "0.1781", "", "",
                    f"{1e3 * cf:.4f}"])

    # Measured C_W (Prohaska rule): Prohaska's line
    # C_T/C_F = (1 + k) + c Fn^4/C_F, least squares over the T2015 points with Fn <= 0.20, ITTC 1957 C_F;
    # the 1-sigma of (1 + k) propagates U_D = 1 % of C_T through the fit.
    pts = []
    for r in sorted(rows):
        fn = round(rows[r][2], 3)
        cf_i = 0.075 / (math.log10(re_by_fn[fn]) - 2.0) ** 2
        pts.append((fn, re_by_fn[fn], rows[r][3] * 1e-3, cf_i))
    fit = [(fn ** 4 / cf_i, ct / cf_i) for fn, _, ct, cf_i in pts if fn <= 0.20]
    xs = np.array([p[0] for p in fit])
    rs = np.array([p[1] for p in fit])
    sxx = float(np.sum((xs - xs.mean()) ** 2))
    slope = float(np.sum((xs - xs.mean()) * (rs - rs.mean())) / sxx)
    one_k = float(rs.mean() - slope * xs.mean())
    sigma = float(0.01 * rs.mean() * math.sqrt(1.0 / len(xs) + xs.mean() ** 2 / sxx))
    with open(out / "kcs_cw_measured.csv", "w", newline="") as handle:
        w = csv.writer(handle, lineterminator="\n")
        w.writerow(["source", "Fn_Lpp", "S_over_Lpp2", "CT_e3", "CF_e3", "CR_e3_upper_bound_k0",
                    "CW_e3", "CW_e3_k_minus_2sigma", "CW_e3_k_plus_2sigma", "RW_over_half_rho_U2_Lpp2_e3"])
        rows_out = [("T2015 Case 2.1 (NMRI, free sinkage and trim, rudder)", fn, 0.1803, ct, cf_i)
                    for fn, _, ct, cf_i in pts]
        rows_out.append(("G2000 (KRISO, fixed, bare hull)", 0.260, 0.1781, 3.560e-3,
                         0.075 / (math.log10(1.4e7) - 2.0) ** 2))
        for src, fn, s, ct, cf_i in rows_out:
            cw = ct - one_k * cf_i
            w.writerow([src, f"{fn:.3f}", f"{s:.4f}", f"{1e3 * ct:.3f}", f"{1e3 * cf_i:.4f}",
                        f"{1e3 * (ct - cf_i):.4f}", f"{1e3 * cw:.4f}",
                        f"{1e3 * (ct - (one_k - 2 * sigma) * cf_i):.4f}",
                        f"{1e3 * (ct - (one_k + 2 * sigma) * cf_i):.4f}", f"{1e3 * cw * s:.5f}"])
    checks["prohaska"] = {"one_plus_k": round(one_k, 4), "sigma_1": round(sigma, 4), "slope_c": round(slope, 4),
                          "points_Fn": [p[0] for p in pts if p[0] <= 0.20]}
    return name, checks, cut_check


def kvlcc2(bench: Path):
    name, stations, profile = read_offsets(bench / "kvlcc2" / "raw" / "g2000_offsets" / "kvlcc2_offsets.ZIP")
    write_offsets(stations, profile, bench / "kvlcc2", "kvlcc2")
    return name, offsets_checks(stations, profile, 20.8)


def main():
    bench = Path(sys.argv[1])
    wave_global = Path(sys.argv[2]) if len(sys.argv) > 2 else None
    kname, kchecks, cut_check = kcs(bench, wave_global)
    vname, vchecks = kvlcc2(bench)
    report = {"kcs": {"offsets_title": kname, "checks": kchecks, "cut_file_vs_global_grid": cut_check},
              "kvlcc2": {"offsets_title": vname, "checks": vchecks}}
    (bench / "offsets_checks.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
