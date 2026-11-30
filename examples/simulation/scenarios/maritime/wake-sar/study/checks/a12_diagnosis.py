# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Damping-model diagnosis (independent check). Report only; no slick contrast is computed here.
# 1. Damping-ratio sign convention: properties of the earlier form (C18 eq. 2 at theta = 0) and of
#    the elastic-film form printed by Ermakov et al. (2018) eq. 6. Formula properties only.
# 2. The clean KHCC composite (sea-clutter study port) at every data condition: components, shares,
#    PR, n(k_B), input and viscous terms at k_B, the Bragg-removed "floor" contrast. Clean model
#    only.
# 3. The wind-input reduction at the Bragg level: B(k_B) with the earlier damping form, at
#    u*_f/u* = 1 and 0.65.
# 4. Clean-model comparisons: Hansen et al. (2016) Table I PR; Ermakov et al. (2016, 2018) TS-X clean NRCS.
import os as _os
from pathlib import Path as _Path

_ROOT = _Path(__file__).resolve().parents[7]
import csv
import json
import math
import sys

SC = str(_ROOT / "examples/simulation/scenarios/maritime/sea-clutter-sar/study")
REF = str(_ROOT / "examples/simulation/scenarios/maritime/wake-sar/study/reference") + "/"
sys.path.insert(0, SC)
import kudryavtsev as K
import numpy as np
from study_common import wrap_angle

RHO, NU, SIG, G = 1025.0, 1.0e-6, K.SURFACE_TENSION_M3_S2, K.GRAVITY_MPS2
C_LIGHT = 299792458.0


def omega(k):
    return np.sqrt(G * k + SIG * k ** 3)


def xy(k, e):
    w = omega(k)
    return e * k ** 2 / (RHO * np.sqrt(2.0 * NU * w ** 3)), e * k / (4.0 * RHO * NU * w)


def y_plus(k, e):   # earlier form: C18 eq. (2) with theta = 0
    x, y = xy(k, e)
    return (1 + x + x * y) / (1 + 2 * x + 2 * x * x)


def y_minus(k, e):  # Ermakov et al. 2018 eq. (6), elastic film
    x, y = xy(k, e)
    return (1 - x + x * y) / (1 - 2 * x + 2 * x * x)


def y_inext(k):
    return np.sqrt(2 * omega(k) / NU) / (8 * k)


class Damped(K.ShortWaveSpectrum):
    """KHCC B_K with the viscous term times y(k; E) and the growth law at u*_f = f u*."""

    def __init__(self, wind, e, ustar_factor=1.0, yfun=y_plus):
        super().__init__(wind)
        uf = wind.friction_velocity_mps * ustar_factor
        self.wf = K.Wind(wind.speed_mps, uf, K.roughness_length(uf))
        self.e, self.yfun = e, yfun

    def effective_growth(self, k_rad_m, phi_rad):
        k = np.asarray(k_rad_m, dtype=float)
        c = K.phase_speed(k)
        cb = K.GROWTH_COEFFICIENT * K.AIR_WATER_DENSITY_RATIO * (
            np.log(math.pi / (k * self.wf.roughness_m)) / K.VON_KARMAN - c / self.wf.friction_velocity_mps)
        wind_term = cb * (self.wf.friction_velocity_mps / c) ** 2
        visc = 4.0 * NU * k ** 2 / omega(k) * (self.yfun(k, self.e) if self.e > 0 else 1.0)
        return (wind_term - visc) * np.exp(-wrap_angle(np.asarray(phi_rad, dtype=float)) ** 2)


def clean(u10, k_r, theta, phi_h, pol):
    wind = K.wind_from_speed(u10)
    sp = K.ShortWaveSpectrum(wind)
    tilt = sp.slope_variances(K.K_LOWER_RAD_M, K.tilt_wavenumber(k_r))
    si2, sc2 = K.project_slope_variances(tilt["up"], tilt["cross"], phi_h)
    kwb = K.breaking_wavenumber_limit(k_r)
    q = K.breaking_fraction_variant(wind, kwb, "q_S")
    cosb = K.breaker_mean_cosine(wind, kwb)
    s = math.sqrt(si2)
    br0 = lambda th: K.sigma0_bragg_pure(sp, k_r, th, phi_h, pol)
    bragg = 0.5 * (br0(theta + s) + br0(theta - s))          # two-point tilt average
    spec = K.sigma0_specular(theta, si2, sc2)
    brk = float(K.sigma0_breaker_azimuthal(theta, phi_h, cosb))
    total = (bragg + spec) * (1 - q) + brk * q
    return {"bragg": bragg * (1 - q), "specular": spec * (1 - q), "breaking": brk * q, "total": total, "q": q}


def looks(code):
    if code == "unknown":
        return [0.0, 0.5 * math.pi, math.pi, 1.5 * math.pi]
    if code == "parallel":
        return [0.0, math.pi]
    return [math.radians(float(code))]


def mean_clean(u10, k_r, theta, look, pol):
    parts = [clean(u10, k_r, theta, p, pol) for p in looks(look)]
    return {key: float(np.mean([p[key] for p in parts])) for key in parts[0]}


def bragg_terms(u10, k_b, phi_h):
    wind = K.wind_from_speed(u10)
    c = float(K.phase_speed(k_b))
    cb = float(K.ShortWaveSpectrum(wind).growth_parameter(k_b))
    w_term = cb * (wind.friction_velocity_mps / c) ** 2
    visc = 4 * NU * k_b ** 2 / float(omega(k_b))
    return w_term, visc, 1.0 / float(K.inverse_n(k_b))


def bragg_ratio_a7(u10, k_b, phi_h, e, f):
    """10 log10 B_clean / B_film at k_B (folded), earlier form, u*_f = f u*. inf if B_film = 0."""
    wind = K.wind_from_speed(u10)
    b0 = float(K.ShortWaveSpectrum(wind).folded(k_b, phi_h))
    b1 = float(Damped(wind, e, f).folded(k_b, phi_h))
    return 10 * math.log10(b0 / b1) if b1 > 0 else float("inf")


def rows(name):
    with open(REF + name) as fh:
        return list(csv.DictReader(l for l in fh if not l.startswith("#")))


def db(v):
    return 10 * math.log10(v) if v > 0 else float("-inf")


out = {}
# ---- 1. damping-ratio forms -----------------------------------------------------------------
k = np.logspace(0, math.log10(2000), 6000)
forms = {}
for e_mn in (5, 15, 20, 22, 25.5, 30, 40, 70):
    e = e_mn * 1e-3
    yp, ym, yi = y_plus(k, e), y_minus(k, e), y_inext(k)
    ip, im = int(np.argmax(yp)), int(np.argmax(ym))
    forms[str(e_mn)] = {
        "plus_max": float(yp[ip]), "plus_k_at_max": float(k[ip]), "plus_min": float(yp.min()),
        "plus_max_over_inext": float(np.max(yp / yi)),
        "minus_max": float(ym[im]), "minus_k_at_max": float(k[im]), "minus_f_at_max_Hz": float(omega(k[im]) / 2 / math.pi),
        "minus_min": float(ym.min()), "minus_max_over_inext": float(np.max(ym / yi)),
    }
out["damping_forms"] = forms
out["E18_fig9c_check_E20"] = {f"k{kk}": {"plus": float(y_plus(kk, 0.02)), "minus": float(y_minus(kk, 0.02))}
                              for kk in (100.0, 217.0, 363.0)}
band_k = {"L 31": 31.0, "S 109": 109.0, "C 136": 136.0, "C 217": 217.0, "X 238": 238.0, "X 363": 363.0}
out["y_at_bands"] = {name: {str(e_mn): {"plus": float(y_plus(kk, e_mn * 1e-3)), "minus": float(y_minus(kk, e_mn * 1e-3)),
                                         "inext": float(y_inext(kk))} for e_mn in (15, 22, 31.6)}
                     for name, kk in band_k.items()}

# ---- 2/3. data rows ---------------------------------------------------------------------------
diag = []


def add_row(dataset, label, u10, k_b, theta_deg, look, e, pols=("VV",)):
    th = math.radians(theta_deg)
    k_r = k_b / (2 * math.sin(th))
    rec = {"dataset": dataset, "label": label, "U10": u10, "k_B": k_b, "inc": theta_deg, "look": look, "E": e}
    for pol in pols:
        c = mean_clean(u10, k_r, th, look, pol)
        rec[pol] = {"total_dB": db(c["total"]), "bragg_share": c["bragg"] / c["total"],
                    "specular_share": c["specular"] / c["total"], "breaking_share": c["breaking"] / c["total"],
                    "floor_contrast_dB": db(c["total"] / (c["specular"] + c["breaking"])) if c["specular"] + c["breaking"] > 0 else float("inf")}
    w_term, visc, n = bragg_terms(u10, k_b, 0.0)
    rec.update({"n": n, "wind_term": w_term, "viscous": visc,
                "yplus": float(y_plus(k_b, e)), "yminus": float(y_minus(k_b, e)),
                "visc_yplus_over_wind": visc * float(y_plus(k_b, e)) / w_term if w_term > 0 else float("inf")})
    phis = looks(look)
    rec["A7_bragg_dB"] = {str(f): float(np.mean([min(bragg_ratio_a7(u10, k_b, p, e, f), 60.0) for p in phis]))
                          for f in (1.0, 0.65)}
    diag.append(rec)
    return rec


seen = {}
for r in rows("slick_contrast_gade1998_digitized.csv"):
    if "clipped" in r["note"]:
        continue
    key = (r["panel"], r["k_br_rad_m"])
    if key in seen:
        continue
    seen[key] = 1
    add_row("gade", f'{r["panel"]} {r["instrument"]}', float(r["U10_m_s"]), float(r["k_br_rad_m"]),
            float(r["incidence_deg"]), "unknown", 0.015)

KX = 2 * math.pi * 9.65e9 / C_LIGHT
held = []
for r in rows("slick_contrast_ermakov2012.csv"):
    if r["band"] != "X" or not r["incidence_deg"]:
        continue
    if r["kind"] == "digitized" and r["date"] == "2011":
        continue
    if "blue cross" in r["instrument"] and r["film"] != "DA":
        continue
    u = r["U10_m_s"]
    u10 = 0.5 * sum(float(x) for x in u.split("-")) if "-" in u else float(u)
    lk = r["look"]
    if "k||V" in lk:
        look = "parallel"
    elif "perpendicular" in lk:
        look = "90"
    elif "kV~" in lk:
        look = lk.split("~")[1].split(" ")[0]
    elif lk == "kV=90":
        look = "90"
    else:
        look = "unknown"
    th = float(r["incidence_deg"])
    e = 0.070 if r["film"] == "DA" else 0.022
    key = (u10, th, look, e)
    if key in seen:
        continue
    seen[key] = 1
    held.append(add_row("ermakov2012", f'{r["instrument"]} {r["kind"]}', u10, 2 * KX * math.sin(math.radians(th)),
                        th, look, e, pols=("VV", "HH")))

for r in rows("slick_contrast_ermakov2018.csv"):
    z0 = 1e-4
    u6 = float(r["U_m_s"])
    u10 = u6
    for _ in range(50):   # U10 from the 6 m reading on the KHCC log profile
        z0 = K.wind_from_speed(u10).roughness_m
        u10 = u6 * math.log(10 / z0) / math.log(6 / z0)
    k_r = 2 * math.pi * float(r["frequency_GHz"]) * 1e9 / C_LIGHT
    th = float(r["incidence_deg"])
    add_row("ermakov2018", f'{r["sensor"]} {r["transect"]} {r["band"]}', u10, 2 * k_r * math.sin(math.radians(th)),
            th, r["kV_deg"], 0.0316, pols=("VV", "HH"))
out["rows"] = diag

# ---- 4. clean comparisons ---------------------------------------------------------------------
kc = 2 * math.pi * 5.405e9 / C_LIGHT
pr = []
for r in rows("clean_sea_polarization_hansen2016.csv"):
    th = math.radians(float(r["incidence_deg"]))
    phi = math.pi - math.radians(float(r["dphi_deg"]))
    vv = clean(float(r["U_m_s"]), kc, th, phi, "VV")
    hh = clean(float(r["U_m_s"]), kc, th, phi, "HH")
    pr.append({"id": r["id"], "inc": float(r["incidence_deg"]), "U": float(r["U_m_s"]),
               "PR_measured": float(r["PR_measured"]), "PR_bragg_published": float(r["PR_bragg"]),
               "PR_model": hh["total"] / vv["total"], "PR_model_bragg_only": hh["bragg"] / vv["bragg"],
               "model_breaking_share_VV": vv["breaking"] / vv["total"],
               "model_breaking_share_HH": hh["breaking"] / hh["total"]})
out["hansen2016_PR"] = pr
kx = 2 * math.pi * 9.65e9 / C_LIGHT
tsx = []
for label, u6, inc, phi_deg, vv_obs, hh_obs in (("2014-08-31", 7.0, 37.0, 40.0, -17.5, -19.5),
                                                ("2015-08-03", 5.0, 32.5, 180.0, -14.5, -16.0)):
    u10 = u6
    for _ in range(50):
        z0 = K.wind_from_speed(u10).roughness_m
        u10 = u6 * math.log(10 / z0) / math.log(6 / z0)
    vv = clean(u10, kx, math.radians(inc), math.radians(phi_deg), "VV")
    hh = clean(u10, kx, math.radians(inc), math.radians(phi_deg), "HH")
    tsx.append({"case": label, "U10": u10, "inc": inc, "VV_obs_dB": vv_obs, "HH_obs_dB": hh_obs,
                "VV_model_dB": db(vv["total"]), "HH_model_dB": db(hh["total"]),
                "VV_shares": {k2: vv[k2] / vv["total"] for k2 in ("bragg", "specular", "breaking")},
                "HH_shares": {k2: hh[k2] / hh["total"] for k2 in ("bragg", "specular", "breaking")}})
out["tsx_clean_nrcs"] = tsx
low = []
for u10 in (2.5, 2.6, 3.0, 3.1, 4.0, 5.0):
    sp = K.ShortWaveSpectrum(K.wind_from_speed(u10))
    roots = [b for b in sp.breakpoints if b < K.K_GAMMA_RAD_M]
    for inc in (32.0, 36.0, 60.0):
        kb = 2 * kx * math.sin(math.radians(inc))
        c = mean_clean(u10, kx, math.radians(inc), "unknown", "VV")
        low.append({"U10": u10, "inc": inc, "k_B": kb, "beta_nu_zero_crossings": list(sp.breakpoints)[:4],
                    "VV_total_dB": db(c["total"]), "bragg_share": c["bragg"] / c["total"],
                    "B_folded_kB_upwind": float(sp.folded(kb, math.pi))})
out["low_wind_X"] = low

with open(sys.argv[1], "w") as fh:
    json.dump(out, fh, indent=1, default=float)

# ---- short printout -------------------------------------------------------------------------
print("damping forms (E mN/m: + max, k; - max, k, f; - max/inext; + min):")
for e_mn, f in forms.items():
    print(f"  {e_mn:>5}: +{f['plus_max']:.2f} @{f['plus_k_at_max']:.0f}  -{f['minus_max']:.2f} @{f['minus_k_at_max']:.0f} "
          f"({f['minus_f_at_max_Hz']:.1f} Hz)  -/inext {f['minus_max_over_inext']:.2f}  +min {f['plus_min']:.3f}  -min {f['minus_min']:.3f}")
print("E18 Fig 9c (E 20 mN/m):", out["E18_fig9c_check_E20"])
for name, d in out["y_at_bands"].items():
    print("  y at", name, {e: (round(v["plus"], 2), round(v["minus"], 2)) for e, v in d.items()})
print("rows: dataset label U10 kB inc look | n  W  V*y+/W  y+ y- | VV dB, Bragg/spec/brk share, floor | Bragg dB u*f 1, 0.65")
for r in diag:
    v = r["VV"]
    print(f"{r['dataset'][:8]:8} {r['label'][:28]:28} {r['U10']:5.2f} {r['k_B']:6.1f} {r['inc']:4.1f} {r['look']:>8} | "
          f"{r['n']:.2f} {r['wind_term']:.2e} {r['visc_yplus_over_wind']:.2f} {r['yplus']:.2f} {r['yminus']:.2f} | "
          f"{v['total_dB']:6.1f} {v['bragg_share']:.2f}/{v['specular_share']:.2f}/{v['breaking_share']:.3f} {v['floor_contrast_dB']:5.1f} | "
          f"{r['A7_bragg_dB']['1.0']:.2f} {r['A7_bragg_dB']['0.65']:.1f}"
          + (f" | HH {r['HH']['total_dB']:.1f} brk {r['HH']['breaking_share']:.2f} floor {r['HH']['floor_contrast_dB']:.1f}" if "HH" in r else ""))
print("Hansen 2016 PR (id inc U: measured / published Bragg / model total / model Bragg-only; model breaking share VV, HH):")
for p in pr:
    print(f"  {p['id']} {p['inc']:.0f} {p['U']:.1f}: {p['PR_measured']:.2f} / {p['PR_bragg_published']:.2f} / "
          f"{p['PR_model']:.2f} / {p['PR_model_bragg_only']:.2f}; {p['model_breaking_share_VV']:.3f}, {p['model_breaking_share_HH']:.3f}")
print("TS-X clean NRCS:", json.dumps(tsx, indent=0, default=float))
print("low-wind X clean:")
for l in low:
    print(f"  U10 {l['U10']} inc {l['inc']} kB {l['k_B']:.0f}: VV {l['VV_total_dB']:.1f} dB, Bragg share {l['bragg_share']:.3f}, "
          f"B(kB) {l['B_folded_kB_upwind']:.2e}, zero crossings {[round(x, 1) for x in l['beta_nu_zero_crossings']]}")
