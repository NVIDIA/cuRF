# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The SAR check of the global Kelvin amplitude calibration.

    python w10_sar_check.py list [STAGE]                 # run names (stages: base fdr9 fdr7)
    python w10_sar_check.py run --sdk SDK [NAME ...]     # build and run (inside the container)
    python w10_sar_check.py analyze                      # checks S0-S4, figures, summary

Runs on an SDK with the calibration, for the four core X-VV 30 deg cases of kelvin_sensitivity.py:

  calibrations and sea twins   the arm-contrast and locus reference
  CASE-a1    the reference wake config unpinned: production (s = 0.407); its film_vessel record
             gives the dark-wake pins; its measured horizon is not used as a pin
  CASE-k0    components.kelvin false, pins (the locus background)
  CASE-w10   the reference wake config with the sensitivity variants' pins, kelvin_history_s pinned
             to the stored thin-ship horizon of kelvin-sensitivity/summary.json, the unscaled mesh
             and no kelvin_amplitude_scale key (production amplitude)
  CASE-s1    CASE-w10 with the per-vessel override kelvin_amplitude_scale: 1 (the uncalibrated
             thin-ship amplitude, same pins; reproduces the stored a = 1 row)

Configs, pins, masks, measures and estimators are kelvin_sensitivity.py's, unchanged; the stored
kelvin-sensitivity/summary.json supplies the bracketing amplitudes (a = 0.25, 0.5), the thresholds
delta and the realization-null clutter rms for the visibility V. Everything goes to
data/output/w10-sar-check/ (runs/, figures/, summary.md, summary.json).

The cases are the feeder's (kelvin_sensitivity.CASES). The check passed on an earlier pair of
hulls (a 366 m container ship at 12 m/s and a 147.2 m destroyer at 8 m/s) whose meshes are not
distributed; that result is the record and is not reproduced by a run on the feeder, which needs
kelvin_sensitivity.py run on the feeder first for the stored summary.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import kelvin_sensitivity as ks  # noqa: E402

w5 = ks.w5
EXAMPLE = ks.EXAMPLE
STORED_PATH = EXAMPLE / "data" / "output" / "kelvin-sensitivity" / "summary.json"
OUT = EXAMPLE / "data" / "output" / "w10-sar-check"

# kelvin_sensitivity.py keeps its output directories as module globals; point them here so its
# run(), pins_of() and Study read and write this check's runs (kelvin-sensitivity/ is not touched).
ks.OUT, ks.RUNS, ks.MESHES, ks.FIGURES = OUT, OUT / "runs", OUT / "meshes", OUT / "figures"
RUNS, FIGURES = ks.RUNS, ks.FIGURES

CASES = ks.CASES
SCALE = 0.407                     # the global Kelvin amplitude calibration
RESISTANCE_RATIO = SCALE ** 2     # 0.165649
INTERP_T = math.log2(SCALE / 0.25)
CHECK_TOL_DB = 0.05               # S0
RESISTANCE_REL_TOL = 1e-4         # S1 (L5)
# Per hull tag (the case-name prefix): the window around the feeder's block coefficient (0.5997) and
# the Kelvin validity warnings its kelvin_vessel record carries (none: the feeder has no transom).
HULL_TAGS = tuple(dict.fromkeys(c.split("-", 1)[0] for c in CASES))        # fdr9, fdr7
BLOCK_WINDOWS = dict.fromkeys(HULL_TAGS, (0.57, 0.67))
EXPECTED_WARNINGS = {h: [] for h in HULL_TAGS}
TAGS = ("a1", "k0", "w10", "s1")


def stored() -> dict:
    return json.loads(STORED_PATH.read_text())


def hull(case: str) -> str:
    return case.split("-", 1)[0]


def split(name: str) -> tuple[str, str]:
    for tag in TAGS:
        if name.endswith(f"-{tag}"):
            return name[: -len(tag) - 1], tag
    return name, ""


def stages() -> dict[str, list[str]]:
    base = ks.CALIBRATIONS + ks.twins() + [f"{c}-a1" for c in CASES]
    out = {"base": base}
    for h in HULL_TAGS:
        out[h] = [f"{c}-{t}" for c in CASES if hull(c) == h for t in ("k0", "w10", "s1")]
    return out


# --- configs -----------------------------------------------------------------------------------------

_ks_config = ks.config


def config(name: str) -> dict:
    """kelvin_sensitivity.config for the calibrations, twins, a1 and k0; w10 and s1 from its pinned
    a = 1 variant (a1p) with the stored thin-ship horizon in place of the measured one."""
    base, tag = split(name)
    if tag not in ("w10", "s1"):
        return _ks_config(name)
    cfg = _ks_config(f"{base}-a1p")
    horizon = float(stored()["cases"][base]["kelvin_history_s"])
    wake = cfg["models"][w5.WAKE]["params"]
    (vessel,) = wake["vessels"]
    wake["kelvin_history_s"] = horizon
    vessel.pop("kelvin_amplitude_scale", None)
    cfg["name"] = name
    cfg["study"].update(variant=tag, kelvin_history_s=horizon, kelvin_history_source="kelvin-sensitivity/summary.json")
    cfg["study"].pop("amplitude_factor", None)
    if tag == "s1":
        vessel["kelvin_amplitude_scale"] = 1.0
        cfg["study"]["kelvin_amplitude_scale"] = 1.0
    return cfg


# kelvin_sensitivity.run builds each run's config through its module-level config().
ks.config = config


# --- analysis ----------------------------------------------------------------------------------------


def record(name: str, event: str) -> dict | None:
    found = ks.records(RUNS / name, event)
    return found[-1] if found else None


def horizon_of(name: str):
    found = [r for r in ks.records(RUNS / name, "reserve_samples") if "kelvin_horizon_s" in r]
    return (found[-1]["kelvin_horizon_s"], found[-1].get("kelvin_tail_rms_m")) if found else (None, None)


def window(lo: float, hi: float, value: float) -> dict:
    return {"window": [lo, hi], "value": value, "pass": bool(lo <= value <= hi)}


class Check:
    def __init__(self):
        sys.path.insert(0, str(EXAMPLE / "scripts"))
        import make_review  # noqa: PLC0415
        self.mr = make_review
        self.run = make_review.Run(RUNS, OUT)
        self.status = ks.status_lines()
        self.stored = stored()

    def measures(self, case: str) -> dict:
        run, ref = self.run, self.stored["cases"][case]
        twin = w5.load_config(case)["twin"]
        names = {"twin": twin, **{t: f"{case}-{t}" for t in TAGS}}
        a1 = names["a1"]
        pins, _ = ks.pins_of(case)
        geo = ks.Geometry(run.config(a1), pins, record(a1, "kelvin_vessel"))
        ml = {k: run.multilook(v)[0] for k, v in names.items()}
        _, mx, my = run.multilook(a1)
        X, Y = np.meshgrid(mx, my)
        m = geo.masks(X, Y, float(mx[1] - mx[0]))
        out = {"names": names, "pins": pins, "s_max_m": m["smax"], "stored_s_max_m": ref["s_max_m"]}

        # arm-band contrast (kelvin_sensitivity measure 1)
        arm = {}
        for key in TAGS:
            entry, both_c, both_t = {}, [], []
            for side, mask in m["arms"].items():
                cs = [ml[key][mask & (m["sub"] == k)].sum() for k in range(ks.SUB_BINS)]
                ts = [ml["twin"][mask & (m["sub"] == k)].sum() for k in range(ks.SUB_BINS)]
                c, se = ks.jackknife(cs, ts)
                entry[side] = {"C_db": c, "se_db": se}
                both_c.append(cs)
                both_t.append(ts)
            c, se = ks.jackknife(np.sum(both_c, 0), np.sum(both_t, 0))
            entry["both"] = {"C_db": c, "se_db": se, "cells": int(sum(np.count_nonzero(v) for v in m["arms"].values()))}
            arm[key] = entry
        out["arm_contrast"] = arm

        # change visibility (measure 3) against the stored realization-null clutter rms
        w = m["wedge"]
        arms_mask = m["arms"]["port"] | m["arms"]["starboard"]
        vis = {"wedge_cells": int(np.count_nonzero(w)), "stored_wedge_cells": ref["visibility"]["wedge_cells"],
               "clutter_rms_db": ref["visibility"]["clutter_rms_db"],
               "arms_clutter_rms_db": ref["visibility"]["arms"]["clutter_rms_db"],
               "reference": "stored kelvin-sensitivity twin-s2 minus twin rms (TWIN-s2 not rerun)", "arms": {}}
        for p, q in (("w10", "s1"), ("w10", "a1"), ("w10", "k0"), ("s1", "k0"), ("a1", "k0"), ("s1", "a1")):
            d = ml[p][w], ml[q][w]
            diff = ks.db(d[0]) - ks.db(d[1])
            rms = float(np.sqrt(np.mean(diff ** 2)))
            vis[f"{p}-{q}"] = {"rms_db": rms, "V": rms / vis["clutter_rms_db"], "mean_db": float(np.mean(diff))}
            da = ks.db(ml[p][arms_mask]) - ks.db(ml[q][arms_mask])
            vis["arms"][f"{p}-{q}"] = float(np.sqrt(np.mean(da ** 2))) / vis["arms_clutter_rms_db"]
        out["visibility"] = vis

        # Kelvin locus power (measure 2)
        s0, x, y = {}, None, None
        for key in ("twin",) + TAGS:
            s0[key], x, y = run.sigma0(names[key])
            s0[key] = s0[key].astype(np.float64)
        Xs, Ys = np.meshgrid(x, y)
        ms = geo.masks(Xs, Ys, ks.MULTILOOK * float(x[1] - x[0]))
        mean = float(s0["twin"][ms["wedge"]].mean())
        sp = ks.Spectrum(geo, x, y, float(x[1] - x[0]), None, mean)
        P = {k: sp.power(v) for k, v in s0.items()}
        spec = {"dk_rad_m": sp.dk}
        for branch in ("all", "transverse", "divergent"):
            loc = sp.locus(geo.k0, branch)
            background = float(P["k0"][loc].sum())
            entry = {"cells": int(np.count_nonzero(loc)), "stored_cells": ref["spectral"][branch]["cells"],
                     "background_vs_twin_db": float(ks.db(background / P["twin"][loc].sum()))}
            for key in ("a1", "w10", "s1"):
                signal = float(sp.power(s0[key] - s0["k0"] + mean)[loc].sum())
                entry[key] = {"signal_to_background_db": float(ks.db(signal / background)),
                              "total_to_background_db": float(ks.db(P[key][loc].sum() / background))}
            spec[branch] = entry
        out["spectral"] = spec
        out["_plot"] = {"ml": ml, "mx": mx, "my": my, "geo": geo, "m": m}
        return out

    def records(self, case: str) -> dict:
        out, film_ref = {}, None
        for tag in TAGS:
            name = f"{case}-{tag}"
            k, f = record(name, "kelvin_vessel"), record(name, "film_vessel")
            horizon, tail = horizon_of(name)
            entry = {"kelvin_horizon_s": horizon, "kelvin_tail_rms_m": tail}
            if k:
                entry.update({key: k.get(key) for key in ("kelvin_amplitude_scale", "wave_resistance_n", "warnings",
                                                          "block_coefficient", "froude", "length_m", "beam_m",
                                                          "draft_m", "panels", "sources", "transom")})
            if f:
                f = {key: v for key, v in f.items() if key != "beam_m"}
                if film_ref is None:
                    film_ref, entry["film_differs"] = f, []
                else:
                    entry["film_differs"] = sorted(key for key in set(f) | set(film_ref) if f.get(key) != film_ref.get(key))
                    entry["film_max_rel_diff"] = max(
                        [abs(f[key] - film_ref[key]) / max(abs(film_ref[key]), 1e-300) for key in f
                         if isinstance(f.get(key), (int, float)) and isinstance(film_ref.get(key), (int, float))
                         and not isinstance(f.get(key), bool)] or [0.0])
            out[tag] = entry
        return out

    def checks(self, case: str, r: dict) -> dict:
        ref = self.stored["cases"][case]
        h = hull(case)
        arm, spec, rec = r["arm_contrast"], r["spectral"], r["records"]
        out = {}
        # S0: the SDK reproduces the stored Kelvin-off measures
        s0 = {"k0_arm_C_db": arm["k0"]["both"]["C_db"], "stored_k0_arm_C_db": ref["arm_contrast"]["k0"]["both"]["C_db"],
              "background_vs_twin_db": spec["all"]["background_vs_twin_db"],
              "stored_background_vs_twin_db": ref["spectral"]["all"]["background_vs_twin_db"]}
        s0["k0_diff_db"] = s0["k0_arm_C_db"] - s0["stored_k0_arm_C_db"]
        s0["background_diff_db"] = s0["background_vs_twin_db"] - s0["stored_background_vs_twin_db"]
        s0["pass"] = bool(abs(s0["k0_diff_db"]) <= CHECK_TOL_DB and abs(s0["background_diff_db"]) <= CHECK_TOL_DB)
        out["S0"] = s0
        # S1: records
        thin = ref["records"][f"{case}-a1"]["wave_resistance_n"]
        expected = RESISTANCE_RATIO * thin
        lo, hi = BLOCK_WINDOWS[h]
        s1 = {"expected_wave_resistance_n": expected, "stored_thin_ship_n": thin}
        ok = True
        for tag in ("w10", "a1"):
            e = rec[tag]
            rel = abs(e["wave_resistance_n"] - expected) / expected
            item = {"kelvin_amplitude_scale": e["kelvin_amplitude_scale"], "wave_resistance_n": e["wave_resistance_n"],
                    "resistance_rel_err": rel, "warnings": e["warnings"], "expected_warnings": EXPECTED_WARNINGS[h],
                    "block_coefficient": e["block_coefficient"], "block_window": [lo, hi], "froude": e["froude"]}
            item["pass"] = bool(abs(e["kelvin_amplitude_scale"] - SCALE) <= 1e-12 and rel <= RESISTANCE_REL_TOL
                                and list(e["warnings"]) == EXPECTED_WARNINGS[h] and lo <= e["block_coefficient"] <= hi)
            ok &= item["pass"]
            s1[tag] = item
        s1["pass"] = bool(ok)
        out["S1"] = s1
        # S2 / S3: brackets from the stored a = 0.25, 0.5 rows widened by delta
        c25, c50 = (ref["arm_contrast"][k]["both"]["C_db"] for k in ("a0.25", "a0.5"))
        d_arm = ref["thresholds"]["arm"]["delta_db"]
        out["S2"] = dict(window(c25 - d_arm, c50 + d_arm, arm["w10"]["both"]["C_db"]), se_db=arm["w10"]["both"]["se_db"],
                         C_025=c25, C_05=c50, delta_db=d_arm)
        p25, p50 = (ref["spectral"]["all"][k]["total_to_background_db"] for k in ("a0.25", "a0.5"))
        d_loc = ref["thresholds"]["spectral_all"]["delta_db"]
        out["S3"] = dict(window(p25 - d_loc, p50 + d_loc, spec["all"]["w10"]["total_to_background_db"]),
                         P_025=p25, P_05=p50, delta_db=d_loc)
        # S4: report
        q25, q50 = (ref["spectral"]["all"][k]["signal_to_background_db"] for k in ("a0.25", "a0.5"))
        s4 = {"t": INTERP_T,
              "arm_interp_db": c25 + INTERP_T * (c50 - c25), "arm_w10_db": arm["w10"]["both"]["C_db"],
              "locus_total_interp_db": p25 + INTERP_T * (p50 - p25),
              "locus_total_w10_db": spec["all"]["w10"]["total_to_background_db"],
              "locus_signal_interp_db": q25 + INTERP_T * (q50 - q25),
              "locus_signal_w10_db": spec["all"]["w10"]["signal_to_background_db"],
              "signal_to_background_db": {b: spec[b]["w10"]["signal_to_background_db"] for b in ("all", "transverse", "divergent")},
              "a1_unpinned": {"arm_C_db": arm["a1"]["both"]["C_db"], "arm_se_db": arm["a1"]["both"]["se_db"],
                              "locus_total_db": spec["all"]["a1"]["total_to_background_db"],
                              "locus_signal_db": spec["all"]["a1"]["signal_to_background_db"],
                              "kelvin_horizon_s": rec["a1"]["kelvin_horizon_s"],
                              "stored_thin_ship_horizon_s": ref["kelvin_history_s"]},
              "V_w10_vs_s1": r["visibility"]["w10-s1"]["V"], "V_w10_vs_s1_arms": r["visibility"]["arms"]["w10-s1"],
              "V_w10_vs_a1": r["visibility"]["w10-a1"]["V"], "V_w10_vs_k0": r["visibility"]["w10-k0"]["V"]}
        s4["arm_minus_interp_db"] = s4["arm_w10_db"] - s4["arm_interp_db"]
        s4["locus_total_minus_interp_db"] = s4["locus_total_w10_db"] - s4["locus_total_interp_db"]
        s4["locus_signal_minus_interp_db"] = s4["locus_signal_w10_db"] - s4["locus_signal_interp_db"]
        # s1 (thin-ship, pinned) against the stored a = 1 row
        s1c = {"arm_C_db": arm["s1"]["both"]["C_db"], "stored_a1_arm_C_db": ref["arm_contrast"]["a1"]["both"]["C_db"],
               "locus_total_db": spec["all"]["s1"]["total_to_background_db"],
               "stored_a1_locus_total_db": ref["spectral"]["all"]["a1"]["total_to_background_db"],
               "locus_signal_db": spec["all"]["s1"]["signal_to_background_db"],
               "stored_a1_locus_signal_db": ref["spectral"]["all"]["a1"]["signal_to_background_db"],
               "V_s1_vs_k0": r["visibility"]["s1-k0"]["V"], "stored_V_a1_vs_k0": ref["visibility"]["a1-k0"]["V"],
               "wave_resistance_n": rec["s1"]["wave_resistance_n"], "stored_a1_wave_resistance_n": thin,
               "kelvin_amplitude_scale": rec["s1"]["kelvin_amplitude_scale"]}
        s1c["arm_diff_db"] = s1c["arm_C_db"] - s1c["stored_a1_arm_C_db"]
        s1c["locus_total_diff_db"] = s1c["locus_total_db"] - s1c["stored_a1_locus_total_db"]
        s1c["locus_signal_diff_db"] = s1c["locus_signal_db"] - s1c["stored_a1_locus_signal_db"]
        s1c["V_diff"] = s1c["V_s1_vs_k0"] - s1c["stored_V_a1_vs_k0"]
        s1c["resistance_rel_diff"] = (s1c["wave_resistance_n"] - thin) / thin
        s4["s1_vs_stored_a1"] = s1c
        out["S4"] = s4
        return out

    def figure(self, case: str, r: dict) -> str:
        """kelvin_sensitivity's contact-sheet style: gray sigma0 on the twin's dB scale (top) and the
        ratio to the twin, +-3 dB (bottom), for s1 | w10 | k0 | a1."""
        mr, p = self.mr, r["_plot"]
        ml, mx, my, geo, m = p["ml"], p["mx"], p["my"], p["geo"], p["m"]
        finite = m["wedge"] | (~m["core"])
        low, high = np.percentile(ks.db(ml["twin"][finite]), [1.0, 99.5])
        length = float(np.hypot(np.ptp(mx), np.ptp(my)))
        s = np.array([0.0, length])
        guides = []
        for sign in (1, -1):
            q = geo.stern[None, :] - s[:, None] * geo.unit + sign * (s * ks.TAN_KELVIN)[:, None] * geo.port
            guides.append((q[:, 0], q[:, 1], mr.YELLOW, 1))
        track = geo.stern[None, :] - s[:, None] * geo.unit
        guides.append((track[:, 0], track[:, 1], mr.CYAN, 1))
        arm, vis, spec = r["arm_contrast"], r["visibility"], r["spectral"]["all"]
        order = [("s1", "s1: s = 1, pinned"), ("w10", "w10: s = 0.407, pinned"),
                 ("k0", "k0: Kelvin off, pinned"), ("a1", "a1: production, unpinned")]
        top, bottom = [], []
        for key, title in order:
            lines = [f"sigma0 dB, gray [{low:.1f}, {high:.1f}]",
                     f"arms {arm[key]['both']['C_db']:+.2f} +- {arm[key]['both']['se_db']:.2f} dB vs twin"]
            if key != "k0":
                lines.append(f"locus total/bg {spec[key]['total_to_background_db']:+.2f} dB")
            top.append(mr.panel(mr.gray(ks.db(ml[key]), low, high), mx, my, f"{case} {title}", lines, guides, 2))
            lines = [f"{key} / twin (dB), +-3 dB"]
            if key in ("s1", "a1", "k0"):
                v = vis[f"w10-{key}"]
                lines.append(f"w10 vs this: rms {v['rms_db']:.2f} dB, V = {v['V']:.2f}")
            bottom.append(mr.panel(mr.diverging(ks.db(ml[key] / ml["twin"]), 3.0), mx, my, f"{key} / twin", lines, guides, 2))
        FIGURES.mkdir(parents=True, exist_ok=True)
        path = FIGURES / f"{case}.png"
        mr.compose(path, top + bottom, 4, f"{case}: Kelvin amplitude, thin-ship s = 1 | calibrated 0.407 | "
                                          "Kelvin off | production; 8x8 multilook, 19.47 deg guides")
        return str(path.relative_to(w5.ROOT))


def analyze() -> int:
    check = Check()
    summary = {"scale": SCALE, "interp_t": INTERP_T, "stored": str(STORED_PATH.relative_to(w5.ROOT)),
               "runs": {n: {"exit": c, "seconds": s} for n, (c, s) in check.status.items()}, "cases": {}}
    for case in CASES:
        r = check.measures(case)
        r["records"] = check.records(case)
        r["checks"] = check.checks(case, r)
        r["figure"] = check.figure(case, r)
        r.pop("_plot")
        summary["cases"][case] = r
        print(f"{case}: done", flush=True)
    summary["gpu_seconds"] = sum(v["seconds"] for v in summary["runs"].values())
    summary["verdict"] = {s: all(r["checks"][s]["pass"] for r in summary["cases"].values()) for s in ("S0", "S1", "S2", "S3")}
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1, default=float) + "\n")
    (OUT / "summary.md").write_text(markdown(summary))
    print(f"wrote {OUT / 'summary.md'}")
    return 0


def mark(ok: bool) -> str:
    return "pass" if ok else "FAIL"


def markdown(summary: dict) -> str:
    cases = summary["cases"]
    v = summary["verdict"]
    lines = ["# Kelvin amplitude calibration SAR check", "",
             "Generated by examples/simulation/scenarios/maritime/wake-sar/study/w10_sar_check.py; brackets, delta and the clutter rms "
             f"from {summary['stored']}.", "",
             "Verdicts: " + ", ".join(f"{s} {mark(v[s])}" for s in ("S0", "S1", "S2", "S3")), "",
             "## S0 (precondition): Kelvin off against the stored table (|diff| <= 0.05 dB)", "",
             "| case | k0 arm C (dB) | stored | diff | locus background vs twin (dB) | stored | diff | |",
             "|---|---|---|---|---|---|---|---|"]
    for case, r in cases.items():
        s = r["checks"]["S0"]
        lines.append(f"| {case} | {s['k0_arm_C_db']:+.4f} | {s['stored_k0_arm_C_db']:+.4f} | {s['k0_diff_db']:+.4f} | "
                     f"{s['background_vs_twin_db']:+.4f} | {s['stored_background_vs_twin_db']:+.4f} | "
                     f"{s['background_diff_db']:+.4f} | {mark(s['pass'])} |")
    lines += ["", "## S1 (hard): kelvin_vessel records of CASE-w10 and CASE-a1", "",
              "| run | scale | wave resistance (N) | expected (N) | rel err | warnings | C_B (window) | Fn | |",
              "|---|---|---|---|---|---|---|---|---|"]
    for case, r in cases.items():
        s = r["checks"]["S1"]
        for tag in ("w10", "a1"):
            e = s[tag]
            lines.append(f"| {case}-{tag} | {e['kelvin_amplitude_scale']:g} | {e['wave_resistance_n']:.6g} | "
                         f"{s['expected_wave_resistance_n']:.6g} | {e['resistance_rel_err']:.1e} | {e['warnings']} | "
                         f"{e['block_coefficient']:.4f} [{e['block_window'][0]}, {e['block_window'][1]}] | "
                         f"{e['froude']:.4f} | {mark(e['pass'])} |")
    lines += ["", "## S2 (hard): arm-band contrast of CASE-w10 against the twin, window [C(0.25) - delta, C(0.5) + delta]", "",
              "| case | C(0.25) | C(0.5) | delta | window | CASE-w10 C (+- SE) | |", "|---|---|---|---|---|---|---|"]
    for case, r in cases.items():
        s = r["checks"]["S2"]
        lines.append(f"| {case} | {s['C_025']:.3f} | {s['C_05']:.3f} | {s['delta_db']:.3f} | "
                     f"[{s['window'][0]:.2f}, {s['window'][1]:.2f}] | {s['value']:.3f} +- {s['se_db']:.3f} | {mark(s['pass'])} |")
    lines += ["", "## S3 (hard): Kelvin locus power (all) of CASE-w10 over CASE-k0, total_to_background_db", "",
              "| case | P(0.25) | P(0.5) | delta | window | CASE-w10 | |", "|---|---|---|---|---|---|---|"]
    for case, r in cases.items():
        s = r["checks"]["S3"]
        lines.append(f"| {case} | {s['P_025']:.3f} | {s['P_05']:.3f} | {s['delta_db']:.3f} | "
                     f"[{s['window'][0]:.2f}, {s['window'][1]:.2f}] | {s['value']:.3f} | {mark(s['pass'])} |")
    lines += ["", f"## S4 (report): log-linear interpolation at t = log2(0.407 / 0.25) = {summary['interp_t']:.3f}", "",
              "| case | arm interp | arm w10 | diff | locus total interp | w10 | diff | locus signal interp | w10 | diff | "
              "signal/bg transverse, divergent |",
              "|---|---|---|---|---|---|---|---|---|---|---|"]
    for case, r in cases.items():
        s = r["checks"]["S4"]
        sb = s["signal_to_background_db"]
        lines.append(f"| {case} | {s['arm_interp_db']:.2f} | {s['arm_w10_db']:.2f} | {s['arm_minus_interp_db']:+.2f} | "
                     f"{s['locus_total_interp_db']:.2f} | {s['locus_total_w10_db']:.2f} | {s['locus_total_minus_interp_db']:+.2f} | "
                     f"{s['locus_signal_interp_db']:.2f} | {s['locus_signal_w10_db']:.2f} | {s['locus_signal_minus_interp_db']:+.2f} | "
                     f"{sb['transverse']:.2f}, {sb['divergent']:.2f} |")
    lines += ["", "Unpinned production CASE-a1 and visibility V (rms of the multilook dB difference over the wedge, core "
              "excluded, over the stored twin-s2 minus twin rms):", "",
              "| case | a1 arm C (+- SE) | a1 locus total | a1 locus signal | a1 horizon (s) | thin-ship horizon (s) | "
              "V w10 vs s1 (arms) | V w10 vs a1 | V w10 vs k0 |", "|---|---|---|---|---|---|---|---|---|"]
    for case, r in cases.items():
        s = r["checks"]["S4"]
        a = s["a1_unpinned"]
        lines.append(f"| {case} | {a['arm_C_db']:.2f} +- {a['arm_se_db']:.2f} | {a['locus_total_db']:.2f} | "
                     f"{a['locus_signal_db']:.2f} | {a['kelvin_horizon_s']} | {a['stored_thin_ship_horizon_s']} | "
                     f"{s['V_w10_vs_s1']:.3f} ({s['V_w10_vs_s1_arms']:.3f}) | {s['V_w10_vs_a1']:.3f} | {s['V_w10_vs_k0']:.3f} |")
    lines += ["", "CASE-s1 (kelvin_amplitude_scale: 1, pinned) against the stored a = 1 row:", "",
              "| case | arm C s1 / stored / diff | locus total s1 / stored / diff | locus signal s1 / stored / diff | "
              "V vs k0 s1 / stored | resistance rel diff |", "|---|---|---|---|---|---|"]
    for case, r in cases.items():
        s = r["checks"]["S4"]["s1_vs_stored_a1"]
        lines.append(f"| {case} | {s['arm_C_db']:.3f} / {s['stored_a1_arm_C_db']:.3f} / {s['arm_diff_db']:+.3f} | "
                     f"{s['locus_total_db']:.3f} / {s['stored_a1_locus_total_db']:.3f} / {s['locus_total_diff_db']:+.3f} | "
                     f"{s['locus_signal_db']:.3f} / {s['stored_a1_locus_signal_db']:.3f} / {s['locus_signal_diff_db']:+.3f} | "
                     f"{s['V_s1_vs_k0']:.3f} / {s['stored_V_a1_vs_k0']:.3f} | {s['resistance_rel_diff']:+.1e} |")
    lines += ["", "## Records", ""]
    for case, r in cases.items():
        for tag, e in r["records"].items():
            lines.append(f"- {case}-{tag}: scale {e.get('kelvin_amplitude_scale')}, wave resistance {e.get('wave_resistance_n')} N, "
                         f"horizon {e.get('kelvin_horizon_s')} s, film fields that differ from a1: {e.get('film_differs')} "
                         f"(max rel {e.get('film_max_rel_diff', 0):.2e})")
    lines += ["", "Figures: " + ", ".join(r["figure"] for r in cases.values()), "",
              f"GPU run time: {summary['gpu_seconds']} s over {len(summary['runs'])} runs", ""]
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    r = sub.add_parser("run")
    r.add_argument("--sdk", type=Path, required=True)
    r.add_argument("names", nargs="*")
    lst = sub.add_parser("list")
    lst.add_argument("stage", nargs="?")
    sub.add_parser("analyze")
    args = parser.parse_args()
    groups = stages()
    if args.command == "list":
        print(" ".join(groups[args.stage] if args.stage else [n for g in groups.values() for n in g]))
        return 0
    if args.command == "run":
        names = [n for a in args.names for n in groups.get(a, [a])] or [n for g in groups.values() for n in g]
        return ks.run(names, args.sdk)
    return analyze()


if __name__ == "__main__":
    sys.exit(main())
