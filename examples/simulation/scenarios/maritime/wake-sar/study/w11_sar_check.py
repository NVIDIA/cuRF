# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The SAR check of breakers placed by the ambient sea's slope.

    python w11_sar_check.py list [STAGE]                 # run names (stages: base fdr9 fdr7 nb)
    python w11_sar_check.py run --sdk SDK [NAME ...]     # build and run (inside the container)
    python w11_sar_check.py analyze                      # checks S0a-S3, figure, summary

Runs on an SDK with slope-placed breakers, for the four core X-VV 30 deg cases of
kelvin_sensitivity.py:

  calibrations and sea twins   the arm-contrast and locus reference
  CASE-a1    the reference wake config unpinned (its film_vessel record gives the dark-wake pins)
  CASE-k0    components.kelvin false, pinned (the locus background)
  CASE-w11   w10_sar_check's CASE-w10 config with only its name changed (sensitivity pins, the
             stored thin-ship horizon, production amplitude 0.407)
  *-nb       for the feeder at 9 m/s, U10 3: the twin and CASE-w11 with the sea-clutter breakers
             off (models.ocean.params.components.breaking false), as w11_diag.py

Configs, pins, masks and estimators are kelvin_sensitivity.py's and w10_sar_check.py's, unchanged.
Read only: w11-diag/ (the CASE-w10 images without slope placement for S0a and S3),
w10-sar-check/summary.json and kelvin-sensitivity/summary.json. Everything goes to
data/output/w11-sar-check/.

The cases are the feeder's (kelvin_sensitivity.CASES). The check passed on an earlier pair of
hulls (a 366 m container ship at 12 m/s and a 147.2 m destroyer at 8 m/s) whose meshes are not
distributed, and it compares against w11-diag/, the output of a script (w11_diag.py) that is not
in the repository. So S0a, the w10 image of S1 and the figures cannot be regenerated from the
repository: analyze stops with that message when w11-diag/ is absent. The stored result is the
record. S2's bound is formed at analysis time from w10-sar-check/summary.json and the stored
threshold; for the earlier hulls it was 8.810, 2.926, 4.881 and 1.295 dB.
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
import w10_sar_check as w10  # noqa: E402

ks, w5 = w10.ks, w10.w5
EXAMPLE = ks.EXAMPLE
OUT = EXAMPLE / "data" / "output" / "w11-sar-check"
DIAG = EXAMPLE / "data" / "output" / "w11-diag"
W10_SUMMARY = EXAMPLE / "data" / "output" / "w10-sar-check" / "summary.json"

# Point kelvin_sensitivity's output globals here (w10_sar_check pointed them at its own directory).
ks.OUT, ks.RUNS, ks.MESHES, ks.FIGURES = OUT, OUT / "runs", OUT / "meshes", OUT / "figures"
RUNS, FIGURES = ks.RUNS, ks.FIGURES

CASES = ks.CASES
NB_CASE = CASES[0]         # fdr9-u3-xvv30
RESIDUAL_BOUND_DB = 0.59  # S1: 3 sqrt(2) x 0.1397 dB (measured on the earlier 366 m hull)
EXACT_DB = 1e-12  # S0b
PRODUCT = Path("image") / "raw" / "block-124-product-data.c64le"


def twin_of(case: str) -> str:
    return w5.load_config(case)["twin"]


def stages() -> dict[str, list[str]]:
    out = {"base": ks.CALIBRATIONS + ks.twins() + [f"{c}-a1" for c in CASES]}
    for h in w10.HULL_TAGS:
        out[h] = [f"{c}-{t}" for c in CASES if w10.hull(c) == h for t in ("k0", "w11")]
    out["nb"] = [f"{twin_of(NB_CASE)}-nb", f"{NB_CASE}-w11-nb"]
    return out


# --- configs -----------------------------------------------------------------------------------------

_w10_config = w10.config


def config(name: str) -> dict:
    if name.endswith("-nb"):
        cfg = config(name[:-3])
        cfg["models"]["ocean"]["params"].setdefault("components", {})["breaking"] = False
        cfg["name"] = name
        cfg.setdefault("study", {})["breaking"] = False
        return cfg
    if name.endswith("-w11"):
        cfg = _w10_config(name[:-4] + "-w10")
        cfg["name"] = name
        cfg["study"]["variant"] = "w11"
        return cfg
    return _w10_config(name)


ks.config = config


# --- analysis ----------------------------------------------------------------------------------------


def jack(num: list, den: list) -> dict:
    c, se = ks.jackknife(num, den)
    return {"C_db": c, "se_db": se}


class Check:
    def __init__(self):
        sys.path.insert(0, str(EXAMPLE / "scripts"))
        import make_review  # noqa: PLC0415

        self.mr = make_review
        self.run = make_review.Run(RUNS, OUT)
        self.diag = make_review.Run(DIAG / "runs", DIAG)
        self.stored = w10.stored()
        self.w10 = json.loads(W10_SUMMARY.read_text())

    def geometry(self, case: str):
        a1 = f"{case}-a1"
        pins, _ = ks.pins_of(case)
        w = f"{case}-w11"
        geo = ks.Geometry(self.run.config(w), pins, w10.record(w, "kelvin_vessel") or w10.record(a1, "kelvin_vessel"))
        _, mx, my = self.run.multilook(w)
        X, Y = np.meshgrid(mx, my)
        return geo, geo.masks(X, Y, float(mx[1] - mx[0])), mx, my

    def s0a(self) -> dict:
        cal = ks.CALIBRATIONS[0]
        pairs = [(cal, cal), (twin_of(NB_CASE), twin_of(NB_CASE)),
                 (f"{twin_of(NB_CASE)}-nb", f"{twin_of(NB_CASE)}-nb"), (f"{NB_CASE}-w11-nb", f"{NB_CASE}-w10-nb")]
        out = {}
        for new, old in pairs:
            a, b = (RUNS / new / PRODUCT).read_bytes(), (DIAG / "runs" / old / PRODUCT).read_bytes()
            out[new] = {"against": f"w11-diag/runs/{old}", "bytes": len(a), "identical": a == b}
        return {"runs": out, "pass": all(v["identical"] for v in out.values())}

    def case(self, case: str) -> dict:
        run, ref = self.run, self.stored["cases"][case]
        names = {"twin": twin_of(case), "k0": f"{case}-k0", "w11": f"{case}-w11"}
        geo, m, mx, my = self.geometry(case)
        ml = {k: run.multilook(v)[0] for k, v in names.items()}
        sub = [m["sub"] == k for k in range(ks.SUB_BINS)]
        arms = m["arms"]["port"] | m["arms"]["starboard"]
        out = {"names": names, "arm_contrast": {}}
        for key in ("k0", "w11"):
            num = [ml[key][arms & s].sum() for s in sub]
            den = [ml["twin"][arms & s].sum() for s in sub]
            out["arm_contrast"][key] = {"both": jack(num, den)}

        # Kelvin locus power over the Kelvin-off background (kelvin_sensitivity measure 2)
        s0, x, y = {}, None, None
        for key in ("twin", "k0", "w11"):
            s0[key], x, y = run.sigma0(names[key])
            s0[key] = s0[key].astype(np.float64)
        Xs, Ys = np.meshgrid(x, y)
        ms = geo.masks(Xs, Ys, ks.MULTILOOK * float(x[1] - x[0]))
        mean = float(s0["twin"][ms["wedge"]].mean())
        sp = ks.Spectrum(geo, x, y, float(x[1] - x[0]), None, mean)
        P = {k: sp.power(v) for k, v in s0.items()}
        loc = sp.locus(geo.k0, "all")
        background = float(P["k0"][loc].sum())
        out["locus"] = {"background_vs_twin_db": float(ks.db(background / P["twin"][loc].sum())),
                        "w11_total_to_background_db": float(ks.db(P["w11"][loc].sum() / background))}

        stored_k0 = ref["arm_contrast"]["k0"]["both"]["C_db"]
        stored_bg = ref["spectral"]["all"]["background_vs_twin_db"]
        k0 = out["arm_contrast"]["k0"]["both"]["C_db"]
        bg = out["locus"]["background_vs_twin_db"]
        out["S0b"] = {"k0_arm_C_db": k0, "stored": stored_k0, "background_vs_twin_db": bg, "stored_background": stored_bg,
                      "pass": bool(abs(k0 - stored_k0) <= EXACT_DB and abs(bg - stored_bg) <= EXACT_DB)}
        c = out["arm_contrast"]["w11"]["both"]["C_db"]
        # S2: the CASE-w10 arm contrast + its single-realization threshold delta_arm
        w10_c = self.w10["cases"][case]["arm_contrast"]["w10"]["both"]["C_db"]
        bound = w10_c + ref["thresholds"]["arm"]["delta_db"]
        out["S2"] = {"arm_C_db": c, "bound_db": bound, "w10_arm_C_db": w10_c,
                     "pass": bool(c <= bound)}
        out["_plot"] = {"ml": ml, "mx": mx, "my": my, "m": m}
        return out

    def s1(self, plot: dict) -> dict:
        run, m = self.run, plot["m"]
        t = twin_of(NB_CASE)
        ml = {"w": plot["ml"]["w11"], "t": plot["ml"]["twin"], "tnb": run.multilook(f"{t}-nb")[0],
              "wnb": run.multilook(f"{NB_CASE}-w11-nb")[0]}
        arms = m["arms"]["port"] | m["arms"]["starboard"]
        regions = {"arms": arms, "wedge_interior": m["wedge"] & ~arms}
        sub = [m["sub"] == k for k in range(ks.SUB_BINS)]
        out = {}
        for label, mask in regions.items():
            S = {k: np.array([v[mask & s].sum() for s in sub]) for k, v in ml.items()}
            tot = {k: float(v.sum()) for k, v in S.items()}
            r = jack(list(S["w"]), list(S["t"] - S["tnb"] + S["wnb"]))
            f_b = 1.0 - tot["tnb"] / tot["t"]
            r_nb = tot["wnb"] / tot["tnb"]
            out[label] = {"C_db": float(ks.db(tot["w"] / tot["t"])), "C_star_db": float(ks.db(f_b + (1 - f_b) * r_nb)),
                          "f_b": f_b, "R_nb_db": float(ks.db(r_nb)), "residual_db": r["C_db"], "residual_se_db": r["se_db"],
                          "cells": int(np.count_nonzero(mask))}
        # The NB_CASE image without slope placement (w11-diag) for the report.
        old = self.diag.multilook(f"{NB_CASE}-w10")[0]
        out["w10_image"] = {}
        for label, mask in regions.items():
            out["w10_image"][label] = {"C_db": float(ks.db(old[mask].sum() / ml["t"][mask].sum())),
                                       "rms_db_vs_w11": float(np.sqrt(np.mean((ks.db(ml["w"][mask]) - ks.db(old[mask])) ** 2)))}
        out["pass"] = bool(all(abs(out[k]["residual_db"]) <= RESIDUAL_BOUND_DB for k in regions))
        return out

    def figure(self, case: str, plot: dict) -> str:
        mr, ml, mx, my = self.mr, plot["ml"], plot["mx"], plot["my"]
        old = self.diag.multilook(f"{case}-w10")[0]
        finite = np.isfinite(ml["twin"]) & (ml["twin"] > 0)
        low, high = np.percentile(ks.db(ml["twin"][finite]), [1.0, 99.5])
        top = [mr.panel(mr.gray(ks.db(old), low, high), mx, my, f"{case} w10", [], [], 2),
               mr.panel(mr.gray(ks.db(ml["w11"]), low, high), mx, my, f"{case} w11", [], [], 2),
               mr.panel(mr.gray(ks.db(ml["twin"]), low, high), mx, my, "sea twin", [], [], 2)]
        bottom = [mr.panel(mr.diverging(ks.db(old / ml["twin"]), 3.0), mx, my, "w10 / twin", [], [], 2),
                  mr.panel(mr.diverging(ks.db(ml["w11"] / ml["twin"]), 3.0), mx, my, "w11 / twin", [], [], 2),
                  mr.panel(mr.diverging(ks.db(ml["w11"] / old), 3.0), mx, my, "w11 / w10", [], [], 2)]
        FIGURES.mkdir(parents=True, exist_ok=True)
        path = FIGURES / f"{case}-w11.png"
        mr.compose(path, top + bottom, 3, f"{case}: w10 against w11 (twin dB scale; ratios +-3 dB)")
        return str(path.relative_to(OUT))


def analyze() -> int:
    if not (DIAG / "runs").is_dir():
        raise SystemExit(
            f"{DIAG}/runs is missing. It holds the CASE-w10 images without slope placement, "
            "written by w11_diag.py (not in the repository) on hulls that are not distributed, "
            "so S0a, S1's w10 image and the figures cannot be regenerated from the repository.")
    check = Check()
    summary = {"S0a": check.s0a(), "cases": {}}
    for case in CASES:
        r = check.case(case)
        plot = r.pop("_plot")
        if case == NB_CASE:
            summary["S1"] = check.s1(plot)
            try:
                r["figure"] = check.figure(case, plot)
            except Exception as error:  # the figure is a report aid; the checks stand without it
                r["figure"] = f"not drawn: {error}"
        summary["cases"][case] = r
    summary["pass"] = bool(summary["S0a"]["pass"] and summary["S1"]["pass"]
                           and all(c["S0b"]["pass"] and c["S2"]["pass"] for c in summary["cases"].values()))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1, default=float))
    (OUT / "summary.md").write_text(markdown(summary))
    print(markdown(summary))
    return 0 if summary["pass"] else 1


def mark(ok: bool) -> str:
    return "pass" if ok else "FAIL"


def markdown(s: dict) -> str:
    lines = ["# Slope-placed breaker SAR check", "", f"Overall: {mark(s['pass'])}", "", "## S0a (bitwise against w11-diag)", ""]
    for name, e in s["S0a"]["runs"].items():
        lines.append(f"- {name} vs {e['against']}: {'identical' if e['identical'] else 'DIFFERENT'} ({e['bytes']} bytes)")
    s1 = s["S1"]
    lines += ["", f"## S1 ({NB_CASE}; |r| <= {RESIDUAL_BOUND_DB} dB): {mark(s1['pass'])}", "",
              "| Region | C (dB) | C* (dB) | r (dB) | SE r | f_b | R_nb (dB) | w10 C (dB) |", "|---|---|---|---|---|---|---|---|"]
    for k in ("arms", "wedge_interior"):
        e = s1[k]
        lines.append(f"| {k} | {e['C_db']:+.3f} | {e['C_star_db']:+.3f} | {e['residual_db']:+.3f} | {e['residual_se_db']:.3f} | "
                     f"{e['f_b']:.3f} | {e['R_nb_db']:+.3f} | {s1['w10_image'][k]['C_db']:+.3f} |")
    lines += ["", "## Per case", "", "| Case | S0b k0 arm (dB) | S0b bg (dB) | arm C w11 (dB) | w10 | S2 bound | locus w11/bg (dB) |",
              "|---|---|---|---|---|---|---|"]
    for case, c in s["cases"].items():
        lines.append(f"| {case} | {c['S0b']['k0_arm_C_db']:+.4f} ({mark(c['S0b']['pass'])}) | {c['S0b']['background_vs_twin_db']:+.4f} | "
                     f"{c['S2']['arm_C_db']:+.3f} ({mark(c['S2']['pass'])}) | {c['S2']['w10_arm_C_db']} | {c['S2']['bound_db']:.3f} | "
                     f"{c['locus']['w11_total_to_background_db']:+.3f} |")
    return "\n".join(lines) + "\n"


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
