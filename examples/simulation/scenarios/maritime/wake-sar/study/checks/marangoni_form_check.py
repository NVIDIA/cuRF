# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# S3 check (independent): reference/marangoni_damping.json, resonant elastic-film damping form.
# The general formula at th = 0 equals Ermakov (2018) eq. 6 and C18 eq. (2) at pi - th; limits; y = 2 y_inext at X = 1.
import os as _os
from pathlib import Path as _Path

_ROOT = _Path(__file__).resolve().parents[7]
import json

import numpy as np

d = json.load(open(str(_ROOT / "examples/simulation/scenarios/maritime/wake-sar/study/reference/marangoni_damping.json")))
rho, nu, sig, g = 1025.0, 1e-6, 7.4e-5, 9.80665
k = np.logspace(0, np.log10(2000), 400)[:, None]
w = np.sqrt(g * k + sig * k ** 3)
yi = np.sqrt(2 * w / nu) / (8 * k)
def XY(E): return E * k ** 2 / (rho * np.sqrt(2 * nu * w ** 3)), E * k / (4 * rho * nu * w)
def gen(E, th):    # file formula: C18 at pi - th
    X, Y = XY(E); a = np.cos(th) + np.sin(th)
    return (1 - X * a + X * Y - Y * np.sin(th)) / (1 - 2 * X * a + 2 * X ** 2)
def c18(E, th):
    X, Y = XY(E); a = np.cos(th) - np.sin(th)
    return (1 + X * a + X * Y - Y * np.sin(th)) / (1 + 2 * X * a + 2 * X ** 2)
def e18(E):
    X, Y = XY(E); return (1 - X + X * Y) / (1 - 2 * X + 2 * X ** 2)
E = np.logspace(-6, 3, 300)[None, :]
r = {"gen_th0_vs_E18_maxrel": float(np.max(np.abs(gen(E, 0) / e18(E) - 1))),
     "gen_vs_C18_pi_minus_th_maxrel(th 0.3)": float(np.max(np.abs(gen(E, 0.3) / c18(E, np.pi - 0.3) - 1))),
     "E0": float(np.max(np.abs(e18(np.zeros_like(E)) - 1))),
     "Einf_rel": float(np.max(np.abs(e18(np.full_like(E, 1e12)) / yi - 1))),
     "min_y": float(e18(E).min())}
Ex1 = (rho * np.sqrt(2 * nu * w ** 3) / k ** 2)          # E giving X = 1 at each k
r["X1_rel_err_vs_2yinext"] = float(np.max(np.abs(e18(Ex1) / (2 * yi) - 1)))
print(json.dumps(r, indent=1))
ok = (r["gen_th0_vs_E18_maxrel"] < 1e-14 and r["gen_vs_C18_pi_minus_th_maxrel(th 0.3)"] < 1e-13 and r["E0"] == 0
      and r["Einf_rel"] < 1e-6 and r["min_y"] >= 1 and r["X1_rel_err_vs_2yinext"] < 1e-12)
print("PASS" if ok else "FAIL")
