# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU-method choice for the Kelvin field (fixed cost model) and the Kelvin half of the time budgets.

    t = max(F_fp32 / P_fp32 + r F_fp64 / P_fp32, B / BW),   r = P_fp32 / P_fp64 from the datasheet (2 for the
    H100 NVL; the default 32 applies only without a datasheet value)

Inputs: the convergence results (protocol.json: Nx, Nz per case; a4.json: dt per case). Assumptions
(logged, fixed before any estimate was computed):

- Scene (the queried region of one sample call): a 2 km x 2 km square centered on the ship(s).
  N_pts points uniform in it. Fields requested per call: eta, grad eta (2), u, v, w, D (2), dD/dx (3),
  div u: n_fields = 11, from 8 distinct kernels (J0/J1 x cos/sin/(1 - cos) combinations).
- Block: 64 pulses at PRF 300 Hz (1 m azimuth resolution at 150 m/s, X band), 0.213 s.
- Kelvin history: the energy reach. A point at (X, y) behind the ship receives emission of ages
  a in [a-, a+], a+- = (-2X +- sqrt(X^2 - 3 y^2)) / (1.5 U) (group velocity <= U/2), so
  N_h,eff = (a+ - a-) / dt clipped by the history; zero outside the 30 deg reach cone.
  Default max_age for Kelvin = T_K = 2 d / U with d the farthest scene point (1414 m).
- (a) direct sum: c_lookup + c_fields = 8 kernels x 16 taps x 2 flops + 40 flops geometry = 296 FP32 flops,
  4 FP64 flops (the source age), per (point, time, source, step). Tables FP32 on (R, s) per depth z_j,
  dR = pi / (4 k_max), ds = pi / (4 omega(k_max)), R up to U max_age + scene diagonal.
  Bytes: tables once per block + outputs.
- (b) spectral accumulation: one periodic grid for all ships, spacing pi / k_max, covering the scene,
  every ship's path over its history (U T) and the Kelvin spread U T / 2 on every side (grid sides
  rounded up to multiples of 1024). The faster unsteady components below k0 are not bounded by
  this margin; the turning-case tail study measures what they carry. Per sample time: n_fields inverse FFTs (5 P log2 P flops, 48 P bytes
  each: three read-write passes of complex64) and 20 FP64 flops per grid point for the phase
  rotation exp(+-i omega t); per new history step: N_s P emission terms of 10 FP32 flops (the fixed
  count N_h,new N_s P^2), 32 bytes per grid point; reads 16 taps x n_fields per point and time.
  Memory: two complex64 accumulators + 2 FFT buffers + the requested fields' outputs.
- (b') spectral accumulation with the factorized emission H(k) = sum_j exp(|k| z_j) M_j(k . e_x):
  per new step N_z P^2 + N_x N_q (a table of M_j in q, N_q = 4 k_max L / 0.1), defined here before
  any number was computed; otherwise as (b).
- (c) steady table plus history correction: a ship-frame steady table (cubic, 16 taps x n_fields)
  plus (a) on the history's departure from steady motion. For a straight track at constant U the
  departure is zero; for a turning track it is the whole history (the linearized path term fails,
  see the accuracy screen).

    python kelvin_cost.py --run RUN
"""

from __future__ import annotations

import argparse
import json
import math

import kelvin_steady as ks
import numpy as np
import w0_common as wc

G = wc.G
SCENE = 2000.0
PRF = 300.0
BLOCK_S = 64 / PRF
N_FIELDS = 11
N_KERNELS = 8
GPU = wc.GPU
RATIO_64 = GPU["fp32_flops"] / GPU["fp64_flops"]
RULE_DIR = wc.OUTPUT_ROOT / "a8"
# One, two and five feeders at the review speeds (the two-ship set is the crossing case's pair).
SHIP_SETS = {1: [("fdr", 9.0)], 2: [("fdr", 9.0), ("fdr", 7.0)],
             5: [("fdr", 9.0), ("fdr", 7.0), ("fdr", 9.0), ("fdr", 7.0), ("fdr", 9.0)]}


def t_est(f32, f64, B):
    return max(f32 / GPU["fp32_flops"] + RATIO_64 * f64 / GPU["fp32_flops"], B / GPU["bandwidth_bps"])


def reach_steps(U, dt, history):
    """Mean over the scene of N_h,eff and the fraction of points with any Kelvin history."""
    xs = np.linspace(-SCENE / 2, SCENE / 2, 401)
    X, Y = np.meshgrid(xs, xs, indexing="ij")
    disc = X**2 - 3 * Y**2
    ok = (X < 0) & (disc > 0)
    am = np.where(ok, (-2 * X - np.sqrt(np.maximum(disc, 0))) / (1.5 * U), 0.0)
    ap = np.where(ok, (-2 * X + np.sqrt(np.maximum(disc, 0))) / (1.5 * U), 0.0)
    span = np.clip(np.minimum(ap, history) - np.minimum(am, history), 0, None)
    return float(np.mean(span) / dt), float(np.mean(ok))


def ship_params(prot, a4, name, U, kname):
    key = ks.case_key(name, U, kname)
    if key not in prot:          # not finished in the run: the shipped panel rule gives N_x, N_z
        rule = {k: {"coef": list(v)} for k, v in wc.SHIPPED_PANEL_RULE.items()}   # the model's rule
        h = ks.hull_of(name)
        kmax = wc.KMAX_CASES[kname]
        k0 = G / U**2
        v = np.array([1.0, math.log2(wc.waterline_length(h) * k0), math.log2(h.T * k0), math.log2(kmax / k0)])
        nx = int(2 ** math.ceil(v @ np.array(rule["Nx"]["coef"])))
        nz = int(2 ** math.ceil(v @ np.array(rule["Nz"]["coef"])))
        dt0 = 2 * math.pi / (8 * math.sqrt(G * min(kmax, 4 * k0)))
        dt = dt0
        while dt > 0.9 * 2 * math.pi / (kmax * U + math.sqrt(G * kmax)):
            dt /= 2
        return nx, nz, dt, wc.waterline_length(h), h.T
    nx, nz = prot[key]["chosen"]
    L_wl = wc.waterline_length(ks.hull_of(name))           # the rest waterline length
    dt = a4.get(key, {}).get("chosen_dt")
    if dt is None:               # no A4 run: the aliasing rule
        kmax = wc.KMAX_CASES[kname]
        k0 = G / U**2
        dt = 2 * math.pi / (8 * math.sqrt(G * min(kmax, 4 * k0)))
        while dt > 0.9 * 2 * math.pi / (kmax * U + math.sqrt(G * kmax)):
            dt /= 2
    return nx, nz, dt, L_wl, prot[key]["T"]


def estimate(ships, kname, n_pts, n_t, history_mode, prot, a4):
    kmax = wc.KMAX_CASES[kname]
    om_max = math.sqrt(G * kmax)
    d_far = math.hypot(SCENE / 2, SCENE / 2)
    res = {}
    # ---------------- per ship quantities
    per = []
    for name, U in ships:
        nx, nz, dt, L, T = ship_params(prot, a4, name, U, kname)
        TK = 2 * d_far / U
        hist = 60.0 if history_mode == "60s" else TK
        heff, frac = reach_steps(U, dt, hist)
        per.append({"name": name, "U": U, "Ns": nx * nz, "Nx": nx, "Nz": nz, "dt": dt, "L": L, "hist": hist,
                    "heff": heff, "reach_fraction": frac})
    # ---------------- (a) direct sum
    f32 = sum(n_pts * n_t * s["Ns"] * s["heff"] * (N_KERNELS * 16 * 2 + 40) for s in per)
    f64 = sum(n_pts * n_t * s["Ns"] * s["heff"] * 4 for s in per)
    mem_a = 0.0
    for s in per:
        nR = (s["U"] * s["hist"] + math.hypot(SCENE, SCENE)) / (math.pi / (4 * kmax))
        ns = s["hist"] / (math.pi / (4 * om_max))
        mem_a += nR * ns * 4 * N_KERNELS * s["Nz"]
    B = mem_a + n_pts * n_t * N_FIELDS * 4
    res["a"] = {"F32": f32, "F64": f64, "B": B, "t_s": t_est(f32, f64, B), "memory_B": mem_a}
    # ---------------- (b) spectral, one grid for all ships
    # each ship: its path over the history (U h behind) plus the Kelvin spread U h / 2 on every side
    reach = max(s["U"] * s["hist"] for s in per)
    span_x = SCENE + 2.0 * reach
    span_y = SCENE + reach
    h = math.pi / kmax
    Px = 1024 * math.ceil(span_x / h / 1024)        # FFT-friendly multiples of 1024
    Py = 1024 * math.ceil(span_y / h / 1024)
    P2 = Px * Py
    lg = math.log2(P2)
    Umax = max(s["U"] for s in per)
    new_steps = [BLOCK_S / s["dt"] for s in per]
    fft_f = n_t * N_FIELDS * 5 * P2 * lg
    fft_b = n_t * N_FIELDS * 48 * P2
    rot64 = n_t * 20 * P2
    reads_f = n_pts * n_t * 16 * N_FIELDS * 2
    reads_b = n_pts * n_t * (16 * N_FIELDS * 4 + N_FIELDS * 4)
    emit_f = sum(ns * s["Ns"] * P2 * 10 for ns, s in zip(new_steps, per))
    emit_b = sum(ns * 32 * P2 for ns in new_steps)
    mem_b = P2 * 8 * (2 + 2) + P2 * 4 * N_FIELDS
    f32b = fft_f + reads_f + emit_f
    Bb = fft_b + reads_b + emit_b
    res["b"] = {"F32": f32b, "F64": rot64, "B": Bb, "t_s": t_est(f32b, rot64, Bb), "memory_B": mem_b,
                "grid": [Px, Py], "parts_t_s": {"fft": t_est(fft_f, rot64, fft_b), "emit": t_est(emit_f, 0, emit_b),
                                                "reads": t_est(reads_f, 0, reads_b)}}
    # ---------------- (b') factorized emission
    emit_f2 = sum(ns * (s["Nz"] * P2 * 8 + s["Nx"] * 4 * kmax * s["L"] / 0.1 * 8) for ns, s in zip(new_steps, per))
    f32b2 = fft_f + reads_f + emit_f2
    res["b'"] = {"F32": f32b2, "F64": rot64, "B": Bb, "t_s": t_est(f32b2, rot64, Bb), "memory_B": mem_b,
                 "grid": [Px, Py]}
    # ---------------- (c) steady table + history correction
    steady_f = n_pts * n_t * 16 * N_FIELDS * 2 * len(per)
    tab_b = sum((4 * s["L"] / h) * (3 * s["L"] / h) * N_FIELDS * 4 for s in per)
    res["c_straight"] = {"F32": steady_f, "F64": 0.0, "B": tab_b + n_pts * n_t * N_FIELDS * 4,
                         "t_s": t_est(steady_f, 0.0, tab_b + n_pts * n_t * N_FIELDS * 4), "memory_B": tab_b}
    res["c_turning"] = {k: (v + res["c_straight"][k] if k in ("F32", "F64", "B", "memory_B") else v)
                        for k, v in res["a"].items()}
    res["c_turning"]["t_s"] = t_est(res["c_turning"]["F32"], res["c_turning"]["F64"], res["c_turning"]["B"])
    res["ships"] = per
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    args = ap.parse_args()
    out_dir = wc.OUTPUT_ROOT / args.run
    global RULE_DIR
    RULE_DIR = out_dir
    prot = json.loads((out_dir / "protocol.json").read_text())
    a4p = out_dir / "a4.json"
    a4 = json.loads(a4p.read_text()) if a4p.exists() else {}
    mem_cap = 0.25 * GPU["memory_bytes"]
    table = {}
    for kname in ("pi/0.5", "pi/2"):
        for nship in (1, 2, 5):
            for hist in ("60s", "default"):
                for n_pts in (1e4, 1e6):
                    for n_t in (1, 4, 64):
                        table[f"{kname}|{nship}|{hist}|{int(n_pts)}|{n_t}"] = estimate(
                            SHIP_SETS[nship], kname, n_pts, n_t, hist, prot, a4)
    decision = {}
    for kname in ("pi/0.5", "pi/2"):
        case = table[f"{kname}|5|default|1000000|4"]
        tie = table[f"{kname}|5|default|10000|4"]
        accuracy = {"a": True, "b": True, "b'": True, "c_turning": False,
                    "c_straight": "straight constant-U tracks only"}
        cands = {}
        for m in ("a", "b", "b'", "c_turning"):
            ok_mem = case[m]["memory_B"] <= mem_cap
            cands[m] = {"t_s": case[m]["t_s"], "memory_GB": case[m]["memory_B"] / 1e9, "memory_ok": ok_mem,
                        "accuracy_ok": accuracy[m], "kept": ok_mem and accuracy[m] is True}
        kept = sorted((v["t_s"], m) for m, v in cands.items() if v["kept"])
        choice = kept[0][1] if kept else None
        tie_note = None
        if len(kept) > 1 and kept[1][0] < 1.5 * kept[0][0]:
            low = sorted((tie[m]["t_s"], m) for _, m in kept[:2])
            choice = low[0][1]
            tie_note = f"within 1.5x at 1e6; decided at 1e4: {low}"
        decision[kname] = {"candidates": cands, "choice": choice, "tie": tie_note,
                           "c_straight_t_s": case["c_straight"]["t_s"]}
    wc.write_json(out_dir / "cost.json", {"gpu": GPU, "fp64_ratio": RATIO_64, "assumptions": __doc__,
                                          "table": table, "decision": decision})
    rows = []
    for key, val in table.items():
        k, ns, hist, npts, nt = key.split("|")
        rows.append([k, ns, hist, npts, nt] + [wc.fmt(val[m]["t_s"] * 1e6, 3) for m in ("a", "b", "b'", "c_straight")]
                    + [wc.fmt(val["b'"]["t_s"] * 1e6 / (float(npts) * float(nt)), 3), wc.fmt(val["b'"]["memory_B"] / 1e9, 3)])
    md = wc.markdown_table(["k_max", "ships", "history", "N_pts", "N_t", "(a) us", "(b) us", "(b') us",
                            "(c) straight us", "(b') us/point-time", "(b') GB"], rows)
    (out_dir / "cost.md").write_text(md + "\n")
    print(json.dumps(decision, indent=1))


if __name__ == "__main__":
    main()
