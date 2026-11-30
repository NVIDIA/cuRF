# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""K8: wave resistance of a point source impulsively started at U.

Lagally with the memory part of the Wehausen-Laitone potential, for a source m at depth f moving
along +x since t = 0:

    R(t) = -4 pi rho m dphi_mem/dX = 8 pi rho m^2 int_0^t ds int_0^inf k sqrt(g k) sin(sqrt(g k) s) J1(k U s) exp(-2 f k) dk

and the steady limit (far-field energy flux) R_s = 8 pi rho k0^2 m^2 int_{-pi/2}^{pi/2} sec^3 exp(-2 f k0 sec^2) dtheta.
With kappa = k / k0 = v^2 and sigma = s g / U both reduce to the depth f~ = f k0 alone:

    R(t) / R_s = int_0^{t g/U} F(sigma) dsigma / J,   F = int 2 v^4 sin(v sigma) J1(v^2 sigma) exp(-2 f~ v^2) dv.

Checks: R(200 U/g) within 2 % of R_s; the dominant frequency of R - R_s over t in [20, 200] U/g is
g / (4 U) within 2 %.

    python kelvin_transient.py --run RUN
"""

from __future__ import annotations

import argparse
import math
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import w0_common as wc
from scipy.optimize import curve_fit
from scipy.special import j1

SIGMA_END = 200.0


def inner(args):
    sig, ft = args
    vmax = math.sqrt(42.0 / (2 * ft))
    xg, wg = np.polynomial.legendre.leggauss(16)
    out = np.empty(sig.size)
    for i, s in enumerate(sig):
        phase = s * (vmax + vmax**2)
        n = max(8, int(math.ceil(phase / math.pi * 1.2)))
        e = np.linspace(0.0, vmax, n + 1)
        v = (0.5 * (e[1:, None] - e[:-1, None]) * (xg + 1) + e[:-1, None]).ravel()
        w = (0.5 * (e[1:, None] - e[:-1, None]) * wg).ravel()
        out[i] = np.sum(w * 2 * v**4 * np.sin(v * s) * j1(v * v * s) * np.exp(-2 * ft * v * v))
    return out


def run_depth(ft, workers):
    # sigma panels: fine near 0, then 0.2 wide; 8-point Gauss-Legendre per panel
    edges = np.concatenate([np.linspace(0, 2, 401), np.linspace(2, SIGMA_END, 991)[1:]])
    xg, wg = np.polynomial.legendre.leggauss(8)
    a, b = edges[:-1, None], edges[1:, None]
    sig = (0.5 * (b - a) * (xg + 1) + a).ravel()
    wsig = (0.5 * (b - a) * wg).ravel()
    chunks = np.array_split(np.arange(sig.size), workers * 4)
    with ProcessPoolExecutor(workers) as pool:
        parts = list(pool.map(inner, [(sig[c], ft) for c in chunks]))
    F = np.concatenate(parts)
    panel = (F * wsig).reshape(-1, 8).sum(1)
    cum = np.concatenate([[0.0], np.cumsum(panel)])            # I at the panel edges
    th = np.linspace(-0.5 * math.pi, 0.5 * math.pi, 400001)[1:-1]
    sec = 1 / np.cos(th)
    J = np.trapezoid(sec**3 * np.exp(-2 * ft * sec**2), th)
    return edges, cum / J


def analyze(t, ratio):
    sel = (t >= 20) & (t <= 200)
    tt, d = t[sel], ratio[sel] - 1.0

    def model(t, a, p, w, ph, c, q):
        return a * t ** (-p) * np.cos(w * t + ph) + c * t ** (-q)

    # initial frequency from the FFT peak of the detrended difference
    dd = d - np.polyval(np.polyfit(np.log(tt), d, 2), np.log(tt))
    tu = np.linspace(tt[0], tt[-1], 4096)
    du = np.interp(tu, tt, dd)
    spec = np.abs(np.fft.rfft(du * np.hanning(du.size)))
    freqs = 2 * math.pi * np.fft.rfftfreq(du.size, tu[1] - tu[0])
    w0 = freqs[1 + int(np.argmax(spec[1:]))]
    best = None
    for ph0 in np.linspace(0, 2 * math.pi, 8, endpoint=False):
        try:
            popt, _ = curve_fit(model, tt, d, p0=[d.std() * 20 ** 0.5, 0.5, w0, ph0, 0.0, 1.0], maxfev=20000)
            r = np.sum((model(tt, *popt) - d) ** 2)
            if best is None or r < best[0]:
                best = (r, popt)
        except RuntimeError:
            continue
    popt = best[1]
    return {"omega_fft": float(w0), "omega_fit": float(abs(popt[2])), "decay_power": float(popt[1]),
            "fit": popt.tolist(), "omega_expected": 0.25}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--workers", type=int, default=8)   # at most 8 worker processes
    args = ap.parse_args()
    out_dir = wc.OUTPUT_ROOT / args.run
    data, series = {}, []
    for ft in (0.05, 0.1, 0.2, 0.5):
        t0 = time.time()
        t, ratio = run_depth(ft, args.workers)
        an = analyze(t, ratio)
        r200 = float(ratio[-1])
        row = {"f_k0": ft, "R200_over_Rs": r200, "R200_pass": abs(r200 - 1) <= 0.02,
               "omega_pass": abs(an["omega_fit"] / 0.25 - 1) <= 0.02, **an, "seconds": time.time() - t0}
        data[f"f={ft}"] = row
        series.append((f"f k0 = {ft}", t, ratio))
        wc.write_csv(out_dir / f"k8_f{ft}.csv", ["t_g_over_U", "R_over_Rs"], zip(t.tolist(), ratio.tolist()))
        print("K8", row, flush=True)
    wc.write_json(out_dir / "k8.json", data)
    wc.svg_plot(out_dir / "k8.svg", series, "K8: impulsively started source, R(t)/R_steady", "t g / U", "R / R_s")


if __name__ == "__main__":
    main()
