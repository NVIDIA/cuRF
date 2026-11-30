# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Panel-method study: the cut evaluator's Kochin sums on the GPU (CuPy, FP64).

The steady spectral cut evaluator (panel_kochin.evaluate_cuts) spends nearly all of its time in the Kochin
point sums: H on each alpha ray at the uniform kappa_n = n dk (n = 0..N), and H at the ray's pole. This
module evaluates exactly those sums on the GPU; everything else (kernel, poles, Filon terms, FFT, the cubic
periodic interpolation) stays the CPU code of panel_kochin._cut_block, fed with the precomputed values.

  H(kappa_n) = sum_points (a + kappa_n beta) exp(kappa_n (z - i u)),   u = x cos(alpha) + y sin(alpha),
               beta = b + c cos(alpha) + d sin(alpha),
  times exp(-(kappa smooth)^2 / 2) and (kappa - U^2 q^2 / g) for the waterplane term,

by blocks: exp(kappa_n g) = exp(j dk g) exp(64 b dk g) with n = 64 b + j, g = z - i u, both factors from
direct exponentials (no power recurrence), summed with batched complex matrix products. A host process uses
the GPU only inside these functions; the CPU remainder runs in forked workers that never call CUDA.
"""

from __future__ import annotations

import math
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor

import benchmark_common as bc
import kelvin_spectral as ksp
import numpy as np
import panel_influence as pi
import panel_kochin as pk
import w0_common as wc

G = wc.G
BLOCK = 64


def _dev_terms(K: pk.Kochin):
    import cupy as cp
    out = []
    for t in K.terms.values():
        if t.size == 0:
            continue
        out.append({k: cp.asarray(getattr(t, k)) for k in ("x", "y", "z", "a", "b", "c", "d")}
                   | {"smooth": t.smooth, "aw": t.aw, "n": t.size})
    return out


def rays(K: pk.Kochin, kappa: np.ndarray, alphas: np.ndarray, batch: int = 4, chunk: int = 32768,
         dev=None) -> np.ndarray:
    """H on the rays alphas at kappa (uniform from 0), shape (len(alphas), kappa.size), complex128."""
    import cupy as cp
    dev = dev or _dev_terms(K)
    N = kappa.size
    dk = float(kappa[1] - kappa[0])
    nbg = (N + BLOCK - 1) // BLOCK
    kap = cp.asarray(kappa)
    jj = cp.arange(BLOCK, dtype=cp.float64) * dk                     # j dk
    bb = cp.arange(nbg, dtype=cp.float64) * (BLOCK * dk)             # 64 b dk
    out = np.zeros((alphas.size, N), complex)
    for i0 in range(0, alphas.size, batch):
        al = cp.asarray(alphas[i0:i0 + batch])
        B = al.size
        c, s = cp.cos(al)[:, None], cp.sin(al)[:, None]
        acc = cp.zeros((B, N), cp.complex128)
        for t in dev:
            S = cp.zeros((B, BLOCK, nbg), cp.complex128)
            Sb = cp.zeros((B, BLOCK, nbg), cp.complex128)
            for p0 in range(0, t["n"], chunk):
                sl = slice(p0, p0 + chunk)
                x, y, z = t["x"][sl], t["y"][sl], t["z"][sl]
                g = z[None, :] - 1j * (c * x[None, :] + s * y[None, :])           # (B, n)
                W = cp.exp(jj[None, :, None] * g[:, None, :])                     # (B, 64, n)
                V = cp.exp(g[:, :, None] * bb[None, None, :])                     # (B, n, nbg)
                beta = t["b"][sl][None, :] + c * t["c"][sl][None, :] + s * t["d"][sl][None, :]
                S += cp.matmul(W, t["a"][sl][None, :, None] * V)
                Sb += cp.matmul(W, beta[:, :, None] * V)
                del W, V, g, beta
            # n = 64 b + j: (B, 64, nbg) -> (B, nbg, 64) -> flat
            Sa = S.transpose(0, 2, 1).reshape(B, -1)[:, :N]
            Sbb = Sb.transpose(0, 2, 1).reshape(B, -1)[:, :N]
            St = Sa + kap[None, :] * Sbb
            if t["smooth"]:
                St *= cp.exp(-0.5 * (kap * t["smooth"]) ** 2)[None, :]
            if t["aw"]:
                St *= kap[None, :] - K.U**2 * (kap[None, :] * c) ** 2 / G
            acc += St
        out[i0:i0 + B] = cp.asnumpy(acc)
    return out


def points(K: pk.Kochin, kappa, q, p, chunk: int = 1 << 22, dev=None) -> np.ndarray:
    """H at arbitrary (kappa, q, p) (1-D arrays), as Kochin.points, on the GPU."""
    import cupy as cp
    dev = dev or _dev_terms(K)
    k, qq, pp = (cp.asarray(np.asarray(v, float).ravel()) for v in (kappa, q, p))
    out = cp.zeros(k.size, cp.complex128)
    for t in dev:
        step = max(1, chunk // t["n"])
        for s0 in range(0, k.size, step):
            kk, q_, p_ = k[s0:s0 + step, None], qq[s0:s0 + step, None], pp[s0:s0 + step, None]
            E = cp.exp(kk * t["z"][None, :] - 1j * (q_ * t["x"][None, :] + p_ * t["y"][None, :]))
            coef = t["a"][None, :] + kk * t["b"][None, :] + q_ * t["c"][None, :] + p_ * t["d"][None, :]
            v = cp.sum(coef * E, axis=1)
            if t["smooth"]:
                v *= cp.exp(-0.5 * (kk[:, 0] * t["smooth"]) ** 2)
            if t["aw"]:
                v *= kk[:, 0] - K.U**2 * q_[:, 0] ** 2 / G
            out[s0:s0 + step] += v
    return cp.asnumpy(out)


def ray_roots(alpha: float, U: float, kmax: float, kappa: np.ndarray):
    """The poles on one ray, exactly as panel_kochin._cut_block finds them (same code, same order)."""
    d = kappa[1]
    c = math.cos(alpha)
    kx = np.concatenate([kappa, kmax + d * np.arange(1, 9)])
    sqx = np.sqrt(G * kx)
    kernel = {"kind": "steady"}
    roots = list(ksp.ray_roots(kx, kx * U * c + sqx, +1, U, c, kernel, kmax))
    roots += list(ksp.ray_roots(kx, kx * U * c - sqx, -1, U, c, kernel, kmax))
    return roots


def evaluate_cuts(K: pk.Kochin, kmax: float, X, y, L: float, workers: int, names_list=(None,),
                  per_osc: float = 1.0, oversample: int = 8, part: tuple | None = None, ray_batch: int = 256):
    """panel_kochin.evaluate_cuts with the Kochin sums on the GPU (all terms only: names_list (None,))."""
    if list(names_list) != [None]:
        raise ValueError("GPU cuts: all terms only")
    X = np.asarray(X, float)
    y = np.asarray(y, float)
    k0 = G / K.U**2
    r = float(np.max(np.hypot(X, y))) + K.extent()
    dkappa = min(math.pi / (1.1 * r), 0.2 / L)
    N = int(math.ceil(kmax / dkappa))
    M = int(2 ** math.ceil(math.log2(oversample * N)))
    al, wa = bc.alpha_nodes_split(k0, kmax, r, (), per_osc=per_osc)
    if part is not None:
        i, nparts = part
        e = np.linspace(0, al.size, nparts + 1).astype(int)
        al, wa = al[e[i]:e[i + 1]], wa[e[i]:e[i + 1]]
    kappa = np.linspace(0.0, kmax, N + 1)
    dev = _dev_terms(K)
    total = np.zeros((1, X.size))
    # fork: the workers never touch CUDA (the context is only used by this process)
    with ProcessPoolExecutor(workers, mp_context=mp.get_context("fork"), initializer=pi._set_threads) as pool:
        for a0 in range(0, al.size, ray_batch):
            als, was = al[a0:a0 + ray_batch], wa[a0:a0 + ray_batch]
            Hr = rays(K, kappa, als, dev=dev)
            roots = [ray_roots(a, K.U, kmax, kappa) for a in als]
            rk = [(ia, rr) for ia, rl in enumerate(roots) for rr, _, _ in rl]
            hr = points(K, [v for _, v in rk], [v * math.cos(als[ia]) for ia, v in rk],
                        [v * math.sin(als[ia]) for ia, v in rk], dev=dev) if rk else np.zeros(0, complex)
            hr_list = [[] for _ in als]
            for (ia, _), h in zip(rk, hr):
                hr_list[ia].append(complex(h))
            nblk = max(1, min(workers, als.size // 4))
            edges = np.linspace(0, als.size, nblk + 1).astype(int)
            jobs = [(als[a:b], was[a:b], _KU(K.U), kmax, X, y, N, M, [None], (Hr[a:b], hr_list[a:b]))
                    for a, b in zip(edges[:-1], edges[1:])]
            for v in pool.map(pk._cut_block, jobs):
                total += v
    return total, {"alpha_nodes": int(al.size), "N_kappa": N, "M_fft": M, "r": r, "backend": "cupy"}


class _KU:
    """The Kochin stand-in passed to the CPU workers: only U is read when the sums are precomputed."""

    def __init__(self, U):
        self.U = U
