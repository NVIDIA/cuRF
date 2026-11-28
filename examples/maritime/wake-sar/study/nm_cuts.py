# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Neumann-Michell (NM) sources: steady cuts of the NM source by the spectral steady evaluator.

The evaluator (panel_kochin._cut_block, unchanged) takes H on each alpha ray at the uniform kappa_n = n dk and
at the ray's poles. For the NM source these come from the exact triangle integrals on the GPU
(nm_core.kochin_sums_gpu), with the plane-wave factor of nm_core constant along a ray:

    H(kappa; alpha) = -(U/4pi) Sum_j [ n_x + i sec(alpha) a_y - tan(alpha) a_z ]_j T_j(kappa, kappa cos, kappa sin).

The sampling (kappa spacing, alpha nodes, FFT size) is panel_cuts_gpu's.
"""

from __future__ import annotations

import math
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor

import benchmark_common as bc
import nm_core as nc
import numpy as np
import panel_cuts_gpu as pcg
import panel_influence as pi
import panel_kochin as pk
import w0_common as wc

G = nc.G


def _H_points(mesh, U, coef, kappa, alpha):
    """H at (kappa_n, alpha_n) (1-D arrays) for the coefficient columns coef (nt, 3) = (n_x, a_y, a_z)."""
    c, s = np.cos(alpha), np.sin(alpha)
    S = nc.kochin_sums_gpu(mesh, kappa, kappa * c, kappa * s, coef)
    return -(U / nc.FOUR_PI) * (S[:, 0] + 1j * S[:, 1] / c - (s / c) * S[:, 2])


def evaluate_cuts(mesh: nc.TriMesh, U: float, a, kmax: float, X, y, L: float, workers: int = 4,
                  mask=None, per_osc: float = 1.0, oversample: int = 8, ray_batch: int = 128):
    """eta at (X, y) (body frame, z = 0) of the NM source with tangential field a (None: Hogner); mask selects
    a subset of triangles (fore/aft split)."""
    X = np.asarray(X, float)
    y = np.asarray(y, float)
    nx, ay, az = nc.nm_coefficients(mesh, a)
    coef = np.stack([nx, ay, az], axis=1)
    if mask is not None:
        coef = coef * mask[:, None]
    k0 = G / U**2
    extent = float(np.max(np.hypot(mesh.V[:, 0], mesh.V[:, 1])))
    r = float(np.max(np.hypot(X, y))) + extent
    dkappa = min(math.pi / (1.1 * r), 0.2 / L)
    N = int(math.ceil(kmax / dkappa))
    M = int(2 ** math.ceil(math.log2(oversample * N)))
    al, wa = bc.alpha_nodes_split(k0, kmax, r, (), per_osc=per_osc)
    kappa = np.linspace(0.0, kmax, N + 1)
    total = np.zeros((1, X.size))
    with ProcessPoolExecutor(workers, mp_context=mp.get_context("fork"), initializer=pi._set_threads) as pool:
        for a0 in range(0, al.size, ray_batch):
            als, was = al[a0:a0 + ray_batch], wa[a0:a0 + ray_batch]
            KK = np.tile(kappa, als.size)
            AA = np.repeat(als, kappa.size)
            Hr = _H_points(mesh, U, coef, KK, AA).reshape(als.size, kappa.size)
            roots = [pcg.ray_roots(a_, U, kmax, kappa) for a_ in als]
            rk = [(ia, rr) for ia, rl in enumerate(roots) for rr, _, _ in rl]
            if rk:
                hr = _H_points(mesh, U, coef, np.array([v for _, v in rk]), np.array([als[ia] for ia, _ in rk]))
            else:
                hr = np.zeros(0, complex)
            hr_list = [[] for _ in als]
            for (ia, _), h in zip(rk, hr):
                hr_list[ia].append(complex(h))
            nblk = max(1, min(workers, als.size // 4))
            edges = np.linspace(0, als.size, nblk + 1).astype(int)
            jobs = [(als[p:q], was[p:q], pcg._KU(U), kmax, X, y, N, M, [None], (Hr[p:q], hr_list[p:q]))
                    for p, q in zip(edges[:-1], edges[1:])]
            for v in pool.map(pk._cut_block, jobs):
                total += v
    return total[0], {"alpha_nodes": int(al.size), "N_kappa": N, "M_fft": M, "r": r}


def michell_cuts(s: float, U: float, kmax: float, X, y, L: float, workers: int = 4):
    """The Michell reference of the Wigley regression H9 (as panel_study.michell_kochin: the
    centerplane source of the parabolic Wigley, 512 x 64 w0_common panels) through the same
    evaluator (GPU sums)."""
    h = wc.Hull(f"wigley_s{s:g}", -50.0, 50.0, 6.25, 10.0 * s, "wigley")    # a name per s: wc.panels caches by name
    P = wc.panels(h, 512, 64)
    Xp, Zp, Mp = P.flat(U)
    zero = np.zeros(Xp.size, complex)
    K = pk.Kochin(U, {"michell": pk.TermSet(Xp, np.zeros(Xp.size), Zp, Mp.astype(complex), zero, zero, zero)}, {})
    e, info = pcg.evaluate_cuts(K, kmax, X, y, L, workers)
    return e[0], info
