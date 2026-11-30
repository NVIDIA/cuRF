# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Neumann-Michell (NM) sources: hull meshes, exact plane-wave triangle integrals, the NM Kochin
function and the far-field resistance (numpy or CuPy, FP64).

Formulation, in the panel study's body frame (x bow, y port, z up; n the unit normal into
the fluid; phit = phi / U, dphit/dn = n_x on the mean wetted hull):

    H_NM(theta) = -(U/4pi) Int_SH [ n_x + i sec(theta) a_y - tan(theta) a_z ] E dS,   a = n x grad(phit),
    E = exp(kappa z - i (q x + p y)),  kappa = K = k0 sec^2(theta), q = K cos(theta), p = K sin(theta),

so a_y = n_z phit_x - n_x phit_z and a_z = n_x phit_y - n_y phit_x. Off the dispersion curve the same vector
factor (0, i kappa/q, -p/q) holds for every plane wave, so along a ray of angle alpha the bracket is
n_x + i sec(alpha) a_y - tan(alpha) a_z (used by the cut evaluator).

The integral of E over a flat triangle is exact: with v0 the shallowest vertex,
    Int_tri exp(k . xi) dS = 2 A exp(k . v0) e[0, k.(v1 - v0), k.(v2 - v0)],
e[...] the second divided difference of exp, evaluated stably (Taylor about the mean for clustered nodes,
otherwise the widest pair in the denominator and phi_1 = expm1(t)/t for the first differences).

Far field and resistance: R_W = (pi rho U^2 / 2) int |A|^2 cos^3 dtheta, A = -(4 k0/U) sec^3 H.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import w0_common as wc

G = wc.G
RHO = wc.RHO
FOUR_PI = 4.0 * math.pi


# --------------------------------------------------------------------------------------------
# exact plane-wave integral over a flat triangle
# --------------------------------------------------------------------------------------------

def _phi1(t, xp=np):
    """(exp(t) - 1) / t for complex t, accurate for small |t|."""
    small = xp.abs(t) < 1e-2
    ts = xp.where(small, 0.0, t)
    big = (xp.exp(ts) - 1.0) / xp.where(small, 1.0, ts)
    # Taylor: 1 + t/2 + t^2/6 + ... (9 terms: error < 1e-20 at |t| = 1e-2)
    ser = xp.ones_like(t)
    term = xp.ones_like(t)
    for n in range(2, 11):
        term = term * t / n
        ser = ser + term
    return xp.where(small, ser, big)


def exp_dd2(a, b, xp=np):
    """Second divided difference e[0, a, b] of exp (complex, broadcast). Re a, Re b <= 0 is assumed by the
    callers (no overflow)."""
    a, b = xp.broadcast_arrays(xp.asarray(a, dtype=complex), xp.asarray(b, dtype=complex))
    zero = xp.zeros_like(a)
    s0, s1, s2 = xp.abs(a), xp.abs(b), xp.abs(a - b)
    D = xp.maximum(xp.maximum(s0, s1), s2)
    # widest pair as (z0, z2), the remaining node z1
    use_ab = (s2 >= s0) & (s2 >= s1)            # pair (a, b), middle 0
    use_0b = ~use_ab & (s1 >= s0)                # pair (0, b), middle a
    z0 = xp.where(use_ab, a, zero)
    z2 = xp.where(use_ab, b, xp.where(use_0b, b, a))
    z1 = xp.where(use_ab, zero, xp.where(use_0b, a, b))

    def dd1(x, y):          # e[x, y] = exp(x) phi1(y - x) with Re x >= Re y (bounded factors)
        swap = x.real < y.real
        xx = xp.where(swap, y, x)
        yy = xp.where(swap, x, y)
        return xp.exp(xx) * _phi1(yy - xx, xp)

    gen = (dd1(z1, z2) - dd1(z0, z1)) / xp.where(D < 1e-3, 1.0, z2 - z0)
    # clustered nodes: Taylor about the mean m, h_n the complete symmetric polynomials of the offsets
    m = (a + b) / 3.0
    d0, d1, d2 = -m, a - m, b - m
    p2 = d0 * d0 + d1 * d1 + d2 * d2
    p3 = d0**3 + d1**3 + d2**3
    p4 = d0**4 + d1**4 + d2**4
    tay = xp.exp(m) * (0.5 + (p2 / 2.0) / 24.0 + (p3 / 3.0) / 120.0 + ((3.0 * p2 * p2 + 6.0 * p4) / 24.0) / 720.0)
    return xp.where(D < 1e-3, tay, gen)


def shallow_first(tri):
    """Vertices of each triangle (..., 3, 3) reordered shallowest first (the base point of tri_plane_wave)."""
    order = np.argsort(-tri[..., 2], axis=-1, kind="stable")
    return np.take_along_axis(tri, order[..., :, None], axis=-2)


def tri_plane_wave(k, ts, xp=np):
    """Int over flat triangles of exp(k . xi) dS for complex 3-vectors k (..., 3), broadcast against the
    triangles ts (..., 3, 3) given shallowest vertex first (shallow_first), so Re k.(v - v0) <= 0."""
    w0, w1, w2 = ts[..., 0, :], ts[..., 1, :], ts[..., 2, :]
    area2 = xp.linalg.norm(xp.cross(w1 - w0, w2 - w0), axis=-1)
    a = xp.sum(k * (w1 - w0), axis=-1)
    b = xp.sum(k * (w2 - w0), axis=-1)
    return area2 * xp.exp(xp.sum(k * w0, axis=-1)) * exp_dd2(a, b, xp)


def wave_vector(kappa, q, p, xp=np):
    """k with exp(k . xi) = E = exp(kappa zeta - i (q xi + p eta))."""
    kappa, q, p = xp.broadcast_arrays(xp.asarray(kappa, float), xp.asarray(q, float), xp.asarray(p, float))
    return xp.stack([-1j * q, -1j * p, kappa + 0j], axis=-1)


# --------------------------------------------------------------------------------------------
# meshes of the mean wetted hull (port half and its mirror)
# --------------------------------------------------------------------------------------------

@dataclass
class TriMesh:
    """Mean wetted hull below z = 0 as flat triangles, normals into the fluid. With sym, the first n_port
    triangles are the port half and triangle n_port + j is the mirror (y -> -y) of triangle j."""
    V: np.ndarray                 # (nv, 3)
    F: np.ndarray                 # (nt, 3) int, counter-clockwise seen from the fluid
    name: str = ""
    n_port: int | None = None     # set when the mesh is the port half plus its mirror
    info: dict = field(default_factory=dict)

    def __post_init__(self):
        t = self.V[self.F]
        self.tri = t
        cr = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
        a2 = np.linalg.norm(cr, axis=1)
        self.area = 0.5 * a2
        self.normal = cr / a2[:, None]
        self.centroid = t.mean(axis=1)
        self.size = np.sqrt(np.max(np.sum((t - np.roll(t, 1, axis=1)) ** 2, axis=2), axis=1))   # longest edge

    @property
    def nt(self):
        return self.F.shape[0]

    @property
    def sym(self):
        return self.n_port is not None

    def mirror_index(self):
        n = self.n_port
        return np.concatenate([np.arange(n, 2 * n), np.arange(0, n)])

    def edge_neighbors(self):
        """Per triangle, the triangles sharing an edge."""
        e = np.sort(np.stack([self.F[:, [0, 1]], self.F[:, [1, 2]], self.F[:, [2, 0]]], axis=1), axis=2)
        e = e.reshape(-1, 2)
        owner = np.repeat(np.arange(self.nt), 3)
        key = e[:, 0].astype(np.int64) * (self.V.shape[0] + 1) + e[:, 1]
        order = np.argsort(key, kind="stable")
        ks, os_ = key[order], owner[order]
        nb = [[] for _ in range(self.nt)]
        same = np.nonzero(ks[1:] == ks[:-1])[0]
        for s in same:
            a, b = os_[s], os_[s + 1]
            if a != b:
                nb[a].append(int(b))
                nb[b].append(int(a))
        return nb

    def vertex_neighbors(self):
        vt = [[] for _ in range(self.V.shape[0])]
        for t, f in enumerate(self.F):
            for v in f:
                vt[v].append(t)
        nb = [set() for _ in range(self.nt)]
        for ts in vt:
            for t in ts:
                nb[t].update(ts)
        return [sorted(s - {i}) for i, s in enumerate(nb)]

    def checks(self):
        """S1-type closure record of the open wetted surface: edges in one or two triangles, consistent
        orientation, smallest triangle, and the open boundary all on z = 0 (the waterline)."""
        e = np.stack([self.F[:, [0, 1]], self.F[:, [1, 2]], self.F[:, [2, 0]]], axis=1).reshape(-1, 2)
        key = np.sort(e, axis=1)
        k = key[:, 0].astype(np.int64) * (self.V.shape[0] + 1) + key[:, 1]
        uniq, inv, cnt = np.unique(k, return_inverse=True, return_counts=True)
        # orientation: a shared edge must appear once in each direction
        fwd = e[:, 0] < e[:, 1]
        bad_orient = 0
        for u in np.nonzero(cnt == 2)[0]:
            idx = np.nonzero(inv == u)[0]
            if fwd[idx[0]] == fwd[idx[1]]:
                bad_orient += 1
        boundary = key[np.isin(inv, np.nonzero(cnt == 1)[0])]
        bz = np.abs(self.V[boundary.ravel(), 2]).max() if boundary.size else 0.0
        return {"triangles": int(self.nt), "edges_gt2": int(np.sum(cnt > 2)), "orientation_errors": int(bad_orient),
                "boundary_edges": int(boundary.shape[0]), "boundary_max_abs_z": float(bz),
                "min_area": float(self.area.min()), "z_max": float(self.V[:, 2].max())}


def symmetric_mesh(Vp: np.ndarray, Fp: np.ndarray, name: str, tol: float = 1e-9) -> TriMesh:
    """Port half (normals into the fluid) plus its mirror; vertices on y = 0 are shared."""
    nv = Vp.shape[0]
    Vs = Vp * np.array([1.0, -1.0, 1.0])
    on_c = np.abs(Vp[:, 1]) <= tol
    remap = np.arange(nv, 2 * nv)
    remap[on_c] = np.nonzero(on_c)[0]
    Fs = remap[Fp[:, ::-1]]
    V = np.concatenate([Vp, Vs])
    F = np.concatenate([Fp, Fs])
    used = np.unique(F)
    new = -np.ones(V.shape[0], int)
    new[used] = np.arange(used.size)
    return TriMesh(V[used], new[F], name, n_port=Fp.shape[0])


def wigley_half(s: float = 1.0, nx: int = 62, nz: int = 4, L: float = 100.0, T: float = 6.25, B: float = 10.0):
    """Port half of the parabolic Wigley Y = (sB/2)(1 - (2x/L)^2)(1 - (z/T)^2) below z = 0: nx waterline
    edges, nz rows uniform in z. Quads split so that no triangle lies in the centerplane."""
    x = np.linspace(-L / 2, L / 2, nx + 1)
    z = np.linspace(-T, 0.0, nz + 1)
    X, Z = np.meshgrid(x, z, indexing="ij")
    Y = 0.5 * s * B * (1 - (2 * X / L) ** 2) * (1 - (Z / T) ** 2)
    Y = np.where(np.abs(Y) < 1e-14, 0.0, Y)
    V = np.stack([X, Y, Z], axis=-1).reshape(-1, 3)
    idx = np.arange(V.shape[0]).reshape(nx + 1, nz + 1)
    F = []
    for i in range(nx):
        for k in range(nz):
            p00, p10, p11, p01 = idx[i, k], idx[i + 1, k], idx[i + 1, k + 1], idx[i, k + 1]
            cand = [((p00, p10, p11), (p00, p11, p01)), ((p00, p10, p01), (p10, p11, p01))]
            for t1, t2 in cand:
                if all(np.any(np.abs(V[list(tr), 1]) > 0) for tr in (t1, t2)):
                    F += [t1, t2]
                    break
            else:
                raise ValueError("degenerate Wigley quad")
    F = np.array(F)
    # orientation: port normals with n_y >= 0 (into the fluid)
    tri = V[F]
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    flip = n[:, 1] < 0
    F[flip] = F[flip][:, ::-1]
    return V, F


def wigley_mesh(s: float = 1.0, level: int = 0, nx0: int = 62, nz0: int = 4) -> TriMesh:
    """Section 6.3 levels: about L/64 at the waterline (62 edges, edge 1.61 m at L 100) halved per level."""
    nx, nz = nx0 * 2**level, nz0 * 2**level
    Vp, Fp = wigley_half(s, nx, nz)
    m = symmetric_mesh(Vp, Fp, f"wigley_s{s:g}_l{level}")
    m.info = {"s": s, "nx": nx, "nz": nz, "level": level, "L": 100.0, "T": 6.25, "B": 10.0 * s, "X_mid": 0.0}
    return m


# --------------------------------------------------------------------------------------------
# Kochin function and resistance
# --------------------------------------------------------------------------------------------

def kochin_sums(mesh: TriMesh, kappa, q, p, C, xp=np, chunk: int = 2_000_000):
    """S(n, m) = sum_j T_j(kappa_n, q_n, p_n) C[j, m], T_j the exact triangle integral of E. C real or complex
    (nt, m). With xp = cupy the sums run on the GPU (FP64)."""
    kappa = xp.asarray(np.asarray(kappa, float).ravel())
    q = xp.asarray(np.asarray(q, float).ravel())
    p = xp.asarray(np.asarray(p, float).ravel())
    Cd = xp.asarray(np.asarray(C)).astype(complex)
    tri = xp.asarray(shallow_first(mesh.tri))
    nt = mesh.nt
    out = xp.zeros((kappa.size, Cd.shape[1]), complex)
    step = max(1, chunk // nt)
    for s in range(0, kappa.size, step):
        k = wave_vector(kappa[s:s + step], q[s:s + step], p[s:s + step], xp)[:, None, :]      # (n, 1, 3)
        T = tri_plane_wave(k, tri[None], xp)                                                  # (n, nt)
        out[s:s + step] = T @ Cd
    return out


_TRI_KERNEL = r'''
#include <cupy/complex.cuh>
typedef complex<double> cd;

__device__ cd phi1(cd t) {
    if (abs(t) < 1e-2) {
        cd ser = cd(1.0, 0.0), term = cd(1.0, 0.0);
        for (int n = 2; n <= 10; ++n) { term = term * t / (double)n; ser += term; }
        return ser;
    }
    return (exp(t) - 1.0) / t;
}

__device__ cd dd1(cd x, cd y) {
    if (x.real() < y.real()) { cd t = x; x = y; y = t; }
    return exp(x) * phi1(y - x);
}

__device__ cd dd2(cd a, cd b) {
    double s0 = abs(a), s1 = abs(b), s2 = abs(a - b);
    double D = fmax(fmax(s0, s1), s2);
    if (D < 1e-3) {
        cd m = (a + b) / 3.0;
        cd d0 = -m, d1 = a - m, d2 = b - m;
        cd p2 = d0 * d0 + d1 * d1 + d2 * d2;
        cd p3 = d0 * d0 * d0 + d1 * d1 * d1 + d2 * d2 * d2;
        cd p4 = d0 * d0 * d0 * d0 + d1 * d1 * d1 * d1 + d2 * d2 * d2 * d2;
        return exp(m) * (0.5 + (p2 / 2.0) / 24.0 + (p3 / 3.0) / 120.0 + ((3.0 * p2 * p2 + 6.0 * p4) / 24.0) / 720.0);
    }
    cd z0, z1, z2, zero = cd(0.0, 0.0);
    if (s2 >= s0 && s2 >= s1) { z0 = a; z2 = b; z1 = zero; }
    else if (s1 >= s0) { z0 = zero; z2 = b; z1 = a; }
    else { z0 = zero; z2 = a; z1 = b; }
    return (dd1(z1, z2) - dd1(z0, z1)) / (z2 - z0);
}

// S[n, m] = sum_j T_j(kappa_n, q_n, p_n) C[j, m];  tri: (nt, 9) shallowest vertex first; C: (nt, M) real
extern "C" __global__ void tri_sums(const double* kap, const double* qq, const double* pp, int npts,
                                   const double* tri, const double* C, int nt, int M, cd* S) {
    int n = blockDim.x * blockIdx.x + threadIdx.x;
    if (n >= npts) return;
    double K = kap[n], q = qq[n], p = pp[n];
    cd acc[12];
    for (int m = 0; m < M; ++m) acc[m] = cd(0.0, 0.0);
    for (int j = 0; j < nt; ++j) {
        const double* t = tri + 9 * j;
        double e1x = t[3] - t[0], e1y = t[4] - t[1], e1z = t[5] - t[2];
        double e2x = t[6] - t[0], e2y = t[7] - t[1], e2z = t[8] - t[2];
        double cx = e1y * e2z - e1z * e2y, cy = e1z * e2x - e1x * e2z, cz = e1x * e2y - e1y * e2x;
        double area2 = sqrt(cx * cx + cy * cy + cz * cz);
        cd a = cd(K * e1z, -(q * e1x + p * e1y));
        cd b = cd(K * e2z, -(q * e2x + p * e2y));
        cd e0 = exp(cd(K * t[2], -(q * t[0] + p * t[1])));
        cd T = area2 * e0 * dd2(a, b);
        for (int m = 0; m < M; ++m) acc[m] += T * C[j * M + m];
    }
    for (int m = 0; m < M; ++m) S[(long long)n * M + m] = acc[m];
}
'''
_TRI_MOD = None


def kochin_sums_gpu(mesh: TriMesh, kappa, q, p, C):
    """kochin_sums with a fused CUDA kernel (one thread per wavenumber, a loop over the triangles); C real
    (nt, m <= 12). Returns numpy complex (n, m)."""
    import cupy as cp
    global _TRI_MOD
    if _TRI_MOD is None:
        _TRI_MOD = cp.RawModule(code=_TRI_KERNEL, options=("--std=c++14",))
    fn = _TRI_MOD.get_function("tri_sums")
    k_ = cp.asarray(np.ascontiguousarray(np.asarray(kappa, float).ravel()))
    q_ = cp.asarray(np.ascontiguousarray(np.asarray(q, float).ravel()))
    p_ = cp.asarray(np.ascontiguousarray(np.asarray(p, float).ravel()))
    C = np.ascontiguousarray(np.asarray(C, float))
    M = C.shape[1]
    assert M <= 12
    tri = cp.asarray(np.ascontiguousarray(shallow_first(mesh.tri).reshape(-1, 9)))
    Cd = cp.asarray(C)
    n = k_.size
    S = cp.empty((n, M), cp.complex128)
    tpb = 128
    step = 1 << 20
    for s0 in range(0, n, step):
        m = min(step, n - s0)
        fn(((m + tpb - 1) // tpb,), (tpb,), (k_[s0:s0 + m], q_[s0:s0 + m], p_[s0:s0 + m], np.int32(m), tri, Cd,
                                            np.int32(mesh.nt), np.int32(M), S[s0:s0 + m]))
    return S.get()


def theta_grid_full(k0: float, n_panels: int = 600, order: int = 16, sec2_max: float = 1e6):
    """Both signs of theta, graded toward theta_max (K(theta_max) = sec2_max k0; the 'unbanded' far field:
    the omitted tail is O(cos^3) of the integrand)."""
    tmax = math.acos(math.sqrt(1.0 / sec2_max))
    th, w = wc.theta_grid(tmax, n_panels, order)
    return np.concatenate([-th[::-1], th]), np.concatenate([w[::-1], w])


def resistance(U: float, th, w, H) -> float:
    """R_W = (pi rho U^2 / 2) int |A|^2 cos^3 dtheta, A = -(4 k0 / U) sec^3 H (both signs of theta)."""
    k0 = G / U**2
    return float(math.pi * RHO * U**2 / 2 * np.sum(w * (4 * k0 / U) ** 2 * np.abs(H) ** 2 / np.cos(th) ** 3))


def nm_coefficients(mesh: TriMesh, a: np.ndarray | None):
    """Per triangle (n_x, a_y, a_z) of the bracket n_x + i sec a_y - tan a_z (a = n x grad phit; None: Hogner)."""
    nx = mesh.normal[:, 0]
    if a is None:
        return nx, np.zeros_like(nx), np.zeros_like(nx)
    return nx, a[:, 1], a[:, 2]


def kochin_nm(mesh: TriMesh, U: float, th, a=None, regions=None, xp=np):
    """H_NM on the dispersion curve at theta (array), for each region mask (dict name -> bool (nt,)), default
    {'all'}. Returns dict name -> H (complex, theta.size)."""
    k0 = G / U**2
    th = np.asarray(th, float)
    K = k0 / np.cos(th) ** 2
    nx, ay, az = nm_coefficients(mesh, a)
    regions = regions or {"all": np.ones(mesh.nt, bool)}
    cols = []
    for msk in regions.values():
        cols += [nx * msk, ay * msk, az * msk]
    if xp is np:
        S = kochin_sums(mesh, K, K * np.cos(th), K * np.sin(th), np.stack(cols, axis=1), xp)
    else:
        S = kochin_sums_gpu(mesh, K, K * np.cos(th), K * np.sin(th), np.stack(cols, axis=1))
    sec, tan = 1.0 / np.cos(th), np.tan(th)
    out = {}
    for i, name in enumerate(regions):
        s0, s1, s2 = S[:, 3 * i], S[:, 3 * i + 1], S[:, 3 * i + 2]
        out[name] = -(U / FOUR_PI) * (s0 + 1j * sec * s1 - tan * s2)
    return out


def fore_aft(mesh: TriMesh, x_mid: float):
    aft = mesh.centroid[:, 0] < x_mid
    return {"fore": ~aft, "aft": aft}


def resistance_split(U, th, w, H_fore, H_aft):
    """R_ff, R_fa, R_aa of R(gamma) = R_ff + gamma R_fa + gamma^2 R_aa."""
    k0 = G / U**2
    c = math.pi * RHO * U**2 / 2 * (4 * k0 / U) ** 2
    wt = w / np.cos(th) ** 3
    return {"R_ff": float(c * np.sum(wt * np.abs(H_fore) ** 2)),
            "R_fa": float(c * np.sum(wt * 2 * np.real(H_fore * np.conj(H_aft)))),
            "R_aa": float(c * np.sum(wt * np.abs(H_aft) ** 2))}


def michell_wigley(s: float, U: float, th) -> np.ndarray:
    """Michell's closed-form H of the parabolic Wigley at theta on the dispersion curve."""
    k0 = G / U**2
    h = wc.Hull("w", -50.0, 50.0, 6.25, 10.0 * s, "wigley")
    K = k0 / np.cos(th) ** 2
    return wc.kochin_continuous(h, K, K * np.cos(th), U)
