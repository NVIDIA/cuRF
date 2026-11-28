# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Neumann-Michell (NM) sources: the Kelvin-Michell Green function and the NM vector Green function,
FP64.

Field point x = (x, y, z), source xi = (xi, eta, zeta), z, zeta < 0; d = xi - x, X = x - xi, Y = y - eta,
Z = z + zeta, k0 = g / U^2. In the sign convention of Liang, Liu and Taskar (2024, eq. 9):

    G = -1/r + 1/r' + G^F,      Gv = (0, d/dzeta G^xi, -d/deta G^xi),

G^xi an antiderivative of G in xi. **Choice of the antiderivative (recorded):** Liang's eq. 11, i.e. on each
side of the plane xi = x the antiderivative whose eta- and zeta-derivatives vanish at the far end on that
side (integrate from xi = -inf when xi < x, from +inf when xi > x). It has no singular line, only a jump
across xi = x. For G^F the same rule is used (the wave part of G^xi carries E/(-iq), as in nm_core,
and vanishes ahead of the field point, Liang eq. 13).

**Form of G^F (recorded):** the exact Havelock form of the FP64 Kelvin reference (kelvin_green),
written as a single integral over the wave angle alpha with the kappa-integral in closed form:

    G^F = -2/r' + Gt,
    Gt  = (k0/pi) Int_{-pi/2}^{pi/2} sec^2 [ 2 Re R(u) + 2 pi e^{KZ} sin(K w) ] dalpha,
    K = k0 sec^2(alpha),  w = X cos(alpha) + Y sin(alpha),  u = K (Z + i w),
    R(u) = exp(u) PVE(u) - 1/u   (kelvin_green.scaled_pve(u, minus_inverse=True); PV + radiation residue),

the -2/r' being (k0/pi) Int sec^2 2 Re(1/u) dalpha in closed form. Gt has no zero-q component, so its
xi-antiderivative is unique; with the plane-wave factors (0, i sec, -tan) of nm_core:

    Gv[Gt]_y = -(2k0/pi) Int sec^3 [ Im R - pi e^{KZ} cos(K w) ] dalpha,
    Gv[Gt]_z = -(2k0/pi) Int sec^2 tan [ Re R + pi e^{KZ} sin(K w) ] dalpha,
    d/dx Gt  =  (k0/pi) Int sec^2 2 Re[ i K cos (R + 1/u^2 - i pi e^u) ] dalpha    (V0 only).

Altogether, G = -1/r - 1/r' + Gt and Gv = V_L[-1/r] + V_L[-1/r'] + Gv[Gt], V_L Liang's eq. 11. For the
quadrature the parts are regrouped so that every non-analytic piece is bounded near the free surface:

    G  = (-1/r + 1/r')                          [analytic, accurate near-pair quadrature]
       + G^F = (-2/r' + Gt)                     [one point per source triangle; bounded]
    Gv = V_L[-1/r] + P                          [analytic, accurate near-pair quadrature]
       + Gs = Gv_sym[-2/r'] + Gv[Gt]            [one point per source triangle; bounded]
    P  = V_L[-1/r'] - Gv_sym[-2/r'] = (0, -sgn(d)(zeta+z)(r'+|d|)/(r' rho'^2), sgn(d)(eta-y)(r'+|d|)/(r' rho'^2)),

Gv_sym the symmetric (principal-value) antiderivative, rho'^2 = (eta-y)^2 + (zeta+z)^2.

Pair sums run on the GPU (CuPy RawKernel, FP64): per pair the alpha-integral by composite 8-point
Gauss-Legendre panels, adaptively sized from the phase rate of K w, the decay of e^{KZ}, the distance to the
zero of w (where R varies on the scale |Z|/R_h) and the approach to pi/2. R(u) as kelvin_green: the PVE series
for |u| <= 8 and near the negative real axis (angle < 0.6) up to |u| = 30, a continued fraction for exp(u) E1(u)
elsewhere below 30, the asymptotic series beyond.
"""

from __future__ import annotations

import math

import kelvin_green as kg
import numpy as np

G_ACC = 9.80665
ASTEP = 0.15             # largest alpha panel per unit cstep (radians)
SGN_TOL = 1e-9           # |xi - x| (m) below which sgn(xi - x) = 0: a node on the plane xi = x (the jump of the
                         # antiderivative) gets the mean of both sides, identically on the GPU and the host
EULER = 0.5772156649015329


# --------------------------------------------------------------------------------------------
# analytic parts
# --------------------------------------------------------------------------------------------

def analytic_parts(x, pts, xp=np):
    """(G_R, Gv_A_y, Gv_A_z) at source points pts (..., 3) for the field point(s) x (..., 3), broadcast:
    G_R = -1/r + 1/r', Gv_A = V_L[-1/r] + P."""
    d = pts[..., 0] - x[..., 0]
    ey = pts[..., 1] - x[..., 1]
    ez = pts[..., 2] - x[..., 2]
    ezp = pts[..., 2] + x[..., 2]
    r = xp.sqrt(d * d + ey * ey + ez * ez)
    rp = xp.sqrt(d * d + ey * ey + ezp * ezp)
    ad = xp.abs(d)
    sg = xp.where(d > SGN_TOL, 1.0, xp.where(d < -SGN_TOL, -1.0, 0.0))
    GR = -1.0 / r + 1.0 / rp
    f = sg / (r * (r + ad))
    rho2p = ey * ey + ezp * ezp
    fp = sg * (rp + ad) / (rp * rho2p)
    gy = -f * ez - fp * ezp
    gz = f * ey + fp * ey
    return GR, gy, gz


def sym_image(x, pts, xp=np):
    """Gv_sym[-2/r'] and -2/r' (the closed-form 1/u part of the alpha integrals)."""
    d = pts[..., 0] - x[..., 0]
    ey = pts[..., 1] - x[..., 1]
    ezp = pts[..., 2] + x[..., 2]
    rp = xp.sqrt(d * d + ey * ey + ezp * ezp)
    rho2p = ey * ey + ezp * ezp
    q = 2.0 * d / (rho2p * rp)
    return -2.0 / rp, q * ezp, -q * ey


# --------------------------------------------------------------------------------------------
# numpy reference of the alpha integrals (scipy-based R, independent of the CUDA code)
# --------------------------------------------------------------------------------------------

def _alpha_integrands(al, X, Y, Z, k0):
    c, s = np.cos(al), np.sin(al)
    sec = 1.0 / c
    K = k0 * sec * sec
    w = X * c + Y * s
    u = K * (Z + 1j * w)
    R = kg.scaled_pve(u, minus_inverse=True)
    e = np.exp(K * Z)
    sn, cs = np.sin(K * w), np.cos(K * w)
    eu = np.exp(u)
    g = (k0 / math.pi) * sec**2 * (2 * R.real + 2 * math.pi * e * sn)
    gy = -(2 * k0 / math.pi) * sec**3 * (R.imag - math.pi * e * cs)
    gz = -(2 * k0 / math.pi) * sec**2 * (s * sec) * (R.real + math.pi * e * sn)
    gx = (k0 / math.pi) * sec**2 * 2 * np.real(1j * K * c * (R + 1.0 / u**2 - 1j * math.pi * eu))
    return np.stack([g, gy, gz, gx])


def _psi(a, X, Y, Z, k0):
    """Monotone progress function of the alpha integrand on [0, pi/2): a / ASTEP, the phase of K w
    (k0 |X| (sec - 1) + k0 |Y| sec tan) and the decay K|Z|, the last two frozen beyond K|Z| = 46, where the
    integrand is smooth up to pi/2 (R ~ -1/u^2 ~ cos^2). Panels advance psi by cstep."""
    sec2_46 = 46.0 / (k0 * abs(Z))
    ap = a if sec2_46 > 1.0 / math.cos(a) ** 2 else (math.acos(math.sqrt(1.0 / sec2_46)) if sec2_46 > 1 else 0.0)
    secp = 1.0 / math.cos(ap)
    return (a / ASTEP + k0 * abs(X) * (secp - 1.0) + k0 * abs(Y) * secp * math.tan(ap)
            + k0 * abs(Z) * secp * secp)


def _step(a, hmax, X, Y, Z, k0, cstep):
    """h <= hmax with psi(a + h) - psi(a) <= cstep (bisection)."""
    p0 = _psi(a, X, Y, Z, k0)
    if _psi(a + hmax, X, Y, Z, k0) - p0 <= cstep:
        return hmax
    lo, hi = 0.0, hmax
    for _ in range(40):
        m = 0.5 * (lo + hi)
        if _psi(a + m, X, Y, Z, k0) - p0 <= cstep:
            lo = m
        else:
            hi = m
    return lo


def alpha_panels(X, Y, Z, k0, cstep=0.5, amax=0.5 * math.pi):
    """Panel edges on [0, pi/2) for the half alpha >= 0 (call with -Y for the other half): the same rule as
    the CUDA kernel."""
    Rh = math.hypot(X, Y)
    dmin = abs(Z) / max(Rh, 1e-300)
    edges = [0.0]
    sing = []
    if Y != 0 and -X / Y > 0:
        sing = [math.atan(-X / Y)]
    segs = [0.0] + sing + [amax]
    for lo, hi in zip(segs[:-1], segs[1:]):
        a = lo
        while a < hi - 1e-15:
            h = _step(a, hi - a, X, Y, Z, k0, cstep)
            cs = min(cstep, 1.0)        # geometric grading toward the zero of w
            if sing and lo == sing[0]:
                h = min(h, cs * max(dmin, a - lo))
            if sing and hi == sing[0]:
                rem = hi - a
                h = min(h, cs * max(dmin, rem) / (1 + cs)) if rem > dmin * (1 + cs) / cs else min(h, rem)
            h = min(h, hi - a)
            a = a + h
            edges.append(a)
    return np.array(edges)


def green_ref(X, Y, Z, k0, cstep=0.5, order=8):
    """(Gt, Gv[Gt]_y, Gv[Gt]_z, d/dx Gt) by the numpy reference of the alpha integrals."""
    x, wq = np.polynomial.legendre.leggauss(order)
    tot = np.zeros(4)
    for sgn in (1.0, -1.0):
        e = alpha_panels(X, sgn * Y, Z, k0, cstep)
        a, b = e[:-1, None], e[1:, None]
        al = (0.5 * (b - a) * (x + 1) + a).ravel()
        wt = (0.5 * (b - a) * wq).ravel()
        f = _alpha_integrands(sgn * al, X, Y, Z, k0)
        tot += f @ wt
    return tot


def green_ref_quad(X, Y, Z, k0, tol=1e-11):
    """The same integrals by scipy's adaptive quadrature with the panel edges as breakpoints (check)."""
    from scipy.integrate import quad
    out = np.zeros(4)
    for sgn in (1.0, -1.0):
        e = alpha_panels(X, sgn * Y, Z, k0, 0.25)
        for comp in range(4):
            tot = 0.0
            for a, b in zip(e[:-1], e[1:]):
                v, _ = quad(lambda al: _alpha_integrands(np.array([sgn * al]), X, Y, Z, k0)[comp, 0], a, b,
                            epsabs=0.0, epsrel=tol, limit=200)
                tot += v
            out[comp] += tot
    return out


# --------------------------------------------------------------------------------------------
# CUDA pair kernel
# --------------------------------------------------------------------------------------------

_KERNEL = r'''
#include <cupy/complex.cuh>
typedef complex<double> cd;
#define PI 3.141592653589793238
#define EULER 0.5772156649015329
#define ASTEP 0.15
#define SGN_TOL 1e-9

__device__ cd Rfun(cd u) {
    double r = abs(u);
    double ang = atan2(fabs(u.imag()), -u.real());
    double sg = (u.imag() > 0.0) ? 1.0 : ((u.imag() < 0.0) ? -1.0 : 0.0);
    if (r <= 8.0 || (ang < 0.6 && r < 30.0)) {
        int terms = (int)(2.718281828459045 * r + 25.0);
        if (terms < 30) terms = 30;
        if (terms > 140) terms = 140;
        cd term = u, tot = u;
        for (int n = 2; n <= terms; ++n) { term = term * (-u) / (double)n; tot += term / (double)n; }
        cd pve = cd(-EULER - log(r), -atan2(-u.imag(), -u.real())) + tot;
        return exp(u) * pve - 1.0 / u;
    }
    cd eu = exp(u);
    if (r < 30.0) {
        double tiny = 1e-300;
        cd b = u + 1.0;
        cd C = cd(1.0 / tiny, 0.0);
        cd D = 1.0 / b;
        cd h = D;
        for (int i = 1; i < 400; ++i) {
            double an = -(double)i * (double)i;
            b = b + 2.0;
            D = 1.0 / (an * D + b);
            C = b + an / C;
            cd de = C * D;
            h = h * de;
            if (abs(de - 1.0) < 1e-16) break;
        }
        return h + cd(0.0, PI * sg) * eu - 1.0 / u;
    }
    cd inv = 1.0 / u;
    cd term = inv;
    cd tot = cd(0.0, 0.0);
    for (int n = 1; n < 26; ++n) { term = term * (-(double)n) * inv; tot += term; }
    return tot + cd(0.0, PI * sg) * eu;
}

__constant__ double D7A[21] = {0.3333333333333333, 0.3333333333333333, 0.3333333333333333,
    0.0597158717, 0.4701420641, 0.4701420641, 0.4701420641, 0.0597158717, 0.4701420641,
    0.4701420641, 0.4701420641, 0.0597158717, 0.7974269853, 0.1012865073, 0.1012865073,
    0.1012865073, 0.7974269853, 0.1012865073, 0.1012865073, 0.1012865073, 0.7974269853};
__constant__ double D7W[7] = {0.225, 0.1323941527, 0.1323941527, 0.1323941527, 0.1259391805, 0.1259391805,
                              0.1259391805};
__constant__ double GLX[8] = {-0.9602898564975363, -0.7966664774136267, -0.5255324099163290, -0.1834346424956498,
                               0.1834346424956498, 0.5255324099163290, 0.7966664774136267, 0.9602898564975363};
__constant__ double GLW[8] = {0.1012285362903763, 0.2223810344533745, 0.3137066458778873, 0.3626837833783620,
                               0.3626837833783620, 0.3137066458778873, 0.2223810344533745, 0.1012285362903763};

__device__ void panel(double a, double h, double sgn, double X, double Y, double Z, double k0,
                      double* acc, int want_dx) {
    for (int q = 0; q < 8; ++q) {
        double al = sgn * (a + 0.5 * h * (GLX[q] + 1.0));
        double wt = 0.5 * h * GLW[q];
        double c = cos(al), s = sin(al);
        double sec = 1.0 / c;
        double K = k0 * sec * sec;
        double w = X * c + Y * s;
        cd u = cd(K * Z, K * w);
        cd R = Rfun(u);
        double e = exp(K * Z);
        double sn, cs;
        sincos(K * w, &sn, &cs);
        double s2 = sec * sec;
        acc[0] += wt * (k0 / PI) * s2 * (2.0 * R.real() + 2.0 * PI * e * sn);
        acc[1] += wt * (-2.0 * k0 / PI) * s2 * sec * (R.imag() - PI * e * cs);
        acc[2] += wt * (-2.0 * k0 / PI) * s2 * (s * sec) * (R.real() + PI * e * sn);
        if (want_dx) {
            cd eu = cd(e * cs, e * sn);
            cd v = cd(0.0, K * c) * (R + 1.0 / (u * u) - cd(0.0, PI) * eu);
            acc[3] += wt * (k0 / PI) * s2 * 2.0 * v.real();
        }
    }
}

__device__ double psi_at(double a, double X, double Y, double Z, double k0) {
    double sec2_46 = 46.0 / (k0 * fabs(Z));
    double ca = cos(a);
    double ap = a;
    if (sec2_46 <= 1.0 / (ca * ca)) ap = (sec2_46 > 1.0) ? acos(sqrt(1.0 / sec2_46)) : 0.0;
    double secp = 1.0 / cos(ap);
    return a / ASTEP + k0 * fabs(X) * (secp - 1.0) + k0 * fabs(Y) * secp * tan(ap)
           + k0 * fabs(Z) * secp * secp;
}

__device__ double step_at(double a, double hmax, double X, double Y, double Z, double k0, double cstep) {
    double p0 = psi_at(a, X, Y, Z, k0);
    if (psi_at(a + hmax, X, Y, Z, k0) - p0 <= cstep) return hmax;
    double lo = 0.0, hi = hmax;
    for (int it = 0; it < 40; ++it) {
        double m = 0.5 * (lo + hi);
        if (psi_at(a + m, X, Y, Z, k0) - p0 <= cstep) lo = m; else hi = m;
    }
    return lo;
}

__device__ int half_integral(double X, double Y, double Z, double k0, double sgn, double cstep,
                             double* acc, int want_dx) {
    // alpha in [0, pi/2) for the half sgn (alpha_actual = sgn * a, so w = X cos a + sgn Y sin a)
    double Ys = sgn * Y;
    double Rh = sqrt(X * X + Y * Y);
    double dmin = fabs(Z) / fmax(Rh, 1e-300);
    double amax = 0.5 * PI;
    double astar = -1.0;
    if (Ys != 0.0 && -X / Ys > 0.0) astar = atan(-X / Ys);
    double segs[3]; int nseg;
    segs[0] = 0.0;
    if (astar > 0.0) { segs[1] = astar; segs[2] = amax; nseg = 2; } else { segs[1] = amax; nseg = 1; }
    int panels = 0;
    for (int k = 0; k < nseg; ++k) {
        double lo = segs[k], hi = segs[k + 1];
        double a = lo;
        while (a < hi - 1e-15) {
            double h = step_at(a, hi - a, X, Y, Z, k0, cstep);
            double cs = fmin(cstep, 1.0);
            if (astar > 0.0 && lo == astar) h = fmin(h, cs * fmax(dmin, a - lo));
            if (astar > 0.0 && hi == astar) {
                double rem = hi - a;
                if (rem > dmin * (1.0 + cs) / cs) h = fmin(h, cs * fmax(dmin, rem) / (1.0 + cs));
                else h = fmin(h, rem);
            }
            h = fmin(h, hi - a);
            panel(a, h, sgn, X, Y, Z, k0, acc, want_dx);
            a += h;
            ++panels;
        }
    }
    return panels;
}

extern "C" __global__ void nm_pairs(const double* fp, int nf, const double* sp, const double* tri, int ns,
                                    double k0, double cstep, int mode, double* out, int* npan) {
    // fp: (nf, 3) field points; sp: (ns, 4) source centroids and areas; tri: (ns, 9) source triangles.
    // out: (nf, ns, 3 or 4) area-weighted integrals over each source triangle
    // mode bit 0: add the analytic parts (G_R, V_L[-1/r] + P); bit 1: also d/dx G^F (4th output)
    long long idx = (long long)blockDim.x * blockIdx.x + threadIdx.x;
    if (idx >= (long long)nf * ns) return;
    int i = (int)(idx / ns), j = (int)(idx % ns);
    double x = fp[3 * i], y = fp[3 * i + 1], z = fp[3 * i + 2];
    double xi = sp[4 * j], eta = sp[4 * j + 1], zeta = sp[4 * j + 2], wa = sp[4 * j + 3];
    double X = x - xi, Y = y - eta, Z = z + zeta;
    int want_dx = (mode & 2) ? 1 : 0;
    double acc[4] = {0.0, 0.0, 0.0, 0.0};
    int np_ = half_integral(X, Y, Z, k0, 1.0, cstep, acc, want_dx);
    np_ += half_integral(X, Y, Z, k0, -1.0, cstep, acc, want_dx);
    // closed-form 1/u part: -2/r' and Gv_sym[-2/r']
    double d = -X, ey = -Y, ezp = Z;
    double rp = sqrt(d * d + ey * ey + ezp * ezp);
    double rho2p = ey * ey + ezp * ezp;
    double qq = 2.0 * d / (rho2p * rp);
    double g = acc[0] - 2.0 / rp;
    double gy = acc[1] + qq * ezp;
    double gz = acc[2] - qq * ey;
    g *= wa; gy *= wa; gz *= wa;
    if (mode & 1) {
        // analytic parts by the 7-point degree-5 rule on the source triangle
        const double* t = tri + 9 * j;
        for (int q = 0; q < 7; ++q) {
            double px = D7A[3 * q] * t[0] + D7A[3 * q + 1] * t[3] + D7A[3 * q + 2] * t[6];
            double py = D7A[3 * q] * t[1] + D7A[3 * q + 1] * t[4] + D7A[3 * q + 2] * t[7];
            double pz = D7A[3 * q] * t[2] + D7A[3 * q + 1] * t[5] + D7A[3 * q + 2] * t[8];
            double dq = px - x, eyq = py - y, ezq = pz - z, ezpq = pz + z;
            double r = sqrt(dq * dq + eyq * eyq + ezq * ezq);
            double rq = sqrt(dq * dq + eyq * eyq + ezpq * ezpq);
            double ad = fabs(dq);
            double sg = (dq > SGN_TOL) ? 1.0 : ((dq < -SGN_TOL) ? -1.0 : 0.0);
            double f = sg / (r * (r + ad));
            double fpp = sg * (rq + ad) / (rq * (eyq * eyq + ezpq * ezpq));
            if (r < 1e-9 * sqrt(wa)) continue;  // the self pair's centroid node (nm_solve subtracts the same rule)
            double wq = wa * D7W[q];
            g += wq * (-1.0 / r + 1.0 / rq);
            gy += wq * (-f * ezq - fpp * ezpq);
            gz += wq * (f * eyq + fpp * eyq);
        }
    }
    int no = want_dx ? 4 : 3;
    out[idx * no] = g;
    out[idx * no + 1] = gy;
    out[idx * no + 2] = gz;
    if (want_dx) {
        // d/dx (-2/r') = 2 X / r'^3
        out[idx * no + 3] = wa * (acc[3] + 2.0 * X / (rp * rp * rp));
    }
    if (npan) npan[idx] = np_;
}
'''

_MOD = None


def _module():
    global _MOD
    if _MOD is None:
        import cupy as cp
        _MOD = cp.RawModule(code=_KERNEL, options=("--std=c++14",))
    return _MOD


def pair_values(fp, sp, k0, cstep=3.0, analytic=True, want_dx=False, count=False, block_rows=None, tri=None):
    """Pair integrals on the GPU: out[i, j, :] = Int over source triangle j of (G, Gv_y, Gv_z[, d/dx G^F]) at
    field point fp[i]: the free-surface parts by one point (centroid sp[j, :3], weight sp[j, 3] = area), the
    analytic parts (with analytic) by the 7-point degree-5 rule on tri[j] (ns, 3, 3). Returns a CuPy array
    (nf, ns, 3 or 4) and, with count, the number of alpha panels per pair (int32)."""
    import cupy as cp
    fn = _module().get_function("nm_pairs")
    fp = cp.asarray(np.ascontiguousarray(fp, float))
    sp = cp.asarray(np.ascontiguousarray(sp, float))
    if tri is None:
        tri = np.repeat(np.asarray(sp)[:, None, :3] if not hasattr(sp, "get") else sp.get()[:, None, :3], 3, axis=1)
    trid = cp.asarray(np.ascontiguousarray(np.asarray(tri, float).reshape(-1, 9)))
    nf, ns = fp.shape[0], sp.shape[0]
    no = 4 if want_dx else 3
    out = cp.empty((nf, ns, no), cp.float64)
    npan = cp.zeros((nf, ns), cp.int32) if count else None
    mode = (1 if analytic else 0) | (2 if want_dx else 0)
    rows = block_rows or max(1, min(nf, int(4_000_000 // max(ns, 1))))
    tpb = 128
    for i0 in range(0, nf, rows):
        i1 = min(nf, i0 + rows)
        n = (i1 - i0) * ns
        fn(((n + tpb - 1) // tpb,), (tpb,),
           (fp[i0:i1], np.int32(i1 - i0), sp, trid, np.int32(ns), np.float64(k0), np.float64(cstep), np.int32(mode),
            out[i0:i1], npan[i0:i1] if count else np.intp(0)))
    return (out, npan) if count else out
