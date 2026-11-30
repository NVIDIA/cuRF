# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Dawson double-body linear free-surface solver (numpy FP64).

  - double body: the hull below z = 0 and its image in z = 0, dPhi'/dn = U n_x, dense FP64 solve;
  - free-surface grid: stations along x (the waterline ends and the transom are stations), lines that
    follow the double-body streamlines on z = 0 (traced from midship, both ways), sublines behind a dry
    transom; one panel per station interval and line pair, collocation at the centroid;
  - Dawson's condition in total-potential form,
        d/dl(Phi_l^2 dphi/dl) + g phi_z = 2 Phi_l^2 Phi_ll,
    the inner derivative analytic, the outer one an upstream difference along the grid line (U2 or U3,
    exact for quadratics or cubics on the local spacing; undisturbed G = U^3 outside the upstream edge);
  - the hull condition dphi/dn = 0 (dphi'/dn = U n_x); the dry-transom rows eta = z_T and the tangent slope;
  - port-starboard symmetry by images (only after P2; production assumes none).

The frame is the study's body frame (x bow, onset flow -U x). phi' is the perturbation,
phi = -U x + phi'.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field

import numpy as np
import panel_geometry as pg
import panel_influence as pi
import scipy.linalg as sla
import scipy.sparse as sp
import w0_common as wc

G = wc.G


# --------------------------------------------------------------------------------------------
# symmetric bodies (half-domain solves)
# --------------------------------------------------------------------------------------------

def split_at_centerplane(q: np.ndarray) -> np.ndarray:
    """Quads straddling y = 0 (lids of a symmetric body) split into port and starboard halves."""
    out = []
    for quad in q:
        y = quad[:, 1]
        if np.all(y >= -1e-12) or np.all(y <= 1e-12):
            out.append(quad)
            continue
        # a lid strip [M_c, M_c+1, P_c+1, P_c] (or its reverse / a triangle): split on the y = 0 line
        pts = list(quad)
        poly = []
        for i in range(4):
            a, b = pts[i], pts[(i + 1) % 4]
            poly.append(a)
            if (a[1] < -1e-12 and b[1] > 1e-12) or (a[1] > 1e-12 and b[1] < -1e-12):
                s = a[1] / (a[1] - b[1])
                c = a + s * (b - a)
                c[1] = 0.0
                poly.append(c)
        poly = np.array(poly)
        for sign in (1.0, -1.0):
            side = [p for p in poly if sign * p[1] >= -1e-12]
            side = [np.array([p[0], 0.0 if abs(p[1]) <= 1e-12 else p[1], p[2]]) for p in side]
            uniq = []
            for p in side:
                if not uniq or np.linalg.norm(p - uniq[-1]) > 1e-12:
                    uniq.append(p)
            if len(uniq) > 1 and np.linalg.norm(uniq[0] - uniq[-1]) <= 1e-12:
                uniq.pop()
            for k in range(1, len(uniq) - 1):
                t = pg._quad_or_none(np.array([uniq[0], uniq[k], uniq[k + 1], uniq[k + 1]]))
                if t is not None:
                    out.append(t)
    return np.array(out)


def port_half(q: np.ndarray) -> np.ndarray:
    """The port panels (centroid y > 0) of a symmetric set whose lids are split at y = 0."""
    return q[q[:, :, 1].mean(axis=1) > 0]


def symmetrize_body(body: pg.Body) -> pg.Body:
    """The body with Y- = -Y+ (half widths averaged), center 0 (benchmark hulls only, after P2)."""
    Yp = [0.5 * (a - b) for a, b in zip(body.Yp, body.Ym)]
    Ym = [-y for y in Yp]
    return pg.Body(body.name, body.sheets, body.bottom, body.faces_fwd, body.faces_aft, body.top, body.rows,
                   body.cols, Yp, Ym, body.aft_faces, body.T, body.B_wl, body.L_wl, body.transom_mesh)


# --------------------------------------------------------------------------------------------
# panel sets with images
# --------------------------------------------------------------------------------------------

@dataclass
class Group:
    """Panels of one kind and their images: sets[0] the panels themselves, then mirror images, all adding
    into the same unknowns."""
    base: pi.PanelSet
    sets: list

    @property
    def size(self):
        return self.base.size


def group(quads: np.ndarray, images: tuple) -> Group:
    """images: tuple of mirror axes combinations, e.g. ((2,), (1,), (1, 2))."""
    base = pi.make_panels(quads)
    sets = [base]
    for axes in images:
        v = quads.copy()
        for a in axes:
            v[:, :, a] *= -1.0
        sets.append(pi.make_panels(v))
    return Group(base, sets)


def flat_sets(groups: list):
    """(sets, offsets) for panel_influence: images share their original's columns."""
    sets, offs, off = [], [], 0
    for g in groups:
        for s in g.sets:
            sets.append(s)
            offs.append(off)
        off += g.size
    return sets, offs, off


# --------------------------------------------------------------------------------------------
# double body
# --------------------------------------------------------------------------------------------

@dataclass
class DoubleBody:
    U: float
    hull: Group
    sigma: np.ndarray
    sym: bool
    net_source: float
    time_s: float
    cond_info: dict = field(default_factory=dict)
    extra: tuple | None = None        # known point sources (x, y, z, m) with their z-images (stern model)

    def velocity(self, pts: np.ndarray, workers=None) -> np.ndarray:
        """grad Phi = -U x + grad Phi' at points (3, m)."""
        sets, offs, n = flat_sets([self.hull])
        sig = [self.sigma] * len(sets)
        _, g = pi.field(pts, sets, sig, want_phi=False, workers=workers)
        g[0] -= self.U
        if self.extra is not None:
            g += point_sources_grad(pts, *self.extra, zimage=True, yimage=self.sym)
        return g


def point_sources_grad(pts, x, y, z, m, zimage=False, yimage=False):
    """grad of sum m / r over point sources (and their mirror images), (3, n_pts)."""
    out = np.zeros((3, pts.shape[0]))
    srcs = [(x, y, z)]
    if zimage:
        srcs.append((x, y, -z))
    if yimage:
        srcs += [(x, -y, zz) for (_, _, zz) in list(srcs)]
    for sx, sy, sz in srcs:
        for a in range(0, pts.shape[0], 2048):
            d = pts[a:a + 2048, None, :] - np.stack([sx, sy, sz], axis=1)[None, :, :]
            r3 = np.linalg.norm(d, axis=2) ** 3
            out[:, a:a + 2048] += -np.einsum("ijk,j->ki", d / r3[:, :, None], m)
    return out


def solve_double_body(hull_quads: np.ndarray, U: float, sym: bool, workers=None, vn: np.ndarray | None = None,
                      extra: tuple | None = None) -> DoubleBody:
    """Section 1.2. hull_quads: the hull below z = 0 (port half when sym). Images: z (and y, yz when sym).
    vn: a transpiration velocity on the hull panels; extra: known sources (x, y, z, m) (stern model)."""
    t0 = time.time()
    images = ((2,), (1,), (1, 2)) if sym else ((2,),)
    H = group(hull_quads, images)
    sets, offs, n = flat_sets([H])
    self_idx = [np.arange(n)] + [None] * (len(sets) - 1)
    mats = pi.assemble(H.base.c, sets, offs, n, [("dir", H.base.n)], self_index=self_idx, workers=workers)
    A = mats.arrays[0]
    try:
        rhs = U * H.base.n[:, 0]
        if vn is not None:
            rhs = rhs + vn
        if extra is not None:
            gx = point_sources_grad(H.base.c, *extra, zimage=True, yimage=sym)
            rhs = rhs - np.einsum("ij,ji->i", H.base.n, gx)
        sig = sla.solve(A, rhs, assume_a="gen", check_finite=False)
    finally:
        mats.release()
    area = H.base.area
    net = abs(np.sum(sig * area)) / np.sum(np.abs(sig) * area)       # the image doubles both sums
    return DoubleBody(U, H, sig, sym, float(net), time.time() - t0, extra=extra)


# --------------------------------------------------------------------------------------------
# free-surface grid
# --------------------------------------------------------------------------------------------

class GridTooLarge(RuntimeError):
    """The free-surface grid would exceed the panel cap (a lower bound on its count, known before tracing)."""

    def __init__(self, n):
        super().__init__(f"free-surface grid of at least {n} panels")
        self.n = n


def _check_size(n_lower: int, n_max: int | None):
    if n_max is not None and n_lower > n_max:
        raise GridTooLarge(n_lower)


@dataclass
class FSGrid:
    quads: np.ndarray          # (n, 4, 3) panels on z = 0 (normal -z, into the fluid)
    strip: np.ndarray          # (n,) strip index (grid line between two lines)
    pos: np.ndarray            # (n,) position along the strip from upstream (0 = upstream-most)
    side: np.ndarray           # (n,) +1 port, -1 starboard
    dry_row: np.ndarray        # (n,) 0, or 1 / 2 for the first / second row behind a dry transom
    z_T: np.ndarray            # (n,) the transom edge height for dry rows
    in_footprint: np.ndarray   # (n,) inside the closure footprint behind a dry transom
    ist: np.ndarray            # (n,) station interval index (stations ist, ist + 1)
    role: np.ndarray           # (n,) 1: the strip outside line 0 (waterline / center line), 2: the next, 0 other
    inner: np.ndarray          # (n, 2, 2) the panel's edge on its strip's inner line (x, y), x ascending
    p_up: np.ndarray           # (n, 2) midpoint of the panel's upstream edge (along its strip)
    p_dn: np.ndarray           # (n, 2) midpoint of the panel's downstream edge
    stations: np.ndarray
    delta: float
    domain: dict


def mirror_fs(fs: FSGrid) -> FSGrid:
    """The full-domain grid as the half grid and its mirror image in y = 0 (P2: the symmetric reduction must
    be exact, so the full solve uses the same panels)."""
    q = fs.quads.copy()
    q[:, :, 1] *= -1.0
    q = q[:, ::-1].copy()                       # the normal stays -z
    inner = fs.inner.copy()
    inner[:, :, 1] *= -1.0
    flip = np.array([1.0, -1.0])
    off = int(fs.strip.max()) + 1
    cat = lambda a, b: np.concatenate([a, b])
    return FSGrid(cat(fs.quads, q), cat(fs.strip, fs.strip + off), cat(fs.pos, fs.pos), cat(fs.side, -fs.side),
                  cat(fs.dry_row, fs.dry_row), cat(fs.z_T, fs.z_T), cat(fs.in_footprint, fs.in_footprint),
                  cat(fs.ist, fs.ist), cat(fs.role, fs.role), cat(fs.inner, inner), cat(fs.p_up, fs.p_up * flip),
                  cat(fs.p_dn, fs.p_dn * flip), fs.stations, fs.delta, fs.domain)


def waterline_of(body: pg.Body, hull_has_closure: dict | None):
    """The inner boundary on the port side: (x, y_port, y_stbd) at the top row of the main component, with
    the closure's top row appended when the wave hull carries it."""
    k = int(np.argmax([np.max(Yp[-1] - Ym[-1]) for Yp, Ym in zip(body.Yp, body.Ym)]))
    cols, Yp, Ym = body.cols[k], body.Yp[k][-1], body.Ym[k][-1]
    wet = (Yp - Ym) > 0
    idx = np.nonzero(wet)[0]
    a, b = max(idx[0] - 1, 0), min(idx[-1] + 1, cols.size - 1)
    x, yp, ym = cols[a:b + 1], Yp[a:b + 1], Ym[a:b + 1]
    # twin columns: keep the inner (wet) one so x is strictly increasing
    keep = np.ones(x.size, bool)
    for i in range(x.size - 1):
        if x[i + 1] == x[i]:
            if yp[i] - ym[i] >= yp[i + 1] - ym[i + 1]:
                keep[i + 1] = False
            else:
                keep[i] = False
    x, yp, ym = x[keep], yp[keep], ym[keep]
    if hull_has_closure is not None:
        ell, xT = hull_has_closure["ell"], hull_has_closure["x_T"]
        yc = 0.5 * (yp[0] + ym[0])
        s = np.linspace(0, ell, 33)[1:]
        f = np.cos(0.5 * math.pi * s / ell) ** 2
        x = np.concatenate([(xT - s)[::-1], x])
        yp = np.concatenate([(yc + (yp[0] - yc) * f)[::-1], yp])
        ym = np.concatenate([(yc + (ym[0] - yc) * f)[::-1], ym])
    return x, yp, ym


def _stations(x_down, x_aft, x_fwd, x_up, delta, x_T=None):
    def seg(a, b):
        n = max(1, int(round((b - a) / delta)))
        return np.linspace(a, b, n + 1)
    parts = [seg(x_down, x_aft), seg(x_aft, x_fwd)[1:], seg(x_fwd, x_up)[1:]]
    st = np.concatenate(parts)
    return np.unique(np.round(st, 12))


def trace_lines(vel, x0: float, y0s: np.ndarray, xs: np.ndarray, step: float):
    """Streamlines through (x0, y0s) on z = 0, sampled at the stations xs: y at each station. Traced in
    arclength with RK4, upstream (against the flow, x increasing) and downstream from x0."""
    ys = np.full((xs.size, y0s.size), np.nan)
    for direction in (+1, -1):
        sel = xs >= x0 - 1e-12 if direction > 0 else xs <= x0 + 1e-12
        xend = xs[sel].max() if direction > 0 else xs[sel].min()
        P = np.stack([np.full(y0s.size, x0), y0s], axis=1)
        X, Y = [P[:, 0].copy()], [P[:, 1].copy()]

        def f(Q):
            v = vel(Q)
            return -direction * v / np.maximum(np.linalg.norm(v, axis=1), 1e-300)[:, None]
        for _ in range(200000):
            if (direction > 0 and np.all(P[:, 0] > xend)) or (direction < 0 and np.all(P[:, 0] < xend)):
                break
            k1 = f(P)
            k2 = f(P + 0.5 * step * k1)
            k3 = f(P + 0.5 * step * k2)
            k4 = f(P + step * k3)
            P = P + step * (k1 + 2 * k2 + 2 * k3 + k4) / 6.0
            X.append(P[:, 0].copy())
            Y.append(P[:, 1].copy())
        X, Y = np.array(X), np.array(Y)
        for j in range(y0s.size):
            order = np.argsort(X[:, j])
            ys[sel, j] = np.interp(xs[sel], X[order, j], Y[order, j])
    return ys


def build_fs(body: pg.Body | None, sb: pg.SpeedBody | None, db: DoubleBody | None, U: float, L: float,
             delta: float, dom: dict, sym: bool, uniform: bool = False, x_src: float = 0.0,
             n_max: int | None = None) -> FSGrid:
    """The free-surface grid. dom: {"up", "down", "lat"} in L beyond the FP, AP and the
    largest half-beam. uniform=True: no hull (P1), straight lines about x_src."""
    if (not uniform) and sb.mode in ("edge", "dry"):
        return build_fs_stern(body, sb, db, U, L, delta, dom, sym, n_max=n_max)
    if uniform:
        x_aft = x_fwd = x_src
        xw = np.array([x_src - 1e-9, x_src + 1e-9]); ypw = np.zeros(2); ymw = np.zeros(2)
        half_b = 0.0
    else:
        clos = None
        if sb.mode in ("small", "wet"):
            clos = {"ell": sb.closure_m, "x_T": sb.transom["x_T"]}
        xw, ypw, ymw = waterline_of(body, clos)
        x_aft, x_fwd = float(xw[0]), float(xw[-1])
        half_b = float(max(np.max(ypw), -np.min(ymw)))
    dry = (not uniform) and sb.mode == "dry"
    x_T = sb.transom["x_T"] if dry else None
    x_down = x_aft - dom["down"] * L
    x_up = x_fwd + dom["up"] * L
    xs = _stations(x_down, x_aft, x_fwd, x_up, delta)
    if dry:
        xs = np.unique(np.concatenate([xs[xs < x_T - 0.5 * delta], [x_T], xs[xs > x_T + 0.5 * delta]]))
    y_out = half_b + dom["lat"] * L
    sides = (1.0,) if sym else (1.0, -1.0)
    quads, strip, pos, side_a, dryrow, zT, foot = [], [], [], [], [], [], []
    ist_a, role_a, inner_a, pup_a, pdn_a = [], [], [], [], []
    s_index = 0
    yc_aft = 0.0 if uniform else 0.5 * (ypw[0] + ymw[0])
    yc_fwd = 0.0 if uniform else 0.5 * (ypw[-1] + ymw[-1])
    for side in sides:
        yw = ypw if side > 0 else ymw
        y0 = np.where(xs < x_aft, yc_aft, np.where(xs > x_fwd, yc_fwd, np.interp(xs, xw, yw)))
        corner = None
        if dry:
            corner = float(np.interp(x_T, xw, yw))
            y0 = np.where(xs < x_T, corner, y0)
        # lines j >= 1: streamlines from the station of largest beam (P1: straight lines)
        if uniform:
            im = int(np.argmin(np.abs(xs - x_src)))
        else:
            im = int(np.argmax(side * y0))
        n_y = max(1, int(math.ceil((y_out - abs(y0[im])) / delta)))
        _check_size((xs.size - 1) * n_y * len(sides), n_max)
        start = y0[im] + side * delta * np.arange(1, n_y + 1)
        if uniform or db is None:
            lines = np.repeat(start[None, :], xs.size, axis=0)
        else:
            def vel(Q):
                pts = np.stack([Q[:, 0], Q[:, 1], np.zeros(Q.shape[0])], axis=1)
                g = db.velocity(pts, workers=1)
                return np.stack([g[0], g[1]], axis=1)
            lines = trace_lines(vel, xs[im], start, xs, 0.25 * delta)
            gap = 0.2 * delta
            lines[:, 0] = np.where(side * (lines[:, 0] - y0) < gap, y0 + side * gap, lines[:, 0])
            for j in range(1, n_y):
                lines[:, j] = np.where(side * (lines[:, j] - lines[:, j - 1]) < gap,
                                       lines[:, j - 1] + side * gap, lines[:, j])
        Y = np.concatenate([y0[:, None], lines], axis=1)
        strips = []
        if dry:
            n_t = max(2, int(math.ceil(abs(corner - yc_aft) / delta)))
            frac = np.arange(n_t) / n_t                      # 0 (center) .. (n_t - 1)/n_t
            sub = yc_aft + (Y[:, :1] - yc_aft) * frac[None, :]
            allY = np.concatenate([sub, Y], axis=1)
            for m in range(allY.shape[1] - 1):
                strips.append((allY[:, m], allY[:, m + 1], m < n_t, 1 if m == n_t else (2 if m == n_t + 1 else 0)))
        else:
            for m in range(Y.shape[1] - 1):
                strips.append((Y[:, m], Y[:, m + 1], False, 1 if m == 0 else (2 if m == 1 else 0)))
        for ya, yb, only_behind, role in strips:
            p = 0
            for i in range(xs.size - 1, 0, -1):          # upstream (large x) to downstream
                xa, xb = xs[i], xs[i - 1]
                if only_behind and xa > x_T + 1e-12:
                    continue
                q = pg._quad_or_none(np.array([[xb, ya[i - 1], 0.0], [xa, ya[i], 0.0], [xa, yb[i], 0.0],
                                               [xb, yb[i - 1], 0.0]]))
                if q is None:
                    continue
                if np.cross(q[2] - q[0], q[3] - q[1])[2] > 0:
                    q = q[::-1].copy()
                quads.append(q)
                ist_a.append(i - 1)
                role_a.append(role)
                inner_a.append([[xb, ya[i - 1]], [xa, ya[i]]])
                pup_a.append([xa, 0.5 * (ya[i] + yb[i])])
                pdn_a.append([xb, 0.5 * (ya[i - 1] + yb[i - 1])])
                strip.append(s_index)
                pos.append(p)
                side_a.append(side)
                dr = (1 if p == 0 else (2 if p == 1 else 0)) if only_behind else 0
                dryrow.append(dr)
                cq = q.mean(axis=0)
                zT.append(-_edge_depth(body, cq[1]) if dr else 0.0)
                inside = False
                if dry and x_T - sb.closure_m < cq[0] < x_T:
                    s_ = x_T - cq[0]
                    hw = abs(corner - yc_aft) * math.cos(0.5 * math.pi * s_ / sb.closure_m) ** 2
                    inside = abs(cq[1] - yc_aft) < hw
                foot.append(inside)
                p += 1
            s_index += 1
    if (not uniform) and sb.mode == "edge":
        _mark_edge_rows(quads, strip, pos, dryrow, zT, xw, ypw, ymw, delta)
    return FSGrid(np.array(quads), np.array(strip), np.array(pos), np.array(side_a), np.array(dryrow),
                  np.array(zT), np.array(foot, bool), np.array(ist_a), np.array(role_a), np.array(inner_a),
                  np.array(pup_a), np.array(pdn_a), xs,
                  delta, {"x_down": x_down, "x_up": x_up, "y_out": y_out, "half_beam": half_b,
                          "x_wl_aft": x_aft, "x_wl_fwd": x_fwd, "x_T": x_T, **dom})


def stern_edge(xw: np.ndarray, yw: np.ndarray, yc: float, side: float, half: float):
    """The free surface's start behind a dry stern on one side: a dry transom or
    an aft waterline edge. From the panel body's waterline (x ascending from its aft end) with the face
    segment from the center line prepended: the corner's half-breadth c (the detected edge's or face's
    half-breadth, at least the waterline's first half-breadth) and x_E(v), the aft end of the waterplane at
    the distance v (0 <= v <= c) from the center line, the first point of the waterline whose half-breadth
    reaches v. A straight transom has x_E = x_T for every v <= c."""
    d = side * (yw - yc)
    xx = np.concatenate([[xw[0]], xw])
    dd = np.concatenate([[0.0], d])
    env = np.maximum.accumulate(dd)
    c = float(min(max(d[0], half), env[-1]))

    def x_E(v):
        v = np.atleast_1d(np.asarray(v, float))
        out = np.empty(v.size)
        for k, vv in enumerate(v):
            i = int(np.searchsorted(env, vv - 1e-12 * max(1.0, abs(vv)), side="left"))
            if i == 0:
                out[k] = xx[0]
            elif i >= env.size:
                out[k] = xx[-1]
            else:
                a, b = dd[i - 1], dd[i]
                t = 1.0 if b <= a else min(1.0, max(0.0, (vv - a) / (b - a)))
                out[k] = xx[i - 1] + t * (xx[i] - xx[i - 1])
        return out
    return c, float(x_E(c)[0]), x_E


def build_fs_stern(body: pg.Body, sb: pg.SpeedBody, db: DoubleBody | None, U: float, L: float, delta: float,
                   dom: dict, sym: bool, n_max: int | None = None) -> FSGrid:
    """The free-surface grid behind a dry stern: the grid lines inside the stern's breadth
    start along the edge curve x_E(y) of the panel body's waterplane, straight sublines from the center
    line to the corner, their first panel bounded upstream by the chord of the edge; rows 1 and 2 behind
    the edge carry the dry conditions; outside the corner the waterline line continues straight aft. The
    dry transom is the special case x_E = x_T (a station), where this reproduces build_fs's sublines."""
    xw, ypw, ymw = waterline_of(body, None)
    x_aft, x_fwd = float(xw[0]), float(xw[-1])
    half_b = float(max(np.max(ypw), -np.min(ymw)))
    tr = sb.transom
    yc = float(tr["y_center"][0]) if "y_center" in tr and np.ndim(tr["y_center"]) else 0.5 * (ypw[0] + ymw[0])
    yc = 0.5 * (ypw[0] + ymw[0]) if not np.isfinite(yc) else yc
    half = 0.5 * float(tr["B_T"])
    x_down = x_aft - dom["down"] * L
    x_up = x_fwd + dom["up"] * L
    sides = (1.0,) if sym else (1.0, -1.0)
    edges = {sd: stern_edge(xw, ypw if sd > 0 else ymw, yc, sd, half) for sd in sides}
    x_c = max(e[1] for e in edges.values())
    xs = _stations(x_down, x_aft, x_fwd, x_up, delta)
    xs = np.unique(np.concatenate([xs[xs < x_c - 0.5 * delta], [x_c], xs[xs > x_c + 0.5 * delta]]))
    y_out = half_b + dom["lat"] * L
    ell = sb.closure_m
    quads, strip, pos, side_a, dryrow, zT, foot = [], [], [], [], [], [], []
    ist_a, role_a, inner_a, pup_a, pdn_a = [], [], [], [], []
    s_index = 0
    yc_fwd = 0.5 * (ypw[-1] + ymw[-1])

    def add(q, i_st, role, inner, pu, pdn, s_i, p, side, dr, zt, inside):
        q = pg._quad_or_none(q)
        if q is None:
            return False
        if np.cross(q[2] - q[0], q[3] - q[1])[2] > 0:
            q = q[::-1].copy()
        quads.append(q); ist_a.append(i_st); role_a.append(role); inner_a.append(inner)
        pup_a.append(pu); pdn_a.append(pdn); strip.append(s_i); pos.append(p); side_a.append(side)
        dryrow.append(dr); zT.append(zt); foot.append(inside)
        return True

    def footprint(x, y, c):
        s_ = max(x_c - x, 0.0)
        return ell > 0 and s_ < ell and abs(y - yc) < c * math.cos(0.5 * math.pi * s_ / ell) ** 2

    info = {}
    for side in sides:
        yw = ypw if side > 0 else ymw
        c, xc_s, x_E = edges[side]
        corner = yc + side * c
        y0 = np.where(xs < x_aft, corner, np.where(xs > x_fwd, yc_fwd, np.interp(xs, xw, yw)))
        y0 = np.where(xs < x_c, corner, y0)
        im = int(np.argmax(side * y0))
        n_y = max(1, int(math.ceil((y_out - abs(y0[im])) / delta)))
        _check_size((xs.size - 1) * n_y * len(sides), n_max)
        start = y0[im] + side * delta * np.arange(1, n_y + 1)
        if db is None:
            lines = np.repeat(start[None, :], xs.size, axis=0)
        else:
            def vel(Q):
                pts = np.stack([Q[:, 0], Q[:, 1], np.zeros(Q.shape[0])], axis=1)
                g = db.velocity(pts, workers=1)
                return np.stack([g[0], g[1]], axis=1)
            lines = trace_lines(vel, xs[im], start, xs, 0.25 * delta)
            gap = 0.2 * delta
            lines[:, 0] = np.where(side * (lines[:, 0] - y0) < gap, y0 + side * gap, lines[:, 0])
            for j in range(1, n_y):
                lines[:, j] = np.where(side * (lines[:, j] - lines[:, j - 1]) < gap,
                                       lines[:, j - 1] + side * gap, lines[:, j])
        # sublines behind the edge: straight, from the center line to the corner
        n_t = max(2, int(math.ceil(c / delta)))
        v = c * np.arange(n_t + 1) / n_t
        xE = x_E(v)
        info[side] = {"c": c, "x_c": xc_s, "n_sub": n_t, "x_E": xE.tolist(), "v": v.tolist()}
        for m in range(n_t):
            ya, yb = yc + side * v[m], yc + side * v[m + 1]
            xe_a, xe_b = xE[m], xE[m + 1]
            xem = 0.5 * (xe_a + xe_b)
            below = np.nonzero(xs <= xem - 0.5 * delta)[0]
            p = 0
            i_b = below[-1]
            # row 1: from the edge chord to the first station at least half a panel behind it
            q = np.array([[xs[i_b], ya, 0.0], [xe_a, ya, 0.0], [xe_b, yb, 0.0], [xs[i_b], yb, 0.0]])
            cq = q.mean(axis=0)
            if add(q, i_b, 0, [[xs[i_b], ya], [xe_a, ya]], [xem, 0.5 * (ya + yb)], [xs[i_b], 0.5 * (ya + yb)],
                   s_index, p, side, 1, -_edge_depth(body, cq[1]), footprint(cq[0], cq[1], c)):
                p += 1
            for i in range(i_b, 0, -1):
                xa, xb = xs[i], xs[i - 1]
                q = np.array([[xb, ya, 0.0], [xa, ya, 0.0], [xa, yb, 0.0], [xb, yb, 0.0]])
                cq = q.mean(axis=0)
                dr = 1 if p == 0 else (2 if p == 1 else 0)
                if add(q, i - 1, 0, [[xb, ya], [xa, ya]], [xa, 0.5 * (ya + yb)], [xb, 0.5 * (ya + yb)],
                       s_index, p, side, dr, -_edge_depth(body, cq[1]) if dr else 0.0,
                       footprint(cq[0], cq[1], c)):
                    p += 1
            s_index += 1
        # the strips outside line 0 (the waterline, then the corner line behind the edge)
        Y = np.concatenate([y0[:, None], lines], axis=1)
        for m in range(Y.shape[1] - 1):
            ya_, yb_ = Y[:, m], Y[:, m + 1]
            role = 1 if m == 0 else (2 if m == 1 else 0)
            p = 0
            for i in range(xs.size - 1, 0, -1):
                xa, xb = xs[i], xs[i - 1]
                q = np.array([[xb, ya_[i - 1], 0.0], [xa, ya_[i], 0.0], [xa, yb_[i], 0.0], [xb, yb_[i - 1], 0.0]])
                if add(q, i - 1, role, [[xb, ya_[i - 1]], [xa, ya_[i]]], [xa, 0.5 * (ya_[i] + yb_[i])],
                       [xb, 0.5 * (ya_[i - 1] + yb_[i - 1])], s_index, p, side, 0, 0.0, False):
                    p += 1
            s_index += 1
    return FSGrid(np.array(quads), np.array(strip), np.array(pos), np.array(side_a), np.array(dryrow),
                  np.array(zT), np.array(foot, bool), np.array(ist_a), np.array(role_a), np.array(inner_a),
                  np.array(pup_a), np.array(pdn_a), xs,
                  delta, {"x_down": x_down, "x_up": x_up, "y_out": y_out, "half_beam": half_b,
                          "x_wl_aft": x_aft, "x_wl_fwd": x_fwd, "x_T": x_c, **dom,
                          "edge": {"x_c": x_c, "y_c": yc, "ell": ell, "sides": {str(k): v for k, v in info.items()}}})


def edge_double_hull(body: pg.Body, sb: pg.SpeedBody, dx: float) -> tuple[np.ndarray, dict]:
    """The double body behind an aft waterline edge. The hull is cut at x_c, the edge's forward end
    (its corner, as in build_fs_stern); panels straddling x_c are clipped there along their row
    edges and the panels aft of it are dropped. The closure starts from the hull section at x_c,
    keeps its depth and tapers cos^2 over lambda_T/4 (sb.closure_m). For the base flow only: the
    wave problem keeps the hull."""
    xw, ypw, ymw = waterline_of(body, None)
    tr = sb.transom
    yc = 0.5 * (ypw[0] + ymw[0])
    half = 0.5 * float(tr["B_T"])
    x_c = max(stern_edge(xw, ypw, yc, 1.0, half)[1], stern_edge(xw, ymw, yc, -1.0, half)[1])
    q = body.hull().copy()
    ax = q[:, :, 0] < x_c - 1e-12
    keep = ~np.all(ax | (np.abs(q[:, :, 0] - x_c) <= 1e-12), axis=1)
    q = q[keep]
    ax = ax[keep]
    for i in np.nonzero(np.any(ax, axis=1))[0]:
        v = q[i].copy()
        for a in np.nonzero(ax[i])[0]:
            # the forward partner on the same row (same z), one of the two neighbours in the quad
            cand = [b for b in ((a + 1) % 4, (a + 3) % 4) if not ax[i, b] and abs(v[b, 2] - v[a, 2]) <= 1e-9]
            if not cand:
                cand = [b for b in ((a + 1) % 4, (a + 3) % 4) if not ax[i, b]]
            if not cand:
                cand = [b for b in range(4) if not ax[i, b]]
            b = cand[0]
            t = (x_c - v[a, 0]) / (q[i, b, 0] - v[a, 0])
            q[i, a] = v[a] + t * (q[i, b] - v[a])
    # the section at x_c per row: the clipped vertices on the cut
    rows = body.rows
    onc = q.reshape(-1, 3)
    onc = onc[np.abs(onc[:, 0] - x_c) <= 1e-9 * max(1.0, abs(x_c))]
    faces = []
    for z in rows:
        sel = np.abs(onc[:, 2] - z) <= 1e-9 * max(1.0, abs(z) + body.T)
        if np.any(sel):
            lo, hi = float(onc[sel, 1].min()), float(onc[sel, 1].max())
            faces.append((x_c, lo, hi) if hi - lo > 1e-9 * body.L_wl else None)
        else:
            faces.append(None)
    ell = sb.closure_m

    class _S:
        pass
    sec = _S()
    sec.aft_faces = [faces]
    sec.rows = rows
    n_c = max(4, int(math.ceil(ell / dx)))
    cp = pg.closure_patch(sec, 0, ell, n_c)
    fr = [j for j, f in enumerate(faces) if f is not None]
    rec = {"x_c": x_c, "closure_m": ell, "n_c": n_c, "section_depth_m": float(-rows[min(fr)]) if fr else 0.0,
           "section_halfwidth_top_m": float(0.5 * (faces[-1][2] - faces[-1][1])) if faces[-1] else 0.0,
           "hull_panels_dropped": int((~keep).sum()), "closure_panels": int(cp.shape[0])}
    return np.concatenate([q, cp]) if cp.size else q, rec


def fs_overlap(fs: FSGrid, tri: np.ndarray, top: np.ndarray, n_s: int = 6) -> dict:
    """The share of each free-surface panel's footprint over the hull: n_s x n_s interior sample
    points (bilinear in the quad, shrunk by 2 %) tested against the plan projection of the immersed mesh
    and of the panel body's waterplane (top lid). Only panels within 2 Delta_F of the hull are tested."""
    under, _ = pg.clip_below(tri, 0.0)
    q = fs.quads
    cen = q.mean(axis=1)
    x_lo, x_hi = under[:, :, 0].min(), under[:, :, 0].max()
    hb = fs.domain["half_beam"]
    near = np.nonzero((cen[:, 0] > x_lo - 2 * fs.delta) & (cen[:, 0] < x_hi + 2 * fs.delta)
                      & (np.abs(cen[:, 1]) < hb + 2 * fs.delta))[0]
    u = (np.arange(n_s) + 0.5) / n_s
    U_, V_ = np.meshgrid(u, u, indexing="ij")
    U_, V_ = 0.01 + 0.98 * U_.ravel(), 0.01 + 0.98 * V_.ravel()
    out = {}
    for name, T in (("mesh", under), ("panel_waterplane", pg.quads_to_tris(top) if top.size else np.zeros((0, 3, 3)))):
        frac = np.zeros(q.shape[0])
        if T.shape[0]:
            P = T[:, :, :2]
            bb_lo, bb_hi = P.min(axis=1), P.max(axis=1)
            for k in near:
                Q = q[k, :, :2]
                pts = ((1 - U_)[:, None] * (1 - V_)[:, None] * Q[0] + U_[:, None] * (1 - V_)[:, None] * Q[1]
                       + U_[:, None] * V_[:, None] * Q[2] + (1 - U_)[:, None] * V_[:, None] * Q[3])
                lo, hi = pts.min(axis=0), pts.max(axis=0)
                sel = np.nonzero(np.all(bb_hi >= lo, axis=1) & np.all(bb_lo <= hi, axis=1))[0]
                if sel.size == 0:
                    continue
                a, b, c = P[sel, 0][None], P[sel, 1][None], P[sel, 2][None]
                x = pts[:, None, :]
                def cr(p0, p1):
                    return (p1[..., 0] - p0[..., 0]) * (x[..., 1] - p0[..., 1]) - (p1[..., 1] - p0[..., 1]) * (x[..., 0] - p0[..., 0])
                s1, s2, s3 = cr(a, b), cr(b, c), cr(c, a)
                ins = ((s1 >= 0) & (s2 >= 0) & (s3 >= 0)) | ((s1 <= 0) & (s2 <= 0) & (s3 <= 0))
                ins &= ~((s1 == 0) & (s2 == 0) & (s3 == 0))
                frac[k] = float(np.mean(np.any(ins, axis=1)))
        bad = np.nonzero(frac > 0)[0]
        out[name] = {"panels_over_hull": int(bad.size), "max_share": float(frac.max()) if frac.size else 0.0,
                     "where": [[float(cen[i, 0]), float(cen[i, 1]), float(frac[i]), int(fs.dry_row[i])]
                               for i in bad[np.argsort(-frac[bad])][:8]]}
    return out


def _mark_edge_rows(quads, strip, pos, dryrow, zT, xw, ypw, ymw, delta):
    """The free surface leaves an aft waterline edge (the stern part of the waterline whose tangent
    is more transverse than longitudinal). Row 1: the panels whose upstream edge midpoint lies
    within half a panel aft of the edge; row 2: the next panel along the same strip. eta = 0 on
    row 1 (z_T = 0)."""
    pts = []
    for yw in (ypw, ymw):
        P = np.column_stack([xw, yw])
        t = np.gradient(P, axis=0)
        trans = np.abs(t[:, 1]) > np.abs(t[:, 0])
        aft = xw < xw.min() + 0.25 * (xw.max() - xw.min())
        pts.append(P[trans & aft])
    E = np.concatenate(pts)
    if E.shape[0] < 2:
        return
    from scipy.spatial import cKDTree
    tree = cKDTree(E)
    q = np.array(quads)
    strip_a, pos_a = np.array(strip), np.array(pos)
    up = np.array([qq[np.argsort(-qq[:, 0])[:2]].mean(axis=0)[:2] for qq in q])
    d, i = tree.query(up)
    first = np.nonzero((d < 0.5 * delta) & (up[:, 0] <= E[i, 0] + 1e-9))[0]
    key = {(int(s_), int(p_)): k for k, (s_, p_) in enumerate(zip(strip_a, pos_a))}
    for k in first:
        dryrow[k] = 1
        zT[k] = 0.0
    for k in first:
        n = key.get((int(strip_a[k]), int(pos_a[k]) + 1))
        if n is not None and dryrow[n] == 0:
            dryrow[n] = 2


def _edge_depth(body: pg.Body, y: float) -> float:
    """Depth of the transom's bottom edge at lateral position y (from the mesh face profile)."""
    tm = body.transom_mesh
    half = 0.5 * tm["width"]
    d = np.abs(y - tm["y_center"])
    # depths where the half width falls to |y - y_c|: the face profile is tabulated from the waterline down
    z = tm["z"]
    inside = half >= d
    if not np.any(inside):
        return 0.0
    return float(-z[inside].min())


# --------------------------------------------------------------------------------------------
# upstream finite differences along the grid lines
# --------------------------------------------------------------------------------------------

def fd_weights(dist: np.ndarray, order: int) -> np.ndarray:
    """Weights w_0..w_order of d/dl at the node, from the node and `order` upstream nodes at arclength
    distances dist[0] < dist[1] < ... behind it (l downstream positive)."""
    l = np.concatenate([[0.0], -np.asarray(dist[:order], float)])
    V = np.vander(l, order + 1, increasing=True).T
    rhs = np.zeros(order + 1)
    rhs[1] = 1.0
    return np.linalg.solve(V, rhs)


def build_fd(fs: FSGrid, cen: np.ndarray, order: int, U: float):
    """Sparse D (n_F x n_F) and the outside contribution vector o: (D G)_i + o_i U^3 is the upstream
    derivative of G at point i. Dry rows have empty rows."""
    n = cen.shape[0]
    rows, cols, vals = [], [], []
    outside = np.zeros(n)
    for s in np.unique(fs.strip):
        idx = np.nonzero(fs.strip == s)[0]
        idx = idx[np.argsort(fs.pos[idx])]
        d = np.linalg.norm(np.diff(cen[idx, :2], axis=0), axis=1)        # spacing between consecutive points
        for p, i in enumerate(idx):
            if fs.dry_row[i]:
                continue
            dist = []
            acc = 0.0
            for k in range(1, order + 1):
                if p - k >= 0:
                    acc += d[p - k]
                else:
                    acc += d[0] if d.size else fs.delta
                dist.append(acc)
            w = fd_weights(np.array(dist), order)
            rows.append(i); cols.append(i); vals.append(w[0])
            for k in range(1, order + 1):
                if p - k >= 0:
                    rows.append(i); cols.append(idx[p - k]); vals.append(w[k])
                else:
                    outside[i] += w[k]
    D = sp.csr_matrix((vals, (rows, cols)), shape=(n, n))
    return D, outside


def along_strip_derivative(fs: FSGrid, cen: np.ndarray, f: np.ndarray, tvec: np.ndarray) -> np.ndarray:
    """Centered second-order d f / dl along each strip (one-sided at the ends), l downstream."""
    out = np.zeros_like(f)
    for s in np.unique(fs.strip):
        idx = np.nonzero(fs.strip == s)[0]
        idx = idx[np.argsort(fs.pos[idx])]
        if idx.size < 3:
            continue
        l = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(cen[idx, :2], axis=0), axis=1))])
        out[idx] = np.gradient(f[idx], l, edge_order=2)
    return out


# --------------------------------------------------------------------------------------------
# the wave problem
# --------------------------------------------------------------------------------------------

@dataclass
class WaveSolution:
    U: float
    hull: Group
    fs: Group
    fsgrid: FSGrid
    sigma_h: np.ndarray
    sigma_f: np.ndarray
    sym: bool
    Phil: np.ndarray           # double-body speed at FS points
    Phill: np.ndarray
    t: np.ndarray              # (n_F, 3) unit streamline direction (horizontal)
    gradphi_f: np.ndarray      # (3, n_F) grad phi' at FS points
    eta_f: np.ndarray          # linearized elevation at FS points
    scheme: str
    counts: dict
    times: dict
    db: DoubleBody | None
    extra_source: tuple | None = None    # P1: (x, y, z, m) Rankine source

    @property
    def groups(self):
        return [self.hull, self.fs] if self.hull is not None else [self.fs]

    @property
    def sigmas(self):
        return [self.sigma_h, self.sigma_f] if self.hull is not None else [self.sigma_f]

    def field(self, pts, want_phi=True, workers=None):
        """phi' and grad phi' at points (z <= 0), from every panel (and the P1 source)."""
        sets, sig = [], []
        for g, s in zip(self.groups, self.sigmas):
            for ps in g.sets:
                sets.append(ps)
                sig.append(s)
        phi, grad = pi.field(pts, sets, sig, want_phi=want_phi, workers=workers)
        if self.extra_source is not None:
            x, y, z, m = (np.atleast_1d(v) for v in self.extra_source)
            if want_phi:
                for k in range(x.size):
                    phi = phi + m[k] / np.linalg.norm(pts - np.array([x[k], y[k], z[k]]), axis=1)
            grad = grad + point_sources_grad(pts, x, y, z, m)
        return phi, grad


def base_flow_fs(db: DoubleBody | None, fs: FSGrid, cen: np.ndarray, U: float, sb: pg.SpeedBody | None,
                 body: pg.Body | None, workers=None):
    """Phi_l and t at the FS collocation points; inside a dry transom's closure footprint the base flow of
    the closure waterline at the same x (the double body's interior is not a flow)."""
    if db is None:
        n = cen.shape[0]
        return np.full(n, U), np.tile(np.array([-1.0, 0.0, 0.0]), (n, 1))
    pts = cen.copy()
    if np.any(fs.in_footprint) and "edge" in fs.domain:
        # the closure footprint starts at the edge's corner, half-breadth c on each side
        e = fs.domain["edge"]
        k = np.nonzero(fs.in_footprint)[0]
        xc, ell, yc = e["x_c"], e["ell"], e["y_c"]
        sd = np.sign(cen[k, 1] - yc + 1e-30)
        cc = np.array([e["sides"][str(1.0 if v > 0 else -1.0)]["c"] if str(1.0 if v > 0 else -1.0) in e["sides"]
                       else e["sides"]["1.0"]["c"] for v in sd])
        s = np.clip(xc - cen[k, 0], 0, ell)
        yb = cc * np.cos(0.5 * math.pi * s / ell) ** 2
        pts[k, 1] = yc + sd * (yb + 1e-3 * fs.delta)
    elif np.any(fs.in_footprint):
        k = np.nonzero(fs.in_footprint)[0]
        xT, ell = sb.transom["x_T"], sb.closure_m
        tr = body.transom_mesh
        half = 0.5 * tr["B_T"]
        yc = tr["y_center"][0]
        s = np.clip(xT - cen[k, 0], 0, ell)
        yb = half * np.cos(0.5 * math.pi * s / ell) ** 2
        pts[k, 1] = yc + np.sign(cen[k, 1] - yc + 1e-30) * (yb + 1e-3 * fs.delta)
    g = db.velocity(pts, workers=workers)
    v = g[:2].T
    sp_ = np.linalg.norm(v, axis=1)
    t = np.zeros((cen.shape[0], 3))
    t[:, :2] = v / np.maximum(sp_, 1e-300)[:, None]
    return sp_, t


def solve_wave(body: pg.Body | None, sb: pg.SpeedBody | None, db: DoubleBody | None, fs: FSGrid, U: float,
               scheme: str = "U2", sym: bool = True, hull_quads: np.ndarray | None = None,
               source: tuple | None = None, buttock_slope: float = 0.0, workers=None,
               mem_limit_gb: float = 30.0, vn: np.ndarray | None = None, inner: str = "mean",
               upstream_rows: int = 0) -> WaveSolution:
    """Assemble and solve the wave problem. hull_quads: the wave-problem hull (port half when sym).

    inner: the inner derivative dphi/dl at a free-surface panel. "point": t . grad phi at the
    centroid; "mean": the panel mean along its grid line, (phi(downstream edge) - phi(upstream
    edge)) / spacing, of the same analytic potential: the point value of a
    piecewise-constant sheet's in-plane velocity carries a first-order aliasing error, -(ln 2/pi) k Delta
    in 1-D, the mean is second order."""
    times = {}
    t0 = time.time()
    order = 2 if scheme == "U2" else 3
    yimg = ((1,),) if sym else ()
    Hg = group(hull_quads, yimg) if hull_quads is not None and hull_quads.size else None
    Fg = group(fs.quads, yimg)
    groups = [Hg, Fg] if Hg is not None else [Fg]
    sets, offs, n = flat_sets(groups)
    nH = Hg.size if Hg is not None else 0
    nF = Fg.size
    gb = 8.0 * n * n * 3.1 / 1e9
    if gb > mem_limit_gb:
        raise MemoryError(f"dense assembly of {n} unknowns needs about {gb:.1f} GB (> {mem_limit_gb} GB)")
    cen_f = Fg.base.c
    Phil, tvec = base_flow_fs(db, fs, cen_f, U, sb, body, workers)
    times["base_flow"] = time.time() - t0
    Phill = along_strip_derivative(fs, cen_f, Phil, tvec)
    # influence matrices
    t1 = time.time()
    A = np.zeros((n, n))
    if Hg is not None:
        si = [np.arange(nH) if (k == 0) else None for k in range(len(sets))]
        mats = pi.assemble(Hg.base.c, sets, offs, n, [("dir", Hg.base.n)], self_index=si, workers=workers)
        A[:nH] = mats.arrays[0]
        mats.release()
    si = []
    for k in range(len(sets)):
        si.append(np.arange(nF) if (offs[k] == nH and sets[k] is Fg.base) else None)
    mats = pi.assemble(cen_f, sets, offs, n, [("dir", tvec), ("comp", 2)], self_index=si, workers=workers)
    Vt, Vz = mats.arrays
    tline = tvec
    if inner == "mean":
        pu = np.column_stack([fs.p_up, np.zeros(nF)])
        pdn = np.column_stack([fs.p_dn, np.zeros(nF)])
        sdist = np.linalg.norm(pdn - pu, axis=1)
        Su = pi.assemble(pu, sets, offs, n, [("phi",)], workers=workers).arrays[0]
        Sd = pi.assemble(pdn, sets, offs, n, [("phi",)], workers=workers).arrays[0]
        Vt = (Sd - Su) / sdist[:, None]
        del Su, Sd
        tline = np.zeros_like(tvec)
        tline[:, :2] = (pdn - pu)[:, :2] / sdist[:, None]
    times["assemble"] = time.time() - t1
    D, outside = build_fd(fs, cen_f, order, U)
    P2 = Phil ** 2
    rhs = np.zeros(n)
    if Hg is not None:
        rhs[:nH] = U * Hg.base.n[:, 0] + (vn if vn is not None else 0.0)
    # free-surface rows
    DF = (D @ sp.diags(P2)).tocsr()
    for i0 in range(0, nF, 2048):           # row blocks: no full-size temporary
        i1 = min(nF, i0 + 2048)
        A[nH + i0:nH + i1] = DF[i0:i1] @ Vt + G * Vz[i0:i1]
    rhs[nH:] = 2.0 * P2 * Phill + U * (DF @ tline[:, 0]) - outside * U**3
    # dry-transom rows: eta = target, eta = (U^2 + Phi_l^2 - 2 Phi_l dphi/dl)/(2g), dphi/dl = -U t_x + t.grad
    dry = np.nonzero(fs.dry_row > 0)[0]
    if dry.size:
        for i in dry:
            target = fs.z_T[i]
            if fs.dry_row[i] == 2:
                # the first-row point of the same strip: eta_2 = z_T + slope * spacing
                s = fs.strip[i]
                j1 = np.nonzero((fs.strip == s) & (fs.dry_row == 1))[0][0]
                target = fs.z_T[j1] + buttock_slope * float(np.linalg.norm(cen_f[i, :2] - cen_f[j1, :2]))
            A[nH + i] = -(Phil[i] / G) * Vt[i]
            rhs[nH + i] = target - (U * U + P2[i] + 2.0 * U * Phil[i] * tline[i, 0]) / (2.0 * G)
    # diagnostic option (P1 upstream-edge test): dphi'/dl = 0 instead of the free-surface condition on the
    # first upstream_rows rows of every strip
    up_rows = np.nonzero(fs.pos < upstream_rows)[0] if upstream_rows else np.zeros(0, int)
    for i in up_rows:
        A[nH + i] = Vt[i]
        rhs[nH + i] = 0.0
    if source is not None:
        xs_, ys_, zs_, m = source
        pts = np.concatenate([Hg.base.c, cen_f]) if Hg is not None else cen_f
        gsrc = point_sources_grad(pts, np.atleast_1d(xs_), np.atleast_1d(ys_), np.atleast_1d(zs_),
                                  np.atleast_1d(m)).T
        if sym and np.any(np.abs(np.atleast_1d(ys_)) > 0):
            raise ValueError("symmetric known sources must be on y = 0")
        if Hg is not None:
            rhs[:nH] -= np.einsum("ij,ij->i", gsrc[:nH], Hg.base.n)
        gf = gsrc[nH:]
        if inner == "mean":
            def phis(q):
                out = np.zeros(q.shape[0])
                for x_, y_, z_, m_ in zip(*(np.atleast_1d(v) for v in source)):
                    out += m_ / np.linalg.norm(q - np.array([x_, y_, z_]), axis=1)
                return out
            dl_src = (phis(pdn) - phis(pu)) / sdist
        else:
            dl_src = np.einsum("ij,ij->i", gf, tvec)
        rhs[nH:] -= DF @ dl_src + G * gf[:, 2]
        if up_rows.size:
            rhs[nH + up_rows] = -dl_src[up_rows]
    del Vz
    t2 = time.time()
    lu = sla.lu_factor(A, overwrite_a=True, check_finite=False)
    sig = sla.lu_solve(lu, rhs, check_finite=False)
    del lu, A
    times["solve"] = time.time() - t2
    sigma_h, sigma_f = sig[:nH], sig[nH:]
    # grad phi' at FS points: the t component from Vt; the full gradient by a field evaluation
    sol = WaveSolution(U, Hg, Fg, fs, sigma_h, sigma_f, sym, Phil, Phill, tvec, np.zeros((3, nF)),
                       np.zeros(nF), scheme, {"N_H": nH, "N_F": nF, "N": n}, times, db, source)
    sol.vn = vn
    t3 = time.time()
    _, grad = sol.field(cen_f, want_phi=False, workers=workers)
    sol.gradphi_f = grad
    if inner == "mean":
        phu, _ = sol.field(pu, want_phi=True, workers=workers)
        phd, _ = sol.field(pdn, want_phi=True, workers=workers)
        dphidl = -U * tline[:, 0] + (phd - phu) / sdist
        # phi_x with the along-line part from the panel mean (the cross-line part pointwise)
        dlm = (phd - phu) / sdist
        along = np.einsum("ij,ji->i", tline, grad)
        sol.gradphi_f = grad + (tline * (dlm - along)[:, None]).T
    else:
        dphidl = -U * tvec[:, 0] + np.einsum("ij,ji->i", tvec, grad)
    sol.inner = inner
    sol.tline = tline
    sol.eta_f = (U * U + P2 - 2.0 * Phil * dphidl) / (2.0 * G)
    times["post"] = time.time() - t3
    times["total"] = time.time() - t0
    mats.release()
    return sol


def eta_at(sol: WaveSolution, pts_xy: np.ndarray) -> np.ndarray:
    """The panel solution's own linearized eta at points on z = 0 inside S_F: the collocation
    values interpolated by a C1 cubic (Clough-Tocher) on the centroids. The representation itself is not
    evaluated off the collocation points: piecewise-constant sources make the in-plane velocity
    log-singular at panel edges."""
    from scipy.interpolate import CloughTocher2DInterpolator
    c = sol.fs.base.c[:, :2]
    e = sol.eta_f
    if sol.sym:
        c = np.concatenate([c, c * np.array([1.0, -1.0])])
        e = np.concatenate([e, e])
    f = CloughTocher2DInterpolator(c, e)
    return f(pts_xy[:, 0], pts_xy[:, 1])
