# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Panel-method study cases: one hull at one speed, end to end (numpy FP64).

  ingestion (cached per hull and panel counts) -> speed bodies -> double body ->
  free-surface grid -> wave solve -> Kochin terms -> far field, R_W, and cuts on request.

Parameters: n_st, n_r (hull stations and rows), n_lam (Delta_F = lambda_T / n_lam), the domain
{up, down, lat} in L beyond the FP, the AP and the largest half-beam, the scheme U2 or U3, and sym (the
port-starboard image, benchmark hulls only, after P2).
"""

from __future__ import annotations

import dataclasses
import math
import pickle
import time
from dataclasses import dataclass, field

import numpy as np
import panel_dawson as pd
import panel_geometry as pg
import panel_hulls as ph
import panel_kochin as pk
import w0_common as wc

G = wc.G
KBAND_FULL = math.pi / 0.5          # the benchmark cut band at full scale
BOX_D = 0.05                        # control box: L multiples beyond the waterline's extent
BOX_Z = 2.0                         # control box depth: draft multiples

_ING: dict = {}
_OFF: dict = {}


@dataclass
class Params:
    n_st: int = 32
    n_r: int = 8
    n_lam: int = 8
    up: float = 0.25
    down: float = 0.5
    lat: float = 0.25
    scheme: str = "U2"
    sym: bool = True
    box: float = 0.05            # control-box distance beyond the waterline, in L

    def key(self):
        return (self.n_st, self.n_r, self.n_lam, self.up, self.down, self.lat, self.scheme, self.sym)

    def as_dict(self):
        d = dict(n_st=self.n_st, n_r=self.n_r, n_lam=self.n_lam, up=self.up, down=self.down, lat=self.lat,
                 scheme=self.scheme, sym=self.sym)
        if self.box != 0.05:
            d["box"] = self.box
        return d


def hull_input(name: str) -> pg.HullInput:
    if name.startswith("wigley"):
        s = float(name.split("_s")[1]) if "_s" in name else 1.0
        return ph.wigley_input(s, name)
    if name in ("kcs", "kvlcc2"):
        return ph.obj_input(name)
    if name == "dtmb5415":
        return ph.dtmb_input()
    if name in wc.REVIEW_SPEEDS:
        return ph.review_input(name)
    raise KeyError(name)


def ingested(name: str, workers: int = 8) -> pg.Ingested:
    if name not in _ING:
        _ING[name] = pg.ingest(hull_input(name), literal_evidence=True)
    return _ING[name]


OFF_CACHE = wc.STUDY_DIR.parent / "data" / "output" / "w7-panel" / "cache"


def offsets(name: str, n_st: int, n_r: int, workers: int = 8, sym: bool = False):
    """Station offsets, cached in memory and on disk (regenerable; keyed by hull, counts and the
    aft-edge flag, so a stage that stops at its budget does not repeat a 10-minute scan)."""
    key = (name, n_st, n_r)
    path = OFF_CACHE / f"off_{name}_{n_st}_{n_r}_A4{int(pg.A4)}.pkl"
    if key not in _OFF and path.exists():
        with open(path, "rb") as handle:
            _OFF[key] = pickle.load(handle)
    if key not in _OFF:
        ing = ingested(name, workers)
        t0 = time.time()
        off = pg.offsets(ing, n_st, n_r, workers)
        _OFF[key] = (off, time.time() - t0)
        OFF_CACHE.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as handle:
            pickle.dump(_OFF[key], handle)
    off, t = _OFF[key]
    return off, pg.build_body(ingested(name), off, symmetric=sym), t


def scale_of(name: str) -> dict:
    """L_ref (Fn), the band (k_max scaled so that k_max L_pp is the full-scale value at model scale)."""
    if name == "dtmb5415":
        return {"L": ph.L_PP["dtmb5415"], "kband": KBAND_FULL * ph.DTMB_LAMBDA}
    if name.startswith("wigley") or name == "catamaran":
        return {"L": 100.0, "kband": KBAND_FULL}
    if name in ph.L_PP:
        return {"L": ph.L_PP[name], "kband": KBAND_FULL}
    ing = ingested(name)
    return {"L": ing.mesh["L_wl"], "kband": KBAND_FULL}


@dataclass
class Case:
    name: str
    U: float
    p: Params
    sb: pg.SpeedBody
    body: pg.Body
    db: pd.DoubleBody
    sol: pd.WaveSolution
    K: pk.Kochin
    times: dict
    extra: dict = field(default_factory=dict)

    @property
    def N(self):
        return self.sol.counts["N"]


def hull_quads_for(q: np.ndarray, sym: bool) -> np.ndarray:
    return pd.port_half(pd.split_at_centerplane(q)) if sym else q


def run_case(name: str, U: float, p: Params, workers: int = 8, kband: float | None = None, which: str = "auto",
             buttock_slope: float | None = None, cap: int = 30000, mirror: bool = False) -> list[Case]:
    """Solve one hull at speed U. Returns one Case, or two for a transitional transom (wet, then dry).
    mirror (P2, with p.sym False): the full domain is the half domain's panels and their mirror image."""
    quads_for = (lambda q, sym: pd.split_at_centerplane(q)) if mirror else hull_quads_for
    t0 = time.time()
    sc = scale_of(name)
    L = sc["L"]
    kband = kband or sc["kband"]
    off, body, t_off = offsets(name, p.n_st, p.n_r, workers, p.sym)
    k0 = G / U**2
    lam = 2 * math.pi / k0
    delta = lam / p.n_lam
    sbs = pg.speed_bodies(body, U, delta)
    out = []
    for sb in sbs:
        if which != "auto" and sb.mode != which:
            continue
        t1 = time.time()
        a5 = None
        if sb.mode == "edge":
            # the double body closes from the hull section at the edge's forward end
            dhq, a5 = pd.edge_double_hull(body, sb, delta)
            sb = dataclasses.replace(sb, double_hull=dhq)
        dh = quads_for(sb.double_hull, p.sym)
        db = pd.solve_double_body(dh, U, p.sym, workers=workers)
        t_db = time.time() - t1
        wh = quads_for(sb.wave_hull, p.sym)
        try:
            # the lower bound of the grid's size is checked before the streamlines are traced
            fs = pd.build_fs(body, sb, db, U, L, delta, {"up": p.up, "down": p.down, "lat": p.lat}, p.sym or mirror,
                             n_max=cap - wh.shape[0])
            if mirror:
                fs = pd.mirror_fs(fs)
        except pd.GridTooLarge as e:
            raise CapExceeded(f"{name}: at least {wh.shape[0] + e.n} panels > cap {cap}", wh.shape[0] + e.n)
        n = wh.shape[0] + fs.quads.shape[0]
        if n > cap:
            raise CapExceeded(f"{name}: {n} panels > cap {cap}", n)
        slope = buttock_slope if buttock_slope is not None else (transom_slope(name) if sb.mode in ("dry", "edge") else 0.0)
        sol = pd.solve_wave(body, sb, db, fs, U, p.scheme, p.sym, wh, buttock_slope=slope, workers=workers)
        face = None
        if sb.mode == "dry" and body.faces_aft.size:
            face = hull_quads_for(body.faces_aft, p.sym)
        t2 = time.time()
        # the Kochin identity on a control box p.box L outside the waterline, down to 2 T (the
        # hull-surface form is ill-conditioned at the waterline corner). The box distance is a study
        # parameter; the value is not independent of it (KCS spread 11.6 %, 5415 13.7 %)
        K = pk.build_kochin_box(sol, sb, kband, p.box * L, -BOX_Z * body.T, workers=workers)
        times = {"offsets_s": t_off, "double_body_s": t_db, "wave_s": sol.times["total"],
                 "kochin_s": time.time() - t2, "case_s": time.time() - t0}
        out.append(Case(name, U, p, sb, body, db, sol, K, times, {"kband": kband, "L": L, "slope": slope, "A5": a5}))
    return out


class CapExceeded(RuntimeError):
    def __init__(self, msg, n):
        super().__init__(msg)
        self.n = n


_SLOPE: dict = {}


def transom_slope(name: str) -> float:
    """dz/dl of the hull bottom at the transom edge on the centerline (l downstream, -x): from the mesh,
    the bottom z (lowest crossing below the waterline) at y = 0 just forward of the transom."""
    if name in _SLOPE:
        return _SLOPE[name]
    ing = ingested(name)
    tm = ing.transom_mesh
    if tm is None:
        _SLOPE[name] = 0.0
        return 0.0
    L = ing.x_hi - ing.x_lo
    edge = bool(tm.get("edge"))
    xs = tm["x_T"] + np.array([0.004, 0.012]) * L
    # aft waterline edge: the counter surface just forward of the edge at a quarter of its breadth
    # (the shallowest crossing below z = 0); an immersed transom: the bottom on the centerline
    # (the deepest)
    yq = (tm["y_center"][0] + 0.25 * tm["B_T"]) if edge else 1e-7 * L
    zb = []
    for x in xs:
        tri = ing.tri
        sel = (tri[:, :, 0].min(axis=1) <= x) & (tri[:, :, 0].max(axis=1) >= x)
        t = tri[sel]
        # crossings of the vertical line (x, 0, z) with the triangles (xy-projection test)
        p0, p1, p2 = t[:, 0], t[:, 1], t[:, 2]
        det = (p1[:, 0] - p0[:, 0]) * (p2[:, 1] - p0[:, 1]) - (p2[:, 0] - p0[:, 0]) * (p1[:, 1] - p0[:, 1])
        ok = np.abs(det) > 1e-30
        p0, p1, p2, det = p0[ok], p1[ok], p2[ok], det[ok]
        y = yq
        l1 = ((x - p0[:, 0]) * (p2[:, 1] - p0[:, 1]) - (p2[:, 0] - p0[:, 0]) * (y - p0[:, 1])) / det
        l2 = ((p1[:, 0] - p0[:, 0]) * (y - p0[:, 1]) - (x - p0[:, 0]) * (p1[:, 1] - p0[:, 1])) / det
        l0 = 1 - l1 - l2
        ins = (l0 >= -1e-12) & (l1 >= -1e-12) & (l2 >= -1e-12)
        z = l0[ins] * p0[ins, 2] + l1[ins] * p1[ins, 2] + l2[ins] * p2[ins, 2]
        z = z[z < 0]
        zb.append((float(z.max()) if edge else float(z.min())) if z.size else 0.0)
    # bottom z rises toward the stern: dz/dl (l = -x) = -(dz/dx)
    _SLOPE[name] = float(-(zb[0] - zb[1]) / (xs[0] - xs[1]))
    return _SLOPE[name]


# --------------------------------------------------------------------------------------------
# measures
# --------------------------------------------------------------------------------------------

def far(case: Case, n_panels: int = 600, names=None):
    th, w, H = pk.far_field(case.K, case.extra["kband"], n_panels=n_panels, names=names)
    return th, w, H


def rw(case: Case, names=None) -> float:
    th, w, H = far(case, names=names)
    return pk.resistance(case.U, th, w, H)


def cw(case: Case, S: float, names=None) -> float:
    return rw(case, names) / (0.5 * wc.RHO * case.U**2 * S)


def blend_H(cases: list[Case], th: np.ndarray) -> np.ndarray:
    """Section 1.4: H = (1 - w) H_wet + w H_dry for a transitional transom; the single case otherwise."""
    if len(cases) == 1:
        return cases[0].K.curve(th)
    wet = [c for c in cases if c.sb.mode == "wet"][0]
    dry = [c for c in cases if c.sb.mode == "dry"][0]
    w = dry.sb.transom["Fn_T"]
    wgt = (w - 1.0) / 1.5
    return (1 - wgt) * wet.K.curve(th) + wgt * dry.K.curve(th)


def run_case_stern(name: str, U: float, p: Params, Re_L: float, workers: int = 8, kband: float | None = None,
                   wake_length: float | None = None) -> tuple[list[Case], dict]:
    """The stern residual: the case solved again with Head's boundary layer (transpiration on the
    hull in both the double body and the wave problem, the wake displacement as centerplane
    sources). One pass: the layer is computed on the potential-flow double body."""
    import panel_stern as pst
    base = run_case(name, U, p, workers, kband=kband)
    out = []
    recs = {}
    sc = scale_of(name)
    L = sc["L"]
    for c in base:
        ing = ingested(name)
        x_fp = ing.x_hi
        vn, rec, te = pst.hull_layer(c, Re_L, L, x_fp)
        fs_end = c.sol.fsgrid.domain["x_down"]
        length = wake_length or max(0.1 * L, min(1.0 * L, min(t["x_te"] for t in te) - fs_end - 0.05 * L))
        xw, zw, mw = pst.wake_sources(c, te, L, length)
        extra = (xw, np.zeros_like(xw), zw, mw)
        t1 = time.time()
        # the double body with the displacement: hull transpiration (the closure and image share it)
        dh = hull_quads_for(c.sb.double_hull, p.sym)
        vn_db = _vn_on(dh, c.sol.hull.base, vn)
        db = pd.solve_double_body(dh, U, p.sym, workers=workers, vn=vn_db, extra=extra)
        wh = hull_quads_for(c.sb.wave_hull, p.sym)
        sol = pd.solve_wave(c.body, c.sb, db, c.sol.fsgrid, U, p.scheme, p.sym, wh, source=extra,
                            buttock_slope=c.extra["slope"], workers=workers, vn=vn)
        K = pk.build_kochin_box(sol, c.sb, c.extra["kband"], p.box * c.extra['L'], -BOX_Z * c.body.T,
                                workers=workers)
        rec.update({"wake_length_m": length, "wake_sources": int(xw.size), "time_s": time.time() - t1,
                    "trailing_edge": te})
        recs[c.sb.mode] = rec
        out.append(Case(name, U, p, c.sb, c.body, db, sol, K, {"case_s": time.time() - t1},
                        dict(c.extra, stern=True)))
    return out, {"base": base, "records": recs}


def _vn_on(quads: np.ndarray, hull_base, vn: np.ndarray) -> np.ndarray:
    """vn on another panel list (the double body's hull, which may add a closure): matched by centroid;
    zero on panels that are not in the wave hull (the closure)."""
    from scipy.spatial import cKDTree
    c = quads.mean(axis=1)
    d, i = cKDTree(hull_base.v.mean(axis=1)).query(c)
    return np.where(d < 1e-9 * (1.0 + np.abs(c).max()), vn[i], 0.0)
