# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""How strongly the Kelvin-wave amplitude shows in the wake SAR review images.

    python kelvin_sensitivity.py run --sdk SDK [NAME ...]    # build and run (inside the container)
    python kelvin_sensitivity.py analyze                     # measures, figures, summary

The thin-ship (Michell) Kelvin sources are linear in the hull half-breadth Y, so a copy of the
hull OBJ with its beam axis (mesh y, the axis the wake model reads as the beam) scaled by a about
the centerline scales the Kelvin field by exactly a and keeps the length and draft. The dark
wake's hull-derived parameters (film width, contents, bubbles, foam) are pinned to the a = 1 run's
reported film_vessel record as per-vessel overrides, and the Kelvin history to its measured
horizon, so only the Kelvin amplitude changes between the variants:

  CASE-a1     the review config, current SDK (the reference; its records give the pins)
  CASE-a1p    the same with every pin (one case only: the pins reproduce the reference image)
  CASE-a0.5   beam x 0.5, pins
  CASE-a0.25  beam x 0.25, pins
  CASE-k0     components.kelvin false, pins

with the review's sea twins, a second sea and clutter realization of each twin (TWIN-s2, seeds + 1)
and the two calibrations. Everything goes to data/output/kelvin-sensitivity/ (runs/, meshes/,
figures/, summary.md, summary.json). Configs come from the review configs in config/cases/
(scripts/w5.py); the review case list and run_review.sh are not changed.

Measures (per case and variant, on the calibrated images; the dark-wake core is the film FWHM
band of the film width law, capped below the arm as in make_review.py's K1 core):
  1 arm-band contrast: 10 log10 of the summed multilook sigma0 in bands |n| = s tan 19.47 deg +-
    max(lambda_T / 2, 16 m), s in [L, s_max], against the same pixels of the twin; jackknife SE
    over 8 along-track sub-bins, and the same estimator for TWIN-s2 against the twin (the
    realization null);
  2 spectral: the power of the tapered wedge image (sigma0 / mean - 1, single look) on the
    Kelvin locus k_a^2 = k0 |k| (k0 = g / U^2; transverse |k_a| / |k| >= sqrt(2/3), divergent
    below), k in [k0, 0.5 rad/m]: the Kelvin signal is the variant minus Kelvin off (same sea,
    same film), the background Kelvin off; single-image noise of a locus power from the twin
    and TWIN-s2 over scaled loci;
  3 visibility of a change: rms over the wedge (core excluded) of the multilook dB difference
    of two variants against the rms of TWIN-s2 minus the twin (two clutter realizations).
"""

from __future__ import annotations

import argparse
import copy
import datetime
import json
import math
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import yaml

HERE = Path(__file__).resolve().parent
EXAMPLE = HERE.parent
sys.path.insert(0, str(EXAMPLE / "scripts"))
import w5  # noqa: E402

OUT = EXAMPLE / "data" / "output" / "kelvin-sensitivity"
RUNS = OUT / "runs"
MESHES = OUT / "meshes"
FIGURES = OUT / "figures"

# The four core X-VV 30 deg cases of the review campaign: the feeder at 9 and 7 m/s, U10 3
# and 7 m/s. Earlier runs of this study and of w10_sar_check.py / w11_sar_check.py used a 366 m
# container ship at 12 m/s and a 147.2 m destroyer at 8 m/s, whose meshes are not distributed.
CASES = ["fdr9-u3-xvv30", "fdr9-u7-xvv30", "fdr7-u3-xvv30", "fdr7-u7-xvv30"]
FACTORS = (0.5, 0.25)
PIN_CHECK = "fdr9-u3-xvv30"
CALIBRATIONS = ["cal-fdr-x30"]
SEED_STEP = 1
PINNED = ("initial_width_m", "diffusivity_m2_s", "entrainment_m_s", "film_source_mol_m",
          "film_lifetime_s", "bubble_source_m", "bubble_lifetime_s", "foam_coverage",
          "foam_width_m", "foam_lifetime_s")
TAN_KELVIN = math.tan(math.radians(w5.KELVIN_HALF_ANGLE_DEG))
MULTILOOK = 8
SUB_BINS = 8
CORE = 1.1774          # film FWHM / 2 in sigma
K_HIGH = 0.5           # rad/m: the top of the spectral locus (12.6 m, three resolution cells)


def twins() -> list[str]:
    return sorted({w5.load_config(c)["twin"] for c in CASES})


def variants(case: str) -> list[str]:
    out = [f"{case}-a1"] + [f"{case}-a{a:g}" for a in FACTORS] + [f"{case}-k0"]
    if case == PIN_CHECK:
        out.insert(1, f"{case}-a1p")
    return out


def all_runs() -> list[str]:
    base = CALIBRATIONS + twins() + [f"{t}-s2" for t in twins()] + [f"{c}-a1" for c in CASES]
    scaled = [v for c in CASES for v in variants(c) if not v.endswith("-a1")]
    return base + scaled


def split(name: str) -> tuple[str, str]:
    """(base review case, variant tag) of a run name."""
    for tag in ("-a1p", "-k0", "-s2", "-a1") + tuple(f"-a{a:g}" for a in FACTORS):
        if name.endswith(tag):
            return name[: -len(tag)], tag[1:]
    return name, ""


# --- logs ------------------------------------------------------------------------------------------


def records(directory: Path, event: str) -> list[dict]:
    out = []
    for log in ("stderr.log", "stdout.log"):
        path = directory / log
        if not path.exists():
            continue
        for line in path.read_text(errors="replace").splitlines():
            key = "curf.wake.vessels diagnostics "
            if key in line and f'"event":"{event}"' in line:
                text = line.split(key, 1)[1]
                out.append(json.loads(text[text.index("{"):]))
    return out


def pins_of(case: str) -> tuple[dict, float]:
    """The a = 1 run's film_vessel values as overrides, and its measured Kelvin horizon."""
    directory = RUNS / f"{case}-a1"
    film = records(directory, "film_vessel")
    reserve = [r for r in records(directory, "reserve_samples") if "kelvin_horizon_s" in r]
    if not film or not reserve:
        raise SystemExit(f"{directory}: no film_vessel or reserve_samples record (run {case}-a1 first)")
    film = film[-1]
    pins = {key: float(film[key]) for key in PINNED}
    pins["film_yield_mol_m2"] = float(film["film_exchange_mol_m"]) / float(film["bubble_source_m"])
    return pins, float(reserve[-1]["kelvin_horizon_s"])


# --- meshes ----------------------------------------------------------------------------------------


def scaled_mesh(obj: Path, a: float, hull: str) -> Path:
    """The OBJ with mesh y (beam) scaled by a about y = 0; normals by the inverse transpose."""
    folder = MESHES / f"{hull}-a{a:g}"
    target = folder / obj.name
    if target.exists():
        return target
    folder.mkdir(parents=True, exist_ok=True)
    for mtl in obj.parent.glob("*.mtl"):
        shutil.copyfile(mtl, folder / mtl.name)
    partial = target.with_suffix(".obj.partial")
    with obj.open() as source, partial.open("w") as sink:
        for line in source:
            if line.startswith("v "):
                parts = line.split()
                y = float(parts[2]) * a
                sink.write(" ".join([parts[0], parts[1], repr(y)] + parts[3:]) + "\n")
            elif line.startswith("vn "):
                parts = line.split()
                n = np.array([float(parts[1]), float(parts[2]) / a, float(parts[3])])
                n /= max(np.linalg.norm(n), 1e-300)
                sink.write(f"vn {n[0]:.7g} {n[1]:.7g} {n[2]:.7g}\n")
            else:
                sink.write(line)
    partial.rename(target)
    return target


# --- configs ---------------------------------------------------------------------------------------


def config(name: str) -> dict:
    base, tag = split(name)
    cfg = copy.deepcopy(w5.load_config(base))
    cfg["name"] = name
    cfg["study"] = {"base": base, "variant": tag or "w5"}
    if tag == "s2":
        cfg["models"]["sea"]["params"]["seed"] = int(cfg["models"]["sea"]["params"]["seed"]) + SEED_STEP
        cfg["models"]["ocean"]["params"]["seed"] = int(cfg["models"]["ocean"]["params"]["seed"]) + SEED_STEP
        cfg["study"]["seeds"] = [cfg["models"]["sea"]["params"]["seed"], cfg["models"]["ocean"]["params"]["seed"]]
        return cfg
    if tag in ("", "a1"):
        if tag == "a1":
            cfg["study"]["amplitude_factor"] = 1.0
        return cfg
    pins, horizon = pins_of(base)
    wake = cfg["models"][w5.WAKE]["params"]
    (ship,) = cfg["ships"]
    (vessel,) = wake["vessels"]
    vessel.update(pins)
    cfg["study"]["pins"] = pins
    if tag == "k0":
        wake["components"]["kelvin"] = False
        cfg["study"]["amplitude_factor"] = 0.0
        return cfg
    a = 1.0 if tag == "a1p" else float(tag[1:])
    wake["kelvin_history_s"] = horizon
    cfg["study"]["kelvin_history_s"] = horizon
    cfg["study"]["amplitude_factor"] = a
    if a != 1.0:
        mesh = scaled_mesh(w5.resolve_asset(ship["obj"]), a, ship["hull"])
        relative = str(mesh.relative_to(w5.ROOT))
        cfg["models"][ship["mesh_model"]]["params"]["mesh"]["obj"] = relative
        ship["obj"] = relative
    return cfg


# --- running (inside the container, CUDA mask set) ------------------------------------------------


def status_lines() -> dict:
    path = RUNS / "status.txt"
    out = {}
    if path.exists():
        for line in path.read_text().splitlines():
            parts = line.split()
            if len(parts) >= 3:
                out[parts[0]] = (int(parts[1]), int(parts[2]))
    return out


def trim(directory: Path) -> None:
    raw = directory / "image" / "raw"
    if not raw.is_dir():
        return
    blocks = sorted(int(p.name.split("-")[1]) for p in raw.glob("block-*-product-data.c64le"))
    if blocks:
        for path in raw.iterdir():
            if not path.name.startswith(f"block-{blocks[-1]}-product-"):
                path.unlink()


def run(names: list[str], sdk: Path) -> int:
    mask = os.environ.get("CUDA_VISIBLE_DEVICES")
    if not mask or os.environ.get("CUDA_DEVICE_ORDER") != "PCI_BUS_ID":
        raise SystemExit("needs CUDA_DEVICE_ORDER=PCI_BUS_ID and CUDA_VISIBLE_DEVICES set")
    sdk = sdk.resolve()
    runner = sdk / "bin" / "curf-run"
    plugins = [arg for p in sorted((sdk / "lib" / "curf" / "plugins").glob("*.so")) for arg in ("--plugin", str(p))]
    RUNS.mkdir(parents=True, exist_ok=True)
    with (OUT / "run.txt").open("a") as log:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=w5.ROOT).stdout.strip()
        log.write(f"start: {datetime.datetime.now(datetime.timezone.utc):%Y-%m-%dT%H:%M:%SZ} commit {commit} "
                  f"sdk {sdk} runs {' '.join(names)}\n")
    for name in names:
        if status_lines().get(name, (1,))[0] == 0:
            print(f"{name}: done, skipped", flush=True)
            continue
        directory = RUNS / name
        shutil.rmtree(directory, ignore_errors=True)
        directory.mkdir(parents=True)
        cfg = config(name)
        pipeline = w5.pipeline(cfg, directory, runner)
        (directory / "pipeline.yaml").write_text(yaml.safe_dump(pipeline, sort_keys=False, width=120))
        record = dict(cfg, rows_per_block=cfg["geometry"]["pulses_per_block"], tiles=0, substituted={},
                      work_limits=pipeline["execution"]["work_limits"],
                      built_utc=f"{datetime.datetime.now(datetime.timezone.utc):%Y-%m-%dT%H:%M:%SZ}")
        (directory / "case.json").write_text(json.dumps(w5.to_json(record), indent=1) + "\n")
        command = ["timeout", "--kill-after=30", "900", str(runner), str(directory / "pipeline.yaml")] + plugins
        start = int(datetime.datetime.now().timestamp())
        with (directory / "stdout.log").open("w") as out, (directory / "stderr.log").open("w") as err:
            code = subprocess.run(command, stdout=out, stderr=err).returncode
        seconds = int(datetime.datetime.now().timestamp()) - start
        with (RUNS / "status.txt").open("a") as status:
            status.write(f"{name} {code} {seconds}\n")
        trim(directory)
        print(f"{datetime.datetime.now():%H:%M:%S} {name}: exit {code} in {seconds} s", flush=True)
        if code != 0:
            print(f"{name} failed: see {directory}/stderr.log; stopping", file=sys.stderr)
            return 1
    return 0


# --- analysis --------------------------------------------------------------------------------------


def db(x):
    return 10.0 * np.log10(x)


def jackknife(case_sums, twin_sums):
    c, t = np.asarray(case_sums, float), np.asarray(twin_sums, float)
    keep = t > 0
    c, t = c[keep], t[keep]
    total = float(db(c.sum() / t.sum()))
    k = c.size
    if k < 3:
        return total, float("nan")
    loo = np.array([db((c.sum() - ci) / (t.sum() - ti)) for ci, ti in zip(c, t)])
    return total, float(math.sqrt((k - 1) / k * np.sum((loo - loo.mean()) ** 2)))


class Geometry:
    """The ship's straight-track frame at t_ref (a = 1 hull), its film width law and masks."""

    def __init__(self, case_json: dict, pins: dict, kelvin: dict):
        (ship,) = case_json["ships"]
        self.U = float(ship["speed_mps"])
        self.L = float(kelvin["length_m"])
        self.B = float(kelvin["beam_m"])
        self.yaw = math.radians(float(ship["heading_deg"]))
        self.unit = np.array([math.cos(self.yaw), math.sin(self.yaw)])
        self.port = np.array([-self.unit[1], self.unit[0]])
        self.origin = np.asarray(ship["origin_xy_tref"], float)
        self.stern = self.origin - 0.5 * self.L * self.unit
        self.sigma0 = pins["initial_width_m"]
        self.K, self.we = pins["diffusivity_m2_s"], pins["entrainment_m_s"]
        self.k0 = w5.GRAVITY / self.U ** 2
        self.lam = 2 * math.pi / self.k0

    def frame(self, X, Y):
        d0, d1 = X - self.stern[0], Y - self.stern[1]
        return -(d0 * self.unit[0] + d1 * self.unit[1]), d0 * self.port[0] + d1 * self.port[1]

    def sigma(self, s):
        age = np.maximum(s, 0.0) / self.U
        return np.sqrt(self.sigma0 ** 2 + 2.0 * self.K * age) + self.we * age

    def core_half(self, s, cell):
        """make_review.py's K1 core: film FWHM / 2 at the bin age, capped below the arm."""
        margin = max(self.lam / 4.0, 2.0 * cell)
        center = (np.floor(np.maximum(s, 0.0) / self.L) + 0.5) * self.L
        return np.minimum(CORE * self.sigma(center), np.maximum(s * TAN_KELVIN - margin, 0.0))

    def masks(self, X, Y, cell):
        s, n = self.frame(X, Y)
        d = np.stack([X - self.origin[0], Y - self.origin[1]], -1)
        hull = (np.abs(d @ self.unit) <= 0.5 * self.L + 10) & (np.abs(d @ self.port) <= 0.5 * self.B + 10)
        smax = float(np.max(s[np.abs(n) <= cell]))
        along = (s >= self.L) & (s <= smax) & ~hull
        core = np.abs(n) < self.core_half(s, cell)
        wedge = along & (np.abs(n) <= s * TAN_KELVIN + 0.5 * self.lam) & ~core
        half = max(0.5 * self.lam, 16.0)
        arms = {side: along & ~core & (np.abs(sign * n - s * TAN_KELVIN) <= half)
                for side, sign in (("port", 1.0), ("starboard", -1.0))}
        sub = np.minimum(((s - self.L) / max(smax - self.L, 1.0) * SUB_BINS).astype(int), SUB_BINS - 1)
        return {"s": s, "n": n, "wedge": wedge, "arms": arms, "sub": sub, "smax": smax, "core": core & along}


def gaussian_blur(mask, sigma_px):
    ny, nx = mask.shape
    ky = np.fft.fftfreq(ny)[:, None]
    kx = np.fft.rfftfreq(nx)[None, :]
    g = np.exp(-2 * (math.pi * sigma_px) ** 2 * (kx ** 2 + ky ** 2))
    return np.fft.irfft2(np.fft.rfft2(mask) * g, s=mask.shape)


class Spectrum:
    """Tapered wedge spectra on one single-look grid (the track along y: k_a = k_y)."""

    def __init__(self, geometry: Geometry, x, y, pixel, weight_source, mean):
        self.geo = geometry
        self.pixel = pixel
        X, Y = np.meshgrid(x, y)
        m = geometry.masks(X, Y, MULTILOOK * pixel)
        rows = np.nonzero(m["wedge"].any(1))[0]
        cols = np.nonzero(m["wedge"].any(0))[0]
        self.window = (slice(rows[0], rows[-1] + 1), slice(cols[0], cols[-1] + 1))
        mask = m["wedge"][self.window].astype(float)
        self.weight = np.clip(gaussian_blur(mask, 0.25 * geometry.lam / pixel), 0, 1) * mask
        self.mean = mean
        ny, nx = mask.shape
        self.shape = (int(2 ** math.ceil(math.log2(ny))), int(2 ** math.ceil(math.log2(nx))))
        ky = 2 * math.pi * np.fft.fftfreq(self.shape[0], pixel)[:, None]
        kx = 2 * math.pi * np.fft.fftfreq(self.shape[1], pixel)[None, :]
        self.ka, self.k = np.abs(ky) + 0 * kx, np.hypot(kx, ky)
        self.dk = 2 * math.pi / (pixel * max(ny, nx))
        self.norm = float(np.sum(self.weight ** 2))

    def power(self, s0):
        f = (s0[self.window] / self.mean - 1.0) * self.weight
        return np.abs(np.fft.fft2(f, self.shape)) ** 2 / self.norm

    def locus(self, k0, branch="all"):
        on = (np.abs(self.ka - np.sqrt(k0 * self.k)) <= 2.0 * self.dk) & (self.k >= k0) & (self.k <= K_HIGH)
        transverse = self.ka >= math.sqrt(2.0 / 3.0) * self.k
        return on & (transverse if branch == "transverse" else ~transverse if branch == "divergent" else True)


def thresholds(out: dict) -> dict:
    """The smallest amplitude factor f = 1 / a that changes each measure by 3 sigma of the
    difference of two single-realization estimates (3 sqrt(2) sigma), from the measure's slope
    per factor 2 over a = 0.25, 0.5, 1 (a log-linear fit); and the factor where the change
    visibility V(1 vs a) reaches 1 (log interpolation over a = 0.5, 0.25, 0)."""
    log2a = np.log2([0.25, 0.5, 1.0])
    result = {}
    arm = out["arm_contrast"]
    c = np.array([arm[k]["both"]["C_db"] for k in ("a0.25", "a0.5", "a1")])
    sigma = float(np.mean([arm[k]["both"]["se_db"] for k in ("a0.25", "a0.5", "a1")]))
    slope = float(np.polyfit(log2a, c, 1)[0])
    delta = 3 * math.sqrt(2) * sigma
    result["arm"] = {"slope_db_per_factor2": slope, "sigma_db": sigma, "delta_db": delta,
                     "factor": 2 ** (delta / slope) if slope > 0 else float("inf")}
    for branch in ("all", "transverse", "divergent"):
        e = out["spectral"][branch]
        level = np.array([e[k]["total_to_background_db"] for k in ("a0.25", "a0.5", "a1")])
        slope = float(np.polyfit(log2a, level, 1)[0])
        delta = 3 * math.sqrt(2) * e["noise_single_db"]
        result[f"spectral_{branch}"] = {"slope_db_per_factor2": slope, "sigma_db": e["noise_single_db"], "delta_db": delta,
                                        "factor": 2 ** (delta / slope) if slope > 0 else float("inf")}
    vis = out["visibility"]
    a = [1.0, 0.5, 0.25, 0.0]
    v = [0.0, vis["a1-a0.5"]["V"], vis["a1-a0.25"]["V"], vis["a1-k0"]["V"]]
    factor = float("inf")
    for i in range(1, 4):
        if v[i] >= 1.0:
            lo, hi = (a[i - 1], a[i])
            t = (1.0 - v[i - 1]) / (v[i] - v[i - 1])
            if hi == 0.0:
                factor = float("inf") if t >= 1 else 1.0 / (lo * (1 - t))
            else:
                factor = 1.0 / (lo * (hi / lo) ** t)
            break
    result["visual_V1"] = {"factor": factor}
    return result


class Study:
    def __init__(self):
        sys.path.insert(0, str(EXAMPLE / "scripts"))
        import make_review  # noqa: PLC0415
        self.mr = make_review
        self.run = make_review.Run(RUNS, OUT)
        self.status = status_lines()

    def ok(self, name):
        return self.status.get(name, (1,))[0] == 0

    def case_measures(self, case: str) -> dict:
        run = self.run
        twin = w5.load_config(case)["twin"]
        twin2 = f"{twin}-s2"
        a1 = f"{case}-a1"
        film = records(RUNS / a1, "film_vessel")[-1]
        kelvin = records(RUNS / a1, "kelvin_vessel")[-1]
        pins, horizon = pins_of(case)
        geo = Geometry(run.config(a1), pins, kelvin)
        names = {"twin": twin, "twin_s2": twin2, "k0": f"{case}-k0", "a0.25": f"{case}-a0.25",
                 "a0.5": f"{case}-a0.5", "a1": a1}
        if case == PIN_CHECK:
            names["a1p"] = f"{case}-a1p"
        ml = {k: run.multilook(v)[0] for k, v in names.items()}
        _, mx, my = run.multilook(a1)
        X, Y = np.meshgrid(mx, my)
        cell = float(mx[1] - mx[0])
        m = geo.masks(X, Y, cell)
        out = {"lambda_T_m": geo.lam, "k0_rad_m": geo.k0, "L_m": geo.L, "B_m": geo.B, "U_mps": geo.U,
               "s_max_m": m["smax"], "kelvin_history_s": horizon, "twin": twin}

        # 1 arm-band contrast
        arm = {}
        for key in ("k0", "a0.25", "a0.5", "a1", "twin_s2"):
            entry = {}
            both_c, both_t = [], []
            for side, mask in m["arms"].items():
                cs = [ml[key][mask & (m["sub"] == k)].sum() for k in range(SUB_BINS)]
                ts = [ml["twin"][mask & (m["sub"] == k)].sum() for k in range(SUB_BINS)]
                c, se = jackknife(cs, ts)
                entry[side] = {"C_db": c, "se_db": se}
                both_c.append(cs)
                both_t.append(ts)
            c, se = jackknife(np.sum(both_c, 0), np.sum(both_t, 0))
            entry["both"] = {"C_db": c, "se_db": se, "cells": int(sum(np.count_nonzero(v) for v in m["arms"].values()))}
            arm[key] = entry
        out["arm_contrast"] = arm

        # 3 visibility of a change: multilook dB difference rms in the wedge (core excluded)
        w = m["wedge"]
        ref = float(np.sqrt(np.mean((db(ml["twin_s2"][w]) - db(ml["twin"][w])) ** 2)))
        pairs = [("a1", "a0.5"), ("a1", "a0.25"), ("a1", "k0"), ("a0.5", "a0.25"), ("a0.5", "k0"), ("a0.25", "k0")]
        if "a1p" in ml:
            pairs.append(("a1", "a1p"))
        vis = {"clutter_rms_db": ref, "wedge_cells": int(np.count_nonzero(w)),
               "null_mean_db": float(np.mean(db(ml["twin_s2"][w]) - db(ml["twin"][w]))),
               "reference": "twin-s2 minus twin (second sea and clutter seed)"}
        for p, q in pairs:
            d = db(ml[p][w]) - db(ml[q][w])
            rms = float(np.sqrt(np.mean(d ** 2)))
            vis[f"{p}-{q}"] = {"rms_db": rms, "V": rms / ref, "mean_db": float(np.mean(d))}
        # the arms only, for the same pairs
        arms_mask = m["arms"]["port"] | m["arms"]["starboard"]
        ref_arm = float(np.sqrt(np.mean((db(ml["twin_s2"][arms_mask]) - db(ml["twin"][arms_mask])) ** 2)))
        vis["arms"] = {"clutter_rms_db": ref_arm}
        for p, q in pairs:
            d = db(ml[p][arms_mask]) - db(ml[q][arms_mask])
            vis["arms"][f"{p}-{q}"] = float(np.sqrt(np.mean(d ** 2))) / ref_arm
        out["visibility"] = vis

        # 2 spectral
        s0 = {}
        x = y = None
        for key in ("twin", "twin_s2", "k0", "a0.25", "a0.5", "a1"):
            s0[key], x, y = run.sigma0(names[key])
            s0[key] = s0[key].astype(np.float64)
        Xs, Ys = np.meshgrid(x, y)
        ms = geo.masks(Xs, Ys, MULTILOOK * float(x[1] - x[0]))
        mean = float(s0["twin"][ms["wedge"]].mean())
        sp = Spectrum(geo, x, y, float(x[1] - x[0]), None, mean)
        P = {k: sp.power(v) for k, v in s0.items()}
        spec = {"box_m": [float(sp.window[1].stop - sp.window[1].start) * sp.pixel,
                          float(sp.window[0].stop - sp.window[0].start) * sp.pixel], "dk_rad_m": sp.dk}
        for branch in ("all", "transverse", "divergent"):
            loc = sp.locus(geo.k0, branch)
            background = float(P["k0"][loc].sum())
            entry = {"cells": int(np.count_nonzero(loc)), "background_vs_twin_db": float(db(background / P["twin"][loc].sum()))}
            for key in ("a0.25", "a0.5", "a1"):
                signal = float(sp.power(s0[key] - s0["k0"] + mean)[loc].sum())
                entry[key] = {"signal_to_background_db": float(db(signal / background)),
                              "total_to_background_db": float(db(P[key][loc].sum() / background))}
            # single-image noise of a locus power: twin-s2 against the twin over scaled loci
            ratios = []
            for g in np.r_[np.geomspace(0.5, 0.8, 5), np.geomspace(1.25, 2.0, 5)]:
                other = sp.locus(geo.k0 * g, branch)
                if np.count_nonzero(other) > 10:
                    ratios.append(float(db(P["twin_s2"][other].sum() / P["twin"][other].sum())))
            entry["null_exact_locus_db"] = float(db(P["twin_s2"][loc].sum() / P["twin"][loc].sum()))
            entry["noise_single_db"] = float(np.std(ratios) / math.sqrt(2)) if ratios else float("nan")
            spec[branch] = entry
        out["spectral"] = spec

        out["thresholds"] = thresholds(out)
        # records: linearity and pins
        out["records"] = self.records(case)
        out["_plot"] = {"ml": ml, "mx": mx, "my": my, "geo": geo, "m": m}
        return out

    def records(self, case: str) -> dict:
        out = {}
        film_ref = None
        for name in variants(case):
            directory = RUNS / name
            kv = records(directory, "kelvin_vessel")
            fv = records(directory, "film_vessel")
            rs = [r for r in records(directory, "reserve_samples") if "kelvin_horizon_s" in r]
            entry = {}
            if kv:
                k = kv[-1]
                entry.update(beam_m=k["beam_m"], length_m=k["length_m"], draft_m=k["draft_m"],
                             wave_resistance_n=k["wave_resistance_n"], panels=k["panels"], sources=k["sources"],
                             transom=k.get("transom"))
            if rs:
                entry.update(kelvin_horizon_s=rs[-1]["kelvin_horizon_s"], kelvin_tail_rms_m=rs[-1].get("kelvin_tail_rms_m"))
            if fv:
                f = {k: v for k, v in fv[-1].items() if k not in ("beam_m",)}
                entry["film_beam_m"] = fv[-1]["beam_m"]
                if film_ref is None:
                    film_ref = f
                    entry["film_differs"] = []
                else:
                    entry["film_differs"] = sorted(key for key in set(f) | set(film_ref)
                                                   if f.get(key) != film_ref.get(key))
                    entry["film_max_rel_diff"] = max(
                        [abs(f[key] - film_ref[key]) / max(abs(film_ref[key]), 1e-300)
                         for key in f if isinstance(f.get(key), (int, float)) and isinstance(film_ref.get(key), (int, float))
                         and not isinstance(f.get(key), bool)] or [0.0])
            out[name] = entry
        r1 = out[f"{case}-a1"].get("wave_resistance_n")
        for name, entry in out.items():
            if r1 and entry.get("wave_resistance_n") is not None:
                entry["resistance_ratio"] = entry["wave_resistance_n"] / r1
        return out

    def image_identity(self, a, b) -> dict:
        va = self.run.image(a)[0]
        vb = self.run.image(b)[0]
        diff = np.abs(va - vb)
        return {"identical": bool(np.array_equal(va, vb)), "max_abs_diff": float(diff.max()),
                "rel_rms": float(np.sqrt(np.mean(diff ** 2) / np.mean(np.abs(va) ** 2)))}

    def figure(self, case: str, result: dict) -> str:
        mr = self.mr
        p = result["_plot"]
        ml, mx, my, geo, m = p["ml"], p["mx"], p["my"], p["geo"], p["m"]
        finite = m["wedge"] | (~m["core"])
        low, high = np.percentile(db(ml["twin"][finite]), [1.0, 99.5])
        length = float(np.hypot(np.ptp(mx), np.ptp(my)))
        s = np.array([0.0, length])
        guides = []
        for sign in (1, -1):
            q = geo.stern[None, :] - s[:, None] * geo.unit + sign * (s * TAN_KELVIN)[:, None] * geo.port
            guides.append((q[:, 0], q[:, 1], mr.YELLOW, 1))
        track = geo.stern[None, :] - s[:, None] * geo.unit
        guides.append((track[:, 0], track[:, 1], mr.CYAN, 1))
        scale = 2
        order = [("twin", "sea twin"), ("k0", "Kelvin off"), ("a0.25", "a = 0.25"), ("a0.5", "a = 0.5"), ("a1", "a = 1")]
        arm = result["arm_contrast"]
        vis = result["visibility"]
        top, bottom = [], []
        for key, title in order:
            lines = [f"sigma0 dB, gray [{low:.1f}, {high:.1f}]"]
            if key != "twin":
                lines.append(f"arms {arm[key]['both']['C_db']:+.2f} +- {arm[key]['both']['se_db']:.2f} dB vs twin")
            top.append(mr.panel(mr.gray(db(ml[key]), low, high), mx, my, f"{case} {title}", lines, guides, scale))
            if key == "twin":
                r = db(ml["twin_s2"] / ml["twin"])
                lines = ["second realization / twin (dB)", f"rms {vis['clutter_rms_db']:.2f} dB in the wedge"]
                bottom.append(mr.panel(mr.diverging(r, 3.0), mx, my, "twin-s2 / twin", lines, guides, scale))
            else:
                r = db(ml[key] / ml["twin"])
                v = vis.get(f"a1-{key}") if key != "a1" else None
                lines = [f"{title} / twin (dB), +-3 dB"]
                if v:
                    lines.append(f"a1 vs this: rms {v['rms_db']:.2f} dB, V = {v['V']:.2f}")
                bottom.append(mr.panel(mr.diverging(r, 3.0), mx, my, f"{title} / twin", lines, guides, scale))
        FIGURES.mkdir(parents=True, exist_ok=True)
        path = FIGURES / f"{case}.png"
        mr.compose(path, top + bottom, 5, f"{case}: Kelvin amplitude a (beam-scaled thin-ship sources), pinned dark wake; "
                                           "8x8 multilook, 19.47 deg guides")
        return str(path.relative_to(w5.ROOT))


def analyze() -> int:
    study = Study()
    summary = {"cases": {}, "runs": {}}
    for name, (code, seconds) in study.status.items():
        summary["runs"][name] = {"exit": code, "seconds": seconds}
    for case in CASES:
        result = study.case_measures(case)
        result["figure"] = study.figure(case, result)
        result.pop("_plot")
        summary["cases"][case] = result
        print(f"{case}: done", flush=True)
    summary["pin_check"] = study.image_identity(f"{PIN_CHECK}-a1", f"{PIN_CHECK}-a1p")
    summary["gpu_seconds"] = sum(v["seconds"] for v in summary["runs"].values())
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1, default=float) + "\n")
    (OUT / "summary.md").write_text(markdown(summary))
    print(f"wrote {OUT / 'summary.md'}")
    return 0


def markdown(summary: dict) -> str:
    lines = ["# Kelvin amplitude sensitivity of the X-VV 30 deg review images", "",
             "Generated by examples/simulation/scenarios/maritime/wake-sar/study/kelvin_sensitivity.py; see its docstring for the method.", "",
             "## 1. Arm-band contrast against the twin (dB, jackknife SE over 8 along-track sub-bins)", "",
             "| case | Kelvin off | a = 0.25 | a = 0.5 | a = 1 | realization null (twin-s2) |", "|---|---|---|---|---|---|"]
    for case, r in summary["cases"].items():
        a = r["arm_contrast"]
        cells = [f"{a[k]['both']['C_db']:+.2f} +- {a[k]['both']['se_db']:.2f}" for k in ("k0", "a0.25", "a0.5", "a1", "twin_s2")]
        lines.append(f"| {case} | " + " | ".join(cells) + " |")
    lines += ["", "## 2. Kelvin locus power: signal (variant minus Kelvin off) over background (Kelvin off), dB", "",
              "| case | branch | cells | a = 0.25 | a = 0.5 | a = 1 | single-image noise (1 sigma) | null on the exact locus |",
              "|---|---|---|---|---|---|---|---|"]
    for case, r in summary["cases"].items():
        for branch in ("all", "transverse", "divergent"):
            e = r["spectral"][branch]
            cells = [f"{e[k]['signal_to_background_db']:+.1f} (tot {e[k]['total_to_background_db']:+.2f})" for k in ("a0.25", "a0.5", "a1")]
            lines.append(f"| {case} | {branch} | {e['cells']} | " + " | ".join(cells)
                         + f" | {e['noise_single_db']:.2f} | {e['null_exact_locus_db']:+.2f} |")
    lines += ["", "## 3. Change visibility V = rms(dB difference) / rms(twin-s2 minus twin), wedge with core excluded", "",
              "| case | clutter rms (dB) | 1 vs 0.5 | 1 vs 0.25 | 1 vs off | 0.5 vs 0.25 | 0.25 vs off | arms only: 1 vs 0.5 | 1 vs off |",
              "|---|---|---|---|---|---|---|---|---|"]
    for case, r in summary["cases"].items():
        v = r["visibility"]
        cells = [f"{v[k]['V']:.3f}" for k in ("a1-a0.5", "a1-a0.25", "a1-k0", "a0.5-a0.25", "a0.25-k0")]
        lines.append(f"| {case} | {v['clutter_rms_db']:.2f} | " + " | ".join(cells)
                     + f" | {v['arms']['a1-a0.5']:.3f} | {v['arms']['a1-k0']:.3f} |")
    lines += ["", "## Smallest measurable amplitude factor f (1 / a)", "",
              "3 sqrt(2) sigma of a single-realization estimate over the measure's slope per factor 2; "
              "visual: V(1 vs a) = 1.", "",
              "| case | arm contrast: slope dB/x2, sigma, f | locus (all): slope, sigma, f | transverse f | divergent f | visual V=1 f |",
              "|---|---|---|---|---|---|"]
    for case, r in summary["cases"].items():
        t = r["thresholds"]
        lines.append(f"| {case} | {t['arm']['slope_db_per_factor2']:.2f}, {t['arm']['sigma_db']:.2f}, {t['arm']['factor']:.2f} | "
                     f"{t['spectral_all']['slope_db_per_factor2']:.2f}, {t['spectral_all']['sigma_db']:.2f}, {t['spectral_all']['factor']:.2f} | "
                     f"{t['spectral_transverse']['factor']:.2f} | {t['spectral_divergent']['factor']:.2f} | {t['visual_V1']['factor']:.2f} |")
    lines += ["", "## Records", ""]
    for case, r in summary["cases"].items():
        for name, e in r["records"].items():
            lines.append(f"- {name}: beam {e.get('beam_m')} m, length {e.get('length_m')} m, draft {e.get('draft_m')} m, "
                         f"wave resistance ratio {e.get('resistance_ratio')}, horizon {e.get('kelvin_horizon_s')} s, "
                         f"film beam {e.get('film_beam_m')} m, film fields that differ from a1: {e.get('film_differs')} "
                         f"(max rel {e.get('film_max_rel_diff', 0):.2e})")
    lines += ["", f"Pin check ({PIN_CHECK} a1 vs a1p): {summary['pin_check']}", "",
              "Figures: " + ", ".join(r["figure"] for r in summary["cases"].values()), "",
              f"GPU run time: {summary['gpu_seconds']} s over {len(summary['runs'])} runs", ""]
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    r = sub.add_parser("run")
    r.add_argument("--sdk", type=Path, required=True)
    r.add_argument("names", nargs="*")
    sub.add_parser("analyze")
    sub.add_parser("list")
    args = parser.parse_args()
    if args.command == "list":
        print(" ".join(all_runs()))
        return 0
    if args.command == "run":
        return run(args.names or all_runs(), args.sdk)
    return analyze()


if __name__ == "__main__":
    sys.exit(main())
