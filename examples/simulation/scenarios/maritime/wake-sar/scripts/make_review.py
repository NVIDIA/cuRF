# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Build the wake SAR review from a run_review.sh run directory.

    python make_review.py RUN_DIR [OUT_DIR]

Reads every case directory that exists (case.json, the logs, the final image) and writes
RUN_DIR/review/ (or OUT_DIR): index.html, index-standalone.html (PNGs embedded), summary.md,
summary.json and the PNGs. Missing or failed cases are listed, never fatal; an error while
measuring one item is shown on the page in place of that item.

The page holds the hard checks H1-H6, the reported quantities K1-K5, D1-D5, F1-F4, S1-S3 with
their references, the diagnostics, the frozen option, the satellite side-by-sides and the
limitations. sigma0 = |I|^2 R^4 / K(x) with K from the run's
five-point calibration (sea-clutter-sar's `calibrate`); contrasts are against the run's no-wake
twin on the same pixels. Host references come from the study modules (study/film_common.py
with the production damping, study/bubbles_study.py) with the run's reported film parameters, and the
empirical sigma0 from sea-clutter-sar/scripts/references.py; they are imported only when a case
needs them. Images are drawn with the ocean-surface example's numpy raster layer (no matplotlib).
"""

from __future__ import annotations

import html
import importlib.util
import json
import math
import os
import shutil
import sys
import time
import traceback
from collections import OrderedDict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
EXAMPLE = HERE.parent
sys.path.insert(0, str(HERE))
import pngread  # noqa: E402
import w5  # noqa: E402

sys.path.insert(0, str(w5.ROOT / "examples" / "simulation" / "tools" / "ocean-surface" / "scripts"))
import png  # noqa: E402
import raster_plot as rp  # noqa: E402

STUDY = EXAMPLE / "study"
REFERENCE_IMAGERY = EXAMPLE / "study" / "reference_imagery"
MULTILOOK = 8                       # pixels per side: 4 delta
R_SPAN_DB = 6.0                     # diverging range of r in dB
CORE = 1.1774                       # core band |n| <= 1.1774 sigma(a): the film FWHM
FWHM_PER_SIGMA = 2.3548
TAN_KELVIN = math.tan(math.radians(w5.KELVIN_HALF_ANGLE_DEG))
WAKE_LINE = "curf.wake.vessels diagnostics "
WARNING_LINE = "curf.wake.vessels: mesh id "
CLUTTER_LINE = "sea_clutter ocean diagnostics "
SBR_LINE = "complex_scene scene_sbr diagnostics "
H3_SPREAD_DB, H4_BOUND_DB = 0.2, 0.05
SUB_BINS = 8
# Peak film coverage x of the host history of the feeder at 7 m/s (D3 c): film_common.peak_film /
# GAMMA_INF_MOL_M2 at these ages.
HOST_D3_WINDOWS = {1800.0: 0.0902, 3600.0: 0.0222}
BAND_NAME = {"x": "X", "c": "C"}
BUDGET_CUTS = (
    "the bubbles-only component switch",
    "the foam-only component switch",
    "the C-band case at U10 7 m/s",
    "sea state 3 at U10 3 m/s (the wind/sea-state cross case)",
)
VARIANT_PAIRS = [("fdr7-u3-xhh30", "fdr7-u3-xvv30"), ("fdr7-u3-cvv30", "fdr7-u3-xvv30"), ("fdr7-u3-chh30", "fdr7-u3-xvv30"),
                 ("fdr9-u7-xvv60", "fdr9-u7-xvv30"), ("fdr9-u7-xvv80", "fdr9-u7-xvv30")]
HULL_LENGTH_M = 86.03                 # the feeder on the waterline
MATCHED_BIN_STARTS_M = (2 * HULL_LENGTH_M, 4 * HULL_LENGTH_M)   # bins [2L, 3L) and [4L, 5L)
S3_LIMIT_M = 600.0                    # inside the 512^2 and the 1024^2 images
CORE_CASES = [("fdr7", "feeder 7 m/s"), ("fdr9", "feeder 9 m/s")]


# --- small helpers --------------------------------------------------------------------------------


def db(value):
    with np.errstate(divide="ignore", invalid="ignore"):
        return 10.0 * np.log10(value)


def fmt(value, digits=3):
    if value is None:
        return "-"
    if isinstance(value, (bool, np.bool_)):
        return "yes" if value else "no"
    if isinstance(value, (int, np.integer)):
        return f"{int(value):,}"
    if isinstance(value, (float, np.floating)):
        v = float(value)
        if not math.isfinite(v):
            return "-"
        return f"{v:.{digits}g}" if (v != 0 and (abs(v) < 1e-3 or abs(v) >= 1e5)) else f"{v:.{digits}f}"
    return str(value)


def verdict(passed):
    return "-" if passed is None else ("pass" if passed else "FAIL")


def jsonable(value):
    return w5.to_json(value)


_SC5 = None


def sc5():
    """sea-clutter-sar's review module: load_image, response_scale, calibrate (numpy, scipy)."""
    global _SC5
    if _SC5 is None:
        spec = importlib.util.spec_from_file_location("sc5_review", w5.SEA_CLUTTER / "scripts" / "make_review.py")
        _SC5 = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(_SC5)
    return _SC5


# --- host references (lazy) ---------------------------------------------------------------------------


class Host:
    """The uncalibrated KHCC composite with the production film damping, the bubble
    rule R1 and the empirical sigma0, tabulated on E nodes per wind and band."""

    def __init__(self):
        sys.path.insert(0, str(STUDY))
        import bubbles_study as bs  # noqa: PLC0415
        import film_common as fc  # noqa: PLC0415

        fc.configure_model("V_a")
        self.fc, self.bs = fc, bs
        self.nodes = np.concatenate([[0.0], np.geomspace(1e-6, fc.E_CAP_N_M, 40)])
        self._states, self._totals = {}, {}
        self._references = None

    def states(self, u10, band):
        key = (round(u10, 6), band)
        if key not in self._states:
            self._states[key] = [self.fc.band_state(u10, float(e), BAND_NAME[band]) for e in self.nodes]
        return self._states[key]

    def components(self, u10, band, inc, pol, phi_h):
        """[node][bragg, specular, breaking, total, q] at the E nodes."""
        key = (round(u10, 6), band, round(inc, 6), pol, round(phi_h, 9))
        if key not in self._totals:
            rows = []
            for state in self.states(u10, band):
                out = self.fc.sigma0(state, inc, float(phi_h), pol.upper())
                rows.append([out["bragg"], out["specular"], out["breaking"], out["total"], state.q])
            self._totals[key] = np.array(rows)
        return self._totals[key]

    def sigma(self, u10, band, inc, pol, phi_h, modulus):
        """Interpolated composite components at E (linear between 0 and the first node, then in ln E)."""
        table = self.components(u10, band, inc, pol, phi_h)
        e = np.clip(np.asarray(modulus, float), 0.0, self.nodes[-1])
        x_nodes = np.concatenate([[0.0], np.log(self.nodes[1:] / self.nodes[1]) + 1.0])
        x = np.where(e < self.nodes[1], e / self.nodes[1], np.log(np.maximum(e, self.nodes[1]) / self.nodes[1]) + 1.0)
        return np.stack([np.interp(x, x_nodes, table[:, j]) for j in range(table.shape[1])], -1)

    def modulus(self, gamma):
        return self.fc.langmuir_modulus(np.asarray(gamma, float))

    def bubbly_total(self, u10, band, inc, pol, look, beta):
        state = self.states(u10, band)[0]
        clean = self.fc.sigma0(state, inc, look, pol.upper())
        return self.bs.rule_sigma0("R1", state, inc, look, pol.upper(), BAND_NAME[band], float(beta), clean), clean["total"]

    def empirical(self, band, pol, wind, incidence_deg, azimuth_rad):
        if self._references is None:
            spec = importlib.util.spec_from_file_location("sc5_references", w5.SEA_CLUTTER / "scripts" / "references.py")
            self._references = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(self._references)
        return self._references.empirical_sigma0(band, pol == "hh", wind, incidence_deg, azimuth_rad)


_HOST = None


def host() -> Host:
    global _HOST
    if _HOST is None:
        _HOST = Host()
    return _HOST


# --- the run --------------------------------------------------------------------------------------------


class Run:
    def __init__(self, run_dir: Path, out: Path):
        self.dir, self.out = run_dir, out
        self.status, self.attempts = {}, {}
        status = run_dir / "status.txt"
        if status.exists():
            for line in status.read_text().splitlines():
                parts = line.split()
                if len(parts) >= 3:
                    entry = {"code": int(parts[1]), "seconds": int(parts[2]), "note": " ".join(parts[3:])}
                    self.attempts.setdefault(parts[0], []).append(entry)
                    self.status[parts[0]] = entry
        self.cases = {}
        for path in sorted(run_dir.glob("*/case.json")):
            if ".rows-" in path.parent.name:
                continue
            case = json.loads(path.read_text())
            case["directory"] = path.parent
            self.cases[path.parent.name] = case
        self.planned = w5.all_names()
        self.planned += [n for n in self.cases if n not in self.planned]
        specs = w5.cases_by_name()
        self.batch_of = {name: case["batch"] for name, case in specs.items()}
        self.expect = {name: case.get("expect") or {} for name, case in specs.items()}
        self._images, self._sigma, self._ml, self._cal, self._lines = OrderedDict(), OrderedDict(), {}, {}, {}

    def ok(self, name) -> bool:
        return name in self.cases and self.status.get(name, {}).get("code") == 0

    def passed(self, name) -> bool:
        """Check a recorded exit, including the diagnostic for an expected refusal."""
        return w5.case_passed(self.expect.get(name, {}), self.status[name]["code"],
                              self.dir / name / "stderr.log")

    def config(self, name) -> dict:
        return self.cases[name]

    # logs and records
    def lines(self, name) -> list[str]:
        if name not in self._lines:
            out = []
            for log in ("stderr.log", "stdout.log"):
                path = self.cases[name]["directory"] / log
                if path.exists():
                    out += path.read_text(errors="replace").splitlines()
            self._lines[name] = out
        return self._lines[name]

    def records(self, name, key=WAKE_LINE, event=None) -> list[dict]:
        out = []
        for line in self.lines(name):
            if key in line:
                text = line.split(key, 1)[1]
                if "{" in text:
                    try:
                        record = json.loads(text[text.index("{"):])
                    except json.JSONDecodeError:
                        continue
                    if event is None or record.get("event") == event:
                        out.append(record)
        return out

    def vessel_record(self, name, event, mesh_id):
        found = [r for r in self.records(name, event=event) if r.get("mesh_id") == mesh_id]
        return found[-1] if found else None

    def warnings(self, name, mesh_id) -> list[str]:
        prefix = f"{WARNING_LINE}{mesh_id}: "
        return sorted({line.split(prefix, 1)[1].strip() for line in self.lines(name) if prefix in line})

    # images
    def image(self, name):
        if name not in self._images:
            loaded = sc5().load_image(self.cases[name]["directory"])
            if loaded is None:
                raise RuntimeError(f"{name}: no final image")
            self._images[name] = loaded
            while len(self._images) > 3:
                self._images.popitem(last=False)
        return self._images[name]

    def calibration(self, cal):
        if cal not in self._cal:
            result = None
            if self.ok(cal):
                case = self.cases[cal]
                geometry = case["geometry"]
                record = {"directory": case["directory"], "geometry": geometry,
                          "calibration_targets": case["calibration_targets"]}
                result = sc5().calibrate(record)
                if result is not None:
                    result.update(point_response(self, cal))
            self._cal[cal] = result
        return self._cal[cal]

    def sigma0(self, name):
        """sigma0 = |I|^2 R^4 / K(x) (single look, float32) and the pixel axes."""
        if name not in self._sigma:
            case = self.cases[name]
            cal = self.calibration(case["calibration"])
            if cal is None:
                raise RuntimeError(f"{name}: calibration {case['calibration']} is missing")
            values, x, y = self.image(name)
            g = case["geometry"]
            xx, yy = np.meshgrid(x, y)
            slant2 = xx ** 2 + yy ** 2 + g["altitude_m"] ** 2
            scale = sc5().response_scale(xx, yy, g["altitude_m"], g["srp_m"])
            s0 = (np.abs(values) ** 2 * slant2 ** 2 / (cal["K"] * scale)).astype(np.float32)
            self._sigma[name] = (s0, x, y)
            while len(self._sigma) > 3:
                self._sigma.popitem(last=False)
        return self._sigma[name]

    def multilook(self, name):
        """The 8 x 8 multilook sigma0 and its cell centers (kept for every case)."""
        if name not in self._ml:
            s0, x, y = self.sigma0(name)
            ny, nx = (s0.shape[0] // MULTILOOK) * MULTILOOK, (s0.shape[1] // MULTILOOK) * MULTILOOK
            ml = s0[:ny, :nx].astype(np.float64).reshape(ny // MULTILOOK, MULTILOOK, nx // MULTILOOK, MULTILOOK).mean(axis=(1, 3))
            mx = x[:nx].reshape(-1, MULTILOOK).mean(axis=1)
            my = y[:ny].reshape(-1, MULTILOOK).mean(axis=1)
            self._ml[name] = (ml, mx, my)
        return self._ml[name]

    def has_image(self, name) -> bool:
        return self.ok(name) and any((self.cases[name]["directory"] / "image" / "raw").glob("block-*-product-data.c64le"))


def point_response(run: Run, cal: str) -> dict:
    """H3: each point's peak in an 8x FFT-upsampled 64 x 64 chip and its -3 dB widths along
    azimuth (x) and ground range (y)."""
    values, x, y = run.image(cal)
    case = run.cases[cal]
    pixel = case["geometry"]["pixel_m"]
    out = []
    for target in case["calibration_targets"]:
        tx, ty = target["position_m"][:2]
        ix, iy = int(np.argmin(np.abs(x - tx))), int(np.argmin(np.abs(y - ty)))
        x0, y0 = max(ix - 32, 0), max(iy - 32, 0)
        chip = values[y0:y0 + 64, x0:x0 + 64]
        if chip.shape != (64, 64):
            out.append({"id": target["id"], "error": "chip outside the image"})
            continue
        # The back-projected image carries a position-dependent linear phase, so the chip's
        # spectrum sits off baseband (up to near Nyquist for the off-center points). Roll its
        # circular centroid to bin 0 before zero-padding, so the band is not split at the edge.
        raw_spectrum = np.fft.fft2(chip)
        power = np.abs(raw_spectrum) ** 2
        k = np.exp(2j * np.pi * np.arange(64) / 64)
        cy = int(round(np.angle((power.sum(1) * k).sum()) / (2 * np.pi) * 64))
        cx = int(round(np.angle((power.sum(0) * k).sum()) / (2 * np.pi) * 64))
        spectrum = np.fft.fftshift(np.roll(raw_spectrum, (-cy, -cx), axis=(0, 1)))
        padded = np.zeros((512, 512), complex)
        padded[224:288, 224:288] = spectrum
        up = np.abs(np.fft.ifft2(np.fft.ifftshift(padded))) ** 2
        py, px = np.unravel_index(int(np.argmax(up)), up.shape)
        peak_x = x[x0] + px / 8.0 * pixel
        peak_y = y[y0] + py / 8.0 * pixel

        def width(profile, center):
            half = profile[center] / 2.0
            left = center
            while left > 0 and profile[left] > half:
                left -= 1
            right = center
            while right < profile.size - 1 and profile[right] > half:
                right += 1
            if profile[left] > half or profile[right] > half:
                return float("nan")
            l = left + (half - profile[left]) / (profile[left + 1] - profile[left])
            r = right - 1 + (profile[right - 1] - half) / (profile[right - 1] - profile[right])
            return (r - l) / 8.0 * pixel

        out.append({"id": target["id"], "position_m": [tx, ty], "offset_m": math.hypot(peak_x - tx, peak_y - ty),
                    "width_azimuth_m": width(up[py, :], px), "width_range_m": width(up[:, px], py)})
    return {"points": out}


# --- ships and the wake frame -------------------------------------------------------------------------------


class Ship:
    """One vessel of a case: its frame at t_ref, film width law and contents (reported, else the
    review.yaml film rules) and the hull footprint."""

    def __init__(self, run: Run, name: str, entry: dict):
        case = run.config(name)
        self.case, self.entry = case, entry
        self.mesh_id = entry["mesh_id"]
        self.t_ref = int(case["geometry"]["t_ref_gps_ns"])
        self.model = case["models"].get(f"{entry['mesh_model']}_track")
        self.kelvin = run.vessel_record(name, "kelvin_vessel", self.mesh_id)
        self.film = run.vessel_record(name, "film_vessel", self.mesh_id)
        review = w5.load_review()["film"]
        self.U = float(entry["speed_mps"]) or float(entry.get("approach_speed_mps", 0.0))
        self.L = float((self.film or {}).get("length_m") or (self.kelvin or {}).get("length_m") or entry["L_wl_m"])
        self.B = float((self.film or {}).get("beam_m") or (self.kelvin or {}).get("beam_m") or entry["B_m"])
        if self.film:
            self.sigma0 = float(self.film["initial_width_m"])
            self.K = float(self.film["diffusivity_m2_s"])
            self.we = float(self.film["entrainment_m_s"])
        else:
            self.sigma0 = float(review["width_s0"]) * self.B
            self.K = float(review["kappa_k"]) * self.U * self.B ** 2 / self.L
            self.we = 0.0
        self.straight = bool(entry.get("straight"))
        origin = np.asarray(entry["origin_xy_tref"], float)
        if self.model is not None:
            xy, yaw = w5.evaluate_track(self.model, self.t_ref, [0.0])
            origin, self.yaw = xy[0], float(yaw[0])
        else:
            self.yaw = math.radians(float(entry["heading_deg"]))
        self.origin = origin
        self.unit = np.array([math.cos(self.yaw), math.sin(self.yaw)])
        self.port = np.array([-self.unit[1], self.unit[0]])
        self.stern = self.origin - 0.5 * self.L * self.unit
        sea = case["models"].get("sea", {}).get("params", {})
        self.current = np.asarray(sea.get("current_mps", [0.0, 0.0]), float)
        self.foam_width = float((self.film or {}).get("foam_width_m") or self.B / float(review["foam_width_divisor"]))

    def sigma(self, age):
        a = np.maximum(np.asarray(age, float), 0.0)
        return np.sqrt(self.sigma0 ** 2 + 2.0 * self.K * a) + self.we * a

    def frame(self, X, Y):
        """(s, n, a) at points: s behind the stern along the water-relative path, n port
        positive, a the emission age of the nearest track point."""
        q = np.stack([np.ravel(X), np.ravel(Y)], 1)
        if self.straight and np.allclose(self.current, 0.0):
            d = q - self.stern
            s = -(d @ self.unit)
            n = d @ self.port
            a = np.where(s >= 0, s / max(self.U, 1e-9), np.nan)
            return s.reshape(np.shape(X)), n.reshape(np.shape(X)), a.reshape(np.shape(X))
        extent = float(np.max(np.hypot(q[:, 0] - self.stern[0], q[:, 1] - self.stern[1]))) + 4 * self.L
        speed = max(self.U, 1.0)
        horizon = min(extent / speed * 1.5 + 400.0, 40000.0)
        t = -np.arange(0.0, horizon, 0.25)
        xy, yaw = w5.evaluate_track(self.model, self.t_ref, t)
        unit = np.stack([np.cos(yaw), np.sin(yaw)], 1)
        stern = xy - 0.5 * self.L * unit + self.current[None, :] * (-t)[:, None]
        step = np.r_[0.0, np.hypot(*np.diff(stern, axis=0).T)]
        path = np.cumsum(step)
        keep = path <= extent
        stern, unit, path, t = stern[keep], unit[keep], path[keep], t[keep]
        # thin to ~0.5 m along the path (and keep the stopped knots' youngest)
        _, first = np.unique(np.round(path / 0.5).astype(np.int64), return_index=True)
        stern, unit, path, t = stern[first], unit[first], path[first], t[first]
        s, n, a = np.empty(len(q)), np.empty(len(q)), np.empty(len(q))
        for start in range(0, len(q), 4096):
            block = q[start:start + 4096]
            d2 = ((block[:, None, :] - stern[None, :, :]) ** 2).sum(-1)
            i = np.argmin(d2, axis=1)  # the youngest of equally near samples (a stopped ship)
            d = block - stern[i]
            s[start:start + 4096] = path[i] - (d * unit[i]).sum(1)
            n[start:start + 4096] = -d[:, 0] * unit[i, 1] + d[:, 1] * unit[i, 0]
            a[start:start + 4096] = -t[i]
        return s.reshape(np.shape(X)), n.reshape(np.shape(X)), a.reshape(np.shape(X))

    def hull_mask(self, X, Y, margin=10.0):
        d = np.stack([np.asarray(X) - self.origin[0], np.asarray(Y) - self.origin[1]], -1)
        along = d @ self.unit
        across = d @ self.port
        return (np.abs(along) <= 0.5 * self.L + margin) & (np.abs(across) <= 0.5 * self.B + margin)

    def gamma(self, age, n):
        """Gamma(a, n) by A2 (straight-track slender form) with the reported contents."""
        if not self.film:
            return None
        fc = host().fc
        f = self.film
        m = fc.film_content(age, float(f["film_source_mol_m"]), float(f["film_exchange_mol_m"]),
                            float(f["film_lifetime_s"]), float(f["bubble_lifetime_s"]))
        sig = self.sigma(age)
        return m / (math.sqrt(2 * math.pi) * sig) * np.exp(-np.asarray(n) ** 2 / (2 * sig ** 2))

    def beta(self, age, n):
        if not self.film or self.film.get("bubble_source_m") is None:
            return None
        m = float(self.film["bubble_source_m"]) * np.exp(-np.asarray(age, float) / float(self.film["bubble_lifetime_s"]))
        sig = self.sigma(age)
        return np.minimum(m / (math.sqrt(2 * math.pi) * sig) * np.exp(-np.asarray(n) ** 2 / (2 * sig ** 2)), 0.64)

    def outline(self, margin=0.0):
        hl, hb = 0.5 * self.L + margin, 0.5 * self.B + margin
        corners = [(-hl, -hb), (hl, -hb), (hl, hb), (-hl, hb), (-hl, -hb)]
        pts = np.array([self.origin + a * self.unit + b * self.port for a, b in corners])
        return pts[:, 0], pts[:, 1]

    def track_line(self, length):
        if self.model is None:
            t = np.array([0.0, -length / max(self.U, 1e-6)])
            xy = self.origin[None, :] - np.outer(np.array([0.0, length]), self.unit)
            return xy[:, 0], xy[:, 1]
        t = -np.linspace(0.0, length / max(self.U, 1.0), 400)
        xy, yaw = w5.evaluate_track(self.model, self.t_ref, t)
        stern = xy - 0.5 * self.L * np.stack([np.cos(yaw), np.sin(yaw)], 1) - self.current[None, :] * t[:, None]
        return stern[:, 0], stern[:, 1]


def ships_of(run: Run, name: str) -> list[Ship]:
    return [Ship(run, name, entry) for entry in run.config(name).get("ships", [])]


# --- per-case analysis -----------------------------------------------------------------------------------


def phi_h(case) -> float:
    """Look azimuth from the wind's toward direction (the look is +y)."""
    return math.radians(90.0 - float(case["sea_direction_deg"]))


def look_name(case):
    a = (math.degrees(phi_h(case)) + 360.0) % 360.0
    return "upwind" if abs(a - 180.0) < 1e-6 else None


def jackknife(case_sum, twin_sum):
    """C = 10 log10(sum case / sum twin) and its leave-one-out jackknife SE over sub-bins."""
    case_sum, twin_sum = np.asarray(case_sum, float), np.asarray(twin_sum, float)
    total = db(case_sum.sum() / twin_sum.sum()) if twin_sum.sum() > 0 else float("nan")
    k = int(np.count_nonzero(twin_sum > 0))
    if k < 3:
        return float(total), float("nan")
    loo = np.array([db((case_sum.sum() - c) / (twin_sum.sum() - t)) for c, t in zip(case_sum, twin_sum) if t > 0])
    se = math.sqrt((k - 1) / k * np.sum((loo - loo.mean()) ** 2))
    return float(total), se


class Analysis:
    """Every reported quantity of one wake case (against its twin), on the multilook grid."""

    def __init__(self, run: Run, name: str):
        self.run, self.name = run, name
        self.case = run.config(name)
        self.g = self.case["geometry"]
        self.delta = float(self.g["patch_spacing_m"])
        self.twin = self.case.get("twin")
        self.ships = ships_of(run, name)
        self.ml, self.mx, self.my = run.multilook(name)
        self.has_twin = bool(self.twin) and run.has_image(self.twin)
        if self.has_twin:
            self.tml = run.multilook(self.twin)[0]
            if self.tml.shape != self.ml.shape:
                raise RuntimeError(f"{name}: twin {self.twin} grid differs")
            self.r = self.ml / np.maximum(self.tml, 1e-30)
        else:
            self.tml, self.r = None, None
        self.X, self.Y = np.meshgrid(self.mx, self.my)
        self.hull = np.zeros(self.X.shape, bool)
        for ship in self.ships:
            self.hull |= ship.hull_mask(self.X, self.Y, w5.load_review()["ships"]["hull_mask_margin_m"])
        self.frames = [ship.frame(self.X, self.Y) for ship in self.ships]
        self.results = {}
        self.u10 = float(self.case["wind_speed_mps"])
        self.band = self.g["band"]
        self.pol = self.case["polarization"]
        self.inc = float(self.g["incidence_deg"])

    def s_max(self, index=0):
        s, n, _ = self.frames[index]
        on = np.abs(n) <= 2 * MULTILOOK * self.g["pixel_m"]
        return float(np.nanmax(s[on])) if np.any(on) else float("nan")

    def host_contrast(self, ship, age, band_half=None):
        """Host C (dB) at the band's mean E, at one age (D1)."""
        if ship.film is None:
            return float("nan")
        h = host()
        sig = float(ship.sigma(age))
        half = CORE * sig if band_half is None else band_half
        n = np.linspace(-half, half, 41)
        e = float(np.mean(h.modulus(ship.gamma(age, n))))
        comp = h.sigma(self.u10, self.band, self.inc, self.pol, phi_h(self.case), [0.0, e])
        return float(db(comp[1, 3] / comp[0, 3]))

    # D1, D2, D3 b, S2
    def dark_wake(self, index=0):
        ship = self.ships[index]
        s, n, a = self.frames[index]
        smax = self.s_max(index)
        L = ship.L
        edges = np.arange(L, smax + 1e-9, L) if smax > 2 * L else np.array([])
        bins = []
        valid = ~self.hull & np.isfinite(a)
        for lo, hi in zip(edges[:-1], edges[1:]):
            inbin = valid & (s >= lo) & (s < hi)
            core = inbin & (np.abs(n) <= CORE * ship.sigma(a))
            if np.count_nonzero(core) < SUB_BINS:
                continue
            sub = np.minimum(((s - lo) / (hi - lo) * SUB_BINS).astype(int), SUB_BINS - 1)
            cs = [self.ml[core & (sub == k)].sum() for k in range(SUB_BINS)]
            ts = [self.tml[core & (sub == k)].sum() for k in range(SUB_BINS)]
            c, se = jackknife(cs, ts)
            age = float(np.nanmean(a[core]))
            entry = {"s_lo_m": lo, "s_hi_m": hi, "age_s": age, "C_db": c, "se_db": se,
                     "pixels": int(np.count_nonzero(core)), "case_sigma0": float(self.ml[core].mean()),
                     "twin_sigma0": float(self.tml[core].mean())}
            try:
                entry["host_C_db"] = self.host_contrast(ship, age)
            except Exception as error:  # noqa: BLE001
                entry["host_error"] = str(error)
            entry.update(self.width(index, inbin, age))
            bins.append(entry)
        out = {"bins": bins, "s_max_m": smax}
        if bins:
            peak = min(bins, key=lambda b: b["C_db"])
            out["peak"] = peak
            out["mean_C_to_limit_db"] = self.mean_contrast(index, S3_LIMIT_M)
        return out

    def mean_contrast(self, index, s_limit):
        """C over the core band for s in [L, s_limit] (S3: comparable between 512^2 and 1024^2)."""
        ship = self.ships[index]
        s, n, a = self.frames[index]
        core = ~self.hull & np.isfinite(a) & (s >= ship.L) & (s <= s_limit) & (np.abs(n) <= CORE * ship.sigma(a))
        if not np.any(core):
            return float("nan")
        sub = np.minimum(((s - ship.L) / (s_limit - ship.L) * SUB_BINS).astype(int), SUB_BINS - 1)
        return jackknife([self.ml[core & (sub == k)].sum() for k in range(SUB_BINS)],
                         [self.tml[core & (sub == k)].sum() for k in range(SUB_BINS)])[0]

    def width(self, index, inbin, age):
        """D2: fit 1 - A exp(-n^2 / 2 w^2) to the bin's mean multilook r across the track."""
        ship = self.ships[index]
        _, n, _ = self.frames[index]
        step = MULTILOOK * self.g["pixel_m"]
        film_fwhm = FWHM_PER_SIGMA * float(ship.sigma(age))
        n_max = max(4.0 * film_fwhm, 8 * step)
        edges = np.arange(-n_max, n_max + step, step)
        centers = 0.5 * (edges[1:] + edges[:-1])
        index_n = np.digitize(n[inbin], edges) - 1
        good = (index_n >= 0) & (index_n < centers.size)
        r = self.r[inbin][good]
        prof = np.full(centers.size, np.nan)
        counts = np.bincount(index_n[good], minlength=centers.size)
        sums = np.bincount(index_n[good], weights=r, minlength=centers.size)
        prof[counts > 0] = sums[counts > 0] / counts[counts > 0]
        ok = np.isfinite(prof)
        out = {"film_fwhm_m": film_fwhm, "profile_n_m": centers.tolist(), "profile_r": prof.tolist()}
        if np.count_nonzero(ok) < 6:
            return out
        y = 1.0 - prof[ok]
        best = None
        for w in np.geomspace(step / 2, n_max, 240):
            g = np.exp(-centers[ok] ** 2 / (2 * w * w))
            amplitude = float(np.dot(y, g) / np.dot(g, g))
            residual = float(np.sum((y - amplitude * g) ** 2))
            if best is None or residual < best[0]:
                best = (residual, w, amplitude)
        out.update(fit_fwhm_m=FWHM_PER_SIGMA * best[1], fit_amplitude=best[2])
        try:
            out["host_fwhm_m"] = self.host_fwhm(ship, age)
        except Exception as error:  # noqa: BLE001
            out["host_fwhm_error"] = str(error)
        out["agreement_bound_m"] = 2 * self.delta + 0.1 * out.get("host_fwhm_m", float("nan"))
        return out

    def host_fwhm(self, ship, age):
        if ship.film is None:
            return float("nan")
        h = host()
        sig = float(ship.sigma(age))
        n = np.linspace(0.0, 6 * sig, 600)
        comp = h.sigma(self.u10, self.band, self.inc, self.pol, phi_h(self.case), h.modulus(ship.gamma(age, n)))
        clean = h.sigma(self.u10, self.band, self.inc, self.pol, phi_h(self.case), [0.0])[0, 3]
        dip = 1.0 - comp[:, 3] / clean
        if dip[0] <= 0:
            return float("nan")
        below = np.nonzero(dip <= 0.5 * dip[0])[0]
        if below.size == 0:
            return float("nan")
        i = below[0]
        x = n[i - 1] + (0.5 * dip[0] - dip[i - 1]) / (dip[i] - dip[i - 1]) * (n[i] - n[i - 1])
        return 2.0 * x

    # K1-K3 (straight tracks)
    def kelvin(self, index=0):
        ship = self.ships[index]
        if not ship.straight or ship.U <= 0:
            return {"note": "curved or stopped track: K1-K3 not measured"}
        lam = 2 * math.pi * ship.U ** 2 / w5.GRAVITY
        smax = self.s_max(index)
        out = {"lambda_T_m": lam, "s_max_m": smax}
        if not (smax > 3 * ship.L):
            out["note"] = "scene too short behind the stern"
            return out
        anomaly = np.abs(db(self.r))
        out["K1"] = self.k1(ship, smax, lam, anomaly)
        # The same search with the dark-wake core excluded.
        half, source = self.core_half_width(index, ship, lam)
        s, n, _ = self.frames[index]
        out["K1_core"] = dict(self.k1(ship, smax, lam, np.where(np.abs(n) < half, np.nan, anomaly)), core_source=source)
        out["K2"] = self.k2(index, ship, smax, lam)
        out["K3"] = self.k3(index, ship, smax, lam)
        return out

    def core_half_width(self, index, ship, lam):
        """The a-priori film FWHM / 2 (the film width law at the age of the pixel's
        along-track bin, bins of L from the stern), capped at s tan(19.47 deg) - margin so the core
        never reaches the Kelvin arm; margin = max(lambda_T / 4, two multilook cells). The D2 fits
        are not used: in many bins they are hundreds of meters wide and swallow the arms."""
        s, _, _ = self.frames[index]
        step = MULTILOOK * self.g["pixel_m"]
        margin = max(lam / 4.0, 2.0 * step)
        bin_center = (np.floor(np.maximum(s, 0.0) / ship.L) + 0.5) * ship.L
        film_half = 0.5 * FWHM_PER_SIGMA * ship.sigma(bin_center / max(ship.U, 1e-9))
        half = np.minimum(film_half, np.maximum(s * TAN_KELVIN - margin, 0.0))
        return half, (f"film FWHM/2 (width law at the bin age), capped at s tan 19.47 deg - {margin:.0f} m")

    def k1(self, ship, smax, lam, anomaly):
        """Radon-type arm search: alpha in [10, 30] deg (0.1), apex within +-L of midship."""
        anomaly = np.where(self.hull, np.nan, anomaly)
        step = MULTILOOK * self.g["pixel_m"]
        x0, dx, y0, dy = self.mx[0], self.mx[1] - self.mx[0], self.my[0], self.my[1] - self.my[0]
        alphas = np.radians(np.arange(10.0, 30.0 + 1e-9, 0.1))
        s = np.arange(2 * ship.L, smax, step / 2)
        best = (-1.0, None, None)
        for apex in np.linspace(-1.5 * ship.L, 0.5 * ship.L, 21):
            scores = np.zeros(alphas.size)
            counts = np.zeros(alphas.size)
            for sign in (1.0, -1.0):
                n = sign * np.outer(np.tan(alphas), s - apex)
                px = ship.stern[0] - s[None, :] * ship.unit[0] + n * ship.port[0]
                py = ship.stern[1] - s[None, :] * ship.unit[1] + n * ship.port[1]
                ix = np.rint((px - x0) / dx).astype(int)
                iy = np.rint((py - y0) / dy).astype(int)
                inside = (ix >= 0) & (ix < anomaly.shape[1]) & (iy >= 0) & (iy < anomaly.shape[0])
                v = np.full(ix.shape, np.nan)
                v[inside] = anomaly[iy[inside], ix[inside]]
                scores += np.nansum(v, axis=1)
                counts += np.sum(np.isfinite(v), axis=1)
            mean = np.where(counts > 0, scores / np.maximum(counts, 1), -1)
            i = int(np.argmax(mean))
            if mean[i] > best[0]:
                best = (float(mean[i]), float(np.degrees(alphas[i])), float(apex))
        tolerance = max(math.degrees(math.atan(lam / (2 * smax))), 0.5)
        alpha = best[1]
        return {"alpha_deg": alpha, "apex_s_m": best[2], "score_db": best[0], "tolerance_deg": tolerance,
                "within": None if alpha is None else abs(alpha - w5.KELVIN_HALF_ANGLE_DEG) <= tolerance}

    def k2(self, index, ship, smax, lam):
        """Transverse wavelength: periodogram of the band-mean r along s (single-look pixels, bins of delta)."""
        s0, x, y = self.run.sigma0(self.name)
        t0 = self.run.sigma0(self.twin)[0]
        X, Y = np.meshgrid(x, y)
        d0, d1 = X - ship.stern[0], Y - ship.stern[1]
        s = -(d0 * ship.unit[0] + d1 * ship.unit[1])
        n = d0 * ship.port[0] + d1 * ship.port[1]
        age = np.maximum(s, 0) / ship.U
        fwhm = FWHM_PER_SIGMA * ship.sigma(age)
        half = 0.5 * s * TAN_KELVIN
        exclude_core = (half - 0.5 * fwhm) >= 4 * self.delta
        band = (s >= ship.L) & (s <= smax) & (np.abs(n) <= half) & ~(exclude_core & (np.abs(n) <= 0.5 * fwhm))
        band &= ~ship.hull_mask(X, Y)
        index_s = ((s[band] - ship.L) / self.delta).astype(int)
        count = int(index_s.max()) + 1 if index_s.size else 0
        if count < 16:
            return {"note": "too few samples"}
        num = np.bincount(index_s, weights=s0[band], minlength=count)
        den = np.bincount(index_s, weights=t0[band], minlength=count)
        good = den > 0
        prof = np.interp(np.arange(count), np.nonzero(good)[0], num[good] / den[good])
        k = np.arange(count)
        prof = prof - np.polyval(np.polyfit(k, prof, 1), k)
        window = np.hanning(count)
        pad = 16 * count
        power = np.abs(np.fft.rfft(prof * window, pad)) ** 2
        freq = np.fft.rfftfreq(pad, d=self.delta)  # cycles per m
        seg = count * self.delta
        lo, hi = 1.0 / min(3 * lam, seg / 2), 1.0 / max(lam / 3, 2 * self.delta)
        sel = np.nonzero((freq >= lo) & (freq <= hi))[0]
        if sel.size < 3:
            return {"note": "lambda_T outside the resolvable band"}
        i = sel[int(np.argmax(power[sel]))]
        if 0 < i < power.size - 1:
            a, b, c = np.log(power[i - 1:i + 2] + 1e-300)
            shift = 0.5 * (a - c) / (a - 2 * b + c) if (a - 2 * b + c) != 0 else 0.0
        else:
            shift = 0.0
        f_peak = freq[i] + shift * (freq[1] - freq[0])
        lam_hat = 1.0 / f_peak
        bound = lam / (2 * seg) + 0.02
        return {"lambda_m": lam_hat, "lambda_T_m": lam, "ratio_minus_1": lam_hat / lam - 1.0, "bound": bound,
                "within": abs(lam_hat / lam - 1.0) <= bound, "segment_m": seg,
                "freq": freq[sel].tolist(), "power": power[sel].tolist()}

    def k3(self, index, ship, smax, lam):
        s, n, a = self.frames[index]
        valid = ~self.hull & (s >= 2 * ship.L) & (s <= smax)
        out = {}
        for side, sign in (("port", 1.0), ("starboard", -1.0)):
            m = sign * n
            arm = s * TAN_KELVIN
            cusp = valid & (np.abs(m - arm) <= lam / 4)
            flank = valid & ((np.abs(m - arm - lam) <= lam / 4) | (np.abs(m - arm + lam) <= lam / 4))
            sub = np.minimum(((s - 2 * ship.L) / max(smax - 2 * ship.L, 1) * SUB_BINS).astype(int), SUB_BINS - 1)
            cs = [self.r[cusp & (sub == k)].mean() if np.any(cusp & (sub == k)) else np.nan for k in range(SUB_BINS)]
            fs = [self.r[flank & (sub == k)].mean() if np.any(flank & (sub == k)) else np.nan for k in range(SUB_BINS)]
            cs, fs = np.array(cs), np.array(fs)
            ok = np.isfinite(cs) & np.isfinite(fs)
            if np.count_nonzero(ok) < 3:
                out[side] = {"note": "band outside the image"}
                continue
            c, se = jackknife(cs[ok], fs[ok])
            out[side] = {"C_db": c, "se_db": se, "visible": abs(c) >= 3 * se}
        return out

    # F1 bright stern
    def bright_stern(self, index=0):
        ship = self.ships[index]
        s, n, a = self.frames[index]
        step = MULTILOOK * self.g["pixel_m"]
        on = ~self.hull & (np.abs(n) <= ship.foam_width) & (s >= 0) & (s <= 10 * ship.B)
        if not np.any(on):
            on = (np.abs(n) <= ship.foam_width) & (s >= 0) & (s <= 10 * ship.B)
        edges = np.arange(0.0, 10 * ship.B + step, step)
        centers = 0.5 * (edges[1:] + edges[:-1])
        index_s = np.digitize(s[on], edges) - 1
        good = (index_s >= 0) & (index_s < centers.size)
        num = np.bincount(index_s[good], weights=self.ml[on][good], minlength=centers.size)
        den = np.bincount(index_s[good], weights=self.tml[on][good], minlength=centers.size)
        prof = np.where(den > 0, db(num / np.maximum(den, 1e-300)), np.nan)
        # l1: from the first finite bin (the hull mask leaves the bins at the stern empty), the
        # contiguous run of bins at r >= +1 dB, measured from the stern.
        length, first = 0.0, None
        for c, v in zip(centers, prof):
            if not np.isfinite(v):
                if first is None:
                    continue
                break
            if first is None:
                first = float(c - 0.5 * step)
            if v < 1.0:
                break
            length = c + 0.5 * step
        out = {"length_m": length, "first_finite_s_m": first, "peak_db": float(np.nanmax(prof)) if np.any(np.isfinite(prof)) else float("nan"),
               "reference_2B_m": 2 * ship.B, "profile_s_m": centers.tolist(), "profile_db": prof.tolist(),
               "hull_masked_near_stern": bool(np.any(self.hull & (np.abs(n) <= ship.foam_width) & (s >= 0) & (s <= 10 * ship.B)))}
        try:
            out.update(self.host_stern(ship, centers))
        except Exception as error:  # noqa: BLE001
            out["host_error"] = str(error)
        return out

    def host_stern(self, ship, s):
        if ship.film is None or ship.U <= 0:
            return {}
        h = host()
        a = np.asarray(s) / ship.U
        f = float(ship.film.get("foam_coverage", 0.0)) * np.exp(-a / float(ship.film["foam_lifetime_s"]))
        e = h.modulus(ship.gamma(a, 0.0))
        comp = h.sigma(self.u10, self.band, self.inc, self.pol, phi_h(self.case), e)
        clean = h.sigma(self.u10, self.band, self.inc, self.pol, phi_h(self.case), [0.0])[0]
        q = comp[:, 4]
        q_p = 1.0 - (1.0 - q) * (1.0 - f)
        smooth = (comp[:, 0] + comp[:, 1]) / np.maximum(1.0 - q, 1e-12)
        breaker = comp[:, 2] / np.maximum(q, 1e-30)
        total = smooth * (1.0 - q_p) + breaker * q_p
        contrast = db(total / clean[3])
        length = 0.0
        for x, v in zip(s, contrast):
            if v < 1.0:
                break
            length = x
        return {"host_profile_db": contrast.tolist(), "host_length_m": float(length)}


# --- rendering -------------------------------------------------------------------------------------------------


def gray(values_db, low, high):
    level = (np.clip((values_db - low) / (high - low), 0, 1) * 255 + 0.5).astype(np.uint8)
    level = np.where(np.isfinite(values_db), level, 128).astype(np.uint8)
    return np.repeat(level[..., None], 3, axis=-1)


def diverging(values_db, span=R_SPAN_DB):
    """Blue (darker than the twin) through white to red (brighter)."""
    t = np.clip(np.nan_to_num(values_db, nan=0.0) / span, -1, 1)
    rgb = np.empty(t.shape + (3,), np.float64)
    rgb[..., 0] = np.where(t < 0, 255 * (1 + 0.9 * t), 255)
    rgb[..., 1] = 255 * (1 - 0.85 * np.abs(t))
    rgb[..., 2] = np.where(t > 0, 255 * (1 - 0.9 * t), 255)
    return rgb.clip(0, 255).astype(np.uint8)


ORANGE, CYAN, YELLOW, GREEN, MAGENTA = (230, 159, 0), (86, 180, 233), (240, 228, 66), (0, 158, 115), (204, 0, 153)


def panel(rgb, mx, my, title, lines=(), overlays=(), scale=1, ruler_m=500.0, footer=None):
    """An image (row 0 = smallest y) drawn with far range up, overlays in scene coordinates."""
    img = rgb[::-1]
    if scale > 1:
        img = np.repeat(np.repeat(img, scale, 0), scale, 1)
    elif scale < 1:
        step = int(round(1 / scale))
        img = img[::step, ::step]
        scale = 1.0 / step
    h, w = img.shape[:2]
    lines = list(lines)
    top = 32 + 18 * len(lines) + 8
    dx, dy = (mx[1] - mx[0]) if len(mx) > 1 else 1.0, (my[1] - my[0]) if len(my) > 1 else 1.0
    extent_x, extent_y = len(mx) * dx, len(my) * dy
    footer = f"{extent_x:.0f} x {extent_y:.0f} m; " + (footer or "x azimuth, far range up")
    canvas = rp.Canvas(max(w + 20, 360, 12 * len(footer) + 20), top + h + 44)
    canvas.text(10, 10, title, rp.BLACK, 2)
    for i, line in enumerate(lines):
        canvas.text(10, 32 + 18 * i, line, rp.TEXT_GRAY, 2)
    canvas.blit(img, 10, top)
    clip = (10, top, 10 + w - 1, top + h - 1)

    def to_px(x, y):
        return (10 + (np.asarray(x) - mx[0]) / dx * scale + 0.5 * scale,
                top + h - 1 - (np.asarray(y) - my[0]) / dy * scale - 0.5 * scale)

    for xs, ys, color, width in overlays:
        cx, cy = to_px(xs, ys)
        canvas.polyline(cx, cy, color, width, clip)
    if ruler_m:
        while ruler_m > 0.6 * extent_x and ruler_m > 10:
            ruler_m /= 5
        length = int(ruler_m / dx * scale)
        canvas.fill_rect(12, top + h - 34, 20 + max(length, 70), top + h - 6, rp.WHITE)
        canvas.fill_rect(16, top + h - 13, 16 + length, top + h - 10, rp.BLACK)
        canvas.text(16, top + h - 30, f"{ruler_m:g} m", rp.BLACK, 2)
    canvas.text(10, top + h + 8, footer, rp.TEXT_GRAY, 2)
    return canvas.pixels


def compose(path, panels, columns, title=""):
    panels = [p for p in panels if p is not None]
    if not panels:
        return None
    rows = [panels[i:i + columns] for i in range(0, len(panels), columns)]
    cw = max(p.shape[1] for p in panels)
    heights = [max(p.shape[0] for p in row) for row in rows]
    head = 34 if title else 0
    canvas = rp.Canvas(cw * columns + 10 * (columns + 1), head + sum(heights) + 10 * (len(rows) + 1))
    if title:
        canvas.text(10, 10, title, rp.BLACK, 2)
    y = head + 10
    for row, height in zip(rows, heights):
        x = 10
        for p in row:
            canvas.blit(p, x, y)
            x += cw + 10
        y += height + 10
    png.write_png(path, canvas.pixels)
    return path.name


def write_panel(path, pixels):
    png.write_png(path, pixels)
    return path.name


def fit_scale(n, target):
    """An integer up-scale (or 1/k down-scale) that brings n pixels near target."""
    if n <= 0:
        return 1
    if n < target / 1.5:
        return max(1, int(target // n))
    if n > target * 1.5:
        return 1.0 / int(math.ceil(n / target))
    return 1


def line_plot(path, series, title, x_label, y_label, vlines=(), hlines=(), errors=(), y_range=None, x_log=False):
    canvas = rp.Canvas(860, 480)
    xs = np.concatenate([np.asarray(s[0], float) for s in series if len(s[0])] or [np.zeros(1)])
    ys = np.concatenate([np.asarray(s[1], float) for s in series if len(s[1])] or [np.zeros(1)])
    finite = np.isfinite(xs) & np.isfinite(ys) & ((xs > 0) if x_log else True)
    if not np.any(finite):
        return None
    xr = rp.padded_range(xs[finite], log=x_log, margin=0.02)
    yr = y_range or rp.padded_range(ys[finite])
    axes = rp.Axes(canvas, 110, 50, 720, 330, xr, yr, x_log=x_log, title=title, x_label=x_label, y_label=y_label)
    for i, s in enumerate(series):
        color = rp.SERIES_COLORS[i % len(rp.SERIES_COLORS)]
        style = s[3] if len(s) > 3 else "line"
        if style == "markers":
            axes.markers(s[0], s[1], color, 7, s[2])
        else:
            axes.plot(s[0], s[1], color, 2, s[2])
    for i, (x, lows, highs) in enumerate(errors):
        axes.error_bars(x, lows, highs, rp.SERIES_COLORS[i % len(rp.SERIES_COLORS)])
    for value, label in vlines:
        if np.isfinite(value) and xr[0] <= value <= xr[1]:
            axes.labeled_line(value, label, rp.SERIES_COLORS[6])
    for value, label in hlines:
        if np.isfinite(value) and yr[0] <= value <= yr[1]:
            axes.horizontal_line(value, rp.SERIES_COLORS[6], 1, label)
    axes.legend("rt")
    png.write_png(path, canvas.pixels)
    return path.name


def histogram_plot(path, sets, title):
    """sigma0 histograms (dB) with the speckle-only reference at each set's mean."""
    canvas = rp.Canvas(860, 480)
    cleaned = []
    for label, values in sets:
        values = np.asarray(values, float)
        values = values[np.isfinite(values) & (values > 0)]
        if values.size >= 10:
            cleaned.append((label, values))
    if not cleaned:
        return None
    anchor = math.floor(float(db(cleaned[0][1].mean())))
    edges = np.arange(anchor - 45.0, anchor + 25.01, 0.5)
    centers = 0.5 * (edges[1:] + edges[:-1])
    curves, peak, means = [], 0.0, []
    for label, values in cleaned:
        h, _ = np.histogram(db(values), edges, density=True)
        curves.append((label, h))
        peak = max(peak, h.max())
        means.append(float(db(values.mean())))
    if not curves:
        return None
    center = float(np.median(means))
    axes = rp.Axes(canvas, 110, 50, 720, 330, (center - 35, center + 20), (0, 1.6 * peak), title=title,
                   x_label="sigma0 (dB)", y_label="density (1/dB)")
    for i, (label, h) in enumerate(curves):
        axes.step(edges, h, rp.SERIES_COLORS[i % len(rp.SERIES_COLORS)], 2, label)
    ratio = 10 ** ((centers - means[0]) / 10)
    axes.plot(centers, np.log(10) / 10 * ratio * np.exp(-ratio), rp.SERIES_COLORS[6], 1, "speckle only, first set's mean")
    axes.legend("rt")
    png.write_png(path, canvas.pixels)
    return path.name


# --- the page ----------------------------------------------------------------------------------------------------


class Page:
    def __init__(self, title):
        self.title = title
        self.sections = []

    def section(self, title):
        self.sections.append((title, []))

    def _add(self, item):
        if not self.sections:
            self.section("Overview")
        self.sections[-1][1].append(item)

    def text(self, value):
        self._add(("text", value))

    def table(self, header, rows, caption=""):
        self._add(("table", (header, rows, caption)))

    def images(self, files, caption=""):
        files = [f for f in files if f]
        if files:
            self._add(("images", (files, caption)))

    def error(self, where, error):
        self._add(("error", f"{where}: {error}"))

    def markdown(self):
        out = [f"# {self.title}", ""]
        for title, items in self.sections:
            out += [f"## {title}", ""]
            for kind, value in items:
                if kind == "text":
                    out += [value, ""]
                elif kind == "error":
                    out += [f"**Not measured.** {value}", ""]
                elif kind == "table":
                    header, rows, caption = value
                    if caption:
                        out += [f"*{caption}*", ""]
                    out.append("| " + " | ".join(header) + " |")
                    out.append("|" + "---|" * len(header))
                    out += ["| " + " | ".join(fmt(c) if not isinstance(c, str) else c for c in row) + " |" for row in rows]
                    out.append("")
                elif kind == "images":
                    files, caption = value
                    out += [" ".join(f"[{f}]({f})" for f in files) + (f" — {caption}" if caption else ""), ""]
        return "\n".join(out)

    def html(self):
        body = [f"<h1>{html.escape(self.title)}</h1>", "<ol class='toc'>"]
        body += [f"<li><a href='#s{i}'>{html.escape(t)}</a></li>" for i, (t, _) in enumerate(self.sections)]
        body.append("</ol>")
        for i, (title, items) in enumerate(self.sections):
            body.append(f"<h2 id='s{i}'>{html.escape(title)}</h2>")
            for kind, value in items:
                if kind == "text":
                    body.append(f"<p>{html.escape(value)}</p>")
                elif kind == "error":
                    body.append(f"<p class='err'>Not measured. {html.escape(value)}</p>")
                elif kind == "table":
                    header, rows, caption = value
                    t = ["<table>"]
                    if caption:
                        t.append(f"<caption>{html.escape(caption)}</caption>")
                    t.append("<tr>" + "".join(f"<th>{html.escape(h)}</th>" for h in header) + "</tr>")
                    for row in rows:
                        cells = []
                        for c in row:
                            text = fmt(c) if not isinstance(c, str) else c
                            cls = " class='fail'" if text == "FAIL" else (" class='pass'" if text == "pass" else "")
                            cells.append(f"<td{cls}>{html.escape(text)}</td>")
                        t.append("<tr>" + "".join(cells) + "</tr>")
                    t.append("</table>")
                    body.append("".join(t))
                elif kind == "images":
                    files, caption = value
                    if caption:
                        body.append(f"<p class='cap'>{html.escape(caption)}</p>")
                    body.append("<div class='row'>" + "".join(
                        f"<a href='{html.escape(f)}'><img src='{html.escape(f)}' class='zoomable'></a>" for f in files) + "</div>")
        style = ("body{font-family:sans-serif;margin:16px;background:#fff;color:#111;max-width:1800px}"
                 "table{border-collapse:collapse;font-size:12px;margin:8px 0}td,th{border:1px solid #ccc;padding:2px 6px}"
                 "caption{text-align:left;font-style:italic}img{max-width:620px;margin:4px;border:1px solid #ddd}"
                 ".row{display:flex;flex-wrap:wrap}.fail{background:#fdd}.pass{background:#dfd}.err{color:#a00}"
                 ".cap{font-size:13px;color:#333}.toc{columns:2}")
        return ("<!doctype html><html><head><meta charset='utf-8'><title>Wake SAR review</title>"
                f"<style>{style}</style></head><body>" + "\n".join(body) + "</body></html>")


# --- the review --------------------------------------------------------------------------------------------------


class Review:
    def __init__(self, run_dir: Path, out: Path):
        self.run = Run(run_dir, out)
        self.out = out
        self.page = Page(f"Wake SAR review: {run_dir.name}")
        self.summary = {"run": run_dir.name, "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                        "checks": [], "cases": {}, "missing": [], "failed": []}
        self.analyses = {}
        self.checks = []

    # helpers
    def analysis(self, name):
        if name not in self.analyses:
            self.analyses[name] = None
            if self.run.has_image(name):
                try:
                    self.analyses[name] = Analysis(self.run, name)
                except Exception as error:  # noqa: BLE001
                    self.summary.setdefault("errors", []).append(f"{name}: {error}")
                    traceback.print_exc()
        return self.analyses[name]

    def check(self, hid, run, measured, bound, passed, note=""):
        self.checks.append({"id": hid, "run": run, "measured": measured, "bound": bound,
                            "pass": None if passed is None else bool(passed), "note": note})

    def guarded(self, where, function, *args):
        try:
            return function(*args)
        except Exception as error:  # noqa: BLE001
            traceback.print_exc()
            self.page.error(where, f"{type(error).__name__}: {error}")
            self.summary.setdefault("errors", []).append(f"{where}: {error}")
            return None

    def wake_cases(self):
        return [n for n in self.run.planned if n in self.run.cases and self.run.config(n)["kind"] in ("wake", "closeup")]

    # ---- build
    def build(self):
        run = self.run
        self.status_section()
        done = [n for n in run.planned if run.ok(n)]
        for name in done:
            if run.config(name)["kind"] == "wake" or (run.config(name)["kind"] == "closeup" and run.config(name).get("twin")):
                self.analysis(name)
        self.page.section("1. Overview grid")
        self.guarded("overview", self.overview)
        self.page.section("2. Per case")
        for name in self.wake_cases():
            if run.config(name)["kind"] in ("wake", "closeup") and self.analyses.get(name):
                self.guarded(f"case {name}", self.per_case, name)
        self.page.section("3. Components")
        self.guarded("components", self.components)
        self.page.section("4. Band, polarization, geometry, orientation")
        self.guarded("variations", self.variations)
        self.page.section("5. Turning, stopped, crossing, frozen")
        self.guarded("specials", self.specials)
        self.page.section("6. Film source split and aft windows")
        self.guarded("film split and windows", self.film_and_windows)
        self.page.section("7. Satellite side-by-sides")
        self.guarded("satellite", self.satellite_pairs)
        self.page.section("8. Limitations")
        self.limitations()
        self.page.section("9. Summary")
        self.guarded("hard checks", self.hard_checks)
        self.guarded("summary", self.summary_tables)
        self.guarded("run tables", self.s8_tables)
        self.write()

    def status_section(self):
        run = self.run
        self.page.section("Run status")
        rows, missing, failed = [], [], []
        for name in run.planned:
            st = run.status.get(name)
            if st is None:
                missing.append(name)
                continue
            if not run.passed(name):
                failed.append(name)
            rows.append([name, run.batch_of.get(name, "-"), st["code"], st["seconds"], st["note"] or "",
                         len(run.attempts.get(name, []))])
        self.summary["missing"], self.summary["failed"] = missing, failed
        self.page.text(f"{len(rows)} of {len(run.planned)} runs attempted. "
                       f"{len(rows) - len(failed)} met the expected outcome. "
                       f"Missing: {', '.join(missing) if missing else 'none'}.")
        self.page.table(["run", "batch", "exit", "seconds", "note", "attempts"], rows)
        per_batch = {}
        for name in run.planned:
            for attempt in run.attempts.get(name, []):
                b = run.batch_of.get(name, "-")
                per_batch.setdefault(b, [0, 0])
                per_batch[b][0] += attempt["seconds"]
                per_batch[b][1] += 1
        self.summary["seconds_per_batch"] = per_batch
        self.page.table(["batch", "GPU seconds (all attempts)", "attempts"],
                        [[b, v[0], v[1]] for b, v in sorted(per_batch.items())], "run times per batch")

    # ---- 1 overview
    def overview(self):
        run = self.run
        panels_s, panels_r = [], []
        ranges = {}
        for env in ("u3", "u7"):
            twins = [n for n in (f"sea-{s}-{env}-xvv30" for s in ("fdr",)) if run.has_image(n)]
            vals = [np.median(db(run.multilook(n)[0])) for n in twins]
            mid = float(np.median(vals)) if vals else -25.0
            ranges[env] = (mid - 15.0, mid + 10.0)
        for key, label in CORE_CASES:
            for env in ("u3", "u7"):
                name = f"{key}-{env}-xvv30"
                a = self.analyses.get(name)
                if a is None:
                    panels_s.append(placeholder(f"{name}: not available"))
                    panels_r.append(placeholder(f"{name}: not available"))
                    continue
                ov = overlays(a)
                scale = fit_scale(len(a.mx), 300)
                panels_s.append(panel(gray(db(a.ml), *ranges[env]), a.mx, a.my, f"{label}, {env}",
                                      [f"sigma0 {ranges[env][0]:.0f}..{ranges[env][1]:.0f} dB, 4 delta looks"], ov, scale))
                if a.r is not None:
                    panels_r.append(panel(diverging(db(a.r)), a.mx, a.my, f"{label}, {env}",
                                          [f"r = case/twin, +-{R_SPAN_DB:g} dB"], ov, scale))
                else:
                    panels_r.append(placeholder(f"{name}: twin missing"))
        f1 = compose(self.out / "overview-sigma0.png", panels_s, 2, "Group A: multilook sigma0 (rows: the feeder at 7 and 9 m/s; columns: U10 3, 7)")
        f2 = compose(self.out / "overview-ratio.png", panels_r, 2, "Group A: r = case / twin in dB (blue darker, red brighter)")
        self.page.images([f1, f2], "Hull outline (orange), track (cyan), the 19.47 deg lines from the stern (yellow).")

    # ---- 2 per case
    def per_case(self, name):
        a = self.analyses[name]
        run = self.run
        out = self.out
        cfg = a.case
        result = {"kind": cfg["kind"], "ships": []}
        self.page.text(f"{name} ({cfg['kind']}, {cfg['batch']}): twin {a.twin or '-'}, "
                       f"U10 {a.u10:g} m/s, {a.band.upper()} {a.pol.upper()} {a.inc:g} deg, delta {a.delta:g} m.")
        ov = overlays(a)
        files = []
        mid = float(np.nanmedian(db(a.tml if a.tml is not None else a.ml)))
        rng = (mid - 15, mid + 10)
        scale = fit_scale(len(a.mx), 560)
        # single-look crop around the (first) stern
        s0, x, y = run.sigma0(name)
        if a.ships:
            cx, cy = a.ships[0].stern
        else:
            cx, cy = np.mean(x), np.mean(y)
        ix, iy = int(np.argmin(np.abs(x - cx))), int(np.argmin(np.abs(y - cy)))
        x0, y0 = max(0, ix - 256), max(0, iy - 384)
        crop = s0[y0:y0 + 512, x0:x0 + 512]
        files.append(write_panel(out / f"{name}-single.png", panel(gray(db(crop), rng[0] - 5, rng[1] + 5), x[x0:x0 + 512],
                                                                    y[y0:y0 + 512], f"{name} single look",
                                                                    ["sigma0 dB, at the stern"], ov, 1)))
        files.append(write_panel(out / f"{name}-ml.png", panel(gray(db(a.ml), *rng), a.mx, a.my, f"{name} multilook",
                                                                [f"sigma0 {rng[0]:.0f}..{rng[1]:.0f} dB"], ov, scale)))
        if a.tml is not None:
            files.append(write_panel(out / f"{name}-twin.png", panel(gray(db(a.tml), *rng), a.mx, a.my,
                                                                      f"twin {a.twin}", ["same dB range"], (), scale)))
        for index, ship in enumerate(a.ships):
            entry = {"mesh_id": ship.mesh_id, "hull": ship.entry["hull"]}
            if a.r is not None and (cfg["kind"] != "closeup"):
                dw = self.guarded(f"{name} D1/D2 mesh {ship.mesh_id}", a.dark_wake, index)
                kv = self.guarded(f"{name} K1-K3 mesh {ship.mesh_id}", a.kelvin, index)
                fb = self.guarded(f"{name} F1 mesh {ship.mesh_id}", a.bright_stern, index)
                entry.update(dark=dw, kelvin=kv, stern=fb)
                arms = []
                for key, color in (("K1", GREEN), ("K1_core", MAGENTA)):
                    k1 = (kv or {}).get(key)
                    if not (k1 and k1.get("alpha_deg") is not None):
                        continue
                    s = np.linspace(2 * ship.L, (kv or {}).get("s_max_m", 0), 50)
                    for sign in (1, -1):
                        n = sign * (s - k1["apex_s_m"]) * math.tan(math.radians(k1["alpha_deg"]))
                        p = ship.stern[None, :] - s[:, None] * ship.unit + n[:, None] * ship.port
                        arms.append((p[:, 0], p[:, 1], color, 2))
                files.append(write_panel(out / f"{name}-ratio-{ship.mesh_id}.png" if index else out / f"{name}-ratio.png",
                                         panel(diverging(db(a.r)), a.mx, a.my, f"{name} r = case/twin",
                                               [f"+-{R_SPAN_DB:g} dB; K1 (green), K1 core excluded (magenta)"], ov + arms, scale)))
                files += self.case_plots(name, a, ship, index, dw, kv, fb)
            entry["diagnostics"] = diagnostics_row(run, name, ship)
            result["ships"].append(entry)
        if cfg["kind"] == "closeup":
            result["F4"] = self.guarded(f"{name} F4", self.closeup, name, a)
        self.page.images(files)
        self.page.table(["mesh", "hull", "Fn", "L/B", "B/T", "rms|dY/dx|", "max|dY/dx|", "bluff", "transom Fn_T (regime)",
                         "panels", "dt (s)", "R_w (N)", "f_drop(pi/delta)", "T_K", "T_H", "tail", "history span (s)", "T_D (s)",
                         "peak x", "chart fallback", "warnings"],
                        [diag_table_row(e["diagnostics"], e["mesh_id"], e["hull"], a.delta) for e in result["ships"]],
                        f"{name}: diagnostics")
        self.summary["cases"][name] = jsonable(result)

    def case_plots(self, name, a, ship, index, dw, kv, fb):
        out, files = self.out, []
        tag = f"{name}-{ship.mesh_id}" if index else name
        k2 = (kv or {}).get("K2") or {}
        if k2.get("freq"):
            files.append(line_plot(out / f"{tag}-k2.png", [(1.0 / np.asarray(k2["freq"]), np.asarray(k2["power"]) / max(k2["power"]),
                                                            "periodogram")],
                                   f"{name} K2: band-mean r along s", "wavelength (m)", "power (normalized)",
                                   vlines=[(k2["lambda_T_m"], "2 pi U^2/g"), (k2["lambda_m"], "peak")]))
        bins = (dw or {}).get("bins") or []
        if bins:
            s = np.array([0.5 * (b["s_lo_m"] + b["s_hi_m"]) for b in bins])
            c = np.array([b["C_db"] for b in bins])
            se = np.array([b["se_db"] for b in bins])
            hc = np.array([b.get("host_C_db", np.nan) for b in bins])
            td = (ship.film or {}).get("T_D_s")
            ages = [b["age_s"] for b in bins]
            files.append(line_plot(out / f"{tag}-d1.png", [(s, c, "image C(s), core band", "markers"), (s, hc, "host composite")],
                                   f"{name} D1: core-band contrast (ages {min(ages):.0f}-{max(ages):.0f} s)",
                                   "s behind the stern (m)", "C (dB)", errors=[(s, c - se, c + se)],
                                   vlines=[(ship.U * float(td), "U T_D")] if td else ()))
            picks = [bins[0], bins[len(bins) // 2], bins[-1]] if len(bins) >= 3 else bins
            series = []
            for b in picks:
                n = np.asarray(b["profile_n_m"])
                series.append((n, np.asarray(b["profile_r"], float), f"r, a={b['age_s']:.0f} s"))
                if "fit_fwhm_m" in b:
                    w = b["fit_fwhm_m"] / FWHM_PER_SIGMA
                    series.append((n, 1 - b["fit_amplitude"] * np.exp(-n ** 2 / (2 * w * w)), f"fit FWHM {b['fit_fwhm_m']:.0f} m"))
            vl = []
            if picks and "host_fwhm_m" in picks[0]:
                vl.append((0.5 * picks[0]["host_fwhm_m"], "host FWHM/2 (first)"))
            if picks:
                vl.append((0.5 * picks[0]["film_fwhm_m"], "film 2.355 sigma/2 (first)"))
            files.append(line_plot(out / f"{tag}-d2.png", series, f"{name} D2: cross-track r at three ages",
                                   "n, port positive (m)", "r (linear)", vlines=vl))
        if fb and fb.get("profile_s_m"):
            series = [(fb["profile_s_m"], fb["profile_db"], "r on the centerline +- sigma_foam", "markers")]
            if fb.get("host_profile_db"):
                series.append((fb["profile_s_m"], fb["host_profile_db"], "host (foam + film)"))
            files.append(line_plot(out / f"{tag}-f1.png", series, f"{name} F1: bright stern", "s behind the stern (m)",
                                   "r (dB)", vlines=[(2 * ship.B, "2B")], hlines=[(1.0, "+1 dB")]))
        if a.tml is not None and bins:
            s_, n_, a_ = a.frames[index]
            core = ~a.hull & np.isfinite(a_) & (s_ >= ship.L) & (np.abs(n_) <= CORE * ship.sigma(a_))
            off = ~a.hull & np.isfinite(s_) & (np.abs(n_) > 4 * CORE * ship.sigma(np.nan_to_num(a_))) & (s_ >= ship.L)
            s0 = self.run.sigma0(name)[0]
            t0 = self.run.sigma0(a.twin)[0]
            fine = np.repeat(np.repeat(core, MULTILOOK, 0), MULTILOOK, 1)
            fine_off = np.repeat(np.repeat(off, MULTILOOK, 0), MULTILOOK, 1)
            ny, nx = fine.shape
            files.append(histogram_plot(out / f"{tag}-hist.png",
                                        [("core band, single look", s0[:ny, :nx][fine]),
                                         ("same pixels, twin", t0[:ny, :nx][fine]),
                                         ("off-wake, single look", s0[:ny, :nx][fine_off]),
                                         ("core band, multilook", a.ml[core]), ("same, twin multilook", a.tml[core])],
                                        f"{name}: sigma0 histograms"))
        return files

    def closeup(self, name, a):
        """F4: the hull box (posed hull + 10 m) energy and the near wake, wake run against -nowake."""
        if a.tml is None:
            return {"note": "the -nowake run is missing"}
        ship = a.ships[0]
        box = ship.hull_mask(a.X, a.Y, 10.0)
        s, n, _ = a.frames[0]
        near = (s >= 0) & (s <= 2 * ship.B) & (np.abs(n) <= ship.B) & ~box
        out = {"hull_box_change_db": float(db(a.ml[box].sum() / a.tml[box].sum())),
               "near_wake_change_db": float(db(a.ml[near].sum() / max(a.tml[near].sum(), 1e-30))) if np.any(near) else None}
        self.page.table(["quantity", "wake / nowake (dB)"], [["hull box (posed hull + 10 m)", out["hull_box_change_db"]],
                                                              ["near wake s in [0, 2B], |n| <= B", out["near_wake_change_db"]]],
                        f"{name} F4 (foam lowers the coherent sea-face reflection, the film raises it)")
        return out

    # ---- 3 components
    def components(self):
        names = [("fdr9-u3-xvv30", "all on (1024^2)"), ("sea5-fdr-u3-xvv30", "none (the twin)"),
                 ("fdr9-u3-xvv30-kelvin", "Kelvin alone (512^2)"), ("fdr9-u3-xvv30-film", "film alone (512^2)")]
        panels, rows = [], []
        for name, label in names:
            a = self.analyses.get(name)
            if name.startswith("sea5"):
                if self.run.has_image(name):
                    ml, mx, my = self.run.multilook(name)
                    mid = float(np.median(db(ml)))
                    panels.append(panel(gray(db(ml), mid - 15, mid + 10), mx, my, label, ["sigma0 (r = 1)"], (), fit_scale(len(mx), 300)))
                else:
                    panels.append(placeholder(f"{name}: not available"))
                continue
            if a is None or a.r is None:
                panels.append(placeholder(f"{name}: not available"))
                continue
            panels.append(panel(diverging(db(a.r)), a.mx, a.my, label, [f"r +-{R_SPAN_DB:g} dB"], overlays(a), fit_scale(len(a.mx), 300)))
            res = self.summary["cases"].get(name, {}).get("ships", [{}])[0]
            dark, stern = res.get("dark") or {}, res.get("stern") or {}
            rows.append([name, fmt((dark.get("peak") or {}).get("C_db")), fmt(dark.get("mean_C_to_limit_db")),
                         fmt(stern.get("length_m")), fmt(stern.get("peak_db"))])
        self.page.images([compose(self.out / "components.png", panels, 2, "Components: the feeder at 9 m/s, U10 3, X VV 30 deg")])
        self.page.table(["case", "D1 peak C (dB)", "C over s in [L, 600 m] (dB)", "F1 l1 (m)", "F1 peak (dB)"], rows)
        f2 = self.guarded("F2", self.bubbles)
        if f2:
            self.page.table(["s (m)", "age (s)", "C all on (dB)", "C film alone (dB)", "difference (dB)", "host R1 bubbles (dB)"],
                            [[b["s_m"], b["age_s"], b["C_all"], b["C_film"], b["diff"], b.get("host_db")] for b in f2["bins"]],
                            "F2: bubbles near the stern (not isolated: the difference also holds foam and Kelvin; expected -0.1 to -1 dB at beta0 0.10)")
            self.summary["F2"] = jsonable(f2)

    def bubbles(self):
        a, b = self.analyses.get("fdr9-u3-xvv30"), self.analyses.get("fdr9-u3-xvv30-film")
        if a is None or b is None or a.r is None or b.r is None:
            return None
        ship = a.ships[0]
        tau_b = float((ship.film or {}).get("bubble_lifetime_s", 150.0))
        limit = min(ship.U * tau_b, b.s_max(0), a.s_max(0))
        edges = np.arange(0.0, limit + 1e-9, ship.L)
        out = {"bins": []}
        for lo, hi in zip(edges[:-1], edges[1:]):
            vals = []
            for an in (a, b):
                s, n, age = an.frames[0]
                core = ~an.hull & np.isfinite(age) & (s >= lo) & (s < hi) & (np.abs(n) <= CORE * an.ships[0].sigma(age))
                if not np.any(core):
                    vals.append(np.nan)
                    continue
                vals.append(float(db(an.ml[core].sum() / an.tml[core].sum())))
            age = 0.5 * (lo + hi) / ship.U
            entry = {"s_m": 0.5 * (lo + hi), "age_s": age, "C_all": vals[0], "C_film": vals[1], "diff": vals[0] - vals[1]}
            try:
                sig = float(ship.sigma(age))
                beta = float(np.mean(ship.beta(age, np.linspace(-CORE * sig, CORE * sig, 21))))
                bubbly, clean = host().bubbly_total(a.u10, a.band, a.inc, a.pol, "upwind", beta)
                entry.update(beta=beta, host_db=float(db(bubbly / clean)))
            except Exception as error:  # noqa: BLE001
                entry["host_error"] = str(error)
            out["bins"].append(entry)
        return out

    # ---- 4 variations
    def variations(self):
        groups = [("fdr7-u3-xvv30", ["fdr7-u3-xhh30", "fdr7-u3-cvv30", "fdr7-u3-chh30"]),
                  ("fdr9-u7-xvv30", ["fdr9-u7-xvv60", "fdr9-u7-xvv80", "fdr9-u7-xvv30-az"])]
        rows = []
        for reference, others in groups:
            panels = []
            for name in [reference] + others:
                a = self.analyses.get(name)
                if a is None or a.r is None:
                    panels.append(placeholder(f"{name}: not available"))
                    continue
                panels.append(panel(diverging(db(a.r)), a.mx, a.my, name, [f"r +-{R_SPAN_DB:g} dB"], overlays(a), fit_scale(len(a.mx), 300)))
                res = self.summary["cases"].get(name, {}).get("ships", [{}])[0]
                dark = res.get("dark") or {}
                rows.append([name, reference, fmt(a.inc), f"{a.band.upper()} {a.pol.upper()}",
                             fmt(dark.get("mean_C_to_limit_db")), fmt((dark.get("peak") or {}).get("C_db"))])
            self.page.images([compose(self.out / f"variations-{reference}.png", panels, 4, f"Variations about {reference}")])
        self.page.table(["case", "reference", "theta_i", "band pol", "C over s in [L, 600 m] (dB)", "peak C (dB)"], rows,
                        "S3: contrasts by band, polarization, incidence and orientation (each against its own twin)")
        self.summary["S3_variations"] = rows

    # ---- 5 specials
    def specials(self):
        names = ["fdr8s-u3-xvv30", "fdr7stop-u3-xvv30", "cross-u3-xvv30", "fdr9-u7-xvv30-az", "fdr8s5-u3-xvv30"]
        panels = []
        for name in names:
            a = self.analyses.get(name)
            if a is None or a.r is None:
                panels.append(placeholder(f"{name}: not available"))
                continue
            panels.append(panel(diverging(db(a.r)), a.mx, a.my, name, [f"r +-{R_SPAN_DB:g} dB"], overlays(a), fit_scale(len(a.mx), 300)))
        self.page.images([compose(self.out / "specials.png", panels, 3, "Turning, stopped, crossing, azimuth track")])
        self.guarded("D4", self.crossing)
        self.guarded("F3", self.stopped)
        self.guarded("frozen", self.frozen)

    def crossing(self):
        a = self.analyses.get("cross-u3-xvv30")
        if a is None or a.r is None or len(a.ships) < 2:
            self.page.text("D4: cross-u3-xvv30 not available.")
            return
        (s1, n1, a1), (s2, n2, a2) = a.frames
        h1, h2 = a.ships
        valid = ~a.hull
        core1 = valid & np.isfinite(a1) & (s1 >= 0) & (np.abs(n1) <= CORE * h1.sigma(a1))
        core2 = valid & np.isfinite(a2) & (s2 >= 0) & (np.abs(n2) <= CORE * h2.sigma(a2))
        overlap = core1 & core2
        rows = []
        if np.any(overlap):
            ages1, ages2 = a1[overlap], a2[overlap]
            c_overlap = float(db(a.ml[overlap].sum() / a.tml[overlap].sum()))
            o1 = core1 & ~core2 & (a1 >= ages1.min()) & (a1 <= ages1.max())
            o2 = core2 & ~core1 & (a2 >= ages2.min()) & (a2 <= ages2.max())
            c1 = float(db(a.ml[o1].sum() / a.tml[o1].sum())) if np.any(o1) else float("nan")
            c2 = float(db(a.ml[o2].sum() / a.tml[o2].sum())) if np.any(o2) else float("nan")
            host_c = float("nan")
            try:
                g = h1.gamma(float(np.mean(ages1)), 0.0) + h2.gamma(float(np.mean(ages2)), 0.0)
                comp = host().sigma(a.u10, a.band, a.inc, a.pol, phi_h(a.case), [0.0, float(host().modulus(g))])
                host_c = float(db(comp[1, 3] / comp[0, 3]))
            except Exception:  # noqa: BLE001
                pass
            rows = [["overlap (both cores)", c_overlap, f"{ages1.mean():.0f} / {ages2.mean():.0f}"],
                    ["9 m/s feeder core outside, same ages", c1, f"{ages1.min():.0f}-{ages1.max():.0f}"],
                    ["7 m/s feeder core outside, same ages", c2, f"{ages2.min():.0f}-{ages2.max():.0f}"],
                    ["host composite at E(Gamma1 + Gamma2), centerlines", host_c, ""]]
            self.summary["D4"] = {"overlap_db": c_overlap, "first_db": c1, "second_db": c2, "host_db": host_c,
                                  "films_add": bool(abs(c_overlap) >= max(abs(c1), abs(c2)))}
        self.page.table(["region", "C (dB)", "ages (s)"], rows, "D4 crossing (films add, |C_overlap| >= max of the two)")

    def stopped(self):
        a = self.analyses.get("fdr7stop-u3-xvv30")
        if a is None or a.r is None:
            self.page.text("F3: fdr7stop-u3-xvv30 not available.")
            return
        ship = a.ships[0]
        s, n, age = a.frames[0]
        box = ~a.hull & (s >= 0) & (s <= 2 * ship.B) & (np.abs(n) <= ship.B)
        aft = ~a.hull & (s >= ship.L) & (np.abs(n) <= CORE * ship.sigma(np.nan_to_num(age)))
        rows = [["stern box s in [0, 2B], |n| <= B", float(db(a.ml[box].sum() / a.tml[box].sum())) if np.any(box) else None],
                ["film wake core, s >= L", float(db(a.ml[aft].sum() / a.tml[aft].sum())) if np.any(aft) else None]]
        self.page.table(["region", "C (dB)"], rows, "F3 stopped feeder (the foam has decayed, no bright stern; the film wake remains)")
        self.summary["F3"] = rows

    def frozen(self):
        base, frozen = self.analyses.get("fdr8s5-u3-xvv30"), self.analyses.get("fdr8s5-u3-xvv30-frozen")
        if base is None or frozen is None:
            self.page.text("5.6: the 512^2 serpentine pair is not available.")
            return
        diff = db(frozen.ml / base.ml)
        ship = base.ships[0]
        s, n, age = base.frames[0]
        sigma_x = float(base.g["sigma_x_m"])
        foot = (s >= 0) & np.isfinite(age) & (np.abs(n) <= 6 * ship.sigma(np.nan_to_num(age)) + 3 * base.delta + 4 * sigma_x)
        rms = float(np.sqrt(np.mean(diff[foot] ** 2))) if np.any(foot) else float("nan")
        block = max(1, int(round(500.0 / (base.mx[1] - base.mx[0]))))
        values = []
        for i in range(0, diff.shape[0], block):
            for j in range(0, diff.shape[1], block):
                m = foot[i:i + block, j:j + block]
                if np.count_nonzero(m) > 0.25 * block * block:
                    values.append(db(frozen.ml[i:i + block, j:j + block][m].sum() / base.ml[i:i + block, j:j + block][m].sum()))
        rms_block = float(np.sqrt(np.mean(np.square(values)))) if values else float("nan")
        kel = self.run.vessel_record("fdr8s5-u3-xvv30-frozen", "kelvin_vessel", ship.mesh_id) or {}
        self.page.images([write_panel(self.out / "frozen-difference.png",
                                      panel(diverging(diff, 3.0), base.mx, base.my, "10 log10(frozen / per-pulse)",
                                            ["multilook, +-3 dB"], overlays(base), fit_scale(len(base.mx), 420)))])
        rows = [["rms over the footprint, multilook (dB)", rms, "speckle term up to ~1.5 dB"],
                ["rms over 500 m blocks (dB)", rms_block, f"{len(values)} blocks"],
                ["turn_total_deg", kel.get("turn_total_deg"), "the serpentine's turn over the aperture"],
                ["turn_net_deg", kel.get("turn_net_deg"), ""], ["speed_change", kel.get("speed_change"), "0"]]
        self.page.table(["quantity", "value", "reference"], rows, "Frozen against per-pulse (host reference: film term ~2.1 dB at 3 m/s)")
        self.summary["frozen"] = jsonable(rows)

    # ---- 6 film split and windows
    def film_and_windows(self):
        ref = self.analyses.get("fdr7-u3-xvv30")
        series, rows = [], []
        for name, label in (("fdr7-u3-xvv30", "phi_s 0.5 (core, 1024^2)"), ("fdr7-u3-xvv30-phis0", "phi_s 0"),
                            ("fdr7-u3-xvv30-phis1", "phi_s 1")):
            res = self.summary["cases"].get(name, {}).get("ships", [{}])[0]
            bins = (res.get("dark") or {}).get("bins") or []
            if not bins:
                continue
            s = [0.5 * (b["s_lo_m"] + b["s_hi_m"]) for b in bins]
            series.append((s, [b["C_db"] for b in bins], label, "markers"))
            for b in bins:
                rows.append([label, 0.5 * (b["s_lo_m"] + b["s_hi_m"]), b["age_s"], b["C_db"], b["se_db"], b.get("fit_fwhm_m"),
                             b.get("host_fwhm_m")])
        if series:
            self.page.images([line_plot(self.out / "phis-d1.png", series, "D5: core-band C(s) for phi_s 0, 0.5, 1",
                                        "s behind the stern (m)", "C (dB)", vlines=[(4.0 * 150.0, "U tau_b")])])
            self.page.table(["case", "s (m)", "age (s)", "C (dB)", "SE (dB)", "FWHM fit (m)", "FWHM host (m)"], rows,
                            "D5: phi_s = 1 delays the film (narrower, fainter young wake for s < U tau_b = 600 m)")
        # D3 fade plot
        pts, err, wrows = [], [], []
        for name in ("fdr7-u3-xvv30-age1800", "fdr7-u3-xvv30-age3600"):
            a = self.analyses.get(name)
            if a is None or a.r is None:
                continue
            ship = a.ships[0]
            s, n, age = a.frames[0]
            core = ~a.hull & np.isfinite(age) & (np.abs(n) <= CORE * ship.sigma(age))
            lo, hi = np.nanmin(s[core]), np.nanmax(s[core])
            sub = np.minimum(((s - lo) / (hi - lo) * SUB_BINS).astype(int), SUB_BINS - 1)
            c, se = jackknife([a.ml[core & (sub == k)].sum() for k in range(SUB_BINS)],
                              [a.tml[core & (sub == k)].sum() for k in range(SUB_BINS)])
            mean_age = float(np.nanmean(age[core]))
            host_c = self.guarded(f"{name} host", a.host_contrast, ship, mean_age)
            pts.append((mean_age, c))
            err.append((mean_age, c - se, c + se))
            target = min(HOST_D3_WINDOWS, key=lambda t: abs(t - mean_age))
            w0 = self.guarded("host window", w0_contrast, a, HOST_D3_WINDOWS[target])
            wrows.append([name, mean_age, c, se, host_c, w0, verdict(abs(c) <= abs(w0) if w0 is not None else None),
                          verdict(c < -3 * se) if target == 1800.0 else "-"])
            self.page.images([write_panel(self.out / f"{name}-ratio.png",
                                          panel(diverging(db(a.r)), a.mx, a.my, name, [f"r +-{R_SPAN_DB:g} dB"], overlays(a),
                                                fit_scale(len(a.mx), 300)))])
        self.page.table(["window", "mean age (s)", "C (dB)", "SE", "host C (dB)", "host history C (dB)", "|C| <= |C_host|", "C < 0 at 3 SE"],
                        wrows, "D3 (c): aft windows; host history: x = " + ", ".join(f"{x:g} at {t:.0f} s" for t, x in sorted(HOST_D3_WINDOWS.items())))
        series = []
        if ref is not None:
            res = self.summary["cases"].get("fdr7-u3-xvv30", {}).get("ships", [{}])[0]
            bins = (res.get("dark") or {}).get("bins") or []
            if bins:
                series.append(([b["age_s"] for b in bins], [b["C_db"] for b in bins], "in-scene bins", "markers"))
            ship = ref.ships[0]
            ages = np.geomspace(60.0, 12000.0, 60)
            try:
                series.append((ages, [ref.host_contrast(ship, float(t)) for t in ages], "host composite"))
            except Exception as error:  # noqa: BLE001
                self.page.error("D3 host curve", error)
        if pts:
            series.append(([p[0] for p in pts], [p[1] for p in pts], "aft windows", "markers"))
        td = None
        if ref is not None and ref.ships[0].film:
            td = ref.ships[0].film.get("T_D_s")
        if series:
            self.page.images([line_plot(self.out / "fade.png", series, "D3: contrast against age, the feeder at 7 m/s, U10 3, X VV 30",
                                        "age (s)", "C (dB)", vlines=[(float(td), "T_D")] if td else (), x_log=True,
                                        errors=[([e[0] for e in err], [e[1] for e in err], [e[2] for e in err])] if err else ())])
        self.summary["D3_windows"] = jsonable(wrows)

    # ---- 7 satellites
    def satellite_pairs(self):
        sources = json.loads((REFERENCE_IMAGERY / "sources.json").read_text())
        pairs = {
            "tsx-tings2019-fig10": ["fdr7-u7-xvv30", "fdr9-u7-xvv30"],
            "tsx-tings2021-fig3": ["fdr7-u3-xhh30", "fdr9-u7-xvv30-az"],
            "tsx-tings2021-fig4": ["fdr9-u3-xvv30", "fdr9-u7-xvv30-az", "cross-u3-xvv30"],
            "tsx-graziano2016-fig5a": ["fdr7-u7-xvv30"],
            "s1-graziano2017-fig7a": ["fdr7-u3-chh30"],
            "s1-graziano2021-fig3a": ["fdr7-u3-cvv30"],
            "s1-zhou2024-fig3": ["fdr7-u3-cvv30", "fdr7-u3-xvv30", "fdr7-u7-xvv30"],
        }
        target = self.out / "reference_imagery"
        target.mkdir(exist_ok=True)
        for image in sources["images"]:
            ident = image["id"]
            src = REFERENCE_IMAGERY / image["file"]
            copy = target / Path(image["file"]).name
            if src.exists() and not copy.exists():
                shutil.copy2(src, copy)
            caption = satellite_caption(image)
            panels = [self.guarded(f"satellite {ident} figure", reference_panel, src, ident, caption,
                                   figure_scale(image))] if src.exists() else \
                [placeholder(f"{ident}: figure missing")]
            for name in pairs.get(ident, []):
                a = self.analyses.get(name)
                if a is None:
                    panels.append(placeholder(f"{name}: not available"))
                    continue
                mid = float(np.nanmedian(db(a.ml)))
                panels.append(panel(gray(db(a.ml), mid - 15, mid + 10), a.mx, a.my, name, ["multilook sigma0, 500 m ruler"],
                                    (), fit_scale(len(a.mx), 300), ruler_m=500.0))
            composed = compose(self.out / f"satellite-{ident}.png", panels, 4,
                               f"{ident} (first panel) beside {', '.join(pairs.get(ident, []))}")
            self.page.text(f"Pair {ident} with {', '.join(pairs.get(ident, []))}. {caption} "
                           f"What it shows: {image['wake_features']} Modifications: {image['modifications']} "
                           "Qualitative.")
            self.page.images([composed, f"reference_imagery/{copy.name}" if copy.exists() else None])

    # ---- 8 limitations
    def limitations(self):
        items = [
            ("The slick-contrast gap: 4.2 dB held-out MAE, VV over-darkened, HH under-darkened", "D1 across HH and VV: fdr7-u3-xvv30 against fdr7-u3-xhh30 and -chh30"),
            ("The low-wind clean-model cutoff: T_D = 0 below about 2.4 m/s; clean VV -37 to -55 dB at 2.5-3.1 m/s", "the u3 cases at the edge"),
            ("The small clean non-Bragg share: contrasts too deep, more in VV", "D1, S2, F1"),
            ("Thin-ship amplitude: the Kelvin field is a thin-ship field scaled by a global 0.407, a fit on three hulls", "every Kelvin case"),
            ("beta0 = 0.10 and beta_foam = 0.90 are choices, not published stern values", "F2, F4"),
            ("Not modeled: narrow-V wakes, foam on Kelvin crests, near-wake turbulence, internal waves", "satellite pairs"),
            ("Band limit: Kelvin components above pi/delta are dropped (K4)", "K4 per case"),
            ("No ship echo in the wake-only images", "all but the close-up"),
        ]
        self.page.table(["limitation", "where it shows"], [list(i) for i in items])
        self.page.table(["cut by the GPU-time budget", "status"], [[c, "not run, not shown"] for c in BUDGET_CUTS])
        self.summary["limitations"] = [{"limitation": a, "where": b} for a, b in items]
        self.summary["budget_cuts"] = list(BUDGET_CUTS)

    # ---- 10 summary
    def hard_checks(self):
        run = self.run
        h5_cases = []
        for name in run.planned:
            if name not in run.cases:
                continue
            cfg = run.config(name)
            self.h1(name, cfg)
            if cfg["kind"] == "wake" and cfg["batch"] in ("1-core", "2-specials", "3-variations") \
                    and not name.startswith("fdr7stop"):
                h5_cases.append(name)
        self.h2()
        for name in run.planned:
            if name in run.cases and run.config(name)["kind"] == "calibration":
                self.h3(name)
        self.h4()
        for name in h5_cases:
            self.h5(name)
        self.h6()
        rows = [[c["id"], c["run"], fmt(c["measured"]) if not isinstance(c["measured"], str) else c["measured"], c["bound"],
                 verdict(c["pass"]), c["note"]] for c in self.checks]
        passed = sum(1 for c in self.checks if c["pass"] is True)
        failed = sum(1 for c in self.checks if c["pass"] is False)
        self.page.text(f"Hard checks: {passed} pass, {failed} fail, {len(self.checks) - passed - failed} not decided "
                       "(missing runs or not reported).")
        self.page.table(["check", "run", "measured", "bound", "verdict", "note"], rows, "H1-H6")
        self.summary["checks"] = jsonable(self.checks)

    def h1(self, name, cfg):
        run = self.run
        st = run.status.get(name)
        if st is None:
            return
        expected_refusal = bool((cfg.get("expect") or {}).get("refused"))
        if expected_refusal:
            return
        problems = []
        if st["code"] != 0:
            problems.append(f"exit {st['code']}")
        text = "\n".join(run.lines(name))
        for word in ("work_limit", "refused"):
            if word in text:
                problems.append(word)
        if st["code"] == 0:
            try:
                values = run.image(name)[0]
                if not np.all(np.isfinite(values)):
                    problems.append("non-finite pixels")
                if not np.any(values):
                    problems.append("all-zero image")
            except Exception as error:  # noqa: BLE001
                problems.append(str(error))
        components = (cfg["models"].get(w5.WAKE) or {}).get("params", {}).get("components", {})
        if cfg["kind"] == "wake" or (cfg["kind"] == "closeup" and w5.WAKE in cfg["models"]):
            for ship in cfg["ships"]:
                if components.get("kelvin") and not run.vessel_record(name, "kelvin_vessel", ship["mesh_id"]):
                    problems.append(f"no kelvin_vessel {ship['mesh_id']}")
                if any(components.get(k) for k in ("film", "bubbles", "foam")) and not run.vessel_record(name, "film_vessel", ship["mesh_id"]):
                    problems.append(f"no film_vessel {ship['mesh_id']}")
            if components.get("kelvin"):
                reserve = run.records(name, event="reserve_samples")
                if not reserve or "kelvin_horizon_s" not in reserve[-1] or "history_span_s" not in reserve[-1]:
                    problems.append("no reserve_samples kelvin_horizon_s / history_span_s")
        if cfg["kind"] == "closeup" and not run.records(name, SBR_LINE):
            problems.append("no scene_sbr record")
        nodes = elasticity_nodes(run, name)
        note = "E-axis node count: not reported by any clutter record" if nodes is None else f"E-axis nodes {nodes}"
        if nodes is not None and cfg["kind"] != "calibration":
            wake_bound = w5.WAKE in cfg["models"]
            if (wake_bound and not (2 <= nodes <= 64)) or (not wake_bound and nodes != 1):
                problems.append(f"E-axis nodes {nodes}")
        self.check("H1", name, "ok" if not problems else "; ".join(problems), "exact", not problems if st else None, note)

    def h2(self):
        a, b = "fdr8s5-u3-xvv30", "fdr8s5-u3-xvv30-repeat"
        if not (self.run.has_image(a) and self.run.has_image(b)):
            self.check("H2", f"{a} / -repeat", "not run", "bitwise", None)
            return
        files = []
        for name in (a, b):
            raw = self.run.cases[name]["directory"] / "image" / "raw"
            files.append(sorted(raw.glob("block-*-product-data.c64le"))[-1])
        same = files[0].read_bytes() == files[1].read_bytes()
        self.check("H2", f"{a} / -repeat", "identical" if same else "differ", "bitwise", same)

    def h3(self, name):
        cal = self.run.calibration(name) if self.run.ok(name) else None
        if cal is None:
            self.check("H3", name, "not run", "<= 0.2 dB; Delta/4; widths 5 %", None)
            return
        delta = float(self.run.config(name)["geometry"]["patch_spacing_m"])
        points = cal.get("points", [])
        offsets = [p.get("offset_m", float("nan")) for p in points]
        ok_spread = cal["spread_db"] <= H3_SPREAD_DB
        ok_offset = all(np.isfinite(o) and o <= delta / 4 for o in offsets)
        # Azimuth width: Delta (1 +- 0.05). Ground-range width: the point's geometric
        # width Delta sin(theta_SRP) / sin(theta_p) (1 +- 0.05).
        g = self.run.config(name)["geometry"]
        theta_c = math.atan2(math.hypot(*g["srp_m"][:2]), g["altitude_m"])
        az, rg = [], []
        for p in points:
            wa, wr = p.get("width_azimuth_m", np.nan), p.get("width_range_m", np.nan)
            theta = math.atan2(math.hypot(*p["position_m"]), g["altitude_m"]) if "position_m" in p else theta_c
            az.append(wa / delta - 1 if wa is not None else np.nan)
            rg.append(wr / (delta * math.sin(theta_c) / math.sin(theta)) - 1 if wr is not None else np.nan)
        ok_width = all(np.isfinite(v) and abs(v) <= 0.05 for v in az + rg)
        stored = []
        for p in points:
            theta = math.atan2(math.hypot(*p["position_m"]), g["altitude_m"]) if "position_m" in p else theta_c
            stored.append({"id": p.get("id"), "position_m": p.get("position_m"), "incidence_deg": math.degrees(theta),
                           "offset_m": p.get("offset_m"), "width_azimuth_m": p.get("width_azimuth_m"),
                           "predicted_azimuth_m": delta, "width_range_m": p.get("width_range_m"),
                           "predicted_range_m": delta * math.sin(theta_c) / math.sin(theta)})
        self.summary.setdefault("calibration_points", {})[name] = {"delta_m": delta, "K_c": cal["K"],
                                                                    "spread_db": cal["spread_db"], "points": stored}
        self.check("H3", name, f"spread {cal['spread_db']:.3f} dB; max offset {np.nanmax(offsets):.3f} m; "
                               f"azimuth width / Delta - 1 max {100 * np.nanmax(np.abs(az)):.1f} %; "
                               f"range width / geometric - 1 max {100 * np.nanmax(np.abs(rg)):.1f} %",
                   f"<= 0.2 dB; <= {delta / 4:g} m; 5 %; 5 %", ok_spread and ok_offset and ok_width,
                   f"K_c {cal['K']:.4g}")

    def h4(self):
        name = "fdr9-u3-xvv30-film"
        a = self.analyses.get(name)
        if a is None or a.r is None:
            self.check("H4", name, "not run", "<= 0.05 dB", None)
            return
        ship = a.ships[0]
        s, n, age = a.frames[0]
        sigma_x = float(a.g["sigma_x_m"])
        # distance to the track (straight: |n| for s >= 0, else the distance to the stern)
        dist = np.where(s >= 0, np.abs(n), np.hypot(s, n))
        foot = dist < 6 * ship.sigma(np.where(s >= 0, np.nan_to_num(age), 0.0)) + 3 * a.delta + 4 * sigma_x
        outside = ~foot & ~a.hull
        c = float(db(a.ml[outside].mean() / a.tml[outside].mean()))
        self.check("H4", name, c, "|.| <= 0.05 dB", abs(c) <= H4_BOUND_DB,
                   f"footprint {100 * np.mean(foot):.1f} % of the image")

    def h5(self, name):
        run = self.run
        cfg = run.config(name)
        if not run.ok(name):
            self.check("H5", name, "not run", "rules", None)
            return
        film_rule = w5.load_review()["film"]
        components = cfg["models"][w5.WAKE]["params"]["components"]
        for entry in cfg["ships"]:
            problems = []
            kel = run.vessel_record(name, "kelvin_vessel", entry["mesh_id"])
            film = run.vessel_record(name, "film_vessel", entry["mesh_id"])
            if components.get("kelvin"):
                if kel is None:
                    problems.append("no kelvin_vessel")
                else:
                    if abs(kel["length_m"] - entry["L_wl_m"]) > 0.01:
                        problems.append(f"length {kel['length_m']:.4f}")
                    fn = kel["speed_mps"] / math.sqrt(w5.GRAVITY * kel["length_m"])
                    if abs(kel["froude"] / fn - 1) > 1e-9:
                        problems.append(f"froude {kel['froude']:.6g} vs {fn:.6g}")
                    expected = entry.get("expected_warnings")
                    if expected is not None and sorted(kel.get("warnings", [])) != sorted(expected):
                        problems.append(f"warnings {kel.get('warnings')}")
                reserve = run.records(name, event="reserve_samples")
                if reserve and reserve[-1].get("kelvin_horizon_capped"):
                    problems.append("kelvin history capped")
            if any(components.get(k) for k in ("film", "bubbles", "foam")):
                if film is None:
                    problems.append("no film_vessel")
                else:
                    U, L, B = film["speed_mps"], film["length_m"], film["beam_m"]
                    rules = {"initial_width_m": float(film_rule["width_s0"]) * B,
                             "diffusivity_m2_s": float(film_rule["kappa_k"]) * U * B * B / L,
                             "entrainment_m_s": 0.0,
                             "film_lifetime_s": float(entry["overrides"].get("film_lifetime_s", film_rule["film_lifetime_s"])),
                             "bubble_lifetime_s": float(film_rule["bubble_lifetime_s"]),
                             "bubble_source_m": float(entry["bubble_source_m"]),
                             "foam_lifetime_s": min(2 * B / (U * math.log(10.0)), float(film_rule["foam_lifetime_cap_s"])) if U > 0 else float(film_rule["foam_lifetime_cap_s"]),
                             "foam_width_m": B / float(film_rule["foam_width_divisor"])}
                    for key, value in rules.items():
                        got = film.get(key)
                        if got is None or (abs(got - value) > 1e-12 * max(abs(value), 1e-300) and not (value == 0 and got == 0)):
                            problems.append(f"{key} {got} vs {value:.12g}")
                    if entry.get("straight") and "phi_s" not in entry and components.get("film"):
                        if abs(float(film["peak_film_x"]) - float(film_rule["peak_film_x"])) > 1e-6:
                            problems.append(f"peak_film_x {film['peak_film_x']}")
            self.check("H5", f"{name} mesh {entry['mesh_id']}", "ok" if not problems else "; ".join(problems), "H5 rules",
                       not problems)

    def h6(self):
        name = "near-refused"
        st = self.run.status.get(name)
        if st is None or name not in self.run.cases:
            self.check("H6", name, "not run", "refused, invalid_argument naming foam_void_fraction", None)
            return
        passed = self.run.passed(name)
        self.check("H6", name, f"exit {st['code']}, expected refusal: {passed}",
                   "nonzero runner exit and diagnostic naming foam_void_fraction", passed)

    def summary_tables(self):
        k_rows, d_rows, f_rows, s_rows = [], [], [], []
        for name, result in self.summary["cases"].items():
            for ship in result.get("ships", []):
                kv = ship.get("kelvin") or {}
                k1, k2, k3 = kv.get("K1") or {}, kv.get("K2") or {}, kv.get("K3") or {}
                diag = ship.get("diagnostics") or {}
                k1c = kv.get("K1_core") or {}
                k_rows.append([name, ship["mesh_id"], fmt(k1.get("alpha_deg")), verdict(k1.get("within")),
                               fmt(k1c.get("alpha_deg")), verdict(k1c.get("within")), fmt(k1.get("tolerance_deg")),
                               fmt(k2.get("lambda_m")), fmt(k2.get("lambda_T_m") or kv.get("lambda_T_m")), verdict(k2.get("within")),
                               " / ".join(f"{s[:1]} {fmt((k3.get(s) or {}).get('C_db'))}+-{fmt((k3.get(s) or {}).get('se_db'))}" for s in ("port", "starboard")),
                               fmt(diag.get("f_drop_at_band")), fmt(diag.get("T_K")), fmt(diag.get("T_H")), fmt(diag.get("tail"))])
                dark = ship.get("dark") or {}
                peak = dark.get("peak") or {}
                d_rows.append([name, ship["mesh_id"], fmt(peak.get("C_db")), fmt(peak.get("se_db")), fmt(peak.get("age_s")),
                               fmt(peak.get("host_C_db")), fmt(peak.get("fit_fwhm_m")), fmt(peak.get("host_fwhm_m")),
                               fmt(peak.get("film_fwhm_m")), fmt(diag.get("T_D")), fmt(dark.get("mean_C_to_limit_db"))])
                stern = ship.get("stern") or {}
                f_rows.append([name, ship["mesh_id"], fmt(stern.get("length_m")), fmt(stern.get("reference_2B_m")),
                               fmt(stern.get("host_length_m")), fmt(stern.get("peak_db"))])
                if peak:
                    s2 = self.guarded(f"S2 {name}", self.s2_row, name, ship["mesh_id"], peak)
                    if s2:
                        s_rows.append(s2)
        self.page.table(["case", "mesh", "K1 alpha (deg)", "K1", "K1 core-excluded alpha (deg)", "K1 core-excl.", "tol (deg)", "K2 lambda (m)", "lambda_T (m)", "K2", "K3 C+-SE (dB)",
                         "K4 f_drop", "K5 T_K (s)", "T_H (s)", "tail"], k_rows,
                        "Kelvin K1-K5 (19.47 deg; lambda_T = 2 pi U^2 / g; tail <= 0.5 %). K1 is reported both over the whole anomaly and with the dark-wake core excluded")
        self.page.table(["case", "mesh", "D1 peak C (dB)", "SE", "age (s)", "host C (dB)", "D2 FWHM fit (m)", "host FWHM (m)",
                         "film FWHM (m)", "T_D (s)", "C over [L, 600 m]"], d_rows,
                        "Dark wake D1-D3 (host C: the uncalibrated host composite at the age of the peak bin)")
        self.page.table(["case", "mesh", "F1 l1 (m)", "2B (m)", "host l1 (m)", "peak (dB)"], f_rows, "Bright stern F1 (RM02 O3: about 2B)")
        self.page.table(["case", "clean sigma0 (dB)", "damped sigma0 (dB)", "host clean (dB)", "host damped (dB)",
                         "host Bragg/spec/break shares (damped)"], s_rows, "S2 at the peak-contrast bin")
        s1 = self.guarded("S1", self.s1_rows)
        if s1:
            self.page.table(["twin", "mean sigma0 (dB)", "empirical (dB)", "model"], s1,
                            "S1: twin mean sigma0 against XMOD2 / CMOD5.N (a reference, not an expectation; U10 3 m/s and 60/80 deg at or outside their domains)")
        self.summary["tables"] = jsonable({"K": k_rows, "D": d_rows, "F": f_rows, "S2": s_rows, "S1": s1})

    def s2_row(self, name, mesh_id, peak):
        a = self.analyses.get(name)
        ship = next(s for s in a.ships if s.mesh_id == mesh_id)
        h = host()
        sig = float(ship.sigma(peak["age_s"]))
        e = float(np.mean(h.modulus(ship.gamma(peak["age_s"], np.linspace(-CORE * sig, CORE * sig, 41)))))
        comp = h.sigma(a.u10, a.band, a.inc, a.pol, phi_h(a.case), [0.0, e])
        shares = comp[1, :3] / comp[1, 3]
        return [name, fmt(float(db(peak["twin_sigma0"]))), fmt(float(db(peak["case_sigma0"]))), fmt(float(db(comp[0, 3]))),
                fmt(float(db(comp[1, 3]))), " / ".join(f"{100 * v:.0f} %" for v in shares)]

    def s1_rows(self):
        rows = []
        for name in self.run.planned:
            if name not in self.run.cases or self.run.config(name)["kind"] != "twin" or not self.run.has_image(name):
                continue
            cfg = self.run.config(name)
            ml, mx, my = self.run.multilook(name)
            g = cfg["geometry"]
            X, Y = np.meshgrid(mx, my)
            inc = np.degrees(np.arctan2(np.hypot(X, Y), g["altitude_m"]))
            look = np.arctan2(Y, X)
            azimuth = look - math.radians(cfg["sea_direction_deg"])
            emp = host().empirical(g["band"], cfg["polarization"], cfg["wind_speed_mps"], inc, azimuth)
            rows.append([name, float(db(ml.mean())), float(db(np.mean(emp))), "XMOD2" if g["band"] == "x" else "CMOD5.N"])
        return rows

    # ---- run tables
    def s8_tables(self):
        run = self.run
        rows = self.run_identity()
        self.page.table(["run", "family", "batch", "GPU s (all attempts)", "disk (MB)", "commit", "SDK (relative)"], rows,
                        "Runs as run: GPU time and disk per run, with the commit and SDK of the invocation that built it")
        fam = {}
        for r in rows:
            f = fam.setdefault(r[1], [0, 0.0, 0])
            f[0] += r[3]
            f[1] += r[4]
            f[2] += 1
        self.page.table(["family", "runs", "GPU s", "GPU min", "disk (MB)"],
                        [[k, v[2], v[0], v[0] / 60.0, v[1]] for k, v in sorted(fam.items())], "GPU time and disk per family")
        total = sum(v[1] for v in fam.values())
        review_mb = dir_mb(self.out)
        self.page.text(f"Disk: {total:.0f} MB in the run directories, {review_mb:.0f} MB in review/ (before this page's PNGs are counted).")
        self.summary["runs_as_run"] = [dict(zip(["run", "family", "batch", "gpu_s", "disk_mb", "commit", "sdk"], r)) for r in rows]
        self.summary["per_family"] = {k: {"runs": v[2], "gpu_s": v[0], "disk_mb": v[1]} for k, v in fam.items()}
        self.summary["disk_mb"] = {"runs": total, "review": review_mb}
        # the per-run H table
        matrix = {}
        for c in self.checks:
            key = c["run"].split(" mesh ")[0]
            cell = matrix.setdefault(key, {})
            prev = cell.get(c["id"])
            cell[c["id"]] = c["pass"] if prev is None else (prev and c["pass"]) if c["pass"] is not None else prev
        hrows = [[name] + [verdict(matrix[name].get(h)) if h in matrix[name] else "n/a" for h in ("H1", "H2", "H3", "H4", "H5", "H6")]
                 for name in run.planned if name in matrix]
        self.page.table(["run", "H1", "H2", "H3", "H4", "H5", "H6"], hrows, "Hard checks per run (n/a: the check does not apply)")
        self.summary["h_per_run"] = {r[0]: dict(zip(["H1", "H2", "H3", "H4", "H5", "H6"], r[1:])) for r in hrows}
        # D1 for every core hull, all bins with SE
        drows = []
        for key, label in CORE_CASES:
            for env in ("u3", "u7"):
                name = f"{key}-{env}-xvv30"
                bins = ((self.summary["cases"].get(name, {}).get("ships") or [{}])[0].get("dark") or {}).get("bins") or []
                drows += [[name, b["s_lo_m"], b["s_hi_m"], b["age_s"], b["C_db"], b["se_db"], b.get("host_C_db")] for b in bins]
        self.page.table(["case", "s from (m)", "s to (m)", "age (s)", "C (dB)", "SE (dB)", "host C (dB)"], drows,
                        "D1 for every core hull and wind, every bin (jackknife SE over 8 sub-bins)")
        self.summary["D1_core_bins"] = drows
        # matched bins across the band, pol and incidence variants and their X VV 30 references
        mrows = []
        for variant, reference in VARIANT_PAIRS:
            for start in MATCHED_BIN_STARTS_M:
                v, r = self.bin_at(variant, start), self.bin_at(reference, start)
                if v is None and r is None:
                    continue
                v, r = v or {}, r or {}
                mrows.append([variant, reference, f"{start:.0f}-{start + HULL_LENGTH_M:.0f}", v.get("age_s"), v.get("C_db"), v.get("se_db"),
                              v.get("fit_fwhm_m"), r.get("C_db"), r.get("se_db"), r.get("fit_fwhm_m"),
                              (v.get("C_db") - r.get("C_db")) if v.get("C_db") is not None and r.get("C_db") is not None else None])
        self.page.table(["variant", "X VV reference", "s bin (m)", "age (s)", "C (dB)", "SE", "D2 FWHM (m)", "ref C (dB)", "ref SE",
                         "ref D2 FWHM (m)", "C - ref C (dB)"], mrows,
                        "D1/D2 at matched bins: the band, polarization and incidence variants (512^2) against their full-size X VV 30 reference at the same s and age")
        self.summary["matched_bins"] = mrows
        # T_H, T_K and the tail per family
        trows = []
        for label, test in (("1024^2 and matched (full size)", lambda g: g["cells"][0] >= 1000), ("512^2", lambda g: g["cells"][0] == 512)):
            values = []
            for name in run.planned:
                if name not in run.cases or not run.ok(name):
                    continue
                cfg = run.config(name)
                if cfg["kind"] not in ("wake", "closeup") or not test(cfg["geometry"]):
                    continue
                reserve = run.records(name, event="reserve_samples")
                if reserve and reserve[-1].get("kelvin_horizon_s") is not None:
                    values.append((reserve[-1]["kelvin_horizon_s"], reserve[-1].get("kelvin_reach_s"), reserve[-1].get("kelvin_tail_fraction")))
            if values:
                th = [v[0] for v in values]
                tk = [v[1] for v in values if v[1] is not None]
                tail = [v[2] for v in values if v[2] is not None]
                trows.append([label, len(values), f"{min(th):.0f}-{max(th):.0f}", f"{min(tk):.0f}-{max(tk):.0f}" if tk else "-",
                              f"{min(tail):.4f}-{max(tail):.4f}" if tail else "-"])
        self.page.table(["runs", "count", "T_H (s)", "T_K (s)", "tail fraction"], trows, "K5 horizons by scene size")
        self.summary["horizons"] = trows

    def bin_at(self, name, start):
        bins = ((self.summary["cases"].get(name, {}).get("ships") or [{}])[0].get("dark") or {}).get("bins") or []
        found = [b for b in bins if abs(b["s_lo_m"] - start) < 1.0]
        return found[0] if found else None

    def run_identity(self):
        """Per run: family, batch, GPU seconds (all attempts), disk, and the commit and SDK of the
        run_review.sh invocation that built it (case.json built_utc against run.txt's starts)."""
        run = self.run
        invocations = []
        path = run.dir / "run.txt"
        if path.exists():
            current = None
            for line in path.read_text().splitlines():
                key, _, value = line.partition(": ")
                if key == "start":
                    current = {"start": value.strip()}
                    invocations.append(current)
                elif current is not None and key in ("commit", "sdk"):
                    current[key] = value.strip()
        rows = []
        for name in run.planned:
            if name not in run.cases:
                continue
            cfg = run.config(name)
            built = cfg.get("built_utc", "")
            owner = None
            for inv in invocations:
                if inv["start"] <= built:
                    owner = inv
            sdk = (owner or {}).get("sdk", "-")
            if sdk.startswith("/"):
                sdk = os.path.relpath(sdk, w5.ROOT)
            gpu = sum(a["seconds"] for a in run.attempts.get(name, []))
            rows.append([name, family(cfg), cfg["batch"], gpu, dir_mb(cfg["directory"]), (owner or {}).get("commit", "-")[:12], sdk])
        return rows

    # ---- output
    def write(self):
        (self.out / "summary.md").write_text(self.page.markdown())
        self.summary["page_sections"] = [t for t, _ in self.page.sections]
        (self.out / "summary.json").write_text(json.dumps(jsonable(self.summary), indent=1) + "\n")
        (self.out / "index.html").write_text(self.page.html(), encoding="utf-8")
        spec = importlib.util.spec_from_file_location("inline_page", w5.SEA_CLUTTER / "scripts" / "inline_page.py")
        inline = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(inline)
        inline.main(["inline_page.py", str(self.out / "index.html")])


# --- helpers used by the review -------------------------------------------------------------------------------


def satellite_caption(image) -> str:
    """The sources.json facts: sensor, band, polarization, incidence, wind and speed when stated,
    the ground scale, the citation and the license."""
    def stated(key):
        value = image.get(key)
        return "not stated" if value in (None, "") else str(value)
    return (f"{image['sensor']}; band {stated('band')}, pol {stated('polarization')}, incidence "
            f"{stated('incidence_deg') + ' deg' if image.get('incidence_deg') is not None else 'not stated'}, "
            f"wind {stated('wind_mps')}, ship speed {stated('ship_speed')}; figure scale "
            f"{image.get('pixel_spacing_m') or image.get('resolution_m') or 'not stated'}. "
            f"{image['citation']} {image['license']} ({image['license_url']}).")


def wrap(text, width):
    lines, line = [], ""
    for word in text.split():
        if line and len(line) + 1 + len(word) > width:
            lines.append(line)
            line = word
        else:
            line = f"{line} {word}" if line else word
    return lines + ([line] if line else [])


def figure_scale(image):
    """(m per stored-figure pixel, note) where sources.json states a pixel spacing, else None.
    The spacing applies to the SAR image as published; the stored figure was downscaled by the
    factor its `modifications` state. The ruler assumes the published figure shows the image at
    that spacing; for two-panel figures the first (left) value is used."""
    import re  # noqa: PLC0415

    spacing = image.get("pixel_spacing_m")
    if spacing is None:
        return None
    first = re.search(r"[0-9.]+", str(spacing))
    if not first:
        return None
    meters = float(first.group())
    mods = image.get("modifications", "")
    whole = re.search(r"from (\d+)x(\d+) to (\d+)x(\d+)", mods)
    box = re.search(r"box (\d+),(\d+),(\d+),(\d+).*?downscaled to (\d+)x(\d+)", mods)
    if whole:
        factor = float(whole.group(1)) / float(whole.group(3))
    elif box:
        factor = (float(box.group(3)) - float(box.group(1))) / float(box.group(5))
    else:
        factor = 1.0
    return meters * factor, f"ruler from the stated {spacing} m pixel spacing (left panel), x{factor:.2f} downscaling"


def reference_panel(path, ident, caption, scale=None, target=560):
    """A stored satellite figure, block-averaged to about `target` pixels wide, with its caption
    and, where a pixel spacing is stated, a 500 m ruler."""
    rgb = pngread.read_png(path)
    if rgb.shape[2] in (1, 2):
        rgb = np.repeat(rgb[..., :1], 3, axis=2)
    rgb = rgb[..., :3].astype(float)
    f = max(1, int(math.ceil(max(rgb.shape[1] / target, rgb.shape[0] / (1.6 * target)))))
    h, w = (rgb.shape[0] // f) * f, (rgb.shape[1] // f) * f
    small = rgb[:h, :w].reshape(h // f, f, w // f, f, 3).mean(axis=(1, 3)).astype(np.uint8)
    lines = wrap(caption, max(30, (small.shape[1] + 20) // 6 - 2))
    canvas = rp.Canvas(max(small.shape[1] + 20, 360), 40 + small.shape[0] + 12 * len(lines) + 16)
    canvas.text(10, 10, ident, rp.BLACK, 2)
    canvas.blit(small, 10, 34)
    if scale is not None:
        per_pixel = scale[0] * f
        ruler = 500.0
        while ruler / per_pixel > 0.6 * small.shape[1] and ruler > 10:
            ruler /= 5
        length = int(round(ruler / per_pixel))
        top = 34 + small.shape[0]
        canvas.fill_rect(12, top - 34, 20 + max(length, 70), top - 6, rp.WHITE)
        canvas.fill_rect(16, top - 13, 16 + length, top - 10, rp.BLACK)
        canvas.text(16, top - 30, f"{ruler:g} m", rp.BLACK, 2)
        lines = lines + wrap(scale[1], max(30, (small.shape[1] + 20) // 6 - 2))
        canvas = _taller(canvas, 44 + small.shape[0] + 12 * len(lines) + 16)
    for i, line in enumerate(lines):
        canvas.text(10, 44 + small.shape[0] + 12 * i, line, rp.TEXT_GRAY, 1)
    return canvas.pixels


def _taller(canvas, height):
    if canvas.height >= height:
        return canvas
    grown = rp.Canvas(canvas.width, height)
    grown.blit(canvas.pixels, 0, 0)
    return grown


def family(cfg) -> str:
    """The runtime family of a run."""
    if cfg["kind"] == "calibration":
        return "calibration"
    if cfg["kind"] == "closeup":
        return "near-* (scene_sbr)"
    return f"{cfg['geometry']['cells'][0]}^2"


def dir_mb(path) -> float:
    total = 0
    for root, _, files in os.walk(path):
        for f in files:
            try:
                total += os.path.getsize(os.path.join(root, f))
            except OSError:
                pass
    return total / 1e6


def placeholder(text):
    canvas = rp.Canvas(360, 120)
    canvas.text(10, 50, text[:44], rp.TEXT_GRAY, 2)
    return canvas.pixels


def overlays(a: Analysis):
    out = []
    for ship in a.ships:
        xs, ys = ship.outline()
        out.append((xs, ys, ORANGE, 2))
        length = float(np.hypot(np.ptp(a.mx), np.ptp(a.my)))
        tx, ty = ship.track_line(length)
        out.append((tx, ty, CYAN, 1))
        if ship.straight:
            s = np.array([0.0, length])
            for sign in (1, -1):
                p = ship.stern[None, :] - s[:, None] * ship.unit + sign * (s * TAN_KELVIN)[:, None] * ship.port
                out.append((p[:, 0], p[:, 1], YELLOW, 1))
    return out


def elasticity_nodes(run: Run, name):
    for record in reversed(run.records(name, CLUTTER_LINE)):
        for key, value in record.items():
            if "elasticity" in key and "node" in key:
                return int(value)
    return None


def diagnostics_row(run: Run, name, ship: Ship) -> dict:
    kel, film = ship.kelvin or {}, ship.film or {}
    reserve = (run.records(name, event="reserve_samples") or [{}])[-1]
    drop = kel.get("f_drop") or []
    f_band = None
    if drop:
        k = np.array([d[0] for d in drop], float)
        f = np.array([d[1] for d in drop], float)
        target = math.pi / float(run.config(name)["geometry"]["patch_spacing_m"])
        order = np.argsort(k)
        f_band = float(np.interp(math.log(target), np.log(k[order]), f[order]))
    transom = kel.get("transom") or {}
    return {"Fn": kel.get("froude"), "L/B": kel.get("length_beam"), "B/T": kel.get("beam_draft"), "rms": kel.get("rms_slope"),
            "max": kel.get("max_slope"), "bluff": kel.get("bluff_share"),
            "transom": f"{fmt(transom.get('froude'))} ({transom.get('regime')})" if transom else "-",
            "panels": kel.get("panels"), "dt": kel.get("time_step_s"), "R_w": kel.get("wave_resistance_n"),
            "f_drop_at_band": f_band, "T_K": reserve.get("kelvin_reach_s"), "T_H": reserve.get("kelvin_horizon_s"),
            "tail": reserve.get("kelvin_tail_fraction"), "history_span": reserve.get("history_span_s"),
            "T_D": film.get("T_D_s"), "peak_x": film.get("peak_film_x"), "fallback": film.get("chart_fallback_fraction"),
            "warnings": run.warnings(name, ship.mesh_id) or kel.get("warnings") or []}


def diag_table_row(d, mesh_id, hull, delta):
    d = d or {}
    span = d.get("history_span")
    return [str(mesh_id), hull, fmt(d.get("Fn")), fmt(d.get("L/B")), fmt(d.get("B/T")), fmt(d.get("rms")), fmt(d.get("max")),
            fmt(d.get("bluff")), d.get("transom") or "-", str(d.get("panels") or "-"), fmt(d.get("dt")), fmt(d.get("R_w")),
            fmt(d.get("f_drop_at_band")), fmt(d.get("T_K")), fmt(d.get("T_H")), fmt(d.get("tail")),
            f"{fmt(span[0])}..{fmt(span[1])}" if span else "-", fmt(d.get("T_D")), fmt(d.get("peak_x")),
            fmt(d.get("fallback")), "; ".join(d.get("warnings") or []) or "-"]


def w0_contrast(a: Analysis, x):
    """Host composite contrast at a uniform film coverage x (the host reference history)."""
    fc = host().fc
    e = float(host().modulus(x * fc.GAMMA_INF_MOL_M2))
    comp = host().sigma(a.u10, a.band, a.inc, a.pol, phi_h(a.case), [0.0, e])
    return float(db(comp[1, 3] / comp[0, 3]))


def main(argv) -> int:
    if len(argv) not in (2, 3):
        print(__doc__, file=sys.stderr)
        return 2
    run_dir = Path(argv[1]).resolve()
    if not run_dir.is_dir():
        print(f"{run_dir}: not a directory", file=sys.stderr)
        return 2
    out = Path(argv[2]).resolve() if len(argv) == 3 else run_dir / "review"
    out.mkdir(parents=True, exist_ok=True)
    review = Review(run_dir, out)
    review.build()
    errors = review.summary.get("errors", [])
    print(f"review: {out / 'index.html'}; {len(review.run.cases)} case directories, "
          f"{len(review.summary['missing'])} runs missing, {len(errors)} items not measured")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
