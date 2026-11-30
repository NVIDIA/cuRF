# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Build the ship-sea review from a run_review.sh run directory: the hard checks G1-G11, the
report-only quantities R1-R12, the images and plots, and the page.

    python make_review.py RUN_DIR [OUT_DIR]

Writes RUN_DIR/review/ (or OUT_DIR): summary.json (every check with measured value, bound and verdict, every
R quantity), summary.md (the same as tables), index.html (tables and images) and the PNGs.
Every expected value comes from review/reference/ss5_reference.json or from the closed-form
mappings of review/reference/ss5_reference.py applied to the pose runs' poses.

The image calibration and raster layer are sea-clutter-sar's (scripts/make_review.py there):
K(x) from the five-point calibration and sigma0 = |I|^2 R^4 / K(x). numpy and scipy only.
"""

from __future__ import annotations

import html
import importlib.util
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import yaml

HERE = Path(__file__).resolve().parent
EXAMPLE = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(EXAMPLE / "review" / "reference"))
import poses  # noqa: E402
import ss5  # noqa: E402
import ss5_reference as R  # noqa: E402  (FP64 references and the closed-form mappings)

_SPEC = importlib.util.spec_from_file_location(
    "sc5_review", ss5.ROOT / "examples/simulation/scenarios/maritime/sea-clutter-sar/scripts/make_review.py")
sc5 = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(sc5)  # load_image, response_scale, calibrate, gray, image_panel, multilook
rp, png = sc5.rp, sc5.png

C0 = 299792458.0
SBR_LINE = "complex_scene scene_sbr diagnostics "
CLUTTER_LINE = "sea_clutter ocean diagnostics "
SEAKEEPING_LINE = "curf.simulation.platform.seakeeping diagnostics"
CLUTTER_DB = (-35.0, 5.0)
SHIP_DB = (-30.0, 30.0)
DEFAULT_MAX_EXTENT_M = 2000.0  # scene_sbr surface_patch.max_extent_m default
# G6b is gated only where the no-hull dark region holds continuous clutter. Criterion: the
# median over mean of the no-hull intensity |I|^2 in the dark region (hull window x dark Y range).
# Fully developed speckle (exponential intensity) gives ln 2 = -1.6 dB, and K-distributed texture
# lowers it by a few dB (shape nu >= 1.5 as in sea-clutter-sar: >= -4 dB); a region lit only by
# a few discrete returns (breakers) has its median at their sidelobe floor, tens of dB below the
# mean.
CONTINUITY_MIN_DB = -10.0


def db(value):
    return 10 * math.log10(value) if value is not None and value > 0 else float("nan")


def fmt(value, digits=3):
    if value is None:
        return "-"
    if isinstance(value, (bool, np.bool_)):
        return "yes" if value else "no"
    if isinstance(value, (int, np.integer)):
        return f"{int(value):,}"
    if isinstance(value, float) and not math.isfinite(value):
        return "-"
    if isinstance(value, (float, np.floating)):
        v = float(value)
        return f"{v:.{digits}g}" if abs(v) < 1e-3 or abs(v) >= 1e5 else f"{v:.{digits}f}"
    return str(value)


def table(header, rows):
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(fmt(c) if not isinstance(c, str) else c for c in row) + " |" for row in rows]
    return "\n".join(lines)


# --- loading ----------------------------------------------------------------------------------------


class Review:
    def __init__(self, run_dir: Path, out: Path | None = None):
        self.dir = run_dir
        self.out = out or run_dir / "review"
        self.out.mkdir(parents=True, exist_ok=True)
        self.common = ss5.load_common()
        self.reference = ss5.load_reference()
        self.status = {}
        self.attempts = {}
        for line in (run_dir / "status.txt").read_text().splitlines():
            parts = line.split()
            if len(parts) >= 3:
                entry = {"code": int(parts[1]), "seconds": int(parts[2]),
                         "paths": None if len(parts) < 4 or parts[3] == "-" else int(parts[3])}
                if len(parts) >= 5:
                    self.attempts.setdefault(parts[0], []).append(entry)
                else:
                    self.status[parts[0]] = entry
        self.cases = {}
        for path in sorted(run_dir.glob("*/case.json")):
            if ".paths-" in path.parent.name or ".rows-" in path.parent.name:
                continue
            case = json.loads(path.read_text())
            case["directory"] = path.parent
            case["name"] = path.parent.name
            run = dict(case["run"])
            run["parts"] = tuple(run.get("parts") or ())
            case["spec"] = ss5.Run(**run)
            self.cases[path.parent.name] = case
        self.collections = json.loads((run_dir / "collections.json").read_text()) if (
            run_dir / "collections.json").exists() else {"groups": {}, "runs": {}, "evaluated": {}}
        self._images, self._histories, self._cal, self._hulls, self._triangles = {}, {}, {}, {}, {}
        self._poses, self._masks = {}, {}

    def ok(self, name) -> bool:
        return name in self.cases and self.status.get(name, {}).get("code") == 0

    # images and phase histories
    def image(self, name):
        if name not in self._images:
            self._images[name] = sc5.load_image(self.cases[name]["directory"])
        return self._images[name]

    def history(self, name):
        if name not in self._histories:
            raw = self.cases[name]["directory"] / "image" / "raw"
            blocks = sorted(raw.glob("block-*-signal-data.c64le"), key=lambda p: int(p.name.split("-")[1]))
            parts = []
            for path in blocks:
                meta = json.loads(path.with_name(path.name.replace("signal-data.c64le", "signal-metadata.json")).read_text())
                shape = meta["tensors"][0]["shape"]
                parts.append(np.fromfile(path, np.complex64).reshape(shape)[0])
            self._histories[name] = np.concatenate(parts).astype(np.complex128)
        return self._histories[name]

    def cal_names(self, name):
        case = self.cases[name]
        spec = case["spec"]
        if case["geometry"]["name"] == "standard":
            return f"cal5-{spec.grazing}", f"cal1-{spec.grazing}"
        group = case["geometry"]["name"].removeprefix("wide-")
        return f"cal5-{group}", f"cal1-{group}"

    def calibration(self, cal5):
        if cal5 not in self._cal:
            case = self.cases[cal5]
            geometry = case["geometry"]
            record = {"directory": case["directory"],
                      "geometry": dict(geometry, pixel_m=geometry["pixel_m"]),
                      "calibration_targets": ss5.calibration_targets(self.common, geometry, True)}
            self._cal[cal5] = sc5.calibrate(record)
        return self._cal[cal5]

    def sigma0(self, name, values=None):
        """sigma0 = |I|^2 R^4 / K(x) of a run's image (or of `values` on its grid)."""
        image, x, y = self.image(name)
        values = image if values is None else values
        geometry = self.cases[name]["geometry"]
        cal = self.calibration(self.cal_names(name)[0])
        xx, yy = np.meshgrid(x, y)
        slant = np.sqrt(xx ** 2 + yy ** 2 + geometry["altitude_m"] ** 2)
        scale = sc5.response_scale(xx, yy, geometry["altitude_m"], geometry["srp_m"])
        return np.abs(values) ** 2 * slant ** 4 / (cal["K"] * scale)

    # geometry
    def hull_points(self, ship):
        if ship not in self._hulls:
            self._hulls.update(poses.hull_point_sets(self.common, [ship]))
        return self._hulls[ship]

    def triangles(self, ship):
        if ship not in self._triangles:
            self._triangles[ship] = ss5.load_triangles(self.common["ships"]["meshes"][ship]["obj"])
        return self._triangles[ship]

    def ship_poses(self, name, times):
        """Each ship's pose at `times` (s after the SAR epoch): from the group's pose run when the
        run moves, else on its track."""
        spec = self.cases[name]["spec"]
        if spec.motion:
            pose_name = f"p-{spec.group}"
            if pose_name not in self._poses:
                self._poses[pose_name] = poses.pose_run_ships(self.cases[pose_name]["directory"], self.reference)
            return {s: poses.interpolate(p, times) for s, p in self._poses[pose_name].items()}
        return poses.track_poses(self.common, self.reference, spec, times)

    def sea_of_run(self, spec):
        return poses.sea_sigmas(spec.sea, spec.grazing) if spec.sea else None


def log_lines(directory: Path) -> list[str]:
    lines = []
    for log in ("stderr.log", "stdout.log"):
        path = directory / log
        if path.exists():
            lines += path.read_text(errors="replace").splitlines()
    return lines


def records(directory: Path, key: str) -> list[dict]:
    out = []
    for line in log_lines(directory):
        if key in line:
            text = line.split(key, 1)[1]
            if "{" in text:
                try:
                    out.append(json.loads(text[text.index("{"):]))
                except json.JSONDecodeError:
                    pass
    return out


def hidden(record: dict) -> int:
    """Hidden patch-rows of a clutter diagnostics line: masked + shadowed + undetermined."""
    return int(record.get("hull_masked", 0) + record.get("hull_shadowed", 0) + record.get("hull_undetermined", 0))


def check(rows, gid, run, measured, bound, passed, note=""):
    rows.append({"id": gid, "run": run, "measured": measured, "bound": bound,
                 "pass": None if passed is None else bool(passed), "note": note})


def ground(review, name):
    image, x, y = review.image(name)
    srp = review.cases[name]["geometry"]["srp_m"]
    return x - srp[0], y - srp[1]


def box_mask(review, name, box):
    gx, gy = ground(review, name)
    cols = (gx >= box["x_m"][0]) & (gx <= box["x_m"][1])
    rows = (gy >= box["y_m"][0]) & (gy <= box["y_m"][1])
    return np.outer(rows, cols)


def g10_box_of(review, name, sea_margin=None):
    case = review.cases[name]
    spec, geometry = case["spec"], case["geometry"]
    times = poses.aperture_times(geometry, 201)
    ships = review.ship_poses(name, times)
    hulls = {s: review.hull_points(s) for s in ships}
    sea = review.sea_of_run(spec) if (spec.sea_in_sbr if sea_margin is None else sea_margin) else None
    speed = ss5.ship_layout(review.common, review.reference, spec)[ss5.ships_of(spec)[0]]["speed_mps"]
    return poses.g10_box(ships, hulls, geometry, np.array(geometry["srp_m"]), sea,
                         int(review.common["scene_sbr"]["max_bounces"]), speed)


# --- RCS against time ----------------------------------------------------------------------------


def rcs(review, name):
    """sigma(t, f) = |S_ship|^2 / |S_cal1|^2 and its summaries."""
    s = review.history(name)
    cal = review.history(review.cal_names(name)[1])
    sigma = np.abs(s) ** 2 / np.abs(cal) ** 2
    n, m = sigma.shape
    wn, wm = np.hamming(n), np.hamming(m)
    weights = np.outer(wn ** 2, wm ** 2)
    band = sigma.mean(axis=1)
    center = sigma[:, m // 2]
    geometry = review.cases[name]["geometry"]
    times = np.arange(n) / geometry["prf_hz"]
    return {"sigma_w": float(np.sum(weights * sigma) / np.sum(weights)), "band": band, "center": center,
            "times": times}


def box_energy(review, name, box):
    image, x, y = review.image(name)
    s0 = review.sigma0(name)
    pixel = review.cases[name]["geometry"]["pixel_m"]
    return float(np.sum(s0[box_mask(review, name, box)]) * pixel * pixel)


# --- masks (G6, R7) -------------------------------------------------------------------------------


def posed_triangles(review, ship, pose: poses.ShipPose, row: int, srp) -> np.ndarray:
    tri = review.triangles(ship)
    lever = np.einsum("ij,nkj->nki", pose.rotation[row], tri - pose.cg_mesh)
    out = pose.cg[row] + lever
    out[..., 0] -= srp[0]
    out[..., 1] -= srp[1]
    return out


def masks_for(review, name, rows=33):
    """Per-row 1 m lattice counts (G6a) and the aperture-mean 0.5 m mask (G6b), the mid-aperture
    0.25 m mask (the Monte Carlo SD) for a hull clutter run; cached per pose source."""
    case = review.cases[name]
    spec, geometry = case["spec"], case["geometry"]
    key = (f"p-{spec.group}" if spec.motion else f"rest-{spec.scene}-{spec.grazing}", geometry["name"])
    if key in review._masks:
        return review._masks[key]
    count_rows = rows if spec.motion or spec.scene == "alongside" else 17
    times = poses.aperture_times(geometry, count_rows)
    ships = review.ship_poses(name, times)
    srp = np.array(geometry["srp_m"])
    radar = poses.platform_positions(geometry, times)
    half = 0.5 * float(review.common["patches"]["region_m"])
    n = int(2 * half)
    counts, fine_masks = [], []
    profile_origin, profile_pixel, profile_shape = (-520.0, -80.0), 0.5, (800, 2080)
    for row in range(times.size):
        u = radar[row] - srp
        u /= np.linalg.norm(u)
        tris = np.concatenate([posed_triangles(review, s, p, row, srp) for s, p in ships.items()])
        lattice = R.dark_mask(tris, u, (-half, -half), 1.0, (n, n))
        counts.append(int(lattice.sum()))
        fine_masks.append(R.dark_mask(tris, u, profile_origin, profile_pixel, profile_shape))
    mid = times.size // 2
    u = radar[mid] - srp
    u /= np.linalg.norm(u)
    tris = np.concatenate([posed_triangles(review, s, p, mid, srp) for s, p in ships.items()])
    sd_mask = R.dark_mask(tris, u, (-260.0, -260.0), 0.25, (2080, 2080))
    result = {"counts": np.array(counts), "mean_mask": np.mean(np.array(fine_masks, float), axis=0),
              "mid_mask": fine_masks[mid], "sd_mask": sd_mask, "profile_origin": profile_origin,
              "profile_pixel": profile_pixel, "ships": ships, "mid_row": mid}
    review._masks[key] = result
    return result


def kernel_key(spec):
    if spec.scene == "moored":
        return "swell-upwind-30deg"
    return f"{spec.sea}-{spec.heading}-{spec.grazing}deg"


def dark_regions(review, name, masks):
    """Window, regions and F-hat bracket of a hull clutter run (G6b): from ss5_reference.json for
    the feeder at rest, else the same rule on the run's own aperture-mean mask."""
    spec = review.cases[name]["spec"]
    kernel = review.reference["clutter_kernel"][kernel_key(spec)]
    ships = masks["ships"]
    mid = masks["mid_row"]
    windows, near = [], math.inf
    srp = review.cases[name]["geometry"]["srp_m"]
    for ship, pose in ships.items():
        p = ss5.particulars(review.reference, ship)
        x = pose.cg[mid, 0] - srp[0]
        windows.append((x - 0.5 * p["length_m"], x + 0.5 * p["length_m"]))
        near = min(near, pose.cg[mid, 1] - srp[1] - 0.5 * p["beam_m"])
    window = (min(w[0] for w in windows), max(w[1] for w in windows))
    if not spec.motion and spec.scene == "feeder":
        entry = review.reference["dark_profiles"][kernel_key(spec)]
        regions = {k: dict(v) for k, v in entry["regions"].items()}
        return window, regions, kernel, entry
    origin, pixel = masks["profile_origin"], masks["profile_pixel"]
    mean = masks["mean_mask"]
    ny, nx = mean.shape
    xs = origin[0] + (np.arange(nx) + 0.5) * pixel
    ys = origin[1] + (np.arange(ny) + 0.5) * pixel
    cols = (xs >= window[0]) & (xs <= window[1])
    dark_rows = np.nonzero(masks["mid_mask"][:, cols].any(axis=1))[0]
    far_end = float(ys[dark_rows].max())
    bounds = {"near": [near - 40.0, near - 8.0], "dark": [near - 8.0, far_end + 8.0],
              "far": [far_end + 16.0, far_end + 48.0]}
    source = masks["mid_mask"].astype(float) if spec.scene == "moored" else mean
    regions = {}
    for region, (low, high) in bounds.items():
        values = [1.0 - float(R.dark_profile(source, origin, pixel, window, np.array([low, high]),
                                              f * kernel["kernel_sigma_azimuth_m"],
                                              f * kernel["kernel_sigma_range_m"])[0]) for f in (0.5, 1.0, 2.0)]
        regions[region] = {"y_m": [low, high], "F_nominal": values[1], "F_min": min(values), "F_max": max(values)}
    bins = np.arange(near - 40.0, far_end + 56.0 + 1e-9, 8.0)
    profiles = [R.dark_profile(source, origin, pixel, window, bins, f * kernel["kernel_sigma_azimuth_m"],
                               f * kernel["kernel_sigma_range_m"]) for f in (0.5, 1.0, 2.0)]
    entry = {"bin_edges_y_m": bins.tolist(), "p_nominal": profiles[1].tolist(),
             "p_min": np.minimum.reduce(profiles).tolist(), "p_max": np.maximum.reduce(profiles).tolist()}
    return window, regions, kernel, entry


def region_energy(review, name, window, y_range):
    image, _, _ = review.image(name)
    gx, gy = ground(review, name)
    cols = (gx >= window[0]) & (gx <= window[1])
    rows = (gy >= y_range[0]) & (gy < y_range[1])
    return float(np.sum(np.abs(image[np.ix_(rows, cols)]) ** 2))


# --- motion (G8, G9, R5, R9) -------------------------------------------------------------------------


MOTION_CASE = {"ss3-up": "feeder-ss3-upwind", "ss3-cross": "feeder-ss3-crosswind",
               "ss5-up": "feeder-ss5-upwind", "ss5-cross": "feeder-ss5-crosswind"}


def motion_case(spec, ship):
    """The reference motion case of a ship of a run. The two feeders alongside are the one hull on
    the group ss3-30-up's sea, heading and speed."""
    del ship
    if spec.group == "m":
        return "moored-swell"
    if spec.group == "a":
        return "feeder-ss3-upwind"
    sea, _, heading = spec.group.split("-")
    return MOTION_CASE[f"{sea}-{heading}"]


def motion_record(pose: poses.ShipPose, common, record_rate):
    """Heave, roll, pitch on the 10 Hz record and their rates."""
    t = pose.times
    k = np.round((t - t[0]) * record_rate)
    on_grid = np.abs((t - t[0]) * record_rate - k) < 1e-6
    t, cg, rot = t[on_grid], pose.cg[on_grid], pose.rotation[on_grid]
    base = poses.yaw_matrix(float(common["ships"]["heading_rad"]))
    rel = np.einsum("ji,njk->nik", base, rot)
    heave = cg[:, 2] - pose.cg_mesh[2]
    roll = np.arctan2(rel[:, 2, 1], rel[:, 2, 2])
    pitch = -np.arcsin(np.clip(rel[:, 2, 0], -1, 1))
    series = {"heave": heave, "roll": roll, "pitch": pitch}
    step = 1.0 / record_rate
    out = {"times": t}
    for key, value in series.items():
        value = value - value.mean()
        rate = np.empty_like(value)
        rate[1:-1] = (value[2:] - value[:-2]) / (2 * step)
        rate[0], rate[-1] = rate[1], rate[-2]
        out[key] = value
        out[f"{key}_rate"] = rate - rate.mean()
    return out


def mean_period(series, step):
    spectrum = np.abs(np.fft.rfft(series)) ** 2
    omega = 2 * math.pi * np.fft.rfftfreq(series.size, step)
    spectrum, omega = spectrum[1:], omega[1:]
    return 2 * math.pi * spectrum.sum() / np.sum(omega * spectrum), omega, spectrum


def doppler_reference(review, name) -> list[dict]:
    """R6 reference per sub-aperture (4 quarters of the aperture): over the posed convex-hull
    points (pose run, or track), the RMS of the LOS velocity v_r = -u.(v + w x r) about its mean
    (motion; 2/lambda times it is the Doppler spread), the azimuth-extent term (V/R) RMS x of the
    points (a static hull's Doppler spread in SRP-referenced data), the sea term sigma_w sin psi for
    runs with the sea, and their quadrature sum, all in m/s."""
    case = review.cases[name]
    spec, geometry = case["spec"], case["geometry"]
    times = poses.aperture_times(geometry, 201)
    ships = review.ship_poses(name, times)
    radar = poses.platform_positions(geometry, times)
    sea = review.sea_of_run(spec) if spec.sea_in_sbr else None
    psi = math.radians(geometry["grazing_deg"])
    out = []
    for q in range(4):
        rows = slice(q * 50, (q + 1) * 50 + 1)
        v_all, x_all = [], []
        for ship, pose in ships.items():
            points = review.hull_points(ship)
            positions = pose.place(points, rows)
            velocities = pose.point_velocity(points, rows)
            u = radar[rows][:, None, :] - positions
            u /= np.linalg.norm(u, axis=2)[..., None]
            v_all.append((-np.sum(u * velocities, axis=2)).ravel())
            x_all.append((positions[..., 0] - geometry["srp_m"][0]).ravel())
        v, x = np.concatenate(v_all), np.concatenate(x_all)
        motion = float(np.sqrt(np.mean((v - v.mean()) ** 2)))
        extent = float(geometry["speed_mps"] / geometry["slant_range_m"] * np.sqrt(np.mean((x - x.mean()) ** 2)))
        sea_term = sea["sigma_w_mps"] * math.sin(psi) if sea else 0.0
        out.append({"motion_mps": motion, "extent_mps": extent, "sea_mps": sea_term,
                    "total_mps": math.sqrt(motion ** 2 + extent ** 2 + sea_term ** 2),
                    "motion_doppler_hz": 2.0 * motion / geometry["wavelength_m"]})
    return out


def deck_height(triangles: np.ndarray) -> float:
    """The main deck height of a mesh (z above the design waterline): the 0.25 m bin holding the
    most area of up-facing faces (normal z > 0.95) between 1 m and 20 m, as the area-weighted
    mean height of those faces (the feeder's hatch-cover tops: 3.62 m)."""
    cross = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    area = 0.5 * np.linalg.norm(cross, axis=1)
    nz = cross[:, 2] / np.maximum(2 * area, 1e-30)
    z = triangles[:, :, 2].mean(axis=1)
    keep = (nz > 0.95) & (z > 1.0) & (z < 20.0)
    edges = np.arange(1.0, 20.0 + 1e-9, 0.25)
    hist, _ = np.histogram(z[keep], edges, weights=area[keep])
    k = int(np.argmax(hist))
    in_bin = keep & (z >= edges[k]) & (z < edges[k + 1])
    return float(np.sum(area[in_bin] * z[in_bin]) / np.sum(area[in_bin]))


def slow_time_outside(review, name, box) -> dict:
    """G10, report-only: the share of the range-compressed ship energy (over cal1, Hamming in
    frequency and slow time, the full aperture) whose equivalent azimuth x = f_D lambda R / (2 V)
    lies outside the box's azimuth band. The Doppler axis spans the unambiguous azimuth extent X_u,
    so this also sees energy beyond the image. Range bins: the box's ground-range band in slant
    range (Y cos psi) +- 5 m."""
    geometry = review.cases[name]["geometry"]
    s = review.history(name) / review.history(review.cal_names(name)[1])
    n, m = s.shape
    pad = 1 << int(math.ceil(math.log2(4 * m)))
    profiles = np.fft.fftshift(np.fft.ifft(s * np.hamming(m)[None, :], pad, axis=1), axes=1)
    ranges = (np.arange(pad) - pad // 2) * C0 / (2 * pad * geometry["frequency_step_hz"])
    cos_psi = math.cos(math.radians(geometry["grazing_deg"]))
    keep = (ranges >= box["y_m"][0] * cos_psi - 5.0) & (ranges <= box["y_m"][1] * cos_psi + 5.0)
    spectrum = np.abs(np.fft.fftshift(np.fft.fft(profiles[:, keep] * np.hamming(n)[:, None], axis=0), axes=0)) ** 2
    power = spectrum.sum(axis=1)
    doppler = (np.arange(n) - n // 2) * geometry["prf_hz"] / n
    x = doppler * geometry["wavelength_m"] * geometry["slant_range_m"] / (2.0 * geometry["speed_mps"])
    outside = (x < box["x_m"][0]) | (x > box["x_m"][1])
    image, gx, _ = review.image(name)
    weights = (np.abs(image) ** 2).sum(axis=0)
    centroid_image = float(np.sum(weights * (gx - geometry["srp_m"][0])) / weights.sum())
    centroid_doppler = float(np.sum(power * x) / power.sum())
    return {"fraction": float(power[outside].sum() / power.sum()), "x_u_m": float(x[-1] - x[0]),
            "band_m": list(box["x_m"]), "centroid_doppler_m": centroid_doppler, "centroid_image_m": centroid_image}


# --- range-Doppler (R6) ------------------------------------------------------------------------------


def range_doppler(review, name, half_range_m):
    # Over cal1 (a unit point at the SRP, same collection): removes the waveform spectrum, so the
    # inverse FFT over frequency compresses range about the SRP.
    s = review.history(name) / review.history(review.cal_names(name)[1])
    geometry = review.cases[name]["geometry"]
    n, m = s.shape
    step = geometry["frequency_step_hz"]
    pad = 1 << int(math.ceil(math.log2(4 * m)))
    profiles = np.fft.fftshift(np.fft.ifft(s * np.hamming(m)[None, :], pad, axis=1), axes=1)
    ranges = (np.arange(pad) - pad // 2) * C0 / (2 * pad * step)
    keep = np.abs(ranges) <= half_range_m
    profiles, ranges = profiles[:, keep], ranges[keep]
    maps = []
    sub = n // 4
    for q in range(4):
        block = profiles[q * sub:(q + 1) * sub] * np.hamming(sub)[:, None]
        spectrum = np.fft.fftshift(np.fft.fft(block, axis=0), axes=0)
        doppler = (np.arange(sub) - sub // 2) * geometry["prf_hz"] / sub
        v = geometry["wavelength_m"] * doppler / 2.0
        power = np.abs(spectrum) ** 2
        weights = power.sum(axis=1)
        mean_v = float(np.sum(weights * v) / weights.sum())
        spread = float(math.sqrt(np.sum(weights * (v - mean_v) ** 2) / weights.sum()))
        maps.append({"power": power, "v": v, "spread_mps": spread})
    return ranges, maps


# --- rendering --------------------------------------------------------------------------------------


def downsample(values, fx, fy):
    ny, nx = (values.shape[0] // fy) * fy, (values.shape[1] // fx) * fx
    return values[:ny, :nx].reshape(ny // fy, fy, nx // fx, fx).mean(axis=(1, 3))


def render_sigma0(path, s0, title, lines, value_range, factor=1, box=None, gx=None, gy=None):
    if box is not None:
        cols = (gx >= box[0]) & (gx <= box[1])
        rows = (gy >= box[2]) & (gy <= box[3])
        s0 = s0[np.ix_(rows, cols)]
    fx = max(factor, int(math.ceil(s0.shape[1] / 1100)))
    width_m = s0.shape[1] * 0.5
    s0 = downsample(s0, fx, factor)
    rgb = sc5.gray(10 * np.log10(np.maximum(s0, 1e-12)), *value_range)
    sc5.image_panel(path, rgb, title, list(lines), width_m, value_range)


def render_signed(path, values, title, lines, gx, gy, box):
    cols = (gx >= box[0]) & (gx <= box[1])
    rows = (gy >= box[2]) & (gy <= box[3])
    v = values[np.ix_(rows, cols)]
    magnitude = np.clip((10 * np.log10(np.maximum(np.abs(v), 1e-12)) + 10.0) / 40.0, 0, 1)
    rgb = np.zeros(v.shape + (3,), np.uint8)
    positive = v > 0
    rgb[..., 0] = np.where(positive, 255 * magnitude, 0)
    rgb[..., 2] = np.where(~positive, 255 * magnitude, 0)
    rgb[..., 1] = (60 * magnitude).astype(np.uint8)
    canvas = rp.Canvas(rgb.shape[1] + 20, rgb.shape[0] + 32 + 18 * len(lines) + 40)
    canvas.text(10, 10, title, rp.BLACK, 2)
    for i, line in enumerate(lines):
        canvas.text(10, 32 + 18 * i, line, rp.TEXT_GRAY, 2)
    top = 32 + 18 * len(lines) + 10
    canvas.blit(rgb[::-1], 10, top)
    png.write_png(path, canvas.pixels)


def line_plot(path, series, title, x_label, y_label, vlines=(), y_range=None):
    canvas = rp.Canvas(860, 480)
    xs = np.concatenate([s[0] for s in series])
    ys = np.concatenate([s[1] for s in series])
    yr = y_range or rp.padded_range(ys)
    axes = rp.Axes(canvas, 110, 50, 720, 330, rp.padded_range(xs, margin=0.01), yr, title=title,
                   x_label=x_label, y_label=y_label)
    for i, (x, y, label) in enumerate(series):
        axes.plot(x, y, rp.SERIES_COLORS[i % len(rp.SERIES_COLORS)], 2, label)
    for value, label in vlines:
        axes.labeled_line(value, label, rp.SERIES_COLORS[6])
    axes.legend("rt")
    png.write_png(path, canvas.pixels)


def rd_panel(path, ranges, maps, title, lines):
    panels = []
    for item in maps:
        keep = np.abs(item["v"]) <= 4.0
        power = item["power"][keep]
        ky = max(1, int(math.ceil(power.shape[0] / 300)))
        kx = max(1, int(math.ceil(power.shape[1] / 360)))
        power = downsample(power, kx, ky)
        p = 10 * np.log10(np.maximum(power, 1e-30))
        top = p.max()
        rgb = sc5.heat(p, top - 40.0, top)
        zoom_y = max(1, 260 // rgb.shape[0])
        zoom_x = max(1, 260 // rgb.shape[1])
        panels.append(np.repeat(np.repeat(rgb, zoom_y, axis=0), zoom_x, axis=1))
    height = max(p.shape[0] for p in panels)
    gap = 12
    width = sum(p.shape[1] for p in panels) + gap * (len(panels) - 1)
    canvas = rp.Canvas(width + 20, height + 32 + 18 * len(lines) + 40)
    canvas.text(10, 10, title, rp.BLACK, 2)
    for i, line in enumerate(lines):
        canvas.text(10, 32 + 18 * i, line, rp.TEXT_GRAY, 2)
    x0 = 10
    top = 32 + 18 * len(lines) + 10
    for rgb in panels:
        canvas.blit(rgb[::-1], x0, top)
        x0 += rgb.shape[1] + gap
    canvas.text(10, top + height + 8, f"each panel: slant range offset -> ({ranges[0]:.0f}..{ranges[-1]:.0f} m), "
                "radial velocity up (-4..4 m/s), 40 dB", rp.TEXT_GRAY, 2)
    png.write_png(path, canvas.pixels)


# --- the checks -----------------------------------------------------------------------------------


def g1(review, rows):
    """Integrity of every run."""
    groups = {}
    for name, case in review.cases.items():
        spec = case["spec"]
        problems = []
        status = review.status.get(name)
        if status is None or status["code"] != 0:
            problems.append(f"exit {None if status is None else status['code']}")
            check(rows, "G1", name, "; ".join(problems), "exact", False)
            continue
        d = case["directory"]
        if spec.kind == "pose":
            data = np.load(d / "poses.npz")
            if not np.all(np.isfinite(data["positions"])):
                problems.append("pose not finite")
            mine = case["model_blocks"]
            groups[spec.group] = mine
        else:
            image, _, _ = review.image(name)
            if not np.all(np.isfinite(image)) or not np.any(image):
                problems.append("image not finite or all zero")
            history = review.history(name)
            if not np.all(np.isfinite(history)) or not np.any(history):
                problems.append("phase history not finite or all zero")
        if spec.kind in ("ship", "combined"):
            sbr = records(d, SBR_LINE)
            expected = len(ss5.ships_of(spec)) if spec.separate else 1
            if len(sbr) != expected:
                problems.append(f"{len(sbr)} scene_sbr records (expected {expected})")
            pulses = np.arange(case["geometry"]["pulses"]) / case["geometry"]["prf_hz"]
            for record in sbr:
                if spec.sea_in_sbr:
                    if not record.get("candidates_with_surface", 0) > 0:
                        problems.append("candidates_with_surface missing or 0")
                elif "candidates_with_surface" in record and record["candidates_with_surface"] != 0:
                    problems.append("candidates_with_surface > 0 without a sea")
                limit_m = max_extent_of(case)
                for patch in record.get("surface_patches", []):
                    sides = (patch["x_m"][1] - patch["x_m"][0], patch["y_m"][1] - patch["y_m"][0])
                    if max(sides) > limit_m:
                        problems.append(f"sea patch side {max(sides):.1f} m > {limit_m:.0f} m")
                anchors = record.get("anchors", [])
                limit = record.get("anchor_max_s", 0.0)
                if limit and len(anchors) > 1:
                    a = np.array(anchors)
                    gaps = np.diff(pulses[a])
                    far = np.diff(a) > 1
                    if np.any(gaps[far] > limit * (1 + 1e-9)):
                        problems.append(f"anchor gap {gaps[far].max():.4f} s > {limit:.4f} s")
            if name == "a-ss" and not (sbr and sbr[0].get("candidates_across_meshes", 0) > 0):
                problems.append("no candidates across meshes")
        if spec.motion and spec.kind != "pose" and not any(SEAKEEPING_LINE in line for line in log_lines(d)):
            problems.append("no seakeeping diagnostics line")
        if spec.kind in ("clutter", "combined") and spec.hulls:
            clutter = records(d, CLUTTER_LINE)
            total = sum(hidden(r) for r in clutter)
            if total <= 0:
                problems.append("no masked or shadowed patch-rows")
        note = ""
        if spec.kind in ("ship", "combined") and not spec.sea_in_sbr:
            sbr = records(d, SBR_LINE)
            if sbr and "candidates_with_surface" in sbr[0]:
                note = "candidates_with_surface 0 without a sea (accepted)"
        check(rows, "G1", name, "; ".join(problems) or "clean", "exact", not problems, note)
    # Pose-run blocks against the SAR runs of the group.
    for name, case in review.cases.items():
        spec = case["spec"]
        if spec.kind == "pose" or spec.group not in groups:
            continue
        pose_blocks = groups[spec.group]
        mismatch = [k for k, v in case["model_blocks"].items() if k in pose_blocks and pose_blocks[k] != v]
        missing = [k for k in case["model_blocks"] if k not in pose_blocks]
        if mismatch or missing:
            check(rows, "G1", f"p-{spec.group} vs {name}", f"blocks differ: {mismatch + missing}", "identical", False)
    for group in groups:
        check(rows, "G1", f"p-{group} blocks", "sea, track and seakeeping blocks identical to every SAR run of "
              "the group", "identical", not any(r["run"].startswith(f"p-{group} vs") for r in rows))


def max_extent_of(case) -> float:
    """surface_patch.max_extent_m of the run's scene_sbr mechanisms (pipeline.yaml), else the default."""
    pipeline = yaml.safe_load((case["directory"] / "pipeline.yaml").read_text())
    limits = [float(m.get("params", {}).get("surface_patch", {}).get("max_extent_m", DEFAULT_MAX_EXTENT_M))
              for m in pipeline["models"].values() if m.get("type") == "curf.complex_scene.scene_sbr"]
    return min(limits) if limits else DEFAULT_MAX_EXTENT_M


def same_files(a: Path, b: Path, pattern: str) -> tuple[bool, int]:
    fa = sorted(p.name for p in (a / "image/raw").glob(pattern))
    fb = sorted(p.name for p in (b / "image/raw").glob(pattern))
    if fa != fb or not fa:
        return False, 0
    return all((a / "image/raw" / f).read_bytes() == (b / "image/raw" / f).read_bytes() for f in fa), len(fa)


def g2(review, rows):
    for name in ("t-ss3-30-up-both-repeat", "c-ss3-30-up-moving-repeat"):
        original = review.cases.get(name, {}).get("spec").repeat_of if name in review.cases else None
        if not (review.ok(name) and original and review.ok(original)):
            check(rows, "G2", name, "missing", "bitwise", False)
            continue
        a, b = review.cases[name]["directory"], review.cases[original]["directory"]
        image_same, n_image = same_files(a, b, "block-*-product-data.c64le")
        signal_same, n_signal = same_files(a, b, "block-*-signal-data.c64le")
        check(rows, "G2", name, f"image {'identical' if image_same else 'DIFFERS'}, phase history "
              f"{'identical' if signal_same else 'DIFFERS'} ({n_signal} blocks)", "bitwise", image_same and signal_same)


def g3(review, rows):
    name = "t-ss3-30-up-both-combined"
    spec = review.cases.get(name, {}).get("spec") if name in review.cases else None
    if not spec or not all(review.ok(n) for n in (name, *spec.parts)):
        check(rows, "G3", name, "missing", "<= 1e-8", False)
        return
    comb = review.image(name)[0]
    total = review.image(spec.parts[0])[0] + review.image(spec.parts[1])[0]
    ratio = float(np.sum(np.abs(comb - total) ** 2) / np.sum(np.abs(comb) ** 2))
    check(rows, "G3", name, ratio, "<= 1e-8", ratio <= 1e-8)


def g4(review, rows, clutter_medians):
    out = {}
    for name, case in review.cases.items():
        spec = case["spec"]
        if spec.kind != "cal5" or not review.ok(name):
            continue
        cal = review.calibration(name)
        image, x, y = review.image(name)
        geometry = case["geometry"]
        pixel = geometry["pixel_m"]
        targets = ss5.calibration_targets(review.common, geometry, True)
        offsets, widths_x, widths_y = [], [], []
        for target in targets:
            tx, ty = target["position_m"][:2]
            ix, iy = int(np.argmin(np.abs(x - tx))), int(np.argmin(np.abs(y - ty)))
            chip = image[iy - 32:iy + 32, ix - 32:ix + 32]
            up = 8
            # Center the chip's band before zero-padding: the image spectrum of a point is offset
            # (and may wrap), and padding through the band would distort the upsampled response.
            spectrum = np.fft.fft2(chip)
            energy = np.abs(spectrum) ** 2
            phase = np.exp(2j * np.pi * np.arange(64) / 64)
            ky0 = int(round(np.angle(np.sum(energy.sum(axis=1) * phase)) * 64 / (2 * np.pi))) % 64
            kx0 = int(round(np.angle(np.sum(energy.sum(axis=0) * phase)) * 64 / (2 * np.pi))) % 64
            spectrum = np.roll(spectrum, (32 - ky0, 32 - kx0), axis=(0, 1))
            padded = np.zeros((64 * up, 64 * up), complex)
            padded[(64 * up - 64) // 2:(64 * up + 64) // 2, (64 * up - 64) // 2:(64 * up + 64) // 2] = spectrum
            fine = np.abs(np.fft.ifft2(np.fft.ifftshift(padded))) ** 2
            py, px = np.unravel_index(np.argmax(fine), fine.shape)

            def vertex(cut, k):  # parabolic peak position (samples) of a cut around its maximum
                a, b, c = np.log(cut[k - 1]), np.log(cut[k]), np.log(cut[k + 1])
                return k + 0.5 * (a - c) / (a - 2 * b + c)
            fx = x[ix - 32] + vertex(fine[py, :], px) * pixel / up
            fy = y[iy - 32] + vertex(fine[:, px], py) * pixel / up
            offsets.append(math.hypot(fx - tx, fy - ty))
            peak = fine[py, px]

            def width(cut):  # -3 dB width with linear interpolation of both crossings
                half_power = 0.5 * peak
                k = int(np.argmax(cut))
                left = k
                while left > 0 and cut[left - 1] >= half_power:
                    left -= 1
                right = k
                while right < cut.size - 1 and cut[right + 1] >= half_power:
                    right += 1
                lo = left - (cut[left] - half_power) / (cut[left] - cut[left - 1])
                hi = right + (cut[right] - half_power) / (cut[right] - cut[right + 1])
                return (hi - lo) * pixel / up
            widths_x.append(width(fine[py, :]))
            widths_y.append(width(fine[:, px]))
        s0 = review.sigma0(name)
        gx, gy = np.meshgrid(x, y)
        far = np.ones(s0.shape, bool)
        for target in targets:
            far &= np.hypot(gx - target["position_m"][0], gy - target["position_m"][1]) > 60.0
        floor = float(np.mean(s0[far]))
        reference = clutter_medians.get(geometry["name"] if geometry["name"] != "standard" else spec.grazing)
        floor_db = db(floor) - db(reference) if reference else float("nan")
        out[name] = {"K": cal["K"], "spread_db": cal["spread_db"], "offsets_m": offsets, "widths_az_m": widths_x,
                     "widths_rg_m": widths_y, "floor_sigma0": floor, "floor_vs_clutter_db": floor_db}
        check(rows, "G4", f"{name} K_c spread", cal["spread_db"], "<= 0.2 dB", cal["spread_db"] <= 0.2)
        check(rows, "G4", f"{name} peak offset", max(offsets), "<= 0.25 m", max(offsets) <= 0.25)
        worst = max(abs(w - 1.0) for w in widths_x + widths_y)
        check(rows, "G4", f"{name} -3 dB widths", f"az {min(widths_x):.3f}..{max(widths_x):.3f}, rg "
              f"{min(widths_y):.3f}..{max(widths_y):.3f} m", "1.00 +- 0.05 m", worst <= 0.05)
        if math.isfinite(floor_db):
            check(rows, "G4", f"{name} floor", floor_db, "<= -20 dB vs lowest no-hull median", floor_db <= -20.0)
        else:
            check(rows, "G4", f"{name} floor", "no no-hull clutter median in this collection",
                  "<= -20 dB vs lowest no-hull median", False)
    return out


def main() -> int:
    started = time.time()
    review = Review(Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve() if len(sys.argv) > 2 else None)
    rows, report = [], {}
    names = review.cases
    print(f"{len(names)} runs", flush=True)

    # Medians of the no-hull clutter images (G4 floor, R1).
    medians, r1 = {}, []
    for name, case in names.items():
        spec = case["spec"]
        if spec.kind == "clutter" and not spec.hulls and review.ok(name) and review.ok(review.cal_names(name)[0]):
            s0 = review.sigma0(name)
            key = case["geometry"]["name"] if case["geometry"]["name"] != "standard" else spec.grazing
            median = float(np.median(s0))
            medians[key] = min(medians.get(key, math.inf), median)
            r1.append({"run": name, "polarization": spec.polarization, "incidence_deg": 90 - spec.grazing,
                       "mean_sigma0_db": db(float(s0.mean())), "median_sigma0_db": db(median),
                       "xmod2": "n/a (XMOD2 domain 20-45 deg incidence)"})
    report["R1"] = r1
    g1(review, rows)
    g2(review, rows)
    g3(review, rows)
    report["G4"] = g4(review, rows, medians)
    print("G1-G4 done", flush=True)

    # G5, R2, R3, G10, G11, R5, R6 (ship runs)
    rcs_table, boxes, energies = {}, {}, {}
    for name, case in names.items():
        spec = case["spec"]
        if spec.kind not in ("ship",) or not review.ok(name):
            continue
        cal5, cal1 = review.cal_names(name)
        if not (review.ok(cal5) and review.ok(cal1)):
            continue
        r = rcs(review, name)
        box = g10_box_of(review, name)
        boxes[name] = box
        e_box = box_energy(review, name, box)
        ratio = db(e_box / r["sigma_w"])
        check(rows, "G5", name, ratio, "abs <= 0.5 dB", abs(ratio) <= 0.5)
        image = review.image(name)[0]
        inside = float(np.sum(np.abs(image[box_mask(review, name, box)]) ** 2) / np.sum(np.abs(image) ** 2))
        gx, gy = ground(review, name)
        # A box that spans (nearly) the whole image in azimuth cannot test azimuth containment.
        spanned = float(np.mean((gx >= box["x_m"][0]) & (gx <= box["x_m"][1])))
        covers = spanned >= 0.95
        check(rows, "G10", name, inside, ">= 0.99", inside >= 0.99,
              f"box X {box['x_m'][0]:.0f}..{box['x_m'][1]:.0f} m, Y {box['y_m'][0]:.0f}..{box['y_m'][1]:.0f} m"
              + (f"; box ⊇ image in azimuth ({100 * spanned:.0f} % of its width): azimuth containment untested"
                 if covers else ""))
        energies[name] = e_box
        rcs_table[name] = {"sigma_w_dbsm": db(r["sigma_w"]), "e_box_dbsm": db(e_box),
                           "band_mean_dbsm": db(float(r["band"].mean())),
                           "band_sd_over_mean": float(r["band"].std() / r["band"].mean()),
                           "band_min_dbsm": db(float(r["band"].min())), "band_max_dbsm": db(float(r["band"].max())),
                           "center_mean_dbsm": db(float(r["center"].mean())),
                           "center_sd_over_mean": float(r["center"].std() / r["center"].mean()),
                           "center_min_dbsm": db(float(r["center"].min())),
                           "center_max_dbsm": db(float(r["center"].max()))}
        rcs_table[name]["_series"] = r
        rcs_table[name]["box_covers_image_azimuth"] = covers
        if spec.sea_in_sbr:
            rcs_table[name]["slow_time_outside"] = slow_time_outside(review, name, box)
        # Azimuth spread of the ship image (R5).
        gx, gy = ground(review, name)
        power = np.abs(image) ** 2 * box_mask(review, name, box)
        wx = power.sum(axis=0)
        mean_x = float(np.sum(wx * gx) / wx.sum())
        rcs_table[name]["azimuth_rms_m"] = float(math.sqrt(np.sum(wx * (gx - mean_x) ** 2) / wx.sum()))
    print("G5/G10 done", flush=True)

    # G11: the hull-sea increment at 10 deg.
    for name in ["t-ss3-10-up-mp", "t-ss3-10-cross-mp", "t-ss5-10-up-mp", "t-ss5-10-cross-mp", "t-ss3-10-up-mp-vv"]:
        none = "t-10-none-vv" if name.endswith("-vv") else "t-10-none"
        if not (review.ok(name) and review.ok(none) and name in boxes):
            check(rows, "G11", name, "missing", ">= 0.70", False)
            continue
        spec = names[name]["spec"]
        increment = np.maximum(np.abs(review.image(name)[0]) ** 2 - np.abs(review.image(none)[0]) ** 2, 0.0)
        gx, gy = ground(review, name)
        box = boxes[name]
        cols = (gx >= box["x_m"][0]) & (gx <= box["x_m"][1])
        times = poses.aperture_times(names[name]["geometry"], 9)
        ships = review.ship_poses(name, times)
        points = review.hull_points("feeder")
        posed = ships["feeder"].place(points)
        above = posed[..., 2] >= 0.0
        y = posed[..., 1] - names[name]["geometry"]["srp_m"][1]
        sea = review.sea_of_run(spec)
        margin = 3.0 + 4.0 * sea["sigma_eta_m"] / math.tan(math.radians(spec.grazing))
        band = (float(y[above].min()) - margin, float(y[above].max()) + margin)
        in_band = (gy >= band[0]) & (gy <= band[1])
        total = float(increment[:, cols].sum())
        share = float(increment[np.ix_(in_band, cols)].sum() / total) if total > 0 else float("nan")
        check(rows, "G11", name, share, ">= 0.70", share >= 0.70, f"band Y {band[0]:.1f}..{band[1]:.1f} m")
    print("G11 done", flush=True)

    # G6a, G6b, G7 (hull clutter runs), R7 profiles.
    profiles, continuity = {}, {}
    for name, case in names.items():
        spec = case["spec"]
        if spec.kind != "clutter" or not spec.hulls or not review.ok(name) or name.endswith("-repeat"):
            continue
        masks = masks_for(review, name)
        n_pred = float(masks["counts"].mean()) * case["geometry"]["pulses"]
        clutter = records(case["directory"], CLUTTER_LINE)
        n = sum(hidden(r) for r in clutter)
        split = {k: sum(r.get(k, 0) for r in clutter) for k in ("hull_masked", "hull_shadowed", "hull_undetermined")}
        per_row = float(masks["counts"].mean())
        if not spec.motion and spec.scene == "feeder":
            mc = review.reference["patch_counts"][f"{spec.grazing}deg"][f"{spec.sea}-{spec.heading}"]
            sd = mc["sd"]
        else:
            sea = R.sea_of(spec.sea, -90.0 if spec.heading == "upwind" else 0.0)
            mc = R.count_sd_monte_carlo(masks["sd_mask"], (-260.0, -260.0), 0.25, sea, spec.grazing, 100,
                                        7100 + len(profiles))
            sd = mc["sd"]
        tolerance = 4.0 * sd / per_row + 0.02
        ratio = n / n_pred - 1.0 if n_pred > 0 else float("nan")
        check(rows, "G6a", name, f"N/N_pred - 1 = {ratio:+.4f} (N {n:,}, N_pred {n_pred:,.0f})",
              f"abs <= {tolerance:.3f}", abs(ratio) <= tolerance,
              f"per-row lattice count {per_row:.0f}, SD {sd:.1f}; masked {split['hull_masked']:,}, shadowed "
              f"{split['hull_shadowed']:,}, undetermined {split['hull_undetermined']:,}"
              + (" (split report-only)" if split["hull_undetermined"] else ""))
        nohull = (f"c-{spec.group}-nohull-wide" if case["geometry"]["name"] != "standard"
                  else ("c-ss3-10-up-nohull-vv" if name.endswith("-vv") else f"c-{spec.group}-nohull"))
        if not review.ok(nohull):
            check(rows, "G6b/G7", name, f"missing {nohull}", "", False)
            continue
        window, regions, kernel, entry = dark_regions(review, name, masks)
        if case["geometry"]["name"] == "standard":
            fractions = {}
            dark_y = regions["dark"]["y_m"]
            image_no = review.image(nohull)[0]
            gxn, gyn = ground(review, nohull)
            cell = np.ix_((gyn >= dark_y[0]) & (gyn < dark_y[1]), (gxn >= window[0]) & (gxn <= window[1]))
            intensity = np.abs(image_no[cell]) ** 2
            continuity_db = db(float(np.median(intensity)) / float(intensity.mean()))
            gate = continuity_db >= CONTINUITY_MIN_DB
            continuity[name] = {"nohull": nohull, "median_over_mean_db": continuity_db, "gated": bool(gate)}
            extra = "" if gate else (f"; report-only: no-hull dark-region median/mean {continuity_db:.1f} dB "
                                     f"< {CONTINUITY_MIN_DB:.0f} dB (no continuous clutter)")
            for region, info in regions.items():
                e_with = region_energy(review, name, window, info["y_m"])
                e_no = region_energy(review, nohull, window, info["y_m"])
                f = 1.0 - e_with / e_no
                fractions[region] = f
                if region == "dark":
                    lo = info["F_min"] / (info["F_min"] + 3 * (1 - info["F_min"]))
                    hi = 3 * info["F_max"] / (3 * info["F_max"] + 1 - info["F_max"])
                    check(rows, "G6b", f"{name} dark", f, f"[{lo:.3f}, {hi:.3f}]", (lo <= f <= hi) if gate else None,
                          f"F-hat {info['F_min']:.3f}/{info['F_nominal']:.3f}/{info['F_max']:.3f}, "
                          f"Y {info['y_m'][0]:.1f}..{info['y_m'][1]:.1f} m" + extra)
                else:
                    check(rows, "G6b", f"{name} {region}", f, "<= 0.05", (f <= 0.05) if gate else None,
                          f"Y {info['y_m'][0]:.1f}..{info['y_m'][1]:.1f} m" + extra)
            # R7: measured p(y) per 8 m bin.
            edges = np.array(entry["bin_edges_y_m"])
            measured = [region_energy(review, name, window, (lo, hi)) / max(region_energy(review, nohull, window, (lo, hi)), 1e-300)
                        for lo, hi in zip(edges[:-1], edges[1:])]
            profiles[name] = {"edges": edges.tolist(), "measured": measured, "nominal": entry["p_nominal"],
                              "min": entry["p_min"], "max": entry["p_max"], "fractions": fractions}
        # G7: far clutter.
        s_with, s_no = np.abs(review.image(name)[0]) ** 2, np.abs(review.image(nohull)[0]) ** 2
        gx, gy = ground(review, name)
        reach = 5.0 * kernel["kernel_sigma_azimuth_m"] + 20.0
        # Farther than 5 sigma_x + 20 m from the window in azimuth (the dark region lies inside it).
        far_cols = (gx < window[0] - reach) | (gx > window[1] + reach)
        select = np.outer(np.ones(gy.size, bool), far_cols)
        count = int(select.sum())
        if count >= 10_000:
            delta = db(float(s_with[select].mean()) / float(s_no[select].mean()))
            check(rows, "G7", name, delta, "abs <= 0.05 dB", abs(delta) <= 0.05, f"{count:,} pixels")
        else:
            check(rows, "G7", name, f"{count:,} pixels", ">= 1e4 pixels to apply", None, "not applicable")
    print("G6/G7 done", flush=True)

    # G8, G9, R5, R9 (pose runs)
    motion = {}
    record_rate = float(review.common["pose"]["record_rate_hz"])
    for name, case in names.items():
        spec = case["spec"]
        if spec.kind != "pose" or not review.ok(name):
            continue
        ships = poses.pose_run_ships(case["directory"], review.reference)
        review._poses[name] = ships
        for ship, pose in ships.items():
            series = motion_record(pose, review.common, record_rate)
            reference = review.reference["motion"][motion_case(spec, ship)]
            entry = {"series": series, "case": motion_case(spec, ship)}
            for dof in ("heave", "roll", "pitch", "heave_rate", "roll_rate", "pitch_rate"):
                accept = reference["acceptance"]["dofs"][dof]
                sigma = float(series[dof].std())
                ratio = sigma / accept["sigma_theory"]
                entry[dof] = {"sigma": sigma, "theory": accept["sigma_theory"], "ratio": ratio,
                              "accept": accept["accept_ratio"]}
                check(rows, "G8", f"{name} {ship} {dof}", ratio,
                      f"[{accept['accept_ratio'][0]:.3f}, {accept['accept_ratio'][1]:.3f}]",
                      accept["accept_ratio"][0] <= ratio <= accept["accept_ratio"][1] if accept["hard"] else None,
                      "" if accept["hard"] else "report only")
            if spec.group == "m":
                for dof in ("heave", "roll"):
                    period, omega, spectrum = mean_period(series[dof], 1.0 / record_rate)
                    bounds = reference["acceptance"]["dofs"][dof]["mean_period_accept_s"]
                    check(rows, "G9", f"{name} {dof}", period, f"[{bounds[0]:.2f}, {bounds[1]:.2f}] s",
                          bounds[0] <= period <= bounds[1])
                    entry[f"{dof}_spectrum"] = (omega, spectrum)
                    smooth = np.convolve(spectrum, np.ones(9) / 9, mode="same")
                    entry[f"{dof}_peak_period_s"] = float(2 * math.pi / omega[np.argmax(smooth)])
                entry["heave_over_eta"] = float(series["heave"].std() / reference["eta_sigma_m"])
            motion[f"{name} {ship}"] = entry
    print("G8/G9 done", flush=True)

    # R3: multipath enhancement; R4, R11 from the reference.
    r3 = []
    for name in sorted(rcs_table):
        spec = names[name]["spec"]
        if not (spec.sea_in_sbr and not spec.motion and spec.scene == "feeder"):
            continue
        none = f"t-{spec.grazing}-none" + ("-vv" if spec.polarization == "vv" else "")
        if none not in rcs_table:
            continue
        mp, nn = 10 ** (rcs_table[name]["sigma_w_dbsm"] / 10), 10 ** (rcs_table[none]["sigma_w_dbsm"] / 10)
        sw = review.reference["seawater"][f"{spec.sea}-{spec.grazing}deg"]
        go = review.reference["hull_sea_go"][f"{spec.sea}-{spec.heading}-{spec.grazing}deg-{spec.polarization}"]
        r3.append({"run": name, "delta_db": db(mp / nn), "added_dbsm": db(mp - nn) if mp > nn else float("nan"),
                   "four_path_model_db": sw[f"four_path_{spec.polarization}_model_db"],
                   "four_path_subgrid_db": sw[f"four_path_{spec.polarization}_subgrid_kept_db"],
                   "go_model_dbsm": go["sigma_dbsm"], "go_full_dbsm": go["sigma_full_slope_dbsm"]})
    report["R3"] = r3
    # The 30 -> 10 deg rise of the added hull-sea power against GO's (model).
    added = {e["run"]: e for e in r3}
    rises = []
    for sea in ("ss3", "ss5"):
        for heading in ("up", "cross"):
            a30, a10 = added.get(f"t-{sea}-30-{heading}-mp"), added.get(f"t-{sea}-10-{heading}-mp")
            if a30 and a10:
                rises.append({"case": f"{sea} {heading}", "rise_db": a10["added_dbsm"] - a30["added_dbsm"],
                              "go_model_rise_db": a10["go_model_dbsm"] - a30["go_model_dbsm"],
                              "go_full_rise_db": a10["go_full_dbsm"] - a30["go_full_dbsm"]})
    report["R3_rise"] = rises

    # R5: modulation index and azimuth spread, motion against no motion.
    r5 = []
    for group in sorted({names[n]["spec"].group for n in rcs_table if names[n]["spec"].group}):
        for moving, still in ((f"t-{group}-motion", None), (f"t-{group}-both", f"t-{group}-mp")):
            if moving not in rcs_table:
                continue
            spec = names[moving]["spec"]
            still = still or f"t-{spec.grazing}-none"
            if still not in rcs_table:
                continue
            times = poses.aperture_times(names[moving]["geometry"], 101)
            ships = review.ship_poses(moving, times)
            v_rms = []
            for ship, pose in ships.items():
                velocities = pose.point_velocity(review.hull_points(ship))
                positions = pose.place(review.hull_points(ship))
                radar = poses.platform_positions(names[moving]["geometry"], times)
                u = radar[:, None, :] - positions
                u /= np.linalg.norm(u, axis=2)[..., None]
                v = -np.sum(u * velocities, axis=2)
                v_rms.append(float(np.sqrt(np.mean((v - v.mean()) ** 2))))
            r5.append({"moving": moving, "still": still,
                       "modulation_moving": rcs_table[moving]["band_sd_over_mean"],
                       "modulation_still": rcs_table[still]["band_sd_over_mean"],
                       "azimuth_rms_moving_m": rcs_table[moving]["azimuth_rms_m"],
                       "azimuth_rms_still_m": rcs_table[still]["azimuth_rms_m"],
                       "r_over_v_rms_vr_m": names[moving]["geometry"]["r_over_v_s"] * max(v_rms),
                       "predicted_rms_m": math.hypot(rcs_table[still]["azimuth_rms_m"],
                                                     names[moving]["geometry"]["r_over_v_s"] * max(v_rms)),
                       "rms_vr_mps": max(v_rms)})
    report["R5"] = r5

    # R8: alongside.
    r8 = {}
    if all(n in rcs_table for n in ("a-ss", "a-sep")):
        box = boxes["a-ss"]
        ess, esep = box_energy(review, "a-ss", box), box_energy(review, "a-sep", box)
        r8["pair_share"] = (ess - esep) / ess
        geometry = names["a-ss"]["geometry"]
        times = poses.aperture_times(geometry, 101)
        ships = review.ship_poses("a-ss", times)
        for ship, pose in ships.items():
            single = poses.g10_box({ship: pose}, {ship: review.hull_points(ship)}, geometry,
                                   np.array(geometry["srp_m"]), review.sea_of_run(names["a-ss"]["spec"]),
                                   int(review.common["scene_sbr"]["max_bounces"]),
                                   float(review.common["ships"]["speed_mps"]))
            a, b = box_energy(review, "a-ss", single), box_energy(review, "a-sep", single)
            r8[f"{ship}_share"] = (a - b) / a
        # The far feeder (feeder2, on the starboard side of feeder, away from the radar): the band around
        # its near waterline side.
        particulars = ss5.particulars(review.reference, "feeder2")
        far = ships["feeder2"]
        y_near = float(far.cg[50, 1] - geometry["srp_m"][1] - 0.5 * particulars["beam_m"])
        x0 = float(far.cg[50, 0] - geometry["srp_m"][0])
        half = 0.5 * particulars["length_m"]
        band = {"x_m": [x0 - half, x0 + half], "y_m": [y_near - 3.0, y_near + 3.0]}
        r8["far_near_band_dbsm"] = {"a-ss": db(box_energy(review, "a-ss", band)),
                                    "a-sep": db(box_energy(review, "a-sep", band)),
                                    "y_m": band["y_m"]}
        # The dihedral of the near feeder's aft deck and the far feeder's near side: its equivalent
        # point is the far feeder's near side at the deck height h_d (the deck plane's virtual fold),
        # laid over by h_d cot psi.
        deck = deck_height(review.triangles("feeder"))
        near = ships["feeder"]
        h_d = deck + float(near.cg[50, 2] - near.cg_mesh[2])
        y_line = y_near - h_d / math.tan(math.radians(geometry["grazing_deg"]))
        line = {"x_m": [x0 - half, x0 + half], "y_m": [y_line - 3.0, y_line + 3.0]}
        r8["deck_wall_line"] = {"near_deck_m": deck, "h_d_m": h_d, "y_m": line["y_m"],
                                "a-ss_dbsm": db(box_energy(review, "a-ss", line)),
                                "a-sep_dbsm": db(box_energy(review, "a-sep", line))}
        sbr = records(names["a-ss"]["directory"], SBR_LINE)
        if sbr:
            r8["across_over_candidates"] = sbr[0].get("candidates_across_meshes", 0) / max(sbr[0].get("candidates", 1), 1)
    report["R8"] = r8

    # R10: diagnostics per run.
    r10 = []
    for name, case in names.items():
        spec = case["spec"]
        if spec.kind not in ("ship", "combined") or name not in review.status:
            continue
        for record in records(case["directory"], SBR_LINE):
            patches = record.get("surface_patches", [])
            sides = [max(p["x_m"][1] - p["x_m"][0], p["y_m"][1] - p["y_m"][0]) for p in patches]
            r10.append({"run": name, "seconds": review.status[name]["seconds"],
                        "slots": record.get("slots"), "slots_used": record.get("slots_used"),
                        "candidates": record.get("candidates"),
                        "candidates_with_surface": record.get("candidates_with_surface"),
                        "across": record.get("candidates_across_meshes"),
                        "anchors": record.get("anchor_count"),
                        "anchors_per_s": record.get("anchor_count", 0) / case["geometry"]["duration_s"],
                        "discovery_s": float(np.sum(record.get("anchor_seconds", [0]))),
                        "largest_patch_m": max(sides) if sides else None,
                        "surface_sigma_h_m": record.get("surface_sigma_h_m"),
                        "surface_update_s": record.get("surface_update_s"),
                        "attempts": [a["paths"] for a in review.attempts.get(name, [])]})
    report["R10"] = r10
    report["R11"] = {k: v["coherent_total_rho_sq_db"] for k, v in review.reference["seawater"].items()
                     if isinstance(v, dict) and "coherent_total_rho_sq_db" in v}
    report["R4"] = {k: {"loss_db_per_bounce": v["subgrid_bias_bound_db_per_bounce"], "rho_mb_sq_db": v["rho_mb_sq_db"]}
                    for k, v in review.reference["seawater"].items() if isinstance(v, dict) and "rho_mb_sq_db" in v}
    print("R done", flush=True)

    # --- images and plots (R2, R6, R7, R9, R12) -----------------------------------------------------
    images = {}
    for name, case in names.items():
        spec = case["spec"]
        if spec.kind not in ("ship", "combined") or not review.ok(name) or name not in boxes:
            continue
        files = []
        gx, gy = ground(review, name)
        box = boxes[name]
        crop = (box["x_m"][0] - 20, box["x_m"][1] + 20, box["y_m"][0] - 20, box["y_m"][1] + 20)
        render_sigma0(review.out / f"{name}-ship.png", review.sigma0(name), f"{name}: ship only, sigma0",
                      [f"G10 box X {box['x_m'][0]:.0f}..{box['x_m'][1]:.0f} m, Y {box['y_m'][0]:.0f}..{box['y_m'][1]:.0f} m"],
                      SHIP_DB, 1, crop, gx, gy)
        files.append(f"{name}-ship.png")
        clutter = clutter_partner(review, name)
        if spec.group is None:
            clutter = None  # the shared static runs: rendered per group below ("neither")
        if clutter and review.ok(clutter) and review.image(clutter)[0].shape == review.image(name)[0].shape:
            combined = review.image(name)[0] + review.image(clutter)[0]
            render_sigma0(review.out / f"{name}-combined.png", review.sigma0(name, combined),
                          f"{name} + {clutter}: combined, sigma0 (1 m looks)", [], (-30.0, 20.0), 2)
            render_sigma0(review.out / f"{name}-combined-zoom.png", review.sigma0(name, combined),
                          f"{name} + {clutter}: combined, ship region", [], (-30.0, 30.0), 1, crop, gx, gy)
            files += [f"{name}-combined.png", f"{name}-combined-zoom.png"]
        # Slant half-range about the SRP: one feeder, or the two alongside (23.2 m between centers).
        ranges, maps = range_doppler(review, name, 40.0 if spec.scene != "alongside" else 60.0)
        rd_panel(review.out / f"{name}-rd.png", ranges, maps, f"{name}: range-Doppler, 4 sub-apertures",
                 [", ".join(f"RMS spread {m['spread_mps']:.2f} m/s" for m in maps)])
        rcs_table[name]["doppler_spread_mps"] = [m["spread_mps"] for m in maps]
        rcs_table[name]["doppler_reference"] = doppler_reference(review, name)
        files.append(f"{name}-rd.png")
        images[name] = files
    # "Neither" (no sea in scene_sbr, no motion) combined with each group's rest-hull clutter.
    neither = [(f"t-{g}-none", f"c-{s}-{g}-{h}-rest", f"neither-{s}-{g}-{h}")
               for g in (30, 10) for s in ("ss3", "ss5") for h in ("up", "cross")]
    neither.append(("t-10-none-vv", "c-ss3-10-up-rest-vv", "neither-ss3-10-up-vv"))
    for ship_run, clutter, label in neither:
        if not (review.ok(ship_run) and review.ok(clutter) and ship_run in boxes):
            continue
        gx, gy = ground(review, ship_run)
        box = boxes[ship_run]
        crop = (box["x_m"][0] - 20, box["x_m"][1] + 20, box["y_m"][0] - 20, box["y_m"][1] + 20)
        combined = review.image(ship_run)[0] + review.image(clutter)[0]
        render_sigma0(review.out / f"{label}-combined.png", review.sigma0(ship_run, combined),
                      f"{ship_run} + {clutter}: neither, combined (1 m looks)", [], (-30.0, 20.0), 2)
        render_sigma0(review.out / f"{label}-combined-zoom.png", review.sigma0(ship_run, combined),
                      f"{ship_run} + {clutter}: neither, ship region", [], (-30.0, 30.0), 1, crop, gx, gy)
        images[label] = [f"{label}-combined.png", f"{label}-combined-zoom.png"]
    for name, case in names.items():  # clutter-only images and the dark-region ratio images
        spec = case["spec"]
        if spec.kind != "clutter" or not review.ok(name) or name.endswith("-repeat"):
            continue
        render_sigma0(review.out / f"{name}.png", review.sigma0(name), f"{name}: clutter only, sigma0 (1 m looks)",
                      [], CLUTTER_DB, 2)
        images[name] = [f"{name}.png"]
    # The multipath increment (R12) and the motion smear.
    for name in sorted(rcs_table):
        spec = names[name]["spec"]
        if spec.sea_in_sbr and not spec.motion and spec.scene == "feeder":
            none = f"t-{spec.grazing}-none" + ("-vv" if spec.polarization == "vv" else "")
            if review.ok(none):
                gx, gy = ground(review, name)
                box = boxes[name]
                diff = review.sigma0(name) - review.sigma0(none)
                render_signed(review.out / f"{name}-increment.png", diff, f"{name} minus {none}: sigma0 increment",
                              ["red: more power with the sea, blue: less (log scale, 40 dB)"], gx, gy,
                              (box["x_m"][0] - 10, box["x_m"][1] + 10, box["y_m"][0] - 10, box["y_m"][1] + 10))
                images.setdefault(name, []).append(f"{name}-increment.png")
    # RCS against time per group (R2).
    for group in sorted({names[n]["spec"].group for n in rcs_table if names[n]["spec"].group} | {"none"}):
        members = [n for n in rcs_table if names[n]["spec"].group == group and not n.endswith(("-repeat", "-vv"))]
        if group != "none" and members:
            spec = names[members[0]]["spec"]
            if spec.scene == "feeder" and f"t-{spec.grazing}-none" in rcs_table:
                members = [f"t-{spec.grazing}-none"] + members
            series = [(rcs_table[n]["_series"]["times"], 10 * np.log10(rcs_table[n]["_series"]["band"]), n) for n in members]
            line_plot(review.out / f"rcs-{group}.png", series, f"{group}: band-averaged RCS against time",
                      "time in the aperture (s)", "RCS (dBsm)")
            series = [(rcs_table[n]["_series"]["times"], 10 * np.log10(rcs_table[n]["_series"]["center"]), n) for n in members]
            line_plot(review.out / f"rcs-center-{group}.png", series, f"{group}: RCS at the carrier against time",
                      "time in the aperture (s)", "RCS (dBsm)")
            images[f"rcs-{group}"] = [f"rcs-{group}.png", f"rcs-center-{group}.png"]
    vv = [n for n in ("t-10-none-vv", "t-ss3-10-up-mp-vv") if n in rcs_table]
    if vv:
        series = [(rcs_table[n]["_series"]["times"], 10 * np.log10(rcs_table[n]["_series"]["band"]), n) for n in vv]
        line_plot(review.out / "rcs-vv.png", series, "VV pair: band-averaged RCS against time",
                  "time in the aperture (s)", "RCS (dBsm)")
        series = [(rcs_table[n]["_series"]["times"], 10 * np.log10(rcs_table[n]["_series"]["center"]), n) for n in vv]
        line_plot(review.out / "rcs-center-vv.png", series, "VV pair: RCS at the carrier against time",
                  "time in the aperture (s)", "RCS (dBsm)")
        images["rcs-vv"] = ["rcs-vv.png", "rcs-center-vv.png"]
    # Dark-region profiles (R7).
    for name, profile in profiles.items():
        edges = np.array(profile["edges"])
        centers = 0.5 * (edges[1:] + edges[:-1])
        line_plot(review.out / f"{name}-profile.png",
                  [(centers, np.array(profile["measured"]), "measured E_with / E_no"),
                   (centers, np.array(profile["nominal"]), "p-hat nominal"),
                   (centers, np.array(profile["min"]), "p-hat x0.5..x2 min"),
                   (centers, np.array(profile["max"]), "p-hat x0.5..x2 max")],
                  f"{name}: dark-region profile over the hull window", "Y, ground range from the SRP (m)",
                  "with / without hulls", y_range=(-0.1, 1.5))
        images.setdefault(name, []).append(f"{name}-profile.png")
    # Motion series (R5, R9).
    for key, entry in motion.items():
        name, ship = key.split(" ")
        spec = names[name]["spec"]
        geometry = ss5.collection(review.common, spec.grazing)
        series = entry["series"]
        t = series["times"]
        mid = geometry["mid_time_s"]
        near = np.abs(t - mid) <= 100.0
        line_plot(review.out / f"{name}-{ship}-motion.png",
                  [(t[near] - mid, series["heave"][near], "heave (m)"),
                   (t[near] - mid, np.degrees(series["roll"][near]), "roll (deg)"),
                   (t[near] - mid, np.degrees(series["pitch"][near]), "pitch (deg)")],
                  f"{name} {ship}: motion, +-100 s about the aperture (marked)", "time from mid-aperture (s)",
                  "m or deg", vlines=[(-0.5 * geometry["duration_s"], "aperture"), (0.5 * geometry["duration_s"], "")])
        images.setdefault(name, []).append(f"{name}-{ship}-motion.png")
        if "heave_spectrum" in entry:
            t_roll = float(ss5.particulars(review.reference, ship)["natural_periods_s"]["roll"])
            series_list = []
            for dof in ("heave", "roll"):
                omega, spectrum = entry[f"{dof}_spectrum"]
                keep = omega < 2.0
                series_list.append((2 * math.pi / omega[keep][1:], spectrum[keep][1:] / spectrum.max(), f"{dof} periodogram"))
            line_plot(review.out / f"{name}-spectra.png", series_list, f"{name}: heave and roll periodograms",
                      "period (s)", "relative power", vlines=[(14.0, "T_p 14 s"), (t_roll, f"T_roll {t_roll:.2f} s")])
            images.setdefault(name, []).append(f"{name}-spectra.png")
    print("images done", flush=True)

    # --- summary --------------------------------------------------------------------------------------
    for entry in rcs_table.values():
        entry.pop("_series", None)
    report["R2"] = rcs_table
    report["R5_motion"] = {k: {d: v[d] for d in ("heave", "roll", "pitch", "heave_rate", "roll_rate", "pitch_rate")}
                           | {kk: v[kk] for kk in ("heave_peak_period_s", "roll_peak_period_s", "heave_over_eta") if kk in v}
                           for k, v in motion.items()}
    report["R7"] = profiles
    report["G6b_continuity"] = continuity
    report["G10_boxes"] = boxes
    report["collections"] = review.collections
    summary = {"run": review.dir.name, "checks": rows, "report": report, "images": images,
               "seconds": time.time() - started}
    (review.out / "summary.json").write_text(json.dumps(R.jsonable(summary), indent=1, default=str) + "\n")
    markdown = summary_markdown(review, rows, report)
    (review.out / "summary.md").write_text(markdown)
    write_page(review, markdown, images)
    failed = [r for r in rows if r["pass"] is False]
    print(f"{len(rows)} check rows, {len(failed)} failed; {time.time() - started:.0f} s")
    for r in failed:
        print(f"FAIL {r['id']} {r['run']}: {r['measured']} (bound {r['bound']}) {r['note']}")
    return 0


def clutter_partner(review, name):
    spec = review.cases[name]["spec"]
    if spec.kind == "combined":
        return None
    if spec.scene == "alongside":
        return "c-a-moving"
    if spec.scene == "moored":
        return "c-m-moving"
    if spec.group is None:
        return f"c-ss3-{spec.grazing}-up-rest" + ("-vv" if spec.polarization == "vv" else "")
    suffix = "-vv" if spec.polarization == "vv" else ""
    return f"c-{spec.group}-moving" if spec.motion else f"c-{spec.group}-rest{suffix}"


def summary_markdown(review, rows, report) -> str:
    lines = [f"# Ship-sea review: {review.dir.name}", ""]
    by_id = {}
    for r in rows:
        by_id.setdefault(r["id"], []).append(r)
    lines += ["## Hard checks (summary)", ""]
    summary_rows = []
    for gid in sorted(by_id, key=lambda g: (int(''.join(c for c in g[1:3] if c.isdigit()) or 0), g)):
        items = by_id[gid]
        passed = sum(1 for r in items if r["pass"] is True)
        failed = sum(1 for r in items if r["pass"] is False)
        other = len(items) - passed - failed
        summary_rows.append([gid, str(len(items)), str(passed), str(failed), str(other)])
    lines += [table(["check", "rows", "pass", "fail", "n/a or report"], summary_rows), ""]
    lines += ["## Hard checks (every row)", ""]
    lines += [table(["check", "run", "measured", "bound", "verdict", "note"],
                    [[r["id"], r["run"], fmt(r["measured"]) if not isinstance(r["measured"], str) else r["measured"],
                      r["bound"], {True: "pass", False: "FAIL", None: "n/a"}[r["pass"]], r["note"]] for r in rows]), ""]
    lines += ["## R1: mean sigma0 of the no-hull clutter", ""]
    lines += [table(["run", "pol", "incidence", "mean (dB)", "median (dB)", "XMOD2"],
                    [[e["run"], e["polarization"], e["incidence_deg"], e["mean_sigma0_db"], e["median_sigma0_db"],
                      e["xmod2"]] for e in report["R1"]]), ""]
    lines += ["## R2: RCS against time (band-averaged and at the carrier)", ""]
    lines += [table(["run", "<sigma>_w (dBsm)", "E_box (dBsm)", "band mean", "SD/mean", "min", "max",
                     "carrier mean", "SD/mean", "min", "max", "azimuth RMS (m)"],
                    [[k, v["sigma_w_dbsm"], v["e_box_dbsm"], v["band_mean_dbsm"], v["band_sd_over_mean"],
                      v["band_min_dbsm"], v["band_max_dbsm"], v["center_mean_dbsm"], v["center_sd_over_mean"],
                      v["center_min_dbsm"], v["center_max_dbsm"], v["azimuth_rms_m"]] for k, v in sorted(report["R2"].items())]), ""]
    lines += ["## R3: multipath enhancement (mp against no sea)", ""]
    lines += [table(["run", "Delta (dB)", "added (dBsm)", "four-path model (dB)", "four-path sub-grid kept (dB)", "GO model (dBsm)",
                     "GO full slopes (dBsm)"],
                    [[e["run"], e["delta_db"], e["added_dbsm"], e["four_path_model_db"], e["four_path_subgrid_db"],
                      e["go_model_dbsm"], e["go_full_dbsm"]] for e in report["R3"]]), ""]
    lines += [table(["case", "added rise 30 -> 10 deg (dB)", "GO model rise (dB)", "GO full-slope rise (dB)"],
                    [[e["case"], e["rise_db"], e["go_model_rise_db"], e["go_full_rise_db"]]
                     for e in report.get("R3_rise", [])]), ""]
    lines += ["## G10 slow time (report-only): range-compressed energy outside the box's azimuth band", ""]
    lines += [table(["run", "outside (full X_u)", "X_u (m)", "box X (m)", "box covers image", "centroid Doppler / image (m)"],
                    [[k, v["slow_time_outside"]["fraction"], v["slow_time_outside"]["x_u_m"],
                      f"{v['slow_time_outside']['band_m'][0]:.0f}..{v['slow_time_outside']['band_m'][1]:.0f}",
                      fmt(v["box_covers_image_azimuth"]),
                      f"{v['slow_time_outside']['centroid_doppler_m']:.1f} / {v['slow_time_outside']['centroid_image_m']:.1f}"]
                     for k, v in sorted(report["R2"].items()) if "slow_time_outside" in v]), ""]
    lines += ["## G6b continuity criterion", ""]
    lines += [table(["run", "no-hull run", "dark-region median / mean (dB)", "gated"],
                    [[k, v["nohull"], v["median_over_mean_db"], fmt(v["gated"])]
                     for k, v in sorted(report.get("G6b_continuity", {}).items())]), ""]
    lines += ["## R4 and R11: sub-grid roughness (reference)", ""]
    lines += [table(["sea, grazing", "rho_MB^2 (dB)", "loss per bounce (dB)", "coherent total rho^2 (dB)"],
                    [[k, v["rho_mb_sq_db"], v["loss_db_per_bounce"], report["R11"].get(k)] for k, v in report["R4"].items()]), ""]
    lines += ["## R5: motion against no motion", ""]
    lines += [table(["moving", "still", "SD/mean moving", "SD/mean still", "az RMS moving (m)", "az RMS still (m)",
                     "(R/V) RMS v_r (m)", "quadrature with still (m)", "RMS v_r (m/s)"],
                    [[e["moving"], e["still"], e["modulation_moving"], e["modulation_still"], e["azimuth_rms_moving_m"],
                      e["azimuth_rms_still_m"], e["r_over_v_rms_vr_m"], e["predicted_rms_m"], e["rms_vr_mps"]]
                     for e in report["R5"]]), ""]
    lines += [table(["pose run, ship", "heave (m)", "theory", "roll (deg)", "theory", "pitch (deg)", "theory"],
                    [[k, v["heave"]["sigma"], v["heave"]["theory"], math.degrees(v["roll"]["sigma"]),
                      math.degrees(v["roll"]["theory"]), math.degrees(v["pitch"]["sigma"]),
                      math.degrees(v["pitch"]["theory"])] for k, v in report["R5_motion"].items()]), ""]
    lines += ["## R6: range-Doppler RMS spread per sub-aperture (m/s)", ""]
    lines += [table(["run", "measured spreads", "reference: motion", "extent (V/R) RMS x", "sea sigma_w sin psi",
                     "quadrature total"],
                    [[k, ", ".join(f"{s:.2f}" for s in v.get("doppler_spread_mps", [])),
                      ", ".join(f"{d['motion_mps']:.2f}" for d in v.get("doppler_reference", [])),
                      ", ".join(f"{d['extent_mps']:.2f}" for d in v.get("doppler_reference", [])),
                      ", ".join(f"{d['sea_mps']:.2f}" for d in v.get("doppler_reference", [])),
                      ", ".join(f"{d['total_mps']:.2f}" for d in v.get("doppler_reference", []))]
                     for k, v in sorted(report["R2"].items())]), ""]
    lines += ["Doppler = 2/lambda x these velocities; the measured spread is of v = lambda f_D / 2.", ""]
    lines += ["## R8: alongside", "", "```", json.dumps(R.jsonable(report["R8"]), indent=1), "```", ""]
    moored = {k: v for k, v in report["R5_motion"].items() if k.startswith("p-m ")}
    lines += ["## R9: moored", "", "```", json.dumps(R.jsonable(moored), indent=1), "```", ""]
    lines += ["## R10: diagnostics", ""]
    lines += [table(["run", "seconds", "slots", "slots used", "candidates", "with sea", "across", "anchors", "anchors/s",
                     "discovery (s)", "largest patch (m)", "work_limit attempts"],
                    [[e["run"], e["seconds"], e["slots"], e["slots_used"], e["candidates"], e["candidates_with_surface"], e["across"],
                      e["anchors"], e["anchors_per_s"], e["discovery_s"], e["largest_patch_m"],
                      ",".join(str(a) for a in e["attempts"]) or "-"] for e in report["R10"]]), ""]
    lines += ["## Wide collections", "", "```", json.dumps(R.jsonable({k: {kk: vv for kk, vv in v.items() if kk != "box"}
                                                                           for k, v in report["collections"].get("evaluated", {}).items()}), indent=1), "```", ""]
    return "\n".join(lines)


def write_page(review, markdown, images):
    body = [f"<h1>Ship-sea SAR review: {html.escape(review.dir.name)}</h1>"]
    for block in markdown.split("\n## ")[1:]:
        title, _, rest = block.partition("\n")
        body.append(f"<h2>{html.escape(title)}</h2>")
        tables = [part for part in rest.strip().split("\n\n") if part.strip()]
        for part in tables:
            if part.startswith("|"):
                body.append(sc5.html_table(part))
            else:
                body.append(f"<pre>{html.escape(part.strip('`'))}</pre>")
    body.append("<h2>Images</h2>")
    for name, files in sorted(images.items()):
        body.append(f"<h3>{html.escape(name)}</h3><div class='row'>")
        body += [f"<a href='{f}'><img src='{f}' class='zoomable'></a>" for f in files]
        body.append("</div>")
    page = ("<!doctype html><html><head><meta charset='utf-8'><title>Ship-sea review</title><style>"
            "body{font-family:sans-serif;margin:16px;background:#fff;color:#111}table{border-collapse:collapse;"
            "font-size:12px;margin:8px 0}td,th{border:1px solid #ccc;padding:2px 6px}img{max-width:560px;margin:4px}"
            ".row{display:flex;flex-wrap:wrap}</style></head><body>" + "\n".join(body) + "</body></html>")
    (review.out / "index.html").write_text(page)


if __name__ == "__main__":
    sys.exit(main())
