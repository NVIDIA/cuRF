# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Per-case analysis of the terrain review.

For one case: the calibrated image sigma0_img = |I|^2 R^4 / K(x); the scene of its exported
layers (forward.py) with the case's carriers, transmissivities and expected images (mu with the
full model, mu with Tr = 1, mu with heights set to 0, and the class-mean image of S2); the class
masks M_k; and the per-case checks S1, S2, S3, A1, A2, Reg, Sh-R, G0-G3. The pair checks
(P1, C1-C3, Sh-T, D1-D3) are in make_review.py and use the results kept here.

The geometry-level work (patches, the march, the image-plane rasters) is shared by the cases of
one scene and collection, so the cases sharing them reuse one Scene.
"""

from __future__ import annotations

import importlib.util
import json
import math
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

import forward as fw
import numpy as np
import references as ref
from scipy import ndimage


def _sea_references():
    """The sea-clutter review's K-distribution estimators (examples/simulation/scenarios/maritime/sea-clutter-sar)."""
    if "sea_references" not in sys.modules:
        path = Path(__file__).resolve().parents[3] / "maritime" / "sea-clutter-sar" / "scripts" / "references.py"
        spec = importlib.util.spec_from_file_location("sea_references", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        sys.modules["sea_references"] = module
    return sys.modules["sea_references"]

C0 = 299792458.0
CAL_DB = 0.10
TAB_DB = 0.025
LEAK_DB = 0.05
HAMMING_RATIO = 1.8168            # rho * integral(w^4) / integral(w^2)^2 per axis
LOG_PATTERN = re.compile(r"patch spacing ([0-9.eE+-]+) m, (\d+) carriers per row, visibility interval (\d+) ns")


def spk(n, se):
    return 10.0 * math.log10(1.0 + n * se)


def db(value):
    return 10.0 * math.log10(value) if value > 0 else -math.inf


# --- loading ------------------------------------------------------------------------------------


def load_image(directory):
    """The final complete image (c64 [ny, nx]), its pixel x, y (m) and the raw data path."""
    raw = Path(directory) / "image" / "raw"
    images = sorted(raw.glob("block-*-product-data.c64le"))
    if not images:
        return None
    path = images[-1]
    block = path.name.split("-")[1]
    meta = json.loads((raw / f"block-{block}-product-metadata.json").read_text())
    if not (meta.get("complete") and meta.get("contributing_windows") == meta.get("collection_windows")):
        raise RuntimeError(f"{path}: image is not complete")
    axis_x = np.fromfile(raw / f"block-{block}-product-axis_x.f64le", np.float64)
    axis_y = np.fromfile(raw / f"block-{block}-product-axis_y.f64le", np.float64)
    values = np.fromfile(path, np.complex64).reshape(len(axis_y), len(axis_x))
    origin = np.array(meta["grid_origin_scene_m"])
    xdir, ydir = np.array(meta["grid_x_direction"]), np.array(meta["grid_y_direction"])
    if not (np.allclose(xdir, [1, 0, 0]) and np.allclose(ydir, [0, 1, 0])):
        raise RuntimeError(f"{path}: expected the image axes along +x and +y")
    return values, origin[0] + axis_x, origin[1] + axis_y, path


def run_log(directory):
    """(spacing m, carriers per row, tau ns) from the mechanism's prepare log line, or None."""
    for name in ("stderr.log", "stdout.log"):
        path = Path(directory) / name
        if path.exists():
            match = LOG_PATTERN.search(path.read_text(errors="replace"))
            if match:
                return float(match.group(1)), int(match.group(2)), int(match.group(3))
    return None


def layers_directory(directory):
    """The case's layer export, or the byte-identical export it was deduplicated against."""
    directory = Path(directory)
    record = directory / "layers.sha256.json"
    if record.exists():
        source = json.loads(record.read_text()).get("source")
        if source:
            return (directory.parent / source / "layers").resolve()
    return directory / "layers"


# --- calibration --------------------------------------------------------------------------------


def response_scale(x, y, radar, srp):
    """K(x) / K_c = (R / R_c) (sin theta_c / sin theta) on z = 0, theta from the vertical."""
    def geometry(px, py):
        ground = np.hypot(px - radar[0], py - radar[1])
        slant = np.sqrt(ground**2 + radar[2] ** 2)
        return slant, ground / slant
    slant, sine = geometry(x, y)
    slant_c, sine_c = geometry(srp[0], srp[1])
    return (slant / slant_c) * (sine_c / sine)


def slant_range(x, y, radar):
    return np.sqrt((x - radar[0]) ** 2 + (y - radar[1]) ** 2 + radar[2] ** 2)


def calibrate(case):
    """K_c from the five points, the K1 spread (dB), each peak against the radar equation (dB)."""
    loaded = load_image(case["directory"])
    if loaded is None:
        return None
    values, x, y, _ = loaded
    g = case["geometry"]
    radar = np.array([g["region_center_m"][0], g["track_y_m"], g["altitude_m"]])
    pixel = g["pixel_m"]
    power = np.abs(values.astype(np.complex128)) ** 2
    common = case["common"]["calibration"]
    box = max(float(common["box_cells"]) * g["rho_m"], float(common["box_min_m"]))
    half = int(round(0.5 * box / pixel))
    constants, scales, peaks, areas = [], [], [], []
    for target in case["calibration_targets"]:
        tx, ty = target["position_m"][:2]
        ix, iy = int(np.argmin(np.abs(x - tx))), int(np.argmin(np.abs(y - ty)))
        window = power[max(iy - half, 0): iy + half + 1, max(ix - half, 0): ix + half + 1]
        energy = float(window.sum()) * pixel * pixel
        slant = float(slant_range(tx, ty, radar))
        constants.append(energy * slant**4 / target["rcs_sqm"])
        scales.append(float(response_scale(tx, ty, radar, g["srp_m"])))
        expected = target["rcs_sqm"] * g["wavelength_m"] ** 2 / ((4 * math.pi) ** 3 * slant**4)
        peaks.append(10 * math.log10(float(window.max()) / expected))
        areas.append(energy / float(window.max()))
    centered = np.array(constants) / np.array(scales)
    return {"K": float(centered.mean()), "spread_db": float(10 * np.log10(centered.max() / centered.min())),
            "unscaled_spread_db": float(10 * np.log10(max(constants) / min(constants))),
            "peak_vs_radar_equation_db": peaks, "response_area_m2": float(np.mean(areas)), "box_m": box,
            "case": case["case"]}


# --- scene (geometry level) ---------------------------------------------------------------------


@dataclass
class Scene:
    key: tuple
    layers: fw.Layers
    collection: fw.Collection
    grid: fw.ImageGrid
    origin: tuple
    region_m: float
    spacing: float
    ground: dict
    canopy: dict
    trunks: dict
    march: dict
    rasters: dict = field(default_factory=dict)
    timings: dict = field(default_factory=dict)


_SCENES: dict = {}


def scene_key(case, x, y):
    g = case["geometry"]
    return (str(layers_directory(case["directory"])), tuple(g["region_origin_m"]), g["region_m"],
            g["expected_patch_spacing_m"], g["track_y_m"], g["altitude_m"], tuple(g["region_center_m"]),
            x.size, float(x[0]), y.size, float(y[0]), int(case["common"]["clutter"]["canopy_layers"]))


def build_scene(case, x, y, log=print):
    key = scene_key(case, x, y)
    if key in _SCENES:
        return _SCENES[key]
    _SCENES.clear()
    import time
    start = time.time()
    g = case["geometry"]
    layers = fw.Layers.load(layers_directory(case["directory"]))
    collection = fw.Collection.from_case(g)
    origin = tuple(g["region_origin_m"])
    region_m = g["region_m"]
    spacing = g["expected_patch_spacing_m"]
    ground = fw.ground_patches(layers, collection, origin, region_m, spacing)
    canopy = fw.canopy_carriers(layers, ground, spacing, int(case["common"]["clutter"]["canopy_layers"]))
    trunks = fw.trunk_carriers(layers, origin, region_m)
    drift = fw.drift_bound(layers, collection, origin, region_m)
    fields = fw.march_fields(layers, drift)
    timings = {"setup_s": time.time() - start}
    march = {}
    for name, (mx, my, mz) in {
        "ground": (ground["x"], ground["y"], ground["z"]),
        "canopy": (canopy["x"], canopy["y"], canopy["z"]),
        "trunk": (trunks["x"], trunks["y"], trunks["z"] + 0.5 * trunks["crown_base"]),
    }.items():
        t0 = time.time()
        march[name] = fw.march(fields, mx, my, mz, collection.radar)
        timings[f"march_{name}_s"] = time.time() - t0
        log(f"  march {name}: {mx.size} rays in {timings[f'march_{name}_s']:.1f} s")
    march["fields"] = fields
    march["drift_m"] = drift
    scene = Scene(key, layers, collection, fw.ImageGrid(x, y), origin, region_m, spacing, ground, canopy,
                  trunks, march, timings=timings)
    _SCENES[key] = scene
    return scene


def geometry_rasters(scene, case):
    """Image-plane rasters shared by every mask of the scene (band independent)."""
    if scene.rasters:
        return scene.rasters
    grid, ground, c = scene.grid, scene.ground, scene.collection
    gx, gy = ground["x"], ground["image_y"]
    r, col, inside = grid.index(gx, gy)
    ny, nx = grid.shape
    flat = r * nx + col
    use = inside
    rasters = {"present": {}}
    for k in range(8):
        rasters["present"][k] = np.bincount(flat[use & (ground["cls"] == k)], minlength=ny * nx).reshape(ny, nx) > 0
    theta_deg = np.degrees(ground["theta_l"])
    rasters["count"] = np.bincount(flat[use], minlength=ny * nx).reshape(ny, nx)
    rasters["theta_sum"] = np.bincount(flat[use], weights=theta_deg[use], minlength=ny * nx).reshape(ny, nx)
    rasters["density_sum"] = np.bincount(flat[use], weights=ground["density"][use], minlength=ny * nx).reshape(ny, nx)
    rasters["fold"] = fw.count_raster(grid, gx, gy, ground["jacobian"] < 0.2) > 0
    rasters["steep"] = fw.count_raster(grid, gx, gy, theta_deg > 80.0) > 0
    rasters["s2_range"] = fw.count_raster(grid, gx, gy, (theta_deg < 20.0) | (theta_deg > 60.0)) > 0
    rasters["s2_range_soil_vv"] = fw.count_raster(grid, gx, gy, (theta_deg < 20.0) | (theta_deg > 50.0)) > 0
    # Canopy columns, base to top through the forward map, by the class of their cell.
    column = ground["template"] != ref.NO_TEMPLATE
    bottom = c.image_y(ground["y"], ground["z"] + ground["base"])
    top = c.image_y(ground["y"], ground["z"] + np.maximum(ground["top"], ground["base"]))
    for name, which in (("canopy_broadleaf", column & (ground["cls"] == 4)),
                        ("canopy_conifer", column & (ground["cls"] == 5)),
                        ("canopy_other", column & (ground["cls"] != 4) & (ground["cls"] != 5))):
        rasters[name] = fw.segments_raster(grid, gx[which], bottom[which], top[which])
    rasters["canopy_any"] = rasters["canopy_broadleaf"] | rasters["canopy_conifer"] | rasters["canopy_other"]
    blocked, path, _ = scene.march["ground"]
    rasters["shadowed"] = fw.count_raster(grid, gx, gy, (blocked > 0) | (path.sum(axis=1) > 0)) > 0
    scene.rasters = rasters
    return rasters


def erosion(case, collection, pixel):
    """(range half width, azimuth half width) in pixels: e_r = 2 x 1.30 rho / sin theta,
    e_a = 2 x 1.30 rho + d_m, d_m = (R / V) 3 / beta."""
    g = case["geometry"]
    _, beta = ref.billingsley(float(case["common"]["clutter"]["wind_mps"]), g["carrier_hz"])
    d_m = g["r_over_v_s"] * 3.0 / beta
    e_r = 2.0 * g["broadening"] * g["rho_ground_m"]
    e_a = 2.0 * g["broadening"] * g["rho_m"] + d_m
    return int(math.ceil(e_r / pixel)), int(math.ceil(e_a / pixel)), e_r, e_a, d_m


def class_masks(scene, case, shadow_on):
    """M_k for every class, and the S2 masks (20-60 deg; soil VV 20-50 deg)."""
    rasters = geometry_rasters(scene, case)
    grid = scene.grid
    half_r, half_a, *_ = erosion(case, scene.collection, grid.pixel)
    ny, nx = grid.shape
    border = np.zeros((ny, nx), bool)
    border[half_r: ny - half_r, half_a: nx - half_a] = True
    common_bad = rasters["fold"] | rasters["steep"]
    open_bad = rasters["canopy_any"] | (rasters["shadowed"] if shadow_on else False)
    masks, s2 = {}, {}
    for k in range(8):
        present = rasters["present"][k]
        if not present.any():
            continue
        other = np.zeros((ny, nx), bool)
        for j in range(8):
            if j != k:
                other |= rasters["present"][j]
        bad = common_bad | other
        if k in ref.FOREST_CLASSES:
            bad = bad | rasters["canopy_other"] | rasters["canopy_conifer" if k == 4 else "canopy_broadleaf"]
        else:
            bad = bad | open_bad
        mask = ~fw.box_dilate(bad, half_r, half_a) & border & fw.box_dilate(present, 2, 2)
        if not mask.any():
            continue
        masks[k] = mask
        polarization = case["settings"]["polarization"]
        out_of_range = rasters["s2_range_soil_vv" if (k == 0 and polarization == "vv") else "s2_range"]
        s2[k] = mask & ~fw.box_dilate(out_of_range, half_r, half_a)
    return masks, s2


# --- powers and expected images -----------------------------------------------------------------


def carrier_powers(scene, case):
    """Per-carrier |S|^2 with Tr (and the Tr itself) for the case's band, polarization and switches."""
    s = case["settings"]
    band, pol = s["band"], s["polarization"]
    components = {"ground": True, "canopy": True, "trunk": True, "shadow": True, **(s.get("components") or {})}
    wind = float(case["common"]["clutter"]["wind_mps"])
    kappa = ref.kappa_by_template(band)
    g, cn, t = scene.ground, scene.canopy, scene.trunks
    out = {}
    tr = {}
    for name in ("ground", "canopy", "trunk"):
        blocked, path, _ = scene.march[name]
        tr[name] = fw.transmissivity(blocked, path, kappa) if components["shadow"] else np.ones(blocked.size)
    sigma0 = np.nan_to_num(ref.ground_sigma0_classes(g["cls"], band, pol, g["theta_l"], g["mv"], g["s"], wind), nan=0.0)
    ground_raw = sigma0 * g["area"]
    sigma_v = ref.sigma_v_by_template(band, pol)
    # Canopy: sigma_v V g, g the canopy_gain of the patch center's nearest cell.
    canopy_raw = sigma_v[cn["template"]] * cn["volume"] * cn["gain"] if cn["x"].size else np.zeros(0)
    if t["x"].size:
        # Trunk-ground: the layer slope at the stem and the stem lean set the off-specular
        # length factor; Gamma_p at the local incidence. The mechanism evaluates it per pulse,
        # so it is averaged over the aperture.
        trunk_raw = fw.trunk_power_aperture(band, pol, scene.layers, t, case["geometry"])
    else:
        trunk_raw = np.zeros(0)
    out["ground"] = ground_raw * tr["ground"] if components["ground"] else np.zeros_like(ground_raw)
    out["canopy"] = canopy_raw * tr["canopy"] if components["canopy"] else np.zeros_like(canopy_raw)
    out["trunk"] = trunk_raw * tr["trunk"] if components["trunk"] else np.zeros_like(trunk_raw)
    out["raw"] = {"ground": ground_raw if components["ground"] else np.zeros_like(ground_raw),
                  "canopy": canopy_raw if components["canopy"] else np.zeros_like(canopy_raw),
                  "trunk": trunk_raw if components["trunk"] else np.zeros_like(trunk_raw)}
    out["tr"] = tr
    out["components"] = components
    return out


def expected_images(scene, case, powers, kernels):
    """mu (the model), mu with Tr = 1, mu with heights set to 0 (Reg), mu without the trunk
    carriers (the S2 split of the trunk share from Delta_state) and the class-mean image."""
    c, g, cn, t, grid = scene.collection, scene.ground, scene.canopy, scene.trunks, scene.grid
    positions = {"ground": (g["x"], g["image_y"], g["y"]),
                 "canopy": (cn["x"], c.image_y(cn["y"], cn["z"]), cn["y"]),
                 "trunk": (t["x"], c.image_y(t["y"], t["z"]), t["y"])}
    images = {}
    for name, use_raw, flat in (("mu", False, False), ("mu_notr", True, False), ("mu_flat", False, True),
                                ("mu_no_trunk", False, False)):
        density = np.zeros(grid.shape)
        for component, (x, y_img, y_ground) in positions.items():
            if name == "mu_no_trunk" and component == "trunk":
                continue
            weights = powers["raw"][component] if use_raw else powers[component]
            if weights.size:
                density += fw.deposit(grid, x, y_ground if flat else y_img, weights)
        images[name] = fw.blur(density, kernels).astype(np.float32)
    s = case["settings"]
    wind = float(case["common"]["clutter"]["wind_mps"])
    mean_power = np.zeros(g["x"].size)
    for k in range(8):
        which = g["cls"] == k
        if which.any():
            mean_db = ref.class_mean_db(k, s["band"], s["polarization"], g["theta_l"][which], wind)
            mean_power[which] = np.nan_to_num(10.0 ** (mean_db / 10.0), nan=0.0) * g["area"][which]
    images["mu_class_mean"] = fw.blur(fw.deposit(grid, g["x"], g["image_y"], mean_power), kernels).astype(np.float32)
    return images


# --- statistics ---------------------------------------------------------------------------------


def independent_samples(area_m2, case):
    g = case["geometry"]
    cell = HAMMING_RATIO**2 * g["rho_m"] * g["rho_ground_m"]
    return area_m2 / cell


def batch_se(sigma0, mu, mask, block):
    """Batch-means relative SE of mean(I) / mean(mu) over blocks of block x block pixels."""
    ny, nx = mask.shape
    ratios = []
    for r0 in range(0, ny - block + 1, block):
        for c0 in range(0, nx - block + 1, block):
            m = mask[r0:r0 + block, c0:c0 + block]
            if m.mean() >= 0.5:
                ratios.append(float(sigma0[r0:r0 + block, c0:c0 + block][m].mean() / mu[r0:r0 + block, c0:c0 + block][m].mean()))
    if len(ratios) < 4:
        return math.nan
    ratios = np.array(ratios)
    return float(ratios.std(ddof=1) / ratios.mean() / math.sqrt(ratios.size))


def lattice(mask, case):
    g = case["geometry"]
    step_a = int(math.ceil(2.0 * g["rho_m"] / g["pixel_m"]))
    step_r = int(math.ceil(2.0 * g["rho_ground_m"] / g["pixel_m"]))
    sub = np.zeros_like(mask)
    sub[::step_r, ::step_a] = True
    return mask & sub


def ks_exponential(x):
    x = np.sort(np.asarray(x, float))
    n = x.size
    cdf = 1.0 - np.exp(-x)
    return float(max(np.max(np.arange(1, n + 1) / n - cdf), np.max(cdf - np.arange(n) / n)))


def multilook_box(values, size):
    """Moving average over size x size pixels, on the same grid."""
    return ndimage.uniform_filter(values.astype(np.float64), size=size, mode="nearest")


def block_mean(values, size):
    ny, nx = (values.shape[0] // size) * size, (values.shape[1] // size) * size
    return values[:ny, :nx].reshape(ny // size, size, nx // size, size).mean(axis=(1, 3))


def registration(sigma0, mu, valid, size, pixel, max_lag):
    """Shift (azimuth m, range m) of the image against mu by the normalized cross-correlation of
    the size x size moving averages in dB over `valid`, with parabolic interpolation; and the
    correlation peak."""
    a = 10 * np.log10(np.maximum(multilook_box(sigma0, size), 1e-12))
    b = 10 * np.log10(np.maximum(multilook_box(mu, size), 1e-12))
    a = np.where(valid, a - a[valid].mean(), 0.0)
    b = np.where(valid, b - b[valid].mean(), 0.0)
    norm = math.sqrt(float(np.sum(a * a) * np.sum(b * b)))
    corr = np.fft.irfft2(np.conj(np.fft.rfft2(b)) * np.fft.rfft2(a), s=a.shape) / norm
    corr = np.fft.fftshift(corr)
    cy, cx = corr.shape[0] // 2, corr.shape[1] // 2
    window = corr[cy - max_lag: cy + max_lag + 1, cx - max_lag: cx + max_lag + 1]
    iy, ix = np.unravel_index(int(np.argmax(window)), window.shape)

    def parabola(m1, m0, p1):
        denominator = m1 - 2 * m0 + p1
        return 0.0 if denominator == 0 else 0.5 * (m1 - p1) / denominator

    dy = iy - max_lag + (parabola(*window[iy - 1: iy + 2, ix]) if 0 < iy < window.shape[0] - 1 else 0.0)
    dx = ix - max_lag + (parabola(*window[iy, ix - 1: ix + 2]) if 0 < ix < window.shape[1] - 1 else 0.0)
    return dx * pixel, dy * pixel, float(window[iy, ix])


# --- the per-case analysis ----------------------------------------------------------------------


def check(checks, case, cid, category, what, estimate, reference, tolerance, verdict=None, note="", unit="dB"):
    if verdict is None:
        verdict = "pass" if (estimate is not None and math.isfinite(estimate) and abs(estimate - (reference or 0.0)) <= tolerance) else "FAIL"
    checks.append({"id": cid, "case": case, "category": category, "what": what, "estimate": estimate,
                   "reference": reference, "tolerance": tolerance, "verdict": verdict, "note": note, "unit": unit})


def analyze(case, calibration, checks, log=print):
    """Everything per case. Returns the result dict (arrays kept for the pair checks)."""
    import time
    loaded = load_image(case["directory"])
    if loaded is None:
        return None
    values, x, y, raw_path = loaded
    name = case["case"]
    g, s = case["geometry"], case["settings"]
    start = time.time()
    scene = build_scene(case, x, y, log)
    c, grid = scene.collection, scene.grid
    xx, yy = np.meshgrid(x, y)
    radar = c.radar
    sigma0 = (np.abs(values.astype(np.complex128)) ** 2 * slant_range(xx, yy, radar) ** 4
              / (calibration["K"] * response_scale(xx, yy, radar, g["srp_m"]))).astype(np.float32)
    del xx, yy
    kernels = fw.ipr_kernels(c, grid.pixel)
    powers = carrier_powers(scene, case)
    images = expected_images(scene, case, powers, kernels)
    mu = images["mu"]
    masks, s2_masks = class_masks(scene, case, powers["components"]["shadow"])
    rasters = scene.rasters
    log(f"  scene and expected images in {time.time() - start:.1f} s")
    result = {"case": name, "sigma0": sigma0, "mu": mu, "images": images, "masks": masks, "s2_masks": s2_masks,
              "x": x, "y": y, "raw_path": str(raw_path), "classes": {}, "stats": {}, "timings": dict(scene.timings)}
    theta_map = np.where(rasters["count"] > 0, rasters["theta_sum"] / np.maximum(rasters["count"], 1), np.nan)
    result["theta_map"] = theta_map.astype(np.float32)
    band, pol = s["band"], s["polarization"]
    wind = float(case["common"]["clutter"]["wind_mps"])
    *_, e_r, e_a, d_m = erosion(case, c, grid.pixel)
    result["erosion"] = {"e_r_m": e_r, "e_a_m": e_a, "d_m_m": d_m}
    area_pixel = grid.pixel**2
    block = int(round(16 * g["rho_m"] / grid.pixel))
    for k, mask in masks.items():
        n_ind = independent_samples(mask.sum() * area_pixel, case)
        entry = {"class": ref.CLASS_LABELS[k], "area_m2": float(mask.sum() * area_pixel), "n_ind": n_ind}
        result["classes"][k] = entry
        if n_ind < 400:
            entry["note"] = "area too small"
            continue
        m_mu = mu[mask].astype(np.float64)
        measured = float(sigma0[mask].astype(np.float64).mean())
        expected = float(m_mu.mean())
        se = math.sqrt(float(np.mean(m_mu**2)) / expected**2) / math.sqrt(n_ind) if expected > 0 else math.nan
        entry.update({"measured": measured, "expected": expected, "se": se,
                      "batch_se": batch_se(sigma0, mu, mask, block),
                      "theta_mean_deg": float(np.nansum(rasters["theta_sum"][mask]) / max(rasters["count"][mask].sum(), 1))})
        if k in ref.OPEN_CLASSES:
            tolerance = spk(4, se) + CAL_DB + TAB_DB + LEAK_DB
            check(checks, name, "S1", "A", f"{ref.CLASS_LABELS[k]}: 10 log(I/E)", db(measured / expected), 0.0, tolerance)
        if entry["batch_se"] > 1.5 * se:
            entry["texture_flag"] = "batch SE above 1.5 SE_k"
        # S2 against the class means at the local incidence.
        m2 = s2_masks.get(k)
        n2 = independent_samples(m2.sum() * area_pixel, case) if m2 is not None else 0.0
        if m2 is not None and n2 >= 400:
            measured2 = float(sigma0[m2].astype(np.float64).mean())
            expected2 = float(mu[m2].astype(np.float64).mean())
            mean_image = float(images["mu_class_mean"][m2].astype(np.float64).mean())
            theta_bar = float(np.nansum(rasters["theta_sum"][m2]) / max(rasters["count"][m2].sum(), 1))
            r1_value, tolerance_t, gated = ref.r1_at(k, band, pol, theta_bar)
            se2 = math.sqrt(float(np.mean(mu[m2].astype(np.float64) ** 2)) / expected2**2) / math.sqrt(n2)
            tolerance = (tolerance_t if math.isfinite(tolerance_t) else 1.5) + spk(4, se2) + CAL_DB
            if k in ref.FOREST_CLASSES:
                density = float(rasters["density_sum"][m2].sum() / max(rasters["count"][m2].sum(), 1))
                entry["a_struct_db"] = abs(10 * math.log10(density)) if density > 0 else math.inf
                tolerance += entry["a_struct_db"]
            deviation = db(measured2 / mean_image) if mean_image > 0 else math.nan
            # The scene offset Ê/Ẽ splits into Δ_state (soil state and stand structure: the
            # model without trunks against the class mean) and the trunk share (the model
            # against itself without trunks). Their sum, the scene offset, bounds the explained
            # verdict.
            no_trunk = float(images["mu_no_trunk"][m2].astype(np.float64).mean())
            delta_state = db(no_trunk / mean_image) if mean_image > 0 and no_trunk > 0 else math.nan
            trunk_share = db(expected2 / no_trunk) if no_trunk > 0 else math.nan
            scene_offset = db(expected2 / mean_image) if mean_image > 0 else math.nan
            entry.update({"s2_measured": measured2, "s2_class_mean": mean_image, "s2_theta_deg": theta_bar,
                          "s2_n_ind": n2, "delta_state_db": delta_state, "trunk_share_db": trunk_share,
                          "r1_db": r1_value,
                          "m_k_db": float(ref.class_mean_db(k, band, pol, math.radians(theta_bar), wind)),
                          "s2_tolerance_db": tolerance})
            if gated and (band == "x" or k == 4):
                if math.isfinite(deviation) and abs(deviation) <= tolerance:
                    verdict = "pass"
                elif math.isfinite(deviation) and abs(deviation) <= tolerance + abs(scene_offset):
                    verdict = "explained (Δ_state + trunk)"
                else:
                    verdict = "FAIL"
                category = "B"
            else:
                verdict, category = "R", "R"
            offsets = f"Δ_state {delta_state:+.2f} dB; trunk share {trunk_share:+.2f} dB"
            check(checks, name, "S2", category, f"{ref.CLASS_LABELS[k]}: 10 log(I/Ẽ) at {theta_bar:.1f} deg", deviation,
                  0.0, tolerance, verdict, f"{offsets}; R1 {r1_value:.2f} dB; measured - R1 "
                  f"{db(measured2) - r1_value:+.2f} dB" if math.isfinite(r1_value) else offsets)
        # S3: the forest column against the full forward model.
        if k in ref.FOREST_CLASSES:
            forest_s3(case, scene, powers, sigma0, mu, mask, k, se, checks, entry)
        # A1 / A2: amplitude statistics on the independent lattice.
        sampled = lattice(mask, case)
        ratio = (sigma0[sampled] / np.maximum(mu[sampled], 1e-30)).astype(np.float64)
        entry["x_samples"] = ratio
        if ratio.size >= 1000 and k in ref.STATIC_CLASSES:
            moment = float(np.mean(ratio**2) / np.mean(ratio) ** 2)
            check(checks, name, "A1", "A", f"{ref.CLASS_LABELS[k]}: mean(X^2)/mean(X)^2", moment, 2.0,
                  8.0 / math.sqrt(ratio.size), note=f"N {ratio.size}, KS {ks_exponential(ratio):.4f}", unit="")
            entry["second_moment"] = moment
            entry["ks"] = ks_exponential(ratio)
        elif ratio.size >= 100:
            moment = float(np.mean(ratio**2) / np.mean(ratio) ** 2)
            entry["second_moment"] = moment
            entry["ks"] = ks_exponential(ratio)
            if k not in ref.STATIC_CLASSES:
                shape = _sea_references().k_shape_estimates(ratio)
                entry["k_shape"] = shape
                check(checks, name, "A2", "R", f"{ref.CLASS_LABELS[k]}: mean(X^2)/mean(X)^2, nu ML {shape['ml']:.3g}",
                      moment, 2.0, math.nan, "R", unit="")
    configuration_checks(case, scene, checks, result)
    registration_check(case, scene, sigma0, mu, images, checks, result)
    if s["preset"] == "hilly_forest":
        terrain_shadow(case, scene, sigma0, images, checks, result)
    result["powers_total"] = {k: float(np.sum(v)) for k, v in powers.items() if isinstance(v, np.ndarray)}
    result["components"] = powers["components"]
    result["timings"]["analysis_s"] = time.time() - start
    return result


def forest_s3(case, scene, powers, sigma0, mu, mask, k, se, checks, entry):
    """S3: I_k against E_k from the full model; SE_sub from the canopy and trunk carriers
    imaged into the mask (one dither draw each), E_march from their mean crossings."""
    grid, c = scene.grid, scene.collection
    band = case["settings"]["band"]
    contributions, squares, crossings, rays = 0.0, 0.0, 0.0, 0
    for name, (x, y, z) in (("ground", (scene.ground["x"], scene.ground["y"], scene.ground["z"])),
                            ("canopy", (scene.canopy["x"], scene.canopy["y"], scene.canopy["z"])),
                            ("trunk", (scene.trunks["x"], scene.trunks["y"], scene.trunks["z"]))):
        if x.size == 0:
            continue
        r, col, inside = grid.index(x, c.image_y(y, z))
        selected = np.zeros(x.size, bool)
        selected[inside] = mask[r[inside], col[inside]]
        p = powers[name][selected]
        contributions += float(p.sum())
        if name != "ground":
            squares += float(np.sum(p**2))
        crossing = scene.march[name][2][selected]
        crossings += float(crossing.sum())
        rays += int(selected.sum())
    se_sub = math.sqrt(squares) / contributions if contributions > 0 else math.inf
    kappa = float(np.mean(ref.kappa_by_template(band)[:2]))
    slope = 1.0 / math.tan(c.theta)
    e_march = 2.0 * kappa * (crossings / max(rays, 1)) * 0.5 * scene.layers.spacing * math.sqrt(1 + slope * slope)
    measured = float(sigma0[mask].astype(np.float64).mean())
    expected = float(mu[mask].astype(np.float64).mean())
    tolerance = spk(4, se) + 10 * math.log10(1 + 4 * se_sub + e_march) + CAL_DB + TAB_DB + LEAK_DB
    entry.update({"se_sub": se_sub, "e_march": e_march})
    check(checks, case["case"], "S3", "A", f"{ref.CLASS_LABELS[k]}: 10 log(I/E), full column", db(measured / expected), 0.0,
          tolerance, note=f"SE_sub {se_sub:.2e}, E_march {e_march:.3f}")


def configuration_checks(case, scene, checks, result):
    """G0 (delay support covers the export), G1 (patch spacing), G2 (visibility interval),
    G3 (carriers per row, R)."""
    name, g = case["case"], case["geometry"]
    layers = scene.layers
    i, j = layers.nearest(scene.ground["x"], scene.ground["y"])
    region_elevation = layers["elevation"][j, i]
    surface = region_elevation + np.where(layers["canopy_template"][j, i] != ref.NO_TEMPLATE, layers["canopy_top"][j, i], 0.0)
    low, high = g["elevation_range_assumed_m"]
    top = float(surface.max())
    margin = float(case["common"]["geometry"]["height_margin_m"])
    ok = float(region_elevation.min()) >= low - 1e-6 and top <= high + margin
    check(checks, name, "G0", "A", "delay support covers the region's heights", float(region_elevation.min()), low, 0.0,
          "pass" if ok else "FAIL", f"elevation {region_elevation.min():.2f} to {region_elevation.max():.2f} m, surface top "
          f"{top:.2f} m; assumed {low:g} to {high:g} + {margin:g} m", unit="m")
    logged = run_log(case["directory"])
    # G1: Delta = L / ceil(L / min(c / 2 B_r, lambda / 2 dphi_a)), dphi_a from the first and last TX.
    start, end = np.array(g["platform_start_m"]), np.array(g["platform_end_m"])
    center = np.array([*g["region_center_m"], 0.0])
    u, v = start - center, end - center
    aperture = math.acos(float(np.dot(u, v) / (np.linalg.norm(u) * np.linalg.norm(v))))
    limit = min(C0 / (2 * g["waveform_bandwidth_hz"]), g["wavelength_m"] / (2 * aperture))
    rule = layers.spacing / math.ceil(layers.spacing / limit - 1e-12)
    expected = g["expected_patch_spacing_m"]
    result["patch_spacing_rule_m"] = rule
    if logged is None:
        check(checks, name, "G1", "A", "patch spacing", math.nan, expected, 0.0, "FAIL", "no prepare log line", unit="m")
    else:
        verdict = "pass" if (abs(logged[0] - rule) < 1e-9 and abs(rule - expected) < 1e-9) else "FAIL"
        check(checks, name, "G1", "A", "patch spacing", logged[0], expected, 0.0, verdict, f"spacing rule {rule:g} m", unit="m")
    # G2: tau = the largest 2^a 5^b ns (a, b <= 9) within Delta H' / (2 h_max v_h) (level flight).
    canopy = np.where(layers["canopy_template"] != ref.NO_TEMPLATE, layers["canopy_top"], 0.0)
    z_max = float(np.max(layers["elevation"] + canopy))
    e_min = float(layers["elevation"].min())
    clearance = g["altitude_m"] - z_max
    relief = z_max - e_min
    bound_s = rule * clearance / (2.0 * relief * g["speed_mps"]) if relief > 0 else math.inf
    divisors = sorted(2**a * 5**b for a in range(10) for b in range(10))
    tau = max((d for d in divisors if d <= bound_s * 1e9 * (1 + 1e-12)), default=0)
    neighbors = {tau}
    for d in divisors:
        if abs(d - bound_s * 1e9) <= 1e-6 * bound_s * 1e9:
            neighbors.add(d)
    result["tau_ns"] = tau
    if logged is None:
        check(checks, name, "G2", "A", "visibility interval", math.nan, tau, 0.0, "FAIL", "no prepare log line", unit="ns")
    else:
        verdict = "pass" if logged[2] in neighbors else "FAIL"
        check(checks, name, "G2", "A", "visibility interval", logged[2], tau, 0.0, verdict,
              f"tau_bound {bound_s * 1e3:.2f} ms; the geometry study gives 62.5-200 ms", unit="ns")
    # G3 (R): carriers per row against the script's count and the geometry study's estimate.
    ground_count = int(scene.ground["x"].size)
    count = ground_count + scene.canopy["x"].size + scene.trunks["x"].size
    result["carriers_per_row_script"] = count
    result["carriers_per_row_logged"] = logged[1] if logged else None
    check(checks, name, "G3", "R", "carriers per row", logged[1] if logged else math.nan, count, math.nan, "R",
          f"script count {count} (ground {ground_count}, canopy {scene.canopy['x'].size}, trunks {scene.trunks['x'].size}); "
          f"study estimate {g['carriers_per_row_estimate']:.3g}", unit="")


def registration_check(case, scene, sigma0, mu, images, checks, result):
    """Reg: the 4 x 4-cell moving averages in dB cross-correlated, image minus 50 m."""
    g, grid = case["geometry"], scene.grid
    size = max(1, int(round(4 * g["rho_m"] / grid.pixel)))
    border = int(math.ceil(min(50.0, 0.25 * g["image_m"]) / grid.pixel))  # 50 m; a quarter of a small image
    valid = np.zeros(grid.shape, bool)
    valid[border:-border, border:-border] = True
    if valid.sum() < 100:
        check(checks, case["case"], "Reg", "A", "registration offset", math.nan, 0.0, 0.0, "invalid",
              "too little image outside the border", unit="m")
        return
    lag = int(math.ceil(8 * g["rho_ground_m"] / grid.pixel))
    dx, dy, peak = registration(sigma0, mu, valid, size, grid.pixel, lag)
    _, _, peak_flat = registration(sigma0, images["mu_flat"], valid, size, grid.pixel, lag)
    result["registration"] = {"dx_m": dx, "dy_m": dy, "peak": peak, "peak_flat": peak_flat}
    ok = abs(dy) <= 0.5 * g["rho_ground_m"] and abs(dx) <= 0.5 * g["rho_m"]
    check(checks, case["case"], "Reg", "A", "registration offset (azimuth, range)", math.hypot(dx, dy), 0.0, 0.0,
          "pass" if ok else "FAIL", f"azimuth {dx:+.3f} m (tol ±{0.5 * g['rho_m']:.3f}), range {dy:+.3f} m "
          f"(tol ±{0.5 * g['rho_ground_m']:.3f}); peak {peak:.3f}, with heights 0: {peak_flat:.3f}", unit="m")


def terrain_shadow(case, scene, sigma0, images, checks, result):
    """Sh-R (R): terrain-shadowed area (march) against the dark area of the 4 x 4-cell multilook
    more than 15 dB below mu computed with Tr = 1."""
    g, grid = case["geometry"], scene.grid
    blocked = scene.march["ground"][0]
    expected_area = float(np.sum(scene.ground["area"][blocked == 1]))
    size = max(1, int(round(4 * g["rho_m"] / grid.pixel)))
    looks = block_mean(sigma0.astype(np.float64), size)
    reference = block_mean(images["mu_notr"].astype(np.float64), size)
    dark = (reference > 0) & (looks < reference * 10 ** (-1.5))
    measured_area = float(dark.sum()) * (size * grid.pixel) ** 2
    result["terrain_shadow"] = {"expected_m2": expected_area, "measured_m2": measured_area}
    check(checks, case["case"], "Sh-R", "R", "terrain-shadow area (m^2)", measured_area, expected_area, math.nan, "R",
          f"expected {expected_area:.0f} m^2 with terrain Tr = 0 ({100 * expected_area / g['region_m'] ** 2:.3f} % of the region)",
          unit="m^2")
