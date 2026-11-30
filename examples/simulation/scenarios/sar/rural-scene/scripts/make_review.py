# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Build the terrain visual review page and its automated checks from a run_review.sh run.

    python scripts/make_review.py RUN_DIR [--case OTHER_RUN/CASE ...]

Reads every case directory (case.json, the block writer's final image, the prepare log and the
layer export) and the point-target calibrations, runs the self-checks K0 (references.py) and K2
(forward.py), the per-case checks (analysis.py: S1, S2, S3, A1, A2, Reg, Sh-R, G0-G3) and the
pair checks here (K1, P1, C1-C3, Sh-T, D1-D3), and writes
RUN_DIR/review/: the PNGs, summary.json (every check with its estimate, reference, tolerance
and verdict), summary.md and index.html. sea-clutter-sar's scripts/inline_page.py then writes
index-standalone.html. Each --case names a case directory of another run that replaces (or adds)
the case of its name. It runs on the CPU (REVIEW_WORKERS processes for the march).

Check categories: A consistency (pass or a diagnosed cause), B realism
(may be explained by the scene's own state, Δ_state), R reported.
"""

from __future__ import annotations

import argparse
import hashlib
import html
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import yaml

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import analysis as an  # noqa: E402
import forward as fw  # noqa: E402
import references as ref  # noqa: E402
import render as rd  # noqa: E402

SINGLE_LOOK_DB = (-35.0, 5.0)
MULTILOOK_DB = (-30.0, 0.0)
RATIO_DB = (-10.0, 10.0)
DISPLAY_MAX = 2000
COMPONENT_CHECK = {"canopy": "C1", "shadow": "C2", "trunk": "C3"}


# --- loading ------------------------------------------------------------------------------------


def run_status(run):
    status = {}
    path = run / "status.txt"
    if path.exists():
        for line in path.read_text().splitlines():
            fields = line.split()  # name, exit, wall seconds[, seconds in curf-run]
            status[fields[0]] = (int(fields[1]), int(fields[-1]))
    return status


def load_case(directory, status):
    case = json.loads((directory / "case.json").read_text())
    case["case"] = directory.name
    case["directory"] = directory
    case["status"] = status.get(directory.name, (None, None))
    case["source_run"] = None
    return case


def load_cases(run, overrides=()):
    status = run_status(run)
    cases = {p.parent.name: load_case(p.parent, status) for p in sorted(run.glob("*/case.json"))}
    for directory in overrides:
        directory = directory.resolve()
        case = load_case(directory, run_status(directory.parent))
        if case["calibration"]:
            raise SystemExit(f"{directory}: a calibration cannot replace the run's own")
        case["source_run"] = directory.parent.name
        cases[directory.name] = case
    return dict(sorted(cases.items()))


def describe(case):
    s = case["settings"]
    parts = [s["preset"].replace("_", " "), f"{s['band'].upper()} {s['polarization'].upper()}",
             f"{float(s['incidence_deg']):g} deg", f"{case['geometry']['rho_m']:.3g} m"]
    off = [k for k, v in (s.get("components") or {}).items() if not v]
    if off:
        parts.append("off: " + ", ".join(off))
    return ", ".join(parts)


def settings_key(case, *without):
    s = {k: v for k, v in case["settings"].items() if k not in without}
    return json.dumps({"settings": s, "overrides": case.get("overrides") or {}}, sort_keys=True)


# --- pair checks --------------------------------------------------------------------------------


def pairs(cases, results):
    """(kind, base, other): pol (VV base, HH other), control (on base, off other), rerun."""
    out = []
    names = [n for n, c in cases.items() if not c["calibration"] and n in results]
    for a in names:
        for b in names:
            if a == b or a.endswith("-rerun") or b.endswith("-rerun"):
                continue
            ca, cb = cases[a], cases[b]
            if ca["settings"].get("polarization") == "vv" and cb["settings"].get("polarization") == "hh" \
                    and settings_key(ca, "polarization") == settings_key(cb, "polarization"):
                out.append(("pol", a, b))
            if not ca["settings"].get("components") and cb["settings"].get("components") \
                    and settings_key(ca, "components") == settings_key(cb, "components"):
                out.append(("control", a, b))
        if a.endswith("-rerun") and a[: -len("-rerun")] in cases:
            out.append(("rerun", a[: -len("-rerun")], a))
    return out


def mean_over(values, mask):
    return float(values[mask].astype(np.float64).mean())


def pair_check(kind, base, other, cases, results, checks, figures, out):
    """One pair's checks; run as soon as both cases are analyzed, while their scene is cached."""
    rb, ro = results[base], results[other]
    if kind == "rerun":
        determinism(base, other, rb, ro, checks)
        return
    if rb["sigma0"].shape != ro["sigma0"].shape:
        return
    if kind == "pol":
        band = cases[base]["settings"]["band"]
        for k, mask in rb["masks"].items():
            entry = rb["classes"][k]
            if entry.get("n_ind", 0) < 400 or "se" not in entry:
                continue
            measured = an.db(mean_over(ro["sigma0"], mask) / mean_over(rb["sigma0"], mask))
            expected = an.db(mean_over(ro["mu"], mask) / mean_over(rb["mu"], mask))
            tolerance = 10 * math.log10(1 + 4 * math.sqrt(2) * entry["se"]) + 2 * an.TAB_DB + an.LEAK_DB
            theta = entry["theta_mean_deg"]
            r1_hh, _, _ = ref.r1_at(k, band, "hh", theta)
            r1_vv, _, _ = ref.r1_at(k, band, "vv", theta)
            model = float(ref.class_mean_db(k, band, "hh", math.radians(theta)) - ref.class_mean_db(k, band, "vv", math.radians(theta)))
            an.check(checks, f"{other} / {base}", "P1", "A", f"{ref.CLASS_LABELS[k]}: HH/VV image - model",
                     measured - expected, 0.0, tolerance,
                     note=f"image HH-VV {measured:+.2f} dB, mu {expected:+.2f} dB; class means {model:+.2f} dB; "
                          f"R1 {r1_hh - r1_vv:+.2f} dB (B)")
    if kind == "control":
        off = [k for k, v in (cases[other]["settings"].get("components") or {}).items() if not v]
        cid = COMPONENT_CHECK.get(off[0], "C?") if off else "C?"
        control_checks(cid, base, other, rb, ro, cases, checks, figures, out)


def control_checks(cid, base, other, rb, ro, cases, checks, figures, out):
    label = f"{other} / {base}"
    for k, mask in rb["masks"].items():
        entry = rb["classes"][k]
        if entry.get("n_ind", 0) < 400 or "se" not in entry:
            continue
        ratio = an.db(mean_over(ro["sigma0"], mask) / mean_over(rb["sigma0"], mask))
        if k in ref.OPEN_CLASSES:
            an.check(checks, label, f"{cid}(a)", "A", f"{ref.CLASS_LABELS[k]}: open mask unchanged", ratio, 0.0, 0.10)
        elif cid == "C3":
            expected = an.db(mean_over(rb["mu"], mask) / mean_over(ro["mu"], mask))
            tolerance = an.spk(4, entry["se"]) + 10 * math.log10(1.01) + an.LEAK_DB
            an.check(checks, label, "C3(b)", "A", f"{ref.CLASS_LABELS[k]}: trunk share, image - model", -ratio - expected,
                     0.0, tolerance, note=f"image on/off {-ratio:+.2f} dB, model {expected:+.2f} dB")
        else:
            an.check(checks, label, f"{cid}(c)", "R", f"{ref.CLASS_LABELS[k]}: delta sigma0 off - on", ratio, math.nan,
                     math.nan, "R")
    size = max(1, int(round(4 * cases[base]["geometry"]["rho_m"] / cases[base]["geometry"]["pixel_m"])))
    looks_on = an.block_mean(rb["sigma0"].astype(np.float64), size)
    looks_off = an.block_mean(ro["sigma0"].astype(np.float64), size)
    ratio_db = 10 * np.log10(np.maximum(looks_off, 1e-12) / np.maximum(looks_on, 1e-12))
    path = f"{other}-ratio.png"
    factor = max(1, int(math.ceil(DISPLAY_MAX / 4 / ratio_db.shape[1])))
    rd.panel(out / path, rd.upsample(rd.colormap(ratio_db, *RATIO_DB, rd.DIVERGING), factor),
             f"{other} / {base}: 4x4-cell ratio", [f"10 log10(off / on), {RATIO_DB[0]:g} to {RATIO_DB[1]:g} dB"],
             bar=(*RATIO_DB, "dB", rd.DIVERGING), footer="azimuth x ->, far range up")
    figures.setdefault(other, []).append((path, "control / base ratio"))
    if cid == "C3":
        mu_off = an.block_mean(ro["mu"].astype(np.float64), size)
        bright_on = int(np.sum(looks_on > 10 * mu_off))
        bright_off = int(np.sum(looks_off > 10 * mu_off))
        an.check(checks, label, "C3(c)", "R", "bright 4x4-cell peaks > 10 dB above mu_off (on, off)", bright_on, bright_off,
                 math.nan, "R", unit="")
    if cid == "C2":
        tree_line_shadow(base, other, rb, ro, cases, checks, figures, out)


def tree_line_shadow(base, other, rb, ro, cases, checks, figures, out):
    """Sh-T: equivalent shadow length behind far canopy edges, shadow-on against off runs."""
    case = cases[base]
    g = case["geometry"]
    scene = an._SCENES.get(rb.get("scene_key"))
    if scene is None:
        scene = an.build_scene(case, rb["x"], rb["y"])
    layers, c, grid = scene.layers, scene.collection, scene.grid
    spacing = layers.spacing
    rho = g["rho_m"]
    e_r = rb["erosion"]["e_r_m"]
    origin, size = scene.origin, scene.region_m
    xs, ys = layers.cell_centers()
    columns = np.nonzero((xs >= origin[0] + 50) & (xs <= origin[0] + size - 50))[0]
    rows = np.nonzero((ys >= origin[1] + 50) & (ys <= origin[1] + size - 50))[0]
    step = int(math.ceil(2 * rho / spacing))
    template, top = layers["canopy_template"], layers["canopy_top"]
    measured, expected = [], []
    profiles_m, profiles_e = [], []
    distance = np.arange(0.0, 60.0, grid.pixel)
    for ci in columns[::step]:
        tall = (template[rows, ci] != ref.NO_TEMPLATE) & (top[rows, ci] >= 8.0)
        open_ = template[rows, ci] == ref.NO_TEMPLATE
        run = 0
        for index in range(rows.size - 1):
            run = run + 1 if tall[index] else 0
            if run * spacing < 10.0 or tall[index + 1]:
                continue
            t_max = float(top[rows[index - run + 1: index + 1], ci].max())
            yj = ys[rows[index]]
            ze = float(layers.bilinear("elevation", xs[ci], yj))
            ex, ey = layers.slope(xs[ci], yj)
            theta_l = float(c.local_incidence(xs[ci], yj, ze, ex, ey))
            needed = (t_max + 2.0) * math.tan(theta_l) + 30.0
            span = int(math.ceil(needed / spacing))
            if index + 1 + span > rows.size or not open_[index + 1: index + 1 + span].all():
                break
            y_edge = float(c.image_y(yj, ze))
            low, high = y_edge + e_r, y_edge + (t_max + 2.0) * math.tan(theta_l) + 20.0
            column = int(np.argmin(np.abs(grid.x - xs[ci])))
            window = (grid.y >= low) & (grid.y <= high)
            reference = window & (grid.y >= high - 15.0)
            if window.sum() < 4 or reference.sum() < 2:
                break
            off_i, on_i = ro["sigma0"][window, column].astype(np.float64), rb["sigma0"][window, column].astype(np.float64)
            off_m, on_m = ro["mu"][window, column].astype(np.float64), rb["mu"][window, column].astype(np.float64)
            ref_i = ro["sigma0"][reference, column].astype(np.float64).mean()
            ref_m = ro["mu"][reference, column].astype(np.float64).mean()
            measured.append(float(np.sum(off_i - on_i) * grid.pixel / ref_i))
            expected.append(float(np.sum(off_m - on_m) * grid.pixel / ref_m))
            along = (grid.y - y_edge)
            pick = (along >= 0) & (along < distance[-1] + grid.pixel)
            profiles_m.append(np.interp(distance, along[pick], (ro["sigma0"][pick, column] - rb["sigma0"][pick, column]) / ref_i))
            profiles_e.append(np.interp(distance, along[pick], (ro["mu"][pick, column] - rb["mu"][pick, column]) / ref_m))
            break
    label = f"{other} / {base}"
    if len(measured) < 30:
        an.check(checks, label, "Sh-T", "R", "tree-line shadow: too few edges", len(measured), 30, math.nan, "R", unit="lines")
    else:
        diff = np.array(measured) - np.array(expected)
        se_line = float(diff.std(ddof=1) / math.sqrt(diff.size))
        ell = float(np.mean(expected))
        tolerance = 4 * se_line + 2.5 * spacing + ell * math.tan(0.5 * g["aperture_angle_rad"])
        an.check(checks, label, "Sh-T", "A", "tree-line equivalent shadow length (m)", float(np.mean(measured)), ell,
                 tolerance, note=f"{diff.size} lines, SE_line {se_line:.3f} m", unit="m")
    if profiles_m:
        path = f"{base}-tree-line-shadow.png"
        rd.profile_plot(out / path, "tree-line shadow: (off - on) / off reference", distance,
                        [(np.mean(profiles_m, axis=0), f"image, {len(profiles_m)} lines"), (np.mean(profiles_e, axis=0), "model")],
                        "image range from the edge (m)", "relative deficit")
        figures.setdefault(other, []).append((path, "Sh-T profiles"))
    # Reported (B): open-ground pixels with a 4 x 4-cell on/off ratio below 0.5.
    rasters = scene.rasters
    open_pixels = np.zeros(rb["sigma0"].shape, bool)
    for k in ref.OPEN_CLASSES:
        open_pixels |= rasters["present"][k]
    open_pixels &= ~rasters["canopy_any"]
    size = max(1, int(round(4 * rho / grid.pixel)))
    ratio = an.block_mean(rb["sigma0"].astype(np.float64), size) / np.maximum(an.block_mean(ro["sigma0"].astype(np.float64), size), 1e-30)
    open_blocks = an.block_mean(open_pixels.astype(np.float64), size) == 1.0
    fraction = float(np.mean(ratio[open_blocks] < 0.5)) if open_blocks.any() else math.nan
    ground = scene.ground
    open_patch = np.isin(ground["cls"], ref.OPEN_CLASSES) & (ground["template"] == ref.NO_TEMPLATE)
    tr = fw.transmissivity(*scene.march["ground"][:2], ref.kappa_by_template(case["settings"]["band"]))
    expected_fraction = float(np.mean(tr[open_patch] < 0.5)) if open_patch.any() else math.nan
    an.check(checks, label, "Sh-T(B)", "B", "open-ground 4x4-cell ratio on/off < 0.5 (fraction)", fraction, expected_fraction,
             math.nan, "R", unit="")


def determinism(base, other, rb, ro, checks):
    a = np.fromfile(rb["raw_path"], np.uint8)
    b = np.fromfile(ro["raw_path"], np.uint8)
    identical = a.size == b.size and bool(np.array_equal(a, b))
    note = "bitwise identical"
    if not identical:
        va = np.fromfile(rb["raw_path"], np.complex64)
        vb = np.fromfile(ro["raw_path"], np.complex64)
        if va.size == vb.size:
            note = f"max relative difference {float(np.max(np.abs(va - vb)) / max(np.max(np.abs(va)), 1e-30)):.3e}"
        else:
            note = "image sizes differ"
    an.check(checks, f"{other} / {base}", "D1", "A", "rerun image bitwise identical", 0.0 if identical else 1.0, 0.0, 0.0,
             "pass" if identical else "FAIL", note, unit="")


def layer_identity(cases, checks):
    """D2: every case of one surface exports byte-identical layer files (layers.sha256.json)."""
    groups = {}
    for name, case in cases.items():
        if case["calibration"] or not case.get("terrain"):
            continue
        surface = {k: v for k, v in case["terrain"]["surface"].items() if k != "layers_export"}
        record = case["directory"] / "layers.sha256.json"
        if not record.exists():
            continue
        groups.setdefault(json.dumps(surface, sort_keys=True), []).append((name, json.loads(record.read_text())["files"]))
    for key, members in groups.items():
        preset = json.loads(key)["preset"]
        reference = members[0][1]
        differing = [name for name, files in members[1:] if files != reference]
        an.check(checks, f"{preset} ({len(members)} cases)", "D2", "A", "layer files and instances.bin identical (SHA-256)",
                 float(len(differing)), 0.0, 0.0, "pass" if not differing else "FAIL",
                 "differ: " + ", ".join(differing) if differing else ", ".join(n for n, _ in members), unit="")


def pipeline_diff(a, b, path=""):
    if isinstance(a, dict) and isinstance(b, dict):
        out = []
        for key in sorted(set(a) | set(b)):
            out += pipeline_diff(a.get(key), b.get(key), f"{path}.{key}")
        return out
    if isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        out = []
        for index, (x, y) in enumerate(zip(a, b)):
            out += pipeline_diff(x, y, f"{path}[{index}]")
        return out
    return [] if a == b else [path]


def control_pairing(cases, results, checks):
    """D3: the pipelines of each control pair differ only in the clutter's components."""
    for kind, base, other in pairs(cases, results):
        if kind != "control":
            continue
        documents = []
        for name in (base, other):
            text = (cases[name]["directory"] / "pipeline.yaml").read_text()
            text = text.replace(str(cases[name]["directory"].resolve()), "<CASE>")
            documents.append(yaml.safe_load(text))
        differences = pipeline_diff(*documents)
        allowed = [d for d in differences if d.startswith(".models.terrain_clutter.params.components")]
        ok = bool(allowed) and len(allowed) == len(differences)
        an.check(checks, f"{other} / {base}", "D3", "A", "pipelines differ only in the varied key", float(len(differences) - len(allowed)),
                 0.0, 0.0, "pass" if ok else "FAIL", "; ".join(differences[:6]), unit="")


# --- rendering ----------------------------------------------------------------------------------


def preview_layers(case, out, previews):
    """Layer previews of the case's surface (once per export)."""
    directory = an.layers_directory(case["directory"])
    key = str(directory)
    if key in previews:
        return previews[key]
    layers = fw.Layers.load(directory)
    preset = case["settings"]["preset"]
    stem = f"layers-{preset}-{hashlib.sha1(key.encode()).hexdigest()[:6]}"
    factor = max(1, int(math.ceil(max(layers.nx, layers.ny) / 1000)))
    extent = (layers.x0, layers.x0 + layers.nx * layers.spacing, layers.y0, layers.y0 + layers.ny * layers.spacing)
    g = case["geometry"]
    region = (g["region_origin_m"][0], g["region_origin_m"][0] + g["region_m"]), (g["region_origin_m"][1], g["region_origin_m"][1] + g["region_m"])
    items = []
    span = f"{extent[1] - extent[0]:.0f} m x {extent[3] - extent[2]:.0f} m, north (+y) up, clutter region in red"
    classes = rd.class_rgb(layers["land_cover"][::factor, ::factor])
    rd.rect_outline(classes, *region, extent, (255, 0, 0))
    rd.panel(out / f"{stem}-classes.png", classes, f"{preset}: land cover", [span], legend=rd.class_legend())
    items.append((f"{stem}-classes.png", "land-cover class map"))
    elevation = rd.downsample_mean(layers["elevation"].astype(np.float64), factor)
    shade = rd.hillshade(elevation, layers.spacing * factor)
    rgb = np.repeat((shade * 200 + 40).astype(np.uint8)[:, :, None], 3, axis=2)
    band = np.floor(elevation / 5.0)
    contour = (band != np.roll(band, 1, 0)) | (band != np.roll(band, 1, 1))
    rgb[contour] = (120, 60, 0)
    rd.rect_outline(rgb, *region, extent, (255, 0, 0))
    rd.panel(out / f"{stem}-hillshade.png", rgb, f"{preset}: hillshade, 5 m contours",
             [f"elevation {layers['elevation'].min():.1f} to {layers['elevation'].max():.1f} m"])
    items.append((f"{stem}-hillshade.png", "hillshade"))
    canopy = layers["canopy_top"].astype(np.float64)
    canopy = np.where(layers["canopy_template"] != ref.NO_TEMPLATE, canopy, 0.0)
    top = canopy[: (layers.ny // factor) * factor, : (layers.nx // factor) * factor].reshape(
        layers.ny // factor, factor, layers.nx // factor, factor).max(axis=(1, 3))
    rd.panel(out / f"{stem}-canopy.png", rd.colormap(top, 0, 35), f"{preset}: canopy top height", [span],
             bar=(0, 35, "m", rd.SEQUENTIAL))
    items.append((f"{stem}-canopy.png", "canopy top"))
    moisture = rd.downsample_mean(layers["soil_moisture"].astype(np.float64), factor)
    rd.panel(out / f"{stem}-moisture.png", rd.colormap(moisture, 0.09, 0.31), f"{preset}: soil moisture", [span],
             bar=(0.09, 0.31, "m3/m3", rd.SEQUENTIAL))
    items.append((f"{stem}-moisture.png", "soil moisture"))
    rms = rd.downsample_mean(layers["soil_rms_height"].astype(np.float64), factor) * 100
    rd.panel(out / f"{stem}-rms.png", rd.colormap(rms, 0.15, 2.9), f"{preset}: soil rms height", [span],
             bar=(0.15, 2.9, "cm", rd.SEQUENTIAL))
    items.append((f"{stem}-rms.png", "soil rms height"))
    # Instances: crown outlines over the class map in a 200 m crop at the region center.
    center = g["region_center_m"]
    half = 100.0
    i0, j0 = layers.nearest(center[0] - half, center[1] - half)
    i1, j1 = layers.nearest(center[0] + half, center[1] + half)
    crop = rd.class_rgb(layers["land_cover"][j0:j1, i0:i1])
    zoom = max(1, 800 // max(crop.shape[0], 1))
    crop = rd.upsample(crop, zoom)
    crop_extent = (layers.x0 + i0 * layers.spacing, layers.x0 + i1 * layers.spacing, layers.y0 + j0 * layers.spacing,
                   layers.y0 + j1 * layers.spacing)
    table = layers.instances
    count = 0
    if table is not None:
        inside = ((table["x_m"] >= crop_extent[0]) & (table["x_m"] < crop_extent[1])
                  & (table["y_m"] >= crop_extent[2]) & (table["y_m"] < crop_extent[3]))
        rows = table[inside]
        count = rows.size
        rd.ellipses(crop, np.stack([rows["x_m"], rows["y_m"]], 1), rows["crown_semi_major_m"], rows["crown_semi_minor_m"],
                    rows["crown_rotation_rad"], [rd.TEMPLATE_COLORS[min(int(t), 3)] for t in rows["template_id"]], crop_extent)
    legend = [(c, n) for c, n in zip(rd.TEMPLATE_COLORS, ["broadleaf", "conifer", "shrub", "hedgerow"])]
    rd.panel(out / f"{stem}-instances.png", crop, f"{preset}: vegetation instances (200 m at the region center)",
             [f"{count} crowns outlined over the class map; {0 if table is None else table.size} instances in the scene"],
             legend=legend)
    items.append((f"{stem}-instances.png", "instance outlines"))
    generator = layers.manifest.get("generator", {})
    previews[key] = (items, generator)
    return previews[key]


def render_case(case, result, out, figures):
    name, g = case["case"], case["geometry"]
    sigma0 = result["sigma0"].astype(np.float64)
    pixel = g["pixel_m"]
    factor = max(1, int(math.ceil(sigma0.shape[1] / DISPLAY_MAX)))
    shown = rd.downsample_mean(sigma0, factor)
    note = f"single look, {pixel:g} m pixels" if factor == 1 else f"display average of {factor} x {factor} pixels"
    lines = [describe(case), f"{note}; receiver noise off"]
    rd.panel(out / f"{name}-image.png", rd.gray(10 * np.log10(np.maximum(shown, 1e-12)), *SINGLE_LOOK_DB),
             f"{name}: sigma0", lines, bar=(*SINGLE_LOOK_DB, "dB", None),
             footer=f"azimuth x ->   {g['image_m']:.0f} m x {g['image_m']:.0f} m, far range up")
    items = [(f"{name}-image.png", "sigma0, single look")]
    size = max(1, int(round(4 * g["rho_m"] / pixel)))
    looks = an.block_mean(sigma0, size)
    zoom = max(1, int(DISPLAY_MAX // 2 // looks.shape[1]))
    rd.panel(out / f"{name}-multilook.png", rd.upsample(rd.gray(10 * np.log10(np.maximum(looks, 1e-12)), *MULTILOOK_DB), zoom),
             f"{name}: sigma0, 4 x 4-cell multilook", [describe(case), "receiver noise off"], bar=(*MULTILOOK_DB, "dB", None),
             footer="azimuth x ->, far range up")
    items.append((f"{name}-multilook.png", "4 x 4-cell multilook"))
    # The region in image geometry: classes at their image positions, mask outlines.
    rasters = an._SCENES[result["scene_key"]].rasters if result.get("scene_key") in an._SCENES else None
    if rasters is not None:
        classes = np.full(sigma0.shape, 255, np.uint8)
        for k in range(8):
            classes[rasters["present"][k]] = k
        for _ in range(3):  # fill the pixels no patch center falls on from their range neighbor
            holes = classes == 255
            classes[1:][holes[1:]] = classes[:-1][holes[1:]]
        rgb = rd.class_rgb(classes)
        rgb[rasters["canopy_any"]] = (rgb[rasters["canopy_any"]] * 0.6).astype(np.uint8)
        for k, mask in result["masks"].items():
            rgb[rd.outline(mask)] = (0, 0, 0)
        for k, mask in result["s2_masks"].items():
            rgb[rd.outline(mask)] = (255, 255, 255)
        f2 = max(1, int(math.ceil(rgb.shape[1] / 1000)))
        rd.panel(out / f"{name}-masks.png", rgb[::f2, ::f2], f"{name}: region in image geometry",
                 ["classes at their image positions (canopy columns darkened)", "S1 masks outlined black, S2 white"],
                 legend=rd.class_legend(), footer="azimuth x ->, far range up")
        items.append((f"{name}-masks.png", "image geometry and masks"))
    entries = []
    theta_map = result["theta_map"]
    for k, mask in result["masks"].items():
        if result["classes"][k].get("n_ind", 0) < 400:
            continue
        theta = theta_map[mask]
        values = sigma0[mask]
        bins = np.arange(15, 67, 2.0)
        which = np.digitize(theta, bins)
        centers, measured = [], []
        for b in range(1, bins.size):
            sel = which == b
            if sel.sum() > 200:
                centers.append(0.5 * (bins[b - 1] + bins[b]))
                measured.append(10 * math.log10(float(values[sel].mean())))
        entries.append({"class": k, "centers": centers, "measured_db": measured})
    s = case["settings"]
    rd.incidence_plot(out / f"{name}-incidence.png", entries, s["band"], s["polarization"],
                      float(case["common"]["clutter"]["wind_mps"]))
    items.append((f"{name}-incidence.png", "sigma0 against local incidence"))
    samples = [(k, e["x_samples"]) for k, e in result["classes"].items() if e.get("x_samples") is not None and e["x_samples"].size >= 100]
    if samples:
        rd.statistics_plots(out / f"{name}-x.png", out / f"{name}-amplitude.png", samples)
        items += [(f"{name}-x.png", "X = sigma0 / mu"), (f"{name}-amplitude.png", "amplitude")]
    figures.setdefault(name, [])
    figures[name] = items + figures[name]


# --- summary ------------------------------------------------------------------------------------


def fmt(value, digits=3):
    if value is None or (isinstance(value, float) and not math.isfinite(value)):
        return "-"
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    return f"{value:.{digits}f}"


def table(header, rows):
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return "\n".join(lines)


def checks_table(checks):
    rows = [[c["id"], c["case"], c["category"], c["what"], fmt(c["estimate"]), fmt(c["reference"]), fmt(c["tolerance"]),
             c["unit"], c["verdict"], c["note"]] for c in checks]
    return table(["check", "case", "cat.", "what", "estimate", "reference", "tolerance", "unit", "verdict", "note"], rows)


def class_table(cases, results):
    rows = []
    for name, result in results.items():
        for k, e in sorted(result["classes"].items()):
            rows.append([name, e["class"], f"{e['area_m2'] / 1e4:.2f}", f"{e['n_ind']:.0f}", fmt(e.get("theta_mean_deg"), 1),
                         fmt(an.db(e["measured"]) if "measured" in e else None, 2),
                         fmt(an.db(e["expected"]) if "expected" in e else None, 2),
                         fmt(an.db(e["s2_class_mean"]) if e.get("s2_class_mean") else None, 2), fmt(e.get("m_k_db"), 2),
                         fmt(e.get("r1_db"), 2), fmt(e.get("delta_state_db"), 2), fmt(e.get("trunk_share_db"), 2),
                         fmt(e.get("second_moment"), 3),
                         fmt((e.get("k_shape") or {}).get("ml"), 3), e.get("note", e.get("texture_flag", ""))])
    return table(["case", "class", "mask (ha)", "N_ind", "mean theta_l", "measured (dB)", "E (S1, dB)", "Ẽ (S2, dB)",
                  "m_k (dB)", "R1 (dB)", "Δ_state (dB)", "trunk share (dB)", "<X²>/<X>²", "nu ML", "note"], rows)


def collection_table(cases, results):
    rows = []
    for name, case in cases.items():
        g = case["geometry"]
        result = results.get(name, {})
        seconds = case["status"][1]
        carriers = result.get("carriers_per_row_logged") or result.get("carriers_per_row_script")
        terms = carriers * g["pulses"] * g["samples"] if carriers and not case["calibration"] else None
        rows.append([name, f"{g['carrier_hz'] / 1e9:.3f}", f"{g['bandwidth_hz'] / 1e6:.1f}", f"{g['rho_m']:.4f}",
                     f"{g['incidence_deg']:g}", f"{g['region_m']:g}", g["pulses"], g["samples"], f"{g['prf_hz']:.0f}",
                     f"{g['aperture_m']:.1f}", g["pulses_per_block"], fmt(carriers, 0) if carriers else "-",
                     f"{terms:.2e}" if terms else "-", seconds if seconds is not None else "-",
                     f"{terms / seconds:.2e}" if terms and seconds else "-", fmt(result.get("tau_ns")),
                     fmt(result.get("patch_spacing_rule_m"))])
    return table(["case", "f (GHz)", "B (MHz)", "rho (m)", "theta (deg)", "region (m)", "pulses", "frequencies", "PRF (Hz)",
                  "aperture (m)", "block rows", "carriers/row", "terms", "run (s)", "terms/s", "tau (ns)", "Delta (m)"], rows)


def calibration_table(calibrations):
    rows = [[key, c["case"], f"{c['K']:.4e}", fmt(c["spread_db"]), fmt(c["unscaled_spread_db"]),
             " ".join(fmt(v, 2) for v in c["peak_vs_radar_equation_db"]), fmt(c["response_area_m2"])] for key, c in calibrations.items()]
    return table(["calibration", "run", "K_c", "spread (dB)", "unscaled (dB)", "peaks vs radar equation (dB)", "response area (m^2)"], rows)


def html_table(markdown):
    lines = [line for line in markdown.splitlines() if line.strip()]
    header = [c.strip() for c in lines[0].strip("|").split("|")]
    body = [[c.strip() for c in line.strip("|").split("|")] for line in lines[2:]]
    out = ["<table><thead><tr>" + "".join(f"<th>{html.escape(h)}</th>" for h in header) + "</tr></thead><tbody>"]
    for row in body:
        cells = []
        for value in row:
            cls = " class='bad'" if value == "FAIL" else (" class='good'" if value == "pass" else "")
            cells.append(f"<td{cls}>{html.escape(value)}</td>")
        out.append("<tr>" + "".join(cells) + "</tr>")
    out.append("</tbody></table>")
    return "\n".join(out)


REAL_SCENE = """
<p class='note'>Qualitative comparison (no third-party imagery in the repository):</p>
<ul>
<li><b>Capella Space Open Data</b> (X band, 9.65 GHz, spotlight, CC BY 4.0), on the AWS Registry of Open Data
(<code>registry.opendata.aws/capella_opendata</code>); license at
<code>support.capellaspace.com/what-is-the-licensing-for-capellas-open-data</code>. The README records the rural
spotlight scene (STAC item ID and acquisition parameters) used for comparison. Compare: brighter forest edges facing the
radar and dark shadow bands behind tree lines; field parcels contrasted by crop and moisture; dark roads and water;
isolated trees with their shadows. The scene has no buildings or vehicles.</li>
<li><b>MSTAR public clutter scenes</b> (airborne X band, 0.3 m, rural; U.S. Government public release, distributed
by AFRL SDMS after registration): the closest airborne analog, at about 75 deg incidence, outside these cases.</li>
</ul>"""

LIMITS = """
<ul>
<li>Receiver noise is off in every case (no NESZ): shadows and water show the clutter physics and processor leakage only.</li>
<li>HH and VV only (no HV); leaf-on vegetation; water static over time.</li>
<li>C-band classes other than forest have no handbook reference and are reported only.</li>
</ul>"""


def html_page(run, cases, results, checks, sections, figures, previews):
    css = """
:root { --bg: #ffffff; --fg: #1d1d1f; --muted: #5f6368; --rule: #d9d9de; --panel: #f5f5f7; --bad: #b3261e; --good: #1e7b34; }
@media (prefers-color-scheme: dark) { :root { --bg: #16171a; --fg: #e8e8ea; --muted: #a0a3a8; --rule: #33353a; --panel: #202226; --bad: #f2b8b5; --good: #8fd19e; } }
body { background: var(--bg); color: var(--fg); font: 14px/1.45 system-ui, sans-serif; margin: 0 16px 48px; }
h1 { font-size: 22px; margin: 20px 0 4px; } h2 { font-size: 18px; margin: 28px 0 8px; border-bottom: 1px solid var(--rule); }
h3 { font-size: 15px; margin: 18px 0 6px; }
p.note, li { color: var(--muted); max-width: 70em; }
table { border-collapse: collapse; margin: 6px 0 14px; font-size: 13px; }
th, td { border: 1px solid var(--rule); padding: 3px 7px; text-align: left; white-space: nowrap; }
th { background: var(--panel); } td.bad { color: var(--bad); font-weight: 600; } td.good { color: var(--good); }
.wrap { overflow-x: auto; }
.row { display: flex; gap: 8px; overflow-x: auto; padding-bottom: 6px; }
.row img { height: 380px; width: auto; background: #fff; border: 1px solid var(--rule); }
"""
    failed = [c for c in checks if c["verdict"] == "FAIL"]
    parts = ["<!doctype html><html><head><meta charset='utf-8'><meta name='viewport' content='width=device-width, initial-scale=1'>",
             f"<title>Rural scene SAR review</title><style>{css}</style></head><body>",
             f"<h1>Rural-scene SAR review: {html.escape(run.name)}</h1>",
             f"<p class='note'>{len(checks)} automated checks, {len(failed)} failed (category A must pass or be diagnosed; "
             "B may be explained by the scene's own state; R is reported). Single-look images span "
             f"{SINGLE_LOOK_DB[0]:g} to {SINGLE_LOOK_DB[1]:g} dB and multilooks {MULTILOOK_DB[0]:g} to {MULTILOOK_DB[1]:g} dB "
             "in every case; far range is at the top, azimuth to the right. Receiver noise is off. Click an image to "
             "see it full size.</p>"]
    if sections.get("run"):
        parts.append(f"<p class='note'>{html.escape(sections['run'])}</p>")
    for title, key in (("Checks", "checks"), ("Collections and run times", "collections"), ("Calibration", "calibration"),
                       ("σ⁰ per class", "classes")):
        parts += [f"<h2>{html.escape(title)}</h2>", "<div class='wrap'>", html_table(sections[key]), "</div>"]
    parts.append("<h2>Scenes (layer exports)</h2>")
    for key, (items, generator) in previews.items():
        parts.append(f"<h3>{html.escape(Path(key).parent.name)} export</h3>")
        parts.append(f"<p class='note'>Resolved generator parameters: <code>{html.escape(json.dumps(generator)[:1500])}</code></p>")
        parts.append("<div class='row'>" + "".join(f"<a href='{p}'><img src='{p}' alt='{html.escape(t)}'></a>" for p, t in items) + "</div>")
    for name, case in cases.items():
        if case["calibration"]:
            continue
        parts.append(f"<h2>{html.escape(name)}: {html.escape(describe(case))}</h2>")
        if case["source_run"]:
            parts.append(f"<p class='note'>From run {html.escape(case['source_run'])}.</p>")
        if name not in results:
            parts.append(f"<p class='note'>No image (exit code {case['status'][0]}); see {html.escape(name)}/stderr.log.</p>")
            continue
        r = results[name]
        g = case["geometry"]
        parts.append(f"<p class='note'>Run {case['status'][1]} s; carriers per row {r.get('carriers_per_row_logged')} "
                     f"(script {r.get('carriers_per_row_script')}); patch spacing {r.get('patch_spacing_rule_m')} m; "
                     f"tau {r.get('tau_ns')} ns; -3 dB widths {g['broadening'] * g['rho_m']:.2f} m (azimuth) and "
                     f"{g['broadening'] * g['rho_ground_m']:.2f} m (ground range); erosion e_r {r['erosion']['e_r_m']:.1f} m, "
                     f"e_a {r['erosion']['e_a_m']:.1f} m (motion d_m {r['erosion']['d_m_m']:.1f} m). Receiver noise off.</p>")
        own = [c for c in checks if c["case"] == name or c["case"].startswith(name + " /") or c["case"].endswith("/ " + name)]
        if own:
            parts += ["<div class='wrap'>", html_table(checks_table(own)), "</div>"]
        parts.append("<div class='row'>" + "".join(
            f"<a href='{p}'><img src='{p}' alt='{html.escape(t)}'></a>" for p, t in figures.get(name, [])) + "</div>")
    parts += ["<h2>Comparison with a real scene</h2>", REAL_SCENE, "<h2>Limits</h2>", LIMITS, "</body></html>"]
    return "\n".join(parts)


def jsonable(value):
    if isinstance(value, dict):
        return {str(k): jsonable(v) for k, v in value.items() if not isinstance(v, np.ndarray) or v.size < 1000}
    if isinstance(value, (list, tuple)):
        return [jsonable(v) for v in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.floating, float)):
        return float(value) if math.isfinite(value) else None
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run", type=Path)
    parser.add_argument("--case", type=Path, action="append", default=[], metavar="OTHER_RUN/CASE")
    args = parser.parse_args()
    run = args.run.resolve()
    out = run / "review"
    out.mkdir(exist_ok=True)
    started = time.time()
    checks = []
    rows, worst, ok = ref.self_check()
    an.check(checks, "-", "K0", "A", f"reference reproduction ({len(rows)} values)", worst, 0.0, 1e-3, "pass" if ok else "FAIL")
    for row in fw.self_check():
        an.check(checks, "-", "K2", "A", row["what"], row["measured"], row["expected"], row["tolerance"],
                 "pass" if row["pass"] else "FAIL", unit="m" if "Beer" not in row["what"] else "Np")
    cases = load_cases(run, args.case)
    calibrations = {}
    for name, case in cases.items():
        if case["calibration"]:
            result = an.calibrate(case)
            if result is not None:
                calibrations[name] = result
                an.check(checks, name, "K1", "A", "calibration spread over five points", result["spread_db"], 0.0, 0.10,
                         note=f"peaks vs radar equation {', '.join(f'{v:.2f}' for v in result['peak_vs_radar_equation_db'])} dB")
                print(f"{name}: K {result['K']:.4e}, spread {result['spread_db']:.3f} dB")
    results, figures, previews, done = {}, {}, {}, set()
    order = sorted((n for n, c in cases.items() if not c["calibration"]),
                   key=lambda n: (str(an.layers_directory(cases[n]["directory"])), cases[n]["calibration_key"], n))
    for name in order:
        case = cases[name]
        calibration = calibrations.get(case["calibration_key"])
        if calibration is None:
            print(f"{name}: no calibration {case['calibration_key']}")
            continue
        print(f"{name}: analyzing")
        result = an.analyze(case, calibration, checks)
        if result is None:
            print(f"{name}: no image (status {case['status']})")
            continue
        result["scene_key"] = next(iter(an._SCENES))
        results[name] = result
        preview_layers(case, out, previews)
        render_case(case, result, out, figures)
        for pair in pairs(cases, results):
            if pair not in done:
                done.add(pair)
                pair_check(*pair, cases, results, checks, figures, out)
    layer_identity(cases, checks)
    control_pairing(cases, results, checks)
    sections = {
        "checks": checks_table(checks),
        "collections": collection_table(cases, results),
        "calibration": calibration_table(calibrations),
        "classes": class_table(cases, results),
        "run": (run / "run.txt").read_text().replace("\n", "; ") if (run / "run.txt").exists() else "",
    }
    markdown = [f"# Terrain review summary: {run.name}", ""]
    for title, key in (("Checks", "checks"), ("Collections and run times", "collections"), ("Calibration", "calibration"),
                       ("Sigma0 per class", "classes")):
        markdown += [f"## {title}", "", sections[key], ""]
    (out / "summary.md").write_text("\n".join(markdown))
    record = {"run": run.name, "checks": jsonable(checks),
              "cases": {n: jsonable({k: v for k, v in r.items() if k in ("classes", "registration",
                                                                         "terrain_shadow", "erosion",
                                                                         "tau_ns", "patch_spacing_rule_m", "timings",
                                                                         "carriers_per_row_logged", "carriers_per_row_script",
                                                                         "powers_total")}) for n, r in results.items()},
              "calibrations": jsonable(calibrations),
              "failed": [f"{c['id']} {c['case']}: {c['what']}" for c in checks if c["verdict"] == "FAIL"]}
    for entry in record["cases"].values():
        for cls in entry.get("classes", {}).values():
            cls.pop("x_samples", None)
    (out / "summary.json").write_text(json.dumps(record, indent=2))
    (out / "index.html").write_text(html_page(run, cases, results, checks, sections, figures, previews))
    failed = sum(c["verdict"] == "FAIL" for c in checks)
    print(f"{len(checks)} checks, {failed} failed; wrote {out / 'index.html'} in {time.time() - started:.0f} s")


if __name__ == "__main__":
    main()
