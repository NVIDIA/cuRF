# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Terrain geometry study: entry script for Studies 3, 4 and 5 (terrain spectra, visibility update
interval, carrier budget). It reproduces every output of the run directory, including summary.md.

Run inside the development container from the checkout root (numpy/scipy only, CPU only):

    python examples/synthetic-aperture-radar/rural-scene-sar/study/terrain_geometry_study.py
    python .../terrain_geometry_study.py --seeds 128 --output-dir DIR [--force]

Default output: examples/synthetic-aperture-radar/rural-scene-sar/data/output/t0-study-geometry/.
The script refuses a directory that already holds summary.md unless --force is given.
Running time: about one minute with 16 threads (128 seeds x 3 styles of 2000^2 fields).

Modules:
  terrain_geometry_common.py  review geometry, aperture geometry, land-cover assumptions, writers
  terrain_spectra.py          Study 3: recipe, style metrics, E1-E5 host Monte Carlo
  visibility_interval.py      Study 4: tau per review case, terrain shadow, changed-state share
  budget_carriers.py          Study 5: patch spacing, carriers and memory per pulse
"""

from __future__ import annotations

import argparse
import math
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import scipy

STUDY_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(STUDY_DIR))

import budget_carriers as bc  # noqa: E402
import terrain_geometry_common as geo  # noqa: E402
import terrain_spectra as ts  # noqa: E402
import visibility_interval as vi  # noqa: E402
from terrain_geometry_common import fmt, markdown_table  # noqa: E402

DEFAULT_OUTPUT = STUDY_DIR.parent / "data" / "output" / "t0-study-geometry"
GPU_SEED_COUNTS = (16, 64)


def git_commit() -> str:
    try:
        return subprocess.run(["git", "-C", str(STUDY_DIR), "rev-parse", "HEAD"],
                              capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unavailable (git not usable here)"


# --- summary.md ------------------------------------------------------------------------------

def study3_section(styles, sensitivity) -> str:
    out = ["## Study 3: terrain spectra (3a, 3b)", ""]
    out.append(
        "Recipe (3a): S(k) = [1 + (k/k_c)²]^(−β/2) on 0 < k ≤ k_N = π/L, k_c = 2π/L_c, "
        "Gaussian amplitudes (DFT of real white noise), zero mode 0, periodic grid, scaled so "
        "max − min = R exactly. Host Monte Carlo: FP64, numpy `default_rng` seeded by "
        f"SeedSequence([{ts.STUDY_ENTROPY:#x}, style, seed]), M_MC = {styles[0]['reference']['rms_slope']['m_mc']} "
        "seeds per style.")
    out.append("")
    out.append(
        f"**Surface test grid (proposed):** N = {ts.TEST_GRID_N} × {ts.TEST_GRID_N} at L = "
        f"{ts.TEST_GRID_L_M:g} m (the 2 km scene, periodic). Style metrics: four 1 km quadrants; "
        "per quadrant 30 m block means on 33 × 33 blocks aligned at the quadrant origin (990 m; "
        "1000 m is not a multiple of 30 m, the last 10 m strip is unused); relief = max − min "
        "of the block means; gentle = share of blocks with |∇| < 8 % by `numpy.gradient` at "
        "30 m (central inside, one-sided at the quadrant edge). Class from the medians of the "
        "pooled quadrant values; E5 per seed = mean over the four quadrants. E4 at full "
        "resolution: periodic central differences at L.")
    out.append("")
    out.append("### 3a. Presets and style classes (R7)")
    out.append("")
    rows = []
    for s in styles:
        rows.append([s["style"], s["beta"], s["hurst"], s["rolloff_m"], s["range_m"],
                     s["median_relief_1km_m"], s["median_gentle_fraction"], s["median_class"],
                     " / ".join(s["allowed_classes"]), "pass" if s["pass"] else "FAIL",
                     s["quadrant_share_allowed"],
                     f"{fmt(s['allowed_range_min_m'])}–{fmt(s['allowed_range_max_m'])}"])
    out.append(markdown_table(
        ["style", "β", "H = β/2 − 1", "L_c (m)", "R (m)", "median 1 km relief (m)",
         "median gentle share", "median class", "allowed", "rule 3a", "single quadrants allowed",
         "R giving an allowed class (m)"], rows))
    out.append("")
    out.append(
        "The last column is the range of R (0.5 m grid) for which the median class stays "
        "allowed at the preset's β and L_c (relief and slopes scale with R). The surface generator "
        "can use it to warn when a user's R leaves the style.")
    out.append("")
    out.append("**Why these parameters.**")
    out.append("")
    sens = {r["beta"]: r for r in sensitivity}
    out.append(
        "- **β > 4 for every preset.** The slope variance of the recipe is ∫ k³ S(k) dk; for "
        "β < 4 (fractal H < 1) it grows without bound as L shrinks. At L = 1 m and L_c = 1 km "
        f"the full-resolution rms slope is {sens[3.0]['ratio_1m_to_30m']:.1f}× the 30 m-block "
        f"slope at β = 3 and {sens[3.5]['ratio_1m_to_30m']:.1f}× at β = 3.5 (table below): a "
        f"\"flat\" field of R = 10 m would have a 1 m rms slope of "
        f"{math.degrees(math.atan(10 * sens[3.0]['rms_slope_1m_per_R'])):.1f}° at β = 3, and a "
        f"100 m hilly field {math.degrees(math.atan(100 * sens[3.0]['rms_slope_1m_per_R'])):.0f}°. "
        "Soil-mantled rural land is smooth at meter scales; meter-scale roughness belongs to "
        "the σ⁰ soil roughness (3a: it never enters the height field). With β = 4–5 the ratio "
        f"is {sens[5.0]['ratio_1m_to_30m']:.1f}–{sens[4.0]['ratio_1m_to_30m']:.1f}. β in the "
        "fractal range (3–4) remains available as the user's roughness override.")
    out.append(
        "- **flat (β 4, L_c 1000 m, R 10 m):** the roughest of the three at short scales "
        "(field-scale undulation) but tiny relief; R = 10 m sits mid-way in its allowed range.")
    out.append(
        "- **rolling (β 5, L_c 1000 m, R 45 m):** long, smooth swells; L_c = 1 km keeps the "
        "longest landform at half the scene so there is no dominant tilt; R = 45 m puts the "
        "median 1 km relief in irregular plains with the gentle share well above 0.5.")
    out.append(
        "- **hilly (β 4.5, L_c 500 m, R 100 m):** L_c = 500 m gives several hills per scene; "
        "R = 100 m places the median in \"hills\" with about 10 % of the area gentle.")
    out.append(
        "- **R7 thresholds.** Partly confirmed: the data.gov record of USGS \"Land Surface Forms "
        "of the Conterminous United States\" (SIM 3085 data release) states the 8 % slope "
        "threshold, the 1 km² neighborhood and the relief classes 0–15, 15–30, 30–90, 90–150, "
        "> 150 m, and names the eight classes; SIM 3085 itself lists 0–15, 16–30, 31–90, 91–150 m "
        "(upper bounds inclusive, as R7 encodes). The \"more than 50 % of the area\" rule and the "
        "class-by-class mapping were read only in a search summary of SIM 3085 (the PDF returns "
        "HTTP 403). See open question 4.")
    out.append("")
    out.append("**β sensitivity** (L_c = 1 km, L = 1 m, 8 seeds, per unit R):")
    out.append("")
    out.append(markdown_table(
        ["β", "rms slope at 1 m / R (1/m)", "rms 30 m-block slope / R (1/m)", "ratio",
         "R where the median gentle share is 0.5 (m)"],
        [[r["beta"], r["rms_slope_1m_per_R"], r["rms_slope_30m_per_R"], r["ratio_1m_to_30m"],
          r["range_for_gentle_half_m"]] for r in sensitivity]))
    out.append("")
    out.append("### 3b. E1–E3 on the host fields (recipe consistency, not a GPU result)")
    out.append("")
    rows = []
    for s in styles:
        c = np.array(s["e2"]["c_values"])
        rows.append([s["style"], s["e1_max_error_m"], s["e2"]["n_modes"],
                     f"{c.min():.4f}–{c.max():.4f}", s["e2"]["tol"],
                     "pass" if s["e2"]["all_pass"] else "FAIL", s["e3"]["n_bins"],
                     s["e3"]["seed_mean_b"], s["e3"]["se_b"], s["e3"]["seed_mean_tol"],
                     "pass" if s["e3"]["all_pass"] and abs(s["e3"]["seed_mean_b"]) <=
                     s["e3"]["seed_mean_tol"] else "FAIL"])
    out.append(markdown_table(
        ["style", "E1 max |range − R| (m, FP64)", "E2 modes", "E2 c (8 seeds)", "E2 tol on |c − 1|",
         "E2", "E3 bins", "E3 seed-mean b", "E3 SE_b", "E3 tol on mean b (3 SE_b/√8)", "E3"],
         rows))
    out.append("")
    out.append(
        "Independent modes: the rfft2 half plane without the conjugate duplicates of the "
        "k_x = 0 and k_x = N/2 columns and without the four real-valued modes, 0 < k < k_N. "
        "E3 bins: decade-aligned edges 10^(m/10) rad/m.")
    out.append("")
    out.append(f"### 3b. E4/E5 host Monte Carlo reference for the surface tests (M_MC = "
               f"{styles[0]['reference']['rms_slope']['m_mc']})")
    out.append("")
    rows = []
    for s in styles:
        for key in ts.E4_KEYS + ts.E5_KEYS:
            r = s["reference"][key]
            rows.append([s["style"], ("E4 " if key in ts.E4_KEYS else "E5 ") + key, r["mean"],
                         r["sd"], *[r[f"tol_m{m}"] for m in GPU_SEED_COUNTS]])
    out.append(markdown_table(
        ["style", "statistic", "MC mean", "s_MC", *[f"tol at M = {m}" for m in GPU_SEED_COUNTS]],
        rows))
    out.append("")
    out.append(
        "Tolerance 3 s_MC (1/M + 1/M_MC)^½. rms_slope is dimensionless (rise/run); slope angles "
        "in degrees. The surface tests set M; the two columns bracket the likely choice.")
    out.append("")
    out.append("### Slope against layer spacing (reported)")
    out.append("")
    rows = []
    for s in styles:
        ratio = s["slope_ratio_by_spacing"]
        sigma = s["reference"]["sigma_h_m"]["mean"]
        rows.append([s["style"], sigma, *[ratio[k] * sigma for k in ("1", "0.5", "0.25")],
                     *[math.degrees(math.atan(ratio[k] * sigma)) for k in ("1", "0.5", "0.25")],
                     s["max_slope_deg_over_seeds"]])
    out.append(markdown_table(
        ["style", "σ_h (m)", "rms slope L = 1", "L = 0.5", "L = 0.25", "atan(rms) L = 1 (deg)",
         "L = 0.5", "L = 0.25", "max slope at L = 1 over seeds (deg)"], rows))
    out.append("")
    out.append(
        "From the continuous spectrum: E|∇_cd h|²/E h² = ∫ S (1 − J0(2kL)) k dk / (L² ∫ S k dk), "
        "times the Monte Carlo σ_h. With β ≥ 4 the slopes barely change with L, so E4 measured "
        "at the test grid carries over to the production spacings.")
    return "\n".join(out)


def study4_section(vis) -> str:
    out = ["## Study 4: shadow and visibility along the aperture", ""]
    out.append("### 4a. Horizon test as the clutter implements it")
    out.append("")
    out.append("""For each patch P (ground patch, canopy-layer patch; trunk carriers use their crown-base point) and each knot time t_k:

1. **Ray.** Radar position R(t_k) from the timeline in the scene ENU frame (FP64 difference to the scene anchor, then FP32). Horizontal unit vector u = (R_xy − P_xy)/|R_xy − P_xy|, ray rise per horizontal meter m = (R_z − z_P)/|R_xy − P_xy|. Each patch has its own u and m (no plane wave).
2. **March.** Sample points s_i = i·δs, i = 1, 2, …, with δs = L/2 exactly (≤ L/2 as required), at P_xy + s_i u. At each sample read bilinearly the elevation e, canopy bottom b and top c (heights above ground), and the object-top layer o (0 outside footprints). Ray height z_i = z_P + m s_i.
3. **Stop** when z_i > z_scene,max (the scene maximum of e + c and of o, computed at prepare) or when the sample leaves the scene: the patch is visible with the transmissivity accumulated so far.
4. **Opaque blocking:** z_i < e(s_i) − ε or z_i < o(s_i) gives Tr = 0 and stops. ε = 10⁻³ m plus the bilinear interpolation error bound of the elevation over δs (so a patch never shadows itself through interpolation; the clutter states the value). The first sample is s_1 = δs, never s = 0.
5. **Crowns:** while e + b < z_i < e + c, add κ(template at s_i) · δs · √(1 + m²) to the optical depth τ_c (3-D path length, per-template κ so mixed stands work). The patch's own crown counts: a lower canopy layer and ground under a crown are attenuated by the crown above them toward the radar.
6. **Result:** Tr(P, t_k) = 0 if blocked, else exp(−2 τ_c). Stored per patch per knot; at a pulse between knots, held at the nearest knot or interpolated linearly in time (4b).

The maximum march length is (z_scene,max − z_P)/m; the table below gives the step count at the review geometry. The knot grid is global, t_k = k τ in GPS ns (independent of the block split), as in the sea clutter.""")
    out.append("")
    out.append("### 4b. Update interval τ per review case (bound d_max ≤ Δ/4)")
    out.append("")
    out.append(
        "τ ≤ Δ H_r,min / (2 h_max (v_h + (ρ_max/H_r,min)|v_z|max)); default τ = largest divisor "
        "of 1 s in whole ns (2^a 5^b ns) meeting it. Δ from rule 5a at L = 1 m. h_max = R + "
        f"tallest template present + {geo.MAX_OBJECT_HEIGHT_M:g} m object. H_r,min = lowest radar "
        "height over the aperture minus (R + canopy max). Pulses per knot at PRF 3 kHz "
        "(airborne; the repository's spotlight-sar configs) and 5 kHz (spaceborne). X band shown; "
        "C band differs only in aperture time (CSV). For airborne level flight τ does not depend "
        "on incidence (v_z = 0). Every row passes the bound by construction (d_max/Δ ≤ 0.25).")
    out.append("")
    rows = []
    for r in vis["rows"]:
        if r["band"] != "X":
            continue
        rows.append([r["platform"], r["bandwidth_mhz"], r["incidence_deg"], r["style"],
                     r["patch_spacing_m"], r["h_max_m"], r["h_r_min_m"], r["edge_speed_mps"],
                     r["tau_bound_ms"], r["tau_default_ms"], r["pulses_per_knot"],
                     r["knots_per_aperture"], r["d_max_over_delta"],
                     "pass" if r["d_max_over_delta"] <= 0.25 else "FAIL",
                     r["fraction_differ_max"], r["fraction_differ_hold_mean"],
                     r["march_steps_max"]])
    out.append(markdown_table(
        ["platform", "B_r (MHz)", "θ (deg)", "style", "Δ (m)", "h_max (m)", "H_r,min (m)",
         "v_e,max (m/s)", "τ bound (ms)", "τ default (ms)", "pulses/knot", "knots/aperture",
         "d_max/Δ", "4b", "f changed, max", "f changed, hold mean", "march steps max"], rows))
    out.append("")
    w = vis["worst"]
    out.append(
        f"**Worst case:** {w['platform']} {w['band']} {w['bandwidth_mhz']:g} MHz, θ = "
        f"{w['incidence_deg']:g}°, {w['style']} (h_max = {fmt(w['h_max_m'])} m, Δ = "
        f"{fmt(w['patch_spacing_m'])} m): τ bound {fmt(w['tau_bound_ms'])} ms, default τ = "
        f"{w['tau_default_ns']} ns = {fmt(w['tau_default_ms'])} ms, {fmt(w['pulses_per_knot'])} "
        f"pulses per knot, {fmt(w['knots_per_aperture'])} knots per {fmt(w['aperture_time_s'])} s "
        "aperture.")
    out.append("")
    out.append(
        "f changed = l_A · d_max (max) and l_A · d_max/2 (nearest-knot hold, mean), with l_A the "
        "moving edge length per area: every crown outline in full (π D per tree, shrub clumps, "
        "both hedgerow sides, building and car outlines; overlaps not removed, an upper bound) "
        "plus the terrain-shadow edges below. The edge speed uses h_max for every edge, so f is "
        "an upper bound.")
    out.append("")
    out.append("**τ against canopy height** (minimum over band, bandwidth and incidence; R per "
               "style, 15 m object):")
    out.append("")
    rows = [[r["platform"], r["style"], r["range_m"], r["canopy_max_m"], r["patch_spacing_m"],
             r["tau_bound_min_ms"], r["tau_default_ns"] / 1e6] for r in vis["canopy_sweep"]]
    out.append(markdown_table(["platform", "style", "R (m)", "canopy max (m)", "Δ (m)",
                               "τ bound (ms)", "τ default (ms)"], rows))
    out.append("")
    out.append("**Terrain shadow on the Study 3 presets** (plane-wave horizon test along range "
               "rows, 8 seeds × 2 axes, test grid):")
    out.append("")
    rows = [[r["style"], r["incidence_deg"], r["grazing_deg"], r["max_range_slope_deg"],
             r["fraction"], r["edge_length_per_m2"]] for r in vis["terrain_shadow"]]
    out.append(markdown_table(["style", "θ (deg)", "grazing (deg)",
                               "max slope along range (deg)", "shadowed share",
                               "shadow-edge length (m/m²)"], rows))
    out.append("")
    out.append(
        "No terrain shadow is possible unless a slope along range exceeds the grazing angle "
        "(mean-value theorem); only the hilly preset at 45° reaches it, on 0.02 % of the area.")
    return "\n".join(out)


def study5_section(spacing, carriers, depth) -> str:
    out = ["## Study 5: patch spacing and carrier budget", ""]
    out.append("### 5a. Patch spacing (rule Δ_max = min(c/2B_r, λ/2Δφ_a), Δ = L/⌈L/Δ_max⌉)")
    out.append("")
    out.append(
        "Δφ_a is set for square pixels (λ/2Δφ_a = c/2B_r), so both limits are equal. The third "
        "bandwidth, c/2 per meter = 149.896 MHz, is this study's alternative for the \"1 m\" "
        "case (open question 1).")
    out.append("")
    rows = [[r["band"], r["bandwidth"], r["range_limit_m"], r["aperture_angle_deg"],
             r["azimuth_limit_m"], r["delta_max_m"], r["layer_spacing_m"], r["subdivision"],
             r["patch_spacing_m"], "pass" if r["patch_spacing_m"] <= r["delta_max_m"] else "FAIL",
             r["ground_patches_2km"]] for r in spacing]
    out.append(markdown_table(["band", "B_r", "c/2B_r (m)", "Δφ_a (deg)", "λ/2Δφ_a (m)",
                               "Δ_max (m)", "L (m)", "L/Δ", "Δ (m)", "Δ ≤ Δ_max",
                               "ground patches, 2 km"], rows))
    out.append("")
    out.append("### 5b. Carriers per pulse (cull region = the whole illuminated scene, L = 1 m)")
    out.append("")
    out.append(
        "Counts do not depend on band, polarization or incidence for a full-scene cull (square "
        "pixels make Δ the same at X and C), so the table lists one row per scene, bandwidth "
        "and scene side; the CSV has every review case. Memory: 52 B per carrier per TX row "
        "(entry_pos f64[3], velocity f32[3], amplitude c64[2], the sea-clutter diagonal carrier "
        "of `ocean_mechanism.cpp`) plus 11 B labels per carrier per sub-batch.")
    out.append("")
    seen = set()
    rows = []
    for r in carriers:
        key = (r["case"].split(" X ")[0].split(" C ")[0], r["bandwidth"], r["scene_side_m"])
        if r["band"] != "X" or r["incidence_deg"] != 45.0 or key in seen:
            continue
        if r["pol"] == "HH":
            continue
        if not r["case"].startswith(("flat", "rolling", "hilly")) and r["scene_side_m"] != 2000.0:
            continue    # objects and controls: the 2 km rows only (all sides in the CSV)
        seen.add(key)
        rows.append([r["case"].replace(" 45", ""), r["bandwidth"], r["scene_side_m"],
                     r["patch_spacing_m"], r["n_ground"], r["n_canopy"], r["n_trunk"],
                     r["total"], r["canopy_cover"], r["share_tr_zero"],
                     r["bytes_per_pulse"] / 1e9, r["label_bytes_per_batch"] / 1e9])
    out.append(markdown_table(["case (θ 45°)", "B_r", "scene side (m)", "Δ (m)", "N_g", "N_c",
                               "N_t", "total", "canopy cover", "share Tr = 0",
                               "GB per TX row", "label GB per batch"], rows))
    out.append("")
    out.append(
        "The share with Tr = 0 at θ = 25° is the terrain-shadow share (0 for every preset) plus "
        "the object shadows; partial crown shadows (0 < Tr < 1) are not counted. Ground carriers "
        "under crowns (share = canopy cover) are attenuated, not removed.")
    out.append("")
    out.append("**Assumptions (design values):**")
    out.append("")
    rows = []
    for style, c in geo.SCENE_COVERS.items():
        rows.append([geo.STYLE_CASE_NAME[style], c.broadleaf_fraction, c.conifer_fraction,
                     c.shrub_fraction, c.hedgerow_m_per_ha, c.isolated_trees_per_ha])
    out.append(markdown_table(["scene", "broadleaf stands", "conifer stands", "shrub",
                               "hedgerow (m/ha)", "isolated trees (/ha)"], rows))
    out.append("")
    rows = [[t.name, t.height_m, t.max_height_m, t.crown_diameter_m, t.crown_depth_m,
             t.stand_density_per_ha, t.has_trunk] for t in geo.TEMPLATES.values()]
    out.append(markdown_table(["template", "height (m)", "max height (m)", "crown D (m)",
                               "crown depth (m)", "stand density (/ha)", "trunk carrier"], rows))
    out.append("")
    out.append(
        f"Crown cover inside stands {geo.STAND_CROWN_COVER}; hedgerow width "
        f"{geo.HEDGEROW_WIDTH_M} m with one broadleaf tree per {geo.HEDGEROW_TREE_SPACING_M:g} m; "
        f"{geo.CANOPY_LAYERS_DEFAULT} canopy layers in every canopy cell, canopy cells on the "
        "ground-patch grid Δ; building 20 × 10 × 8 m and car 4.5 × 1.8 × 1.5 m (shadow bound: long "
        "side normal to range). Stand densities: temperate broadleaf high forest 300–500 "
        "stems/ha (400), conifer plantation 500–1000 (700). Controls: canopy off removes N_c "
        "(trunks stay), trunk bounce off removes N_t, shadows off changes no count.")
    out.append("")
    out.append("**Canopy layer depth against the slant-resolution height δ_r/cos θ** "
               "(2 layers; uniform horizontal dithering removes the sheets):")
    out.append("")
    rows = [[r["template"], r["crown_depth_m"], r["layer_depth_m"], r["bandwidth"],
             r["incidence_deg"], r["resolution_height_m"], r["ratio"]] for r in depth]
    out.append(markdown_table(["template", "crown depth (m)", "Δz per layer (m)", "B_r",
                               "θ (deg)", "δ_r/cos θ (m)", "Δz / (δ_r/cos θ)"], rows))
    return "\n".join(out)


def geometry_section() -> str:
    rows = []
    for platform_name in ("airborne", "spaceborne"):
        for band in ("X", "C"):
            for bandwidth in geo.RANGE_BANDWIDTHS_HZ:
                res = geo.range_resolution_m(bandwidth)
                for theta in geo.INCIDENCES_DEG:
                    g = geo.aperture_geometry(platform_name, band, theta, res)
                    rows.append([platform_name, band, bandwidth / 1e6, theta,
                                 g.slant_range_center_m, math.degrees(g.aperture_angle_rad),
                                 g.aperture_time_s, g.height_min_m, g.rho_max_m,
                                 g.speed_horizontal_max_mps, g.speed_vertical_max_mps])
    near_far = []
    for theta in geo.INCIDENCES_DEG:
        rho = geo.AIRBORNE_ALTITUDE_M * math.tan(math.radians(theta))
        near = math.degrees(math.atan((rho - 1000.0) / geo.AIRBORNE_ALTITUDE_M))
        far = math.degrees(math.atan((rho + 1000.0) / geo.AIRBORNE_ALTITUDE_M))
        width = math.degrees(2.0 * math.atan(1000.0 / math.hypot(rho, geo.AIRBORNE_ALTITUDE_M)))
        near_far.append(f"θ = {theta:g}°: incidence {near:.1f}°–{far:.1f}° across the 2 km scene "
                        f"in range; azimuth beamwidth ≥ {width:.1f}° to illuminate 2 km")
    out = ["## Review geometry and derived aperture", ""]
    out.append(markdown_table(
        ["platform", "band", "B_r (MHz)", "θ (deg)", "slant range (m)", "Δφ_a (deg)",
         "aperture (s)", "H_r,min (m)", "ρ_max (m)", "v_h,max (m/s)", "|v_z|max (m/s)"], rows))
    out.append("")
    out.append(
        "Square pixels: azimuth resolution = c/2B_r. Spaceborne: circular orbit, spherical "
        "non-rotating Earth (R_e = 6371 km), speed 7.6 km/s as given; v_z is the vertical "
        "speed in the scene's ENU frame over the aperture. Airborne, 6 km altitude: " +
        "; ".join(near_far) + ".")
    return "\n".join(out)


OPEN_QUESTIONS = """## Open questions (each with the recommended answer)

1. **The \"1 m\" bandwidth.** 150 MHz gives c/2B_r = 0.9993 m < 1 m, so rule 5a with L = 1 m subdivides to Δ = 0.5 m: 4× the carriers of a 1 m grid (1.6·10⁷ instead of 4.0·10⁶ ground patches for 2 km). *Recommended:* define the 1 m review case by B_r = c/(2 · 1 m) = 149.896 MHz, so Δ = L = 1 m. The rule is unchanged.
2. **Full-scene budget at 0.3 m.** A 2 km spotlight at Δ = 0.25 m needs 0.71–1.48·10⁸ carriers per pulse, 3.7–7.7 GB per TX row at 52 B. A block of tens of rows cannot be held on the shared GPU. *Recommended:* the clutter emits carriers in tiles (CarrierBatchHeader.n_carriers is a tile size by contract) with a row-block × tile memory limit, and the 0.3 m review cases illuminate a 1 km scene (1.8–3.7·10⁷ carriers, 0.9–1.9 GB per row). Run time is a separate performance concern.
3. **β above the fractal range for the presets.** The presets use β = 4–5 (H = 1–1.5) so meter-scale slopes stay realistic (Study 3). *Recommended:* accept; document β as the roughness input with a range of about 3–6 and have the surface generator warn that for β < 4 the full-resolution slopes depend strongly on L.
4. **R7 thresholds partly confirmed.** The 8 % threshold, 1 km² window and relief bounds are confirmed in the USGS data.gov record; the >50 % rule and the class mapping only in a search summary of SIM 3085 (PDF 403). *Recommended:* accept R7 as used; R7 is secondary verification only.
5. **E5 window definition.** 30 m does not divide 1 km. *Recommended:* fix the estimator used here for the surface tests (four quadrants, 33 × 33 blocks of 30 m aligned at each quadrant's origin, numpy.gradient at 30 m, medians of pooled quadrants for the class, quadrant mean per seed for E5). The surface tests must reproduce it exactly, because E5's reference is this host Monte Carlo.
6. **Surface test grid.** *Recommended:* N = 2000, L = 1 m (2 km periodic) for E1–E5, with M_MC = 128 here. The slope table shows that with β ≥ 4 the E4 slopes barely change between L = 1 m and 0.25 m, so one grid suffices.
7. **τ fixed or computed.** τ depends on Δ, R, canopy and object heights and the platform. *Recommended:* the clutter computes τ at prepare from the bound and the actual config (largest 2^a 5^b ns), rather than a constant. The review values range from 40 ms (worst, airborne 0.3 m hilly forest: 120 pulses per knot) to 250 ms.
8. **Horizon-march cost.** Per knot, each carrier marches up to 144 (25°) to 308 (45°) steps at L = 1 m in the hilly forest, which is about 2–5·10¹⁰ layer samples per knot at 0.3 m full scene. *Recommended:* keep the per-patch test in the clutter for correctness; list per-cell evaluation on the layer grid L with interpolation to patches as a possible speedup, checked against the per-patch result.
9. **Canopy patch grid.** Canopy cells are counted on the ground-patch grid Δ. With a uniform horizontal dither inside each cell, the expected intensity is position-independent for any cell size, so a coarser canopy grid (for example L) would avoid scalloping too, with fewer scatterers per resolution cell (less Gaussian speckle). *Recommended:* keep Δ (realism first) and measure the coarser grid separately.
10. **PRF.** Pulses per knot use the assumed PRFs (3 kHz airborne, 5 kHz spaceborne). *Recommended:* the review configs state the PRF; τ itself does not depend on it.
11. **E5 gentle share of the flat preset has s_MC = 0.** Every 30 m block of every seed is below 8 %, so the tolerance is 0 and the check is an identity (any GPU block at ≥ 8 % fails). *Recommended:* keep it as is; it is a valid and strict check of the flat preset, and the surface tests should list it as an identity rather than a statistical check.
12. **Geometry limits (nothing impossible, two caveats).** At 6 km altitude the 2 km scene spans incidence 16.7°–32.3° (25° case) and 39.8°–49.4° (45° case) in range, and illuminating it needs an azimuth beamwidth of at least 13–17° (an X-band antenna ≤ 0.1 m). *Recommended:* treat the full-scene cull as an upper bound only (as 5b says) and quote the review incidences at the scene center; the 1 km scene of question 2 halves both spreads."""


def build_summary(styles, sensitivity, vis, spacing, carriers, depth, info) -> str:
    head = f"""# Geometry study: terrain spectra, visibility interval, carrier budget (Studies 3–5)

Generated by `examples/synthetic-aperture-radar/rural-scene-sar/study/terrain_geometry_study.py`
(seeds {info['seeds']}, numpy {info['numpy']}, scipy {info['scipy']}, commit {info['commit']},
{info['seconds']:.0f} s).
Every number below is in the CSV and JSON files beside this file.

**Bands:** X 9.6 GHz and C 5.4 GHz (the study's review geometry; the conventions' 9.65 and
5.405 GHz change λ by 0.5 % and no result here: Δ is set by c/2B_r).

## Results at a glance

| Item | Rule | Result |
|---|---|---|
| 3a style classes | median class allowed by R7 | {', '.join(f"{s['style']}: {s['median_class']} ({'pass' if s['pass'] else 'FAIL'})" for s in styles)} |
| 3b E1–E3 on host fields | identity, c = 1, b = 0 | {'pass' if all(s['e2']['all_pass'] and s['e3']['all_pass'] for s in styles) else 'FAIL'} for every style |
| 3b E4/E5 reference | M_MC ≥ 64 | M_MC = {info['seeds']} per style |
| 4b τ | d_max ≤ Δ/4 | worst default τ = {fmt(vis['worst']['tau_default_ms'])} ms ({vis['worst']['platform']}, {vis['worst']['bandwidth_mhz']:g} MHz, {vis['worst']['style']}); all rows pass |
| 5a spacing | Δ = L/⌈L/Δ_max⌉ ≤ Δ_max | 0.25 m at 500 MHz; 0.5 m at 150 MHz with L = 1 m (open question 1) |
| 5b carriers | full 2 km scene | {fmt(min(r['total'] for r in carriers if r['scene_side_m'] == 2000.0 and r['bandwidth'] == '500 MHz' and not r['case'].startswith('control')))}–{fmt(max(r['total'] for r in carriers if r['scene_side_m'] == 2000.0 and r['bandwidth'] == '500 MHz' and not r['case'].startswith('control')))} per pulse at 0.3 m |
"""
    return "\n\n".join([head, geometry_section(), study3_section(styles, sensitivity), study4_section(vis),
                        study5_section(spacing, carriers, depth), OPEN_QUESTIONS]) + "\n"


# --- main ------------------------------------------------------------------------------------

def main() -> int:
    parser = argparse.ArgumentParser(description="Terrain geometry study (Studies 3-5)")
    parser.add_argument("--seeds", type=int, default=128, help="M_MC per style (>= 64)")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--force", action="store_true", help="replace this script's outputs")
    args = parser.parse_args()
    if args.seeds < 64:
        parser.error("Study 3b requires M_MC >= 64")
    out = args.output_dir
    if (out / "summary.md").exists() and not args.force:
        print(f"{out} already holds a run; pass --force to replace it", file=sys.stderr)
        return 1
    out.mkdir(parents=True, exist_ok=True)

    start = time.perf_counter()
    styles = ts.run(args.seeds, GPU_SEED_COUNTS)
    sensitivity = ts.beta_sensitivity()
    vis = vi.run()
    spacing = bc.spacing_rows()
    carriers = bc.run(vis["terrain_shadow"], layer_spacing_m=1.0)
    depth = bc.layer_depth_rows()
    seconds = time.perf_counter() - start

    info = {"seeds": args.seeds, "numpy": np.__version__, "scipy": scipy.__version__,
            "python": platform.python_version(), "commit": git_commit(), "seconds": seconds}

    geo.write_json(out / "run_info.json", info)
    geo.write_json(out / "study3_terrain.json", styles)
    geo.write_csv(out / "study3_styles.csv", [
        {k: s[k] for k in ("style", "beta", "hurst", "rolloff_m", "range_m",
                           "median_relief_1km_m", "median_gentle_fraction", "median_class",
                           "pass", "quadrant_share_allowed", "allowed_range_min_m",
                           "allowed_range_max_m", "e1_max_error_m", "max_slope_deg_over_seeds")}
        for s in styles])
    geo.write_csv(out / "study3_t1_reference.csv", [
        {"style": s["style"], "check": "E4" if key in ts.E4_KEYS else "E5", "statistic": key,
         **s["reference"][key]} for s in styles for key in ts.E4_KEYS + ts.E5_KEYS])
    geo.write_csv(out / "study3_beta_sensitivity.csv", sensitivity)
    geo.write_json(out / "study4_visibility.json",
                   {"worst": vis["worst"], "canopy_sweep": vis["canopy_sweep"],
                    "terrain_shadow": vis["terrain_shadow"]})
    geo.write_csv(out / "study4_tau.csv", vis["rows"])
    geo.write_csv(out / "study4_tau_canopy_sweep.csv", vis["canopy_sweep"])
    geo.write_csv(out / "study4_terrain_shadow.csv", vis["terrain_shadow"])
    geo.write_csv(out / "study5_spacing.csv", spacing)
    geo.write_csv(out / "study5_carriers.csv", carriers)
    geo.write_csv(out / "study5_layer_depth.csv", depth)
    (out / "summary.md").write_text(build_summary(styles, sensitivity, vis, spacing, carriers, depth, info))
    print(f"done in {seconds:.0f} s: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
