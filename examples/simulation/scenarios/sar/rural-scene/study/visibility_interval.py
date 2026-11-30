# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Study 4: the visibility update interval tau along the aperture.

Bound (4b): d_max = v_e,max tau / 2 <= Delta / 4, hence
    tau <= Delta H_r,min / (2 h_max (v_h + (rho_max / H_r,min) |v_z|max)),
with h_max = R + maximum canopy height + maximum object height. The default tau is the largest
whole number of ns dividing 1 s (2^a 5^b ns) that meets the bound.

Per review case this script reports tau, pulses per knot (at the PRF assumptions of
terrain_geometry_common.PRF_HZ), knots per aperture, the achieved d_max, and the fraction of
patches whose visibility state differs from exact at a pulse, in closed form:
    f_max = l_A d_max (an edge sweeps at most d_max past its true place),
    f_hold = l_A d_max / 2 (nearest-knot hold: the time offset is uniform on [-tau/2, tau/2]),
with l_A the moving edge length per unit area (shadow and crown-silhouette outlines).

Inputs that are not geometry:
  - R and the terrain recipe per style from terrain_spectra.STYLES;
  - the maximum canopy height per style: the tallest template present (max_height_m);
  - the maximum object height MAX_OBJECT_HEIGHT_M (15 m) in every style (the building case);
  - H_r,min = the lowest radar height above the scene datum over the aperture minus
    (R + canopy max): the highest point that can be shadowed;
  - Delta from rule 5a with layer spacing L = 1 m (budget_carriers gives every L).

Terrain shadow (Tr = 0 share and its edge length): a plane-wave horizon test along range rows
of host fields of the Study 3 recipe (the surface test grid, 8 seeds). A point x is shadowed when
some x' nearer the radar has h(x') + x' cot(theta) > h(x) + x cot(theta), a running maximum per
row. By the mean-value theorem no shadow exists unless some slope along range exceeds
cot(theta), which the reported maximum slope shows directly.
"""

from __future__ import annotations

import math

import numpy as np
import terrain_geometry_common as geo
import terrain_spectra as ts

SHADOW_SEEDS = 8
NOMINAL_LAYER_SPACING_M = 1.0
CANOPY_SWEEP_M = (0.0, 10.0, 20.0, 30.0, 40.0)


def style_canopy_max_m(style: str) -> float:
    cover = geo.SCENE_COVERS[style]
    heights = [geo.TEMPLATES["shrub"].max_height_m if cover.shrub_fraction > 0 else 0.0,
               geo.TEMPLATES["hedgerow"].max_height_m if cover.hedgerow_m_per_ha > 0 else 0.0]
    if cover.broadleaf_fraction > 0 or cover.hedgerow_m_per_ha > 0 or \
            cover.isolated_trees_per_ha > 0:
        heights.append(geo.TEMPLATES["broadleaf"].max_height_m)
    if cover.conifer_fraction > 0:
        heights.append(geo.TEMPLATES["conifer"].max_height_m)
    return max(heights)


def largest_ns_divisor_of_second(limit_s: float) -> int:
    """Largest 2^a 5^b (a, b <= 9) in ns that is <= limit_s; 0 when the bound is below 1 ns."""
    limit_ns = limit_s * 1e9
    best = 0
    for a in range(10):
        for b in range(10):
            value = 2 ** a * 5 ** b
            if value <= limit_ns and value > best:
                best = value
    return best


def tau_bound_s(spacing_m: float, h_max_m: float, g: geo.ApertureGeometry,
                h_shadowable_m: float):
    h_r = g.height_min_m - h_shadowable_m
    edge_speed = (h_max_m / h_r) * (g.speed_horizontal_max_mps +
                                    (g.rho_max_m / h_r) * g.speed_vertical_max_mps)
    return spacing_m * h_r / (2.0 * h_max_m * (g.speed_horizontal_max_mps +
                                               (g.rho_max_m / h_r) * g.speed_vertical_max_mps)), \
        edge_speed, h_r


def canopy_edge_length_per_area(style: str, with_objects: bool = True) -> float:
    """l_A (m per m^2): crown silhouettes and object outlines whose shadow edges move. Upper
    bound: every crown outline counts in full (pi D per tree), overlaps not removed."""
    cover = geo.SCENE_COVERS[style]
    bl, co, sh, hr = (geo.TEMPLATES[k] for k in ("broadleaf", "conifer", "shrub", "hedgerow"))
    per_m2 = 1e-4   # per ha -> per m^2
    length = 0.0
    length += cover.broadleaf_fraction * bl.stand_density_per_ha * per_m2 * math.pi * bl.crown_diameter_m
    length += cover.conifer_fraction * co.stand_density_per_ha * per_m2 * math.pi * co.crown_diameter_m
    length += cover.shrub_fraction * 4.0 / sh.crown_diameter_m           # clumps of diameter D
    length += 2.0 * cover.hedgerow_m_per_ha * per_m2                     # both hedgerow sides
    hedgerow_trees = cover.hedgerow_m_per_ha / geo.HEDGEROW_TREE_SPACING_M
    length += (cover.isolated_trees_per_ha + hedgerow_trees) * per_m2 * math.pi * bl.crown_diameter_m
    if with_objects:
        area = geo.SCENE_SIDE_M ** 2
        for obj in (geo.BUILDING, geo.CAR):
            length += 2.0 * (obj["length_m"] + obj["width_m"]) / area
    return length


def terrain_shadow(preset: ts.StylePreset, style_index: int, incidence_deg: float,
                   seeds: int = SHADOW_SEEDS):
    """Plane-wave horizon test along range rows: shadow fraction, shadow-edge length per area
    (transitions per m of row, edges taken normal to range) and the largest slope along range."""
    cot = 1.0 / math.tan(math.radians(incidence_deg))
    n, spacing = ts.TEST_GRID_N, ts.TEST_GRID_L_M
    x = np.arange(n) * spacing
    filt = ts.amplitude_filter(n, spacing, preset.beta, preset.rolloff_m)
    fractions, edges, max_slope = [], [], 0.0
    for seed in range(seeds):
        rng = np.random.default_rng(np.random.SeedSequence([ts.STUDY_ENTROPY, style_index, seed]))
        h = ts.synthesize(rng, n, spacing, preset, filt)
        for field in (h, h.T):                      # both horizontal axes as the range axis
            g = field + cot * x[:, None]            # radar toward -x along axis 0
            horizon = np.maximum.accumulate(g, axis=0)
            shadow = np.zeros_like(g, dtype=bool)
            shadow[1:] = horizon[:-1] > g[1:]
            fractions.append(float(shadow.mean()))
            edges.append(float(np.count_nonzero(shadow[1:] != shadow[:-1])) / (n * n * spacing))
            slope = np.abs(np.diff(field, axis=0)) / spacing
            max_slope = max(max_slope, float(slope.max()))
    return {"fraction": float(np.mean(fractions)), "edge_length_per_m2": float(np.mean(edges)),
            "max_range_slope": max_slope, "grazing_slope": cot,
            "max_range_slope_deg": math.degrees(math.atan(max_slope)),
            "grazing_deg": 90.0 - incidence_deg}


def run():
    shadow = {}
    for index, preset in enumerate(ts.STYLES):
        for theta in geo.INCIDENCES_DEG:
            shadow[(preset.name, theta)] = terrain_shadow(preset, index, theta)

    rows = []
    for platform in ("airborne", "spaceborne"):
        for band in ("X", "C"):
            for bandwidth in geo.RANGE_BANDWIDTHS_HZ:
                resolution = geo.range_resolution_m(bandwidth)
                limit = geo.patch_spacing_limit_m(band, bandwidth, resolution)
                spacing = geo.patch_spacing_m(NOMINAL_LAYER_SPACING_M, limit)
                for theta in geo.INCIDENCES_DEG:
                    g = geo.aperture_geometry(platform, band, theta, resolution)
                    for preset in ts.STYLES:
                        canopy = style_canopy_max_m(preset.name)
                        h_max = preset.range_m + canopy + geo.MAX_OBJECT_HEIGHT_M
                        bound, v_e, h_r = tau_bound_s(spacing, h_max, g, preset.range_m + canopy)
                        tau_ns = largest_ns_divisor_of_second(bound)
                        tau = tau_ns * 1e-9
                        d_max = v_e * tau / 2.0
                        sh = shadow[(preset.name, theta)]
                        l_a = canopy_edge_length_per_area(preset.name) + sh["edge_length_per_m2"]
                        steps = math.ceil(h_max * (g.rho_max_m / h_r) / (0.5 * NOMINAL_LAYER_SPACING_M))
                        rows.append({
                            "platform": platform, "band": band, "bandwidth_mhz": bandwidth / 1e6,
                            "incidence_deg": theta, "style": preset.name,
                            "patch_spacing_m": spacing, "range_m": preset.range_m,
                            "canopy_max_m": canopy, "object_max_m": geo.MAX_OBJECT_HEIGHT_M,
                            "h_max_m": h_max, "h_r_min_m": h_r, "rho_max_m": g.rho_max_m,
                            "v_h_mps": g.speed_horizontal_max_mps,
                            "v_z_mps": g.speed_vertical_max_mps,
                            "edge_speed_mps": v_e, "tau_bound_ms": bound * 1e3,
                            "tau_default_ns": tau_ns, "tau_default_ms": tau * 1e3,
                            "prf_hz": geo.PRF_HZ[platform],
                            "pulses_per_knot": tau * geo.PRF_HZ[platform],
                            "aperture_time_s": g.aperture_time_s,
                            "knots_per_aperture": g.aperture_time_s / tau if tau > 0 else math.inf,
                            "d_max_m": d_max, "d_max_over_delta": d_max / spacing,
                            "edge_length_per_m2": l_a,
                            "fraction_differ_max": l_a * d_max,
                            "fraction_differ_hold_mean": 0.5 * l_a * d_max,
                            "march_steps_max": steps,
                        })

    worst = min(rows, key=lambda r: r["tau_bound_ms"])
    sweep = []
    for platform in ("airborne", "spaceborne"):
        for preset in ts.STYLES:
            for canopy in CANOPY_SWEEP_M:
                taus = []
                for band in ("X", "C"):
                    for bandwidth in geo.RANGE_BANDWIDTHS_HZ:
                        resolution = geo.range_resolution_m(bandwidth)
                        spacing = geo.patch_spacing_m(
                            NOMINAL_LAYER_SPACING_M,
                            geo.patch_spacing_limit_m(band, bandwidth, resolution))
                        for theta in geo.INCIDENCES_DEG:
                            g = geo.aperture_geometry(platform, band, theta, resolution)
                            h_max = preset.range_m + canopy + geo.MAX_OBJECT_HEIGHT_M
                            taus.append((tau_bound_s(spacing, h_max, g,
                                                     preset.range_m + canopy)[0], spacing))
                tau_min, spacing_min = min(taus)
                sweep.append({"platform": platform, "style": preset.name, "range_m": preset.range_m,
                              "canopy_max_m": canopy, "object_max_m": geo.MAX_OBJECT_HEIGHT_M,
                              "patch_spacing_m": spacing_min,
                              "tau_bound_min_ms": tau_min * 1e3,
                              "tau_default_ns": largest_ns_divisor_of_second(tau_min)})
    shadow_rows = [{"style": s, "incidence_deg": t, **v} for (s, t), v in shadow.items()]
    return {"rows": rows, "worst": worst, "canopy_sweep": sweep, "terrain_shadow": shadow_rows}


if __name__ == "__main__":
    result = run()
    for row in result["rows"]:
        if row["band"] == "X":
            print(row["platform"], row["bandwidth_mhz"], row["incidence_deg"], row["style"],
                  f"tau {row['tau_default_ms']:.3f} ms ({row['tau_bound_ms']:.3f})",
                  f"ppk {row['pulses_per_knot']:.1f}", f"f {row['fraction_differ_max']:.4f}")
    print("worst", result["worst"])
    for row in result["terrain_shadow"]:
        print(row)
