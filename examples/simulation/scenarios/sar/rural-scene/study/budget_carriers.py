# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Study 5: patch spacing and carriers per pulse for the review cases.

Rule 5a: Delta_max = min(c / (2 B_r), lambda / (2 Delta phi_a)), Delta = L / ceil(L /
Delta_max). The azimuth extent Delta phi_a is set for square pixels, lambda / (2 Delta phi_a) =
c / (2 B_r), so the range term decides (both terms are reported).

Carriers per pulse (5b), cull region = the whole illuminated scene (no clutter gain threshold
is applied, so this is the spotlight upper bound; the CSV also lists 1 km and 0.5 km scenes):
  N_g = (side / Delta)^2;
  N_c = n_layers (default 2) x canopy area / Delta^2: every canopy cell holds n_layers patches
        (crown-relative layers; an upper bound for layer slabs fixed in height), canopy cells on
        the ground-patch grid;
  N_t = one trunk carrier per tree: stands (density per template x stand area), hedgerow trees
        (one per HEDGEROW_TREE_SPACING_M) and isolated trees;
  total = N_g + N_c + N_t (one diagonal HH/VV carrier, so polarization does not multiply).
Canopy area = stand area x STAND_CROWN_COVER + shrub area + hedgerow length x width + crowns of
isolated and hedgerow trees (overlap with the hedgerow not removed: an upper bound).

Memory per pulse at the sea-clutter diagonal carrier size (src/simulator/plugins/sea_clutter/mechanism/
ocean_mechanism.cpp, bytes_per_path; layout per_tx, presence kHasVelocity | kHasLabels):
  per carrier and TX row: entry_pos f64[3] 24 B + velocity f32[3] 12 B + amplitude c64[2] 16 B
  = 52 B; per carrier once per sub-batch: instance_id i64 + class_id u16 + bounce_order u8 =
  11 B (include/curf/contracts/data.hpp, CarrierArrays).

Also reported: the share of carriers with Tr = 0 (terrain shadow from visibility_interval plus
object shadows), and the canopy layer depth against the slant-resolution height delta_r/cos th.
"""

from __future__ import annotations

import math

import terrain_geometry_common as geo

BYTES_PER_CARRIER_ROW = 3 * 8 + 3 * 4 + 2 * 8     # 52
BYTES_PER_CARRIER_LABELS = 8 + 2 + 1              # 11
SCENE_SIDES_M = (2000.0, 1000.0, 500.0)
EXACT_ONE_METER_BANDWIDTH_HZ = geo.SPEED_OF_LIGHT_MPS / 2.0   # c / (2 B) = 1 m exactly


def bandwidth_cases():
    """(label, B_r): the two review bandwidths and the exact 1 m alternative (open question 1)."""
    return [("500 MHz", 500.0e6), ("150 MHz", 150.0e6),
            ("149.896 MHz (c/2 per m)", EXACT_ONE_METER_BANDWIDTH_HZ)]


def spacing_rows():
    rows = []
    for band in ("X", "C"):
        for label, bandwidth in bandwidth_cases():
            resolution = geo.range_resolution_m(bandwidth)
            dphi = geo.aperture_angle_rad(band, resolution)
            limit = geo.patch_spacing_limit_m(band, bandwidth, resolution)
            for layer in geo.LAYER_SPACINGS_M:
                spacing = geo.patch_spacing_m(layer, limit)
                rows.append({"band": band, "bandwidth": label, "bandwidth_hz": bandwidth,
                             "range_limit_m": resolution,
                             "aperture_angle_deg": math.degrees(dphi),
                             "azimuth_limit_m": geo.wavelength_m(band) / (2.0 * dphi),
                             "delta_max_m": limit, "layer_spacing_m": layer,
                             "subdivision": round(layer / spacing), "patch_spacing_m": spacing,
                             "ground_patches_2km": (geo.SCENE_SIDE_M / spacing) ** 2})
    return rows


def scene_counts(style: str, side_m: float, spacing_m: float, canopy: bool = True,
                 trunks: bool = True, layers: int = geo.CANOPY_LAYERS_DEFAULT):
    cover = geo.SCENE_COVERS[style]
    area = side_m * side_m
    hectares = area * 1e-4
    bl, co = geo.TEMPLATES["broadleaf"], geo.TEMPLATES["conifer"]
    hedgerow_length = cover.hedgerow_m_per_ha * hectares
    hedgerow_trees = hedgerow_length / geo.HEDGEROW_TREE_SPACING_M
    isolated_trees = cover.isolated_trees_per_ha * hectares
    crown_area = math.pi * (bl.crown_diameter_m / 2.0) ** 2
    canopy_area = (area * (cover.broadleaf_fraction + cover.conifer_fraction) * geo.STAND_CROWN_COVER
                   + area * cover.shrub_fraction
                   + hedgerow_length * geo.HEDGEROW_WIDTH_M
                   + (hedgerow_trees + isolated_trees) * crown_area)
    n_g = (side_m / spacing_m) ** 2
    n_c = layers * canopy_area / spacing_m ** 2 if canopy else 0.0
    stand_trees = hectares * (cover.broadleaf_fraction * bl.stand_density_per_ha
                              + cover.conifer_fraction * co.stand_density_per_ha)
    n_t = (stand_trees + hedgerow_trees + isolated_trees) if trunks else 0.0
    return {"n_ground": n_g, "n_canopy": n_c, "n_trunk": n_t, "total": n_g + n_c + n_t,
            "canopy_cover": canopy_area / area}


def object_shadow_area_m2(incidence_deg: float, building: bool, car: bool) -> float:
    """Ground shadow behind a box: its side normal to range times height x tan(theta), taking
    the long side normal to range (upper bound)."""
    tan = math.tan(math.radians(incidence_deg))
    area = 0.0
    for present, obj in ((building, geo.BUILDING), (car, geo.CAR)):
        if present:
            area += obj["length_m"] * obj["height_m"] * tan
    return area


def review_cases():
    """Review cases: styles x {X HH, X VV, C VV} x theta {25, 45}; the building
    and car case on the rolling scene; controls on the hilly forest scene at X VV."""
    cases = []
    for style in ("flat", "rolling", "hilly"):
        for band, pol in (("X", "HH"), ("X", "VV"), ("C", "VV")):
            for theta in geo.INCIDENCES_DEG:
                cases.append({"case": f"{geo.STYLE_CASE_NAME[style]} {band} {pol} {theta:g}",
                              "style": style, "band": band, "pol": pol, "incidence_deg": theta,
                              "objects": False, "canopy": True, "trunks": True})
    for theta in geo.INCIDENCES_DEG:
        cases.append({"case": f"building and car, rolling X VV {theta:g}", "style": "rolling",
                      "band": "X", "pol": "VV", "incidence_deg": theta, "objects": True,
                      "canopy": True, "trunks": True})
    for name, canopy, trunks in (("canopy off", False, True), ("shadows off", True, True),
                                 ("trunk bounce off", True, False)):
        cases.append({"case": f"control {name}, hilly X VV 45", "style": "hilly", "band": "X",
                      "pol": "VV", "incidence_deg": 45.0, "objects": False, "canopy": canopy,
                      "trunks": trunks, "shadows": name != "shadows off"})
    return cases


def run(terrain_shadow_rows, layer_spacing_m: float = 1.0):
    """Carrier table. terrain_shadow_rows: visibility_interval's terrain-shadow rows."""
    shadow = {(r["style"], r["incidence_deg"]): r["fraction"] for r in terrain_shadow_rows}
    rows = []
    for case in review_cases():
        for label, bandwidth in bandwidth_cases():
            resolution = geo.range_resolution_m(bandwidth)
            limit = geo.patch_spacing_limit_m(case["band"], bandwidth, resolution)
            spacing = geo.patch_spacing_m(layer_spacing_m, limit)
            for side in SCENE_SIDES_M:
                counts = scene_counts(case["style"], side, spacing, case["canopy"], case["trunks"])
                area = side * side
                terrain = shadow[(case["style"], case["incidence_deg"])]
                if not case.get("shadows", True):
                    terrain = 0.0
                objects = (object_shadow_area_m2(case["incidence_deg"], True, True) / area
                           if case["objects"] else 0.0)
                total = counts["total"]
                rows.append({
                    **{k: case[k] for k in ("case", "style", "band", "pol", "incidence_deg")},
                    "bandwidth": label, "range_resolution_m": resolution,
                    "delta_max_m": limit, "layer_spacing_m": layer_spacing_m,
                    "patch_spacing_m": spacing, "scene_side_m": side,
                    "n_ground": counts["n_ground"], "n_canopy": counts["n_canopy"],
                    "n_trunk": counts["n_trunk"], "total": total,
                    "canopy_cover": counts["canopy_cover"],
                    "share_tr_zero": (terrain + objects) if case.get("shadows", True) else 0.0,
                    "bytes_per_pulse": total * BYTES_PER_CARRIER_ROW,
                    "label_bytes_per_batch": total * BYTES_PER_CARRIER_LABELS,
                })
    return rows


def layer_depth_rows():
    """Canopy layer depth (crown depth / 2 layers) against delta_r / cos(theta)."""
    rows = []
    for name in ("broadleaf", "conifer", "shrub", "hedgerow"):
        t = geo.TEMPLATES[name]
        dz = t.crown_depth_m / geo.CANOPY_LAYERS_DEFAULT
        for label, bandwidth in bandwidth_cases()[:2]:
            resolution = geo.range_resolution_m(bandwidth)
            for theta in geo.INCIDENCES_DEG:
                vertical = resolution / math.cos(math.radians(theta))
                rows.append({"template": name, "crown_depth_m": t.crown_depth_m,
                             "layer_depth_m": dz, "bandwidth": label, "incidence_deg": theta,
                             "resolution_height_m": vertical, "ratio": dz / vertical})
    return rows


if __name__ == "__main__":
    for row in spacing_rows():
        print(row)
    for row in run([{"style": s, "incidence_deg": t, "fraction": 0.0}
                    for s in ("flat", "rolling", "hilly") for t in geo.INCIDENCES_DEG]):
        if row["scene_side_m"] == 2000.0 and row["pol"] == "VV" and row["band"] == "X":
            print(row["case"], row["bandwidth"], f"{row['total']:.3e}",
                  f"{row['bytes_per_pulse'] / 1e9:.2f} GB")
