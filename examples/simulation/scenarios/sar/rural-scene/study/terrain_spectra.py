# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Study 3: terrain height-field recipe per style and the surface test reference values.

Recipe (3a):
  S(k) = [1 + (k / k_c)^2]^(-beta / 2) for 0 < k <= k_N = pi / L, k_c = 2 pi / L_c, else 0;
  h = s * IDFT[sqrt(S) xi], xi complex standard normal with Hermitian symmetry (here: the
  DFT of real white Gaussian noise, which is exactly that), zero mode 0, periodic N x N grid;
  s is set so that max h - min h = R exactly (check E1).

Style metrics (3a, R7 = tests/terrain/references/terrain_style_morap.csv):
  The 2 km layer splits into four 1 km quadrants. In each quadrant the field is averaged over
  30 m blocks aligned at the quadrant's origin (33 x 33 blocks, 990 m; the last 10 m strip of
  each quadrant is not used, because 1000 m is not a multiple of 30 m). Per quadrant:
    relief = max - min of the block means;
    gentle = fraction of blocks with |grad| < 0.08, grad by numpy.gradient (central
             differences inside, one-sided at the quadrant edge) on the 30 m block grid.
  The style is judged on the Monte Carlo median of the pooled quadrant values (4 per seed):
    flat plains:      gentle > 0.5 and relief <= 15 m;
    smooth/irregular plains (rolling): gentle > 0.5 and 15 < relief <= 90 m;
    hills, breaks/foothills (hilly):   gentle <= 0.5 and 30 < relief <= 150 m.
  For the surface test statistic E5 the per-seed value is the mean over the four quadrants.

E4 (full resolution, central differences at L on the periodic grid):
  rms slope = sqrt(mean(h_x^2 + h_y^2)); slope angle = atan |grad h| in degrees, P50, P90;
  sigma_h = standard deviation of h over the layer.

E2/E3 are scale-free and need no Monte Carlo reference; this script evaluates them on the host
fields only to show that the recipe and the estimators agree (c ~ 1, b ~ 0).
Independent modes: the rfft2 half plane without the conjugate duplicates in the kx = 0 and
kx = N/2 columns and without the four real-valued modes; 0 < k < k_N.

Seeds: numpy default_rng(SeedSequence([STUDY_ENTROPY, style index, seed])); independent of
any GPU (Philox) stream by construction.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass

import numpy as np
from scipy import fft as sfft
from scipy.special import digamma, j0, polygamma

STUDY_ENTROPY = 0x7E44A1   # fixed entropy of the study's terrain Monte Carlo
FFT_WORKERS = 8

# Surface test grid proposed by this study: the 2 km scene at L = 1 m.
TEST_GRID_N = 2000
TEST_GRID_L_M = 1.0
QUADRANT_CELLS = TEST_GRID_N // 2       # 1000 m quadrants
BLOCK_M = 30.0
GENTLE_SLOPE = 0.08


@dataclass(frozen=True)
class StylePreset:
    name: str
    beta: float           # 2-D spectral exponent (the user's "roughness"), H = beta/2 - 1
    rolloff_m: float      # L_c
    range_m: float        # R, max - min of the layer
    allowed_classes: tuple


# Chosen per style (summary.md "Study 3" gives the reasons). beta > 4 everywhere: for beta < 4
# the slope variance grows without bound as L shrinks (integral of k^(3 - beta)), so a
# fractal-range beta (3-4) makes the 1 m slopes several times the 30 m slopes, which a
# soil-mantled rural surface does not show; meter-scale roughness belongs to the sigma0 soil
# roughness (3a), not to the height field.
STYLES = (
    StylePreset("flat", 4.0, 1000.0, 10.0, ("flat plains",)),
    StylePreset("rolling", 5.0, 1000.0, 45.0, ("smooth plains", "irregular plains")),
    StylePreset("hilly", 4.5, 500.0, 100.0, ("hills", "breaks/foothills")),
)


# --- spectrum and synthesis ------------------------------------------------------------------

def spectrum(k, beta: float, rolloff_m: float):
    k_c = 2.0 * math.pi / rolloff_m
    return (1.0 + (k / k_c) ** 2) ** (-0.5 * beta)


def rfft_wavenumbers(n: int, spacing_m: float):
    kx = 2.0 * math.pi * np.fft.fftfreq(n, d=spacing_m)[:, None]
    ky = 2.0 * math.pi * np.fft.rfftfreq(n, d=spacing_m)[None, :]
    return np.hypot(kx, ky)


def amplitude_filter(n: int, spacing_m: float, beta: float, rolloff_m: float):
    """sqrt(S) on the rfft2 grid, 0 at the zero mode and for k > k_N."""
    k = rfft_wavenumbers(n, spacing_m)
    k_n = math.pi / spacing_m
    s = np.zeros_like(k)
    band = (k > 0.0) & (k <= k_n)
    s[band] = spectrum(k[band], beta, rolloff_m)
    return np.sqrt(s)


def synthesize(rng, n: int, spacing_m: float, preset: StylePreset, filt=None):
    """One layer of the recipe, scaled to max - min = R. Returns float64 [n, n]."""
    if filt is None:
        filt = amplitude_filter(n, spacing_m, preset.beta, preset.rolloff_m)
    white = rng.standard_normal((n, n))
    spec = sfft.rfft2(white, workers=FFT_WORKERS) * filt
    h = sfft.irfft2(spec, s=(n, n), workers=FFT_WORKERS)
    h -= h.min()
    h *= preset.range_m / h.max()
    return h


def independent_mode_mask(n: int, spacing_m: float):
    """Independent, complex-valued modes of the rfft2 grid with 0 < k < k_N."""
    k = rfft_wavenumbers(n, spacing_m)
    mask = (k > 0.0) & (k < math.pi / spacing_m)
    half = n // 2
    for col in (0, half):          # these columns hold conjugate pairs (kx, -kx)
        mask[half + 1:, col] = False
        mask[0, col] = False       # real-valued modes
        mask[half, col] = False
    return mask


# --- E1 to E5 ------------------------------------------------------------------------------

def e1_range_error(h, range_m: float) -> float:
    return abs(float(h.max() - h.min()) - range_m)


def e2_amplitude_check(h, spacing_m: float, preset: StylePreset, mask, s_grid):
    """c = m2 / m1^2 - 1 of X = I / S over independent modes; expected 1, tol 3 * 2 / sqrt(N)."""
    periodogram = np.abs(sfft.rfft2(h, workers=FFT_WORKERS)) ** 2
    x = periodogram[mask] / s_grid[mask]
    m1 = x.mean()
    m2 = np.mean(x * x)
    c = m2 / (m1 * m1) - 1.0
    n_modes = int(mask.sum())
    tol = 3.0 * 2.0 / math.sqrt(n_modes)
    return {"c": float(c), "n_modes": n_modes, "tol": tol, "pass": abs(c - 1.0) <= tol}


def e3_bins(n: int, spacing_m: float, mask, s_grid, k_grid):
    """Annular bins at 10 per decade on decade-aligned edges 10^(m/10) rad/m."""
    k = k_grid[mask]
    s = s_grid[mask]
    idx = np.floor(10.0 * np.log10(k)).astype(np.int64)
    bins = []
    for b in np.unique(idx):
        sel = idx == b
        sb = s[sel]
        bins.append({"select": sel, "n": int(sel.sum()), "s_mean": float(sb.mean()),
                     "k_mean": float(k[sel].mean()),
                     "n_eff": float(sb.sum() ** 2 / np.sum(sb * sb))})
    return bins


def e3_slope_check(h, mask, bins):
    """WLS slope b of r_j = ln Ibar_j - ln Sbar_j - [psi(n_j) - ln n_j] against ln kbar_j."""
    periodogram = (np.abs(sfft.rfft2(h, workers=FFT_WORKERS)) ** 2)[mask]
    x, r, w = [], [], []
    for bn in bins:
        i_mean = periodogram[bn["select"]].mean()
        nj = bn["n"]
        r.append(math.log(i_mean) - math.log(bn["s_mean"]) - (digamma(nj) - math.log(nj)))
        x.append(math.log(bn["k_mean"]))
        w.append(1.0 / float(polygamma(1, bn["n_eff"])))
    x, r, w = map(np.asarray, (x, r, w))
    xw = np.sum(w * x) / w.sum()
    sxx = np.sum(w * (x - xw) ** 2)
    b = float(np.sum(w * (x - xw) * r) / sxx)
    se = float(sxx ** -0.5)
    return {"b": b, "se_b": se, "n_bins": len(bins), "pass": abs(b) <= 3.0 * se}


def e4_statistics(h, spacing_m: float):
    gx = (np.roll(h, -1, 0) - np.roll(h, 1, 0)) / (2.0 * spacing_m)
    gy = (np.roll(h, -1, 1) - np.roll(h, 1, 1)) / (2.0 * spacing_m)
    g2 = gx * gx + gy * gy
    angle = np.degrees(np.arctan(np.sqrt(g2)))
    p50, p90 = np.percentile(angle, [50.0, 90.0])
    return {"rms_slope": float(math.sqrt(g2.mean())), "slope_p50_deg": float(p50),
            "slope_p90_deg": float(p90), "sigma_h_m": float(h.std()),
            "max_slope_deg": float(angle.max())}


def quadrant_block_slopes(h, spacing_m: float):
    """Per quadrant: 30 m block means, their relief and |grad| (both in the field's units)."""
    cells = int(round(BLOCK_M / spacing_m))
    blocks = QUADRANT_CELLS // cells
    out = []
    for qx in (0, 1):
        for qy in (0, 1):
            q = h[qx * QUADRANT_CELLS:qx * QUADRANT_CELLS + blocks * cells,
                  qy * QUADRANT_CELLS:qy * QUADRANT_CELLS + blocks * cells]
            means = q.reshape(blocks, cells, blocks, cells).mean(axis=(1, 3))
            gx, gy = np.gradient(means, BLOCK_M)
            out.append((float(means.max() - means.min()), np.hypot(gx, gy).ravel()))
    return out


def classify(relief_m: float, gentle_fraction: float) -> str:
    """MoRAP class of R7 (relief bounds: low exclusive, high inclusive)."""
    if gentle_fraction > 0.5:
        if relief_m <= 15.0:
            return "flat plains"
        if relief_m <= 30.0:
            return "smooth plains"
        if relief_m <= 90.0:
            return "irregular plains"
        return "escarpments"
    if relief_m <= 30.0:
        return "low hills"
    if relief_m <= 90.0:
        return "hills"
    if relief_m <= 150.0:
        return "breaks/foothills"
    return "low mountains"


# --- Monte Carlo -----------------------------------------------------------------------------

E4_KEYS = ("rms_slope", "slope_p50_deg", "slope_p90_deg", "sigma_h_m")
E5_KEYS = ("relief_1km_m", "gentle_fraction_30m")


def monte_carlo(preset: StylePreset, style_index: int, seeds: int,
                n: int = TEST_GRID_N, spacing_m: float = TEST_GRID_L_M,
                spectral_checks: int = 8):
    """Run the recipe for `seeds` seeds. Keeps per-seed E4/E5 values and the normalized
    quadrant block slopes (|grad|/R) and reliefs (relief/R) for the allowed-R scan."""
    filt = amplitude_filter(n, spacing_m, preset.beta, preset.rolloff_m)
    mask = independent_mode_mask(n, spacing_m)
    k_grid = rfft_wavenumbers(n, spacing_m)
    s_grid = filt ** 2
    bins = e3_bins(n, spacing_m, mask, s_grid, k_grid)
    per_seed = {key: [] for key in E4_KEYS + E5_KEYS + ("max_slope_deg", "e1_error_m")}
    quad_relief_norm, quad_slopes_norm = [], []
    e2, e3 = [], []
    start = time.perf_counter()
    for seed in range(seeds):
        rng = np.random.default_rng(np.random.SeedSequence([STUDY_ENTROPY, style_index, seed]))
        h = synthesize(rng, n, spacing_m, preset, filt)
        per_seed["e1_error_m"].append(e1_range_error(h, preset.range_m))
        stats = e4_statistics(h, spacing_m)
        for key in E4_KEYS + ("max_slope_deg",):
            per_seed[key].append(stats[key])
        quads = quadrant_block_slopes(h, spacing_m)
        reliefs = [q[0] for q in quads]
        gentle = [float(np.mean(q[1] < GENTLE_SLOPE)) for q in quads]
        per_seed["relief_1km_m"].append(float(np.mean(reliefs)))
        per_seed["gentle_fraction_30m"].append(float(np.mean(gentle)))
        quad_relief_norm.extend(r / preset.range_m for r in reliefs)
        quad_slopes_norm.extend(q[1] / preset.range_m for q in quads)
        if seed < spectral_checks:
            e2.append(e2_amplitude_check(h, spacing_m, preset, mask, s_grid))
            e3.append(e3_slope_check(h, mask, bins))
    elapsed = time.perf_counter() - start
    per_seed = {k: np.asarray(v) for k, v in per_seed.items()}
    return {"per_seed": per_seed, "quad_relief_norm": np.asarray(quad_relief_norm),
            "quad_slopes_norm": np.stack(quad_slopes_norm), "e2": e2, "e3": e3,
            "seconds": elapsed, "n_bins": len(bins)}


def style_class_at_range(mc, range_m: float):
    """Median quadrant relief and gentle fraction, and the class, at elevation range R
    (relief and slopes scale linearly with R; the shape of the field does not change)."""
    relief = float(np.median(mc["quad_relief_norm"]) * range_m)
    gentle = float(np.median(np.mean(mc["quad_slopes_norm"] * range_m < GENTLE_SLOPE, axis=1)))
    return relief, gentle, classify(relief, gentle)


def allowed_range_interval(mc, allowed: tuple, grid=None):
    """Smallest and largest R on a 0.5 m grid whose median class is allowed."""
    if grid is None:
        grid = np.arange(0.5, 400.0 + 1e-9, 0.5)
    ok = [r for r in grid if style_class_at_range(mc, r)[2] in allowed]
    if not ok:
        return None, None
    return float(min(ok)), float(max(ok))


def quadrant_class_shares(mc, range_m: float, allowed: tuple) -> float:
    """Share of single quadrants (not medians) whose class is allowed: the per-window spread."""
    relief = mc["quad_relief_norm"] * range_m
    gentle = np.mean(mc["quad_slopes_norm"] * range_m < GENTLE_SLOPE, axis=1)
    return float(np.mean([classify(r, g) in allowed for r, g in zip(relief, gentle)]))


def slope_to_height_ratio(preset: StylePreset, spacing_m: float, domain_m: float = 2000.0):
    """sqrt(E|grad_cd h|^2 / E h^2) from the continuous isotropic spectrum: the central
    difference at L has the azimuth-averaged transfer (1 - J0(2 k L)) / L^2. Reported to show
    how the full-resolution slope grows when L shrinks (a property of the recipe, not a gate)."""
    k = np.geomspace(2.0 * math.pi / domain_m, math.pi / spacing_m, 200_001)
    s = spectrum(k, preset.beta, preset.rolloff_m)
    m0 = np.trapezoid(s * k, k)
    m_cd = np.trapezoid(s * k * (1.0 - j0(2.0 * k * spacing_m)), k) / spacing_m ** 2
    return float(math.sqrt(m_cd / m0))


def beta_sensitivity(betas=(3.0, 3.5, 4.0, 4.5, 5.0), rolloff_m: float = 1000.0, seeds: int = 8):
    """Why the presets use beta > 4: the full-resolution (L = 1 m) rms slope against the rms
    slope of the 30 m block means, per unit R, at L_c = 1 km (8 seeds; seeds keyed 100 + i)."""
    rows = []
    for i, beta in enumerate(betas):
        preset = StylePreset(f"beta{beta:g}", beta, rolloff_m, 1.0, ())
        mc = monte_carlo(preset, 100 + i, seeds, spectral_checks=0)
        full = float(mc["per_seed"]["rms_slope"].mean())
        block = float(np.sqrt(np.mean(mc["quad_slopes_norm"] ** 2)))
        rows.append({"beta": beta, "rolloff_m": rolloff_m, "seeds": seeds,
                     "rms_slope_1m_per_R": full, "rms_slope_30m_per_R": block,
                     "ratio_1m_to_30m": full / block,
                     "range_for_gentle_half_m": float(
                         GENTLE_SLOPE / np.median(np.median(mc["quad_slopes_norm"], axis=1)))})
    return rows


def tolerance(s_mc: float, m_gpu: int, m_mc: int) -> float:
    """E4/E5 tolerance 3 s_MC (1/M + 1/M_MC)^(1/2)."""
    return 3.0 * s_mc * math.sqrt(1.0 / m_gpu + 1.0 / m_mc)


def run(seeds: int = 128, gpu_seed_counts=(16, 64)):
    """Study 3 results: one dict per style plus row lists for the CSV files."""
    results = []
    for index, preset in enumerate(STYLES):
        mc = monte_carlo(preset, index, seeds)
        ps = mc["per_seed"]
        relief, gentle, morap = style_class_at_range(mc, preset.range_m)
        r_lo, r_hi = allowed_range_interval(mc, preset.allowed_classes)
        reference = {}
        for key in E4_KEYS + E5_KEYS:
            values = ps[key]
            s_mc = float(values.std(ddof=1))
            reference[key] = {
                "mean": float(values.mean()), "sd": s_mc, "m_mc": seeds,
                **{f"tol_m{m}": tolerance(s_mc, m, seeds) for m in gpu_seed_counts}}
        e2 = mc["e2"]
        e3 = mc["e3"]
        b = np.array([x["b"] for x in e3])
        results.append({
            "style": preset.name, "beta": preset.beta, "hurst": preset.beta / 2.0 - 1.0,
            "rolloff_m": preset.rolloff_m, "range_m": preset.range_m,
            "allowed_classes": list(preset.allowed_classes),
            "median_relief_1km_m": relief, "median_gentle_fraction": gentle,
            "median_class": morap, "pass": morap in preset.allowed_classes,
            "quadrant_share_allowed": quadrant_class_shares(mc, preset.range_m,
                                                            preset.allowed_classes),
            "allowed_range_min_m": r_lo, "allowed_range_max_m": r_hi,
            "e1_max_error_m": float(ps["e1_error_m"].max()),
            "max_slope_deg_over_seeds": float(ps["max_slope_deg"].max()),
            "reference": reference,
            "e2": {"c_values": [x["c"] for x in e2], "tol": e2[0]["tol"],
                   "n_modes": e2[0]["n_modes"], "all_pass": all(x["pass"] for x in e2)},
            "e3": {"b_values": b.tolist(), "se_b": e3[0]["se_b"], "n_bins": e3[0]["n_bins"],
                   "all_pass": all(x["pass"] for x in e3),
                   "seed_mean_b": float(b.mean()),
                   "seed_mean_tol": 3.0 * e3[0]["se_b"] / math.sqrt(len(b))},
            "slope_ratio_by_spacing": {f"{dl:g}": slope_to_height_ratio(preset, dl)
                                       for dl in (0.25, 0.5, 1.0)},
            "seconds": mc["seconds"],
        })
    return results


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seeds", type=int, default=8, help="quick look (the study uses 128)")
    args = parser.parse_args()
    for res in run(args.seeds):
        print(res["style"], res["median_class"], res["pass"],
              f"relief {res['median_relief_1km_m']:.1f}",
              f"gentle {res['median_gentle_fraction']:.3f}",
              f"R allowed [{res['allowed_range_min_m']}, {res['allowed_range_max_m']}]",
              f"rms slope {res['reference']['rms_slope']['mean']:.4f}",
              f"E2 {res['e2']['all_pass']} E3 {res['e3']['all_pass']}",
              f"{res['seconds']:.1f} s")
