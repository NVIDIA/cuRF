<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Ocean surface

See [Ocean-surface configuration](../../../../../docs/reference/simulation/plugins/ocean_surface.md) for model parameters and limits.

This example shows the realistic open-ocean surface of the `curf.ocean_surface`
plugin. It renders stills, animations and statistics plots for a set of sea
states so the result can be reviewed by eye.

## What the sea is

- **Spectrum:** a JONSWAP sea (γ = 3.3) from a sea-state preset 0–9. Hs, Tp, γ,
  spreading, direction and wind speed can each be overridden.
- **Directions:** cos-2s spreading that is narrow at the peak and broader for
  shorter waves.
- **Wave shape:**
  - choppy (Lagrangian) geometry, which crowds the surface toward the crests,
    with `choppiness` from 0 to 1;
  - second-order Stokes bound waves over every pair of waves in the cascade, so
    crests are higher than troughs are deep and the mean level stays at zero. A
    rank-R expansion of the interaction kernels (`second_order.rank`, default 8)
    corrects the choppy geometry toward the exact second order. Its 2R terms go
    through the FFT in batches of 4, so each tile and time costs ⌈2R/4⌉·4 extra
    transforms (16 at the default rank). Below choppiness 1, pairs of waves with
    comparable wavenumbers still get the exact second order. Short waves riding
    much longer ones keep the first-order shape that the reduced choppiness
    gives them; the cutoff is a wavenumber ratio above 4, blended from 2.
- **Current and depth:** a uniform current; deep water.
- **Coverage:** a cascade of two periodic FFT tiles evaluated on the GPU, from
  a 2 km scene at 0.25 m up to 20 km.

## Running

Inside the development container, from the repository root, build the
`curf_ocean_dump` target in an already configured cuRF build. Set `OCEAN_DUMP`
to the resulting build-tree executable:

```bash
cmake --build build/ocean-surface --target curf_ocean_dump
OCEAN_DUMP="$PWD/build/ocean-surface/tools/ocean_surface/ocean_dump" \
  bash examples/simulation/tools/ocean-surface/study/run_review.sh ocean-review
```

Substitute your configured build directory if needed. The script writes about
6 GB under `examples/simulation/tools/ocean-surface/data/output/ocean-review/`.
Each raster samples the sea at the sea's own finest spacing, so no wave is
shorter than two pixels and nothing aliases.

All cases use seed 7, with waves traveling 30° counterclockwise from +x.

- **`review/`:** animations of a 256 m window at 0.5 m, 20 s at 10 fps. Cases:
  - sea states 1, 3, 5 and 7 at the default settings;
  - sea state 5 with choppiness 0;
  - sea state 5 with second order off (`--second-order off`), against the
    default rank-8 correction;
  - sea state 3 with a current of (1, 0.5) m/s.
- **`review-overview/`:** one frame of the whole 2 km region at 1 m for sea
  states 1, 3, 5 and 7, used for spectra and statistics, and a 10 km scene
  at 5 m.
- **`review-repetition/`:** sea state 5 over 1.5 km at the native 0.25 m, at
  choppiness 0 and 1, to judge whether the 614 m finest tile shows as a
  repeating slope texture.

**What each review directory holds:**
- height, slope and shaded stills, plus GIF animations;
- realized spectra against JONSWAP theory, up to the raster Nyquist;
- the direction distribution, skipped for windows too small to resolve it;
- elevation and slope histograms, with window statistics and their standard
  errors;
- time series;
- a cross-case comparison, a contact sheet and a summary.

Animations are GIFs because the container has no ffmpeg. The plots are drawn
with a small numpy raster layer because it has no matplotlib or Pillow.

**Requirements:** the scripts need Python ≥ 3.10 and numpy ≥ 2.0, and nothing
else beyond the standard library.

**Custom cases:** `ocean_dump --help` lists every option. It refuses a non-empty
output directory without `--overwrite`, and an output over 20 GB without
`--allow-large`. `--second-order on|off` and `--rank R` (1–64) set the second
order; `--statistics-only` writes only `meta.json`, with the moments of every
field and the expansion's diagnostics (rank, node count, eigenvalues, residual,
mean offset and create-time peak memory), and no rasters.
