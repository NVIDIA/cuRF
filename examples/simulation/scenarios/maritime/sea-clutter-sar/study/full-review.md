<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Sea-clutter SAR

See [Sea-clutter configuration](../../../../../../docs/reference/simulation/plugins/sea_clutter.md) for model parameters and limits.

This example images the sea clutter of the `curf.sea_clutter.ocean` mechanism with a
spotlight SAR: a set of review cases, calibrated σ⁰ images, statistics against the
empirical references, and one page that shows them side by side for visual review.

The `study/` directory holds the design study scripts (see [study/README.md](../study/README.md)).

## Running

Build and install the SDK and set `CURF_SDK` to its install prefix. Then, inside the
development container, from anywhere in the checkout:

```bash
examples/simulation/scenarios/maritime/sea-clutter-sar/run_review.sh RUN_NAME            # every case
examples/simulation/scenarios/maritime/sea-clutter-sar/run_review.sh RUN_NAME x-ss3-upwind-vv x-ss3-upwind-hh
```

- **Output:** everything goes to `data/output/RUN_NAME/`; the script refuses a non-empty run
  directory. Each case directory holds `scenario.yaml` (the point-target scenario that fixes
  the collection), `pipeline.yaml` (the config that ran), `case.json` (every derived
  number), `stdout.log`, `stderr.log` and the image under `image/raw/`. `status.txt` lists
  each case's exit code and seconds; `run.txt` the commit and SDK.
- **Disk:** the writer's per-pulse and carrier records are deleted after each run, so a case
  keeps about 7 MB (the image). `REVIEW_KEEP_RAW=1` keeps them.
- **Review page:** `data/output/RUN_NAME/review/index.html`, with `summary.md` and
  `summary.json`. `scripts/make_review.py RUN_DIR` rebuilds it without rerunning;
  `--case OTHER_RUN/CASE` (repeatable) puts a case rerun in another run on the page in place of
  the case of its name, and the page names that run.
- **Self-contained page:** `index.html` loads its PNGs from beside it. `index-standalone.html`
  (written by `scripts/inline_page.py`, about 46 MB) embeds every image, for viewers that open
  the page alone; click an image to see it full size.
- **SDK:** `CURF_SDK` names the installed SDK and is required.
- **Requirements:** Python ≥ 3.10 with numpy, scipy and PyYAML (all in the container). The
  plots use the numpy raster layer of [ocean raster helpers](../../../../tools/ocean-surface/scripts).

## Cases

Every case file is `config/<case>.yaml`, a few keys merged with `config/common.yaml`.

| Group | Cases |
|---|---|
| X band (9.65 GHz), 35° | `x-ss{3,5}-{upwind,crosswind}-{vv,hh}` |
| C band (5.405 GHz), 35° | `c-ss{3,5}-{upwind,crosswind}-{vv,hh}` |
| Incidence | `x-inc{15,50}-ss3-upwind-{vv,hh}` |
| Swell | `x-swell-{upwind,crosswind}-vv`: the sea state 3 preset and its 6.5 m/s wind with Hs 2 m, Tp 10 s, γ 6, s_max 75 |
| Controls | `x-ss3-upwind-vv-no-{bragg,specular,breaking,modulation,speckle}`; `x-ss5-upwind-{vv,hh}-no-breaking` (breaking dominates at high wind) |
| Ship | `x-ss3-upwind-vv-ship`: the 90 m container feeder (`curf.complex_scene.sbr`, two bounces) and the sea in one scatter stage |

- **Sea states:** the ocean-surface presets: sea state 3 is U10 6.5 m/s, Hs 0.85 m, Tp 5 s
  (peak wavelength 39 m); sea state 5 is U10 12 m/s, Hs 3 m, Tp 8 s (100 m).
- **Look:** the radar looks along +y. Upwind sets the wind (and waves) toward −y, at the
  radar; crosswind sets them along +x, the flight direction.
- **Calibration runs:** `run_review.sh` adds `cal-<band>-<incidence>` for every geometry the
  selected cases use: five unit-RCS points in the same collection.
- **Controls:** every switch of the mechanism's `components` (all on by default) is a control,
  including `speckle`.
- **Ship:** the mesh is the container feeder,
  `examples/simulation/assets/feeder/feeder.obj` ([its README](../../../../assets/feeder/README.md)). It sits
  at the scene center with its waterline at z = 0, heading 30° from the flight direction.
  It does not move with the waves, and the sea under it still scatters: ship–sea interaction
  is not modeled. The ship uses SBR (see "Ship" below); `common.yaml`'s `ship` block
  holds its settings, and a case's `ship` mapping overrides them (`ship: {method: po}`).

## Collection

`scripts/sar_case.py` turns a case into a stepped-frequency (FD) spotlight collection:

- **Platform:** 4000 m altitude, 150 m/s along +x at y = 0, looking along +y. The scene
  reference point (SRP) is on the mean sea surface at the case's incidence, so R/V is 33 s at
  35° (an airborne maritime-patrol geometry).
- **Resolution:** 1 m (−3 dB, Hamming windows on both axes) in ground range and azimuth:
  bandwidth B = 1.30 c / (2 · 1 m · sin θ) and aperture L = 1.30 λ R / (2 · 1 m).
- **Pulses:** the pulse spacing λR / (2 X_u) keeps an azimuth extent X_u = 1.5 × the 512 m
  patch region unambiguous, which leaves room for velocity bunching. The pulse count is then
  N = 1.30 X_u / 1 m = 998, independent of band and range, rounded up to 1008 (blocks of 16).
- **Frequencies:** the delay support covers the region over the whole aperture with a 40 m
  slant margin (waves, the ship's superstructure). The frequency step leaves 25% guard on
  that support.
- **Image:** 448 m × 448 m (the patch region less 32 m on each side) at 0.5 m, by
  back-projection (`range_oversample` 8). The SRP is the image center.
- **Sea:** `curf.ocean_surface.sea` over 640 m at 0.5 m (it resolves k < 2π, the band join),
  seed 7, second order on. The clutter mechanism samples it band-limited at π/Δ.
- **Clutter:** `curf.sea_clutter.ocean` with seed 3, 1 m patches over 512 m × 512 m
  centered on the SRP, `frequency_hz` the carrier and `max_block_rows` 16.

### Scene size and budget

At X band and 35°, per TX row:

| Quantity | Value |
|---|---|
| Patches | 512² = 262,144 |
| Carriers | 3 per patch (Bragg toward, away, specular) = 786,432, plus the breaker pool (sized for q = 0.3 by default, about 0.08 M) ≈ 0.87 M |
| Pulses | 1008 (aperture 99 m, PRF 1519 Hz, 0.66 s) |
| Frequencies | 1087 (340 MHz in 313 kHz steps) |
| Synthesis terms | 0.87 M × 1008 × 1087 ≈ 9.5 × 10¹¹ |

One case takes about 20 s, and the full review about 15 minutes. The region is
1/16 of the design study's Study 3 budget (2 km at 1 m, 12 M carriers per pulse), and large enough to
hold about 11 sea state 3 and 4 sea state 5 peak wavelengths. Larger regions cost about the
patch count × pulses × frequencies: a 1024 m region would cost 4 × 2 × 2 = 16 times as much.

### Pipeline

The spotlight skeleton (timeline with the per-pulse SRP Doppler, delay support, matched FD
reference, back-projection image, blocks) comes from a point-target scenario expanded by
`curf-run --expand`. `sar_case.py` then adds the sea, the clutter mechanism and the
polarized isotropic antennas (H or V, unit gain; the timeline's `nominal_rx_jones` is the
receive polarization), and binds `[ocean]` or `[ship, ocean]` to the scatter stage, renamed
`sea_scatter`, that feeds synthesis. The scenario's one point target only shapes the
expansion: `sar_case.py` drops it (the models `points`, `scene` and `rcs`).

The block writer gets no carrier input: it copies every carrier it gets to the host, which for
the sea would be about 10⁹ carriers per case. The raw directory therefore holds no carrier
records, and each record's `execution.scene_contents` names the mechanisms behind the IQ
(`curf.sea_clutter.ocean`, and the ship's) with `carriers_recorded` false.

A scenario can hold the same sea and clutter as its `sea: {surface, clutter}` section
([scenario reference](../../../../../../docs/reference/simulation/scenario.md#sea)), and `curf::Simulator` takes
it as `SimulatorConfig::sea`. `tests/scenario/sea_example_case.py` writes a case of this example
both ways (`sar_case.py`'s pipeline and the equivalent `sea` scenario);
`scenario.sea_example` checks that the two expansions differ only in the work limits and the
matched reference's `setup_work_limits` (which the example raises for image formation), and
`tests/simulator/sea_x_ss3_32m.yaml` is case `x-ss3-upwind-vv` with a 32 m region in that form.
The scenario's expansion wires the stages as above: the sea in `sea_scatter`, and without
targets no stage `scatter` and no carrier records. With a ship, a scenario runs the scattering mesh in a stage `mesh_scatter`
beside `sea_scatter` (the writer records neither), where the example binds `[ship, ocean]` in
one stage.

## From image to σ⁰

The image is normalized so that a point's peak is its received field amplitude
(`phy00_physical_image`). A point of RCS s at x integrates to E(x) = s K(x) / R⁴ over the
ground-plane image, and a distributed scene has mean intensity σ⁰ K(x) / R⁴, so
σ⁰ = |I|² R⁴ / K(x), with R the slant range from the aperture center.

K(x) is the peak response times the ground-plane response area. That area scales as
R / sin θ: the azimuth cell is λR/2L with a fixed aperture, and the ground-range cell is
c/(2B sin θ). So K(x) = K_c (R / R_c)(sin θ_c / sin θ).

Each calibration run images five unit-RCS points (the center and ±0.3 region in x and y).
The integral of |I|² over a 40 m box around each point gives K_c. The review reports:
- the spread of K_c over the five points, which checks the R⁴ and area scaling. The area
  term matters: without it the spread at 15° is 1.1 dB;
- each peak against the radar equation. The peaks sit about 1 dB low because the 0.5 m
  pixels do not land on the Hamming peak; the integrated energy does not depend on that.

## Review page

For each case, side by side:

- **Image:** σ⁰ in dB, single look, from −35 to +5 dB for every case, far range at the top
  and azimuth to the right. The 4 m multilook (8 × 8 pixels), from −30 to 0 dB, shows the wave
  modulation through the speckle.
- **σ⁰ histogram:** single look and multilook, with the measured and empirical means and the
  histogram pure speckle would give at a constant σ⁰. The excess width is the texture.
- **Amplitude distribution:** amplitude normalized by the range trend (the azimuth mean of
  each range row, smoothed over 16 m), sampled every other pixel, against Rayleigh and the
  K distribution with the maximum-likelihood shape ν. The table also gives ν from moments and
  from ⟨I ln I⟩ (Blacknell and Tough).
- **Spectra:** the intensity spectra of the normalized multilook along azimuth and range, and
  the 2-D spectrum. The lines mark the sea's peak wavenumber, the azimuth cutoff fitted to
  the azimuth autocorrelation (a exp(−(πx/λ_c)²) over 3–150 m, Kerbaol et al. 1998), and
  2π (R/V) σ_vr. That last value is the e-folding wavelength of the velocity-bunching factor
  exp(−k_x² (R/V)² σ_vr²) (Hasselmann and Hasselmann 1991), with σ_vr the line-of-sight orbital
  velocity of the resolved sea from the study's spectrum port.
- **Profile:** σ⁰ against incidence across the swath, against the empirical mean.

**Reading the azimuth cutoff.** The fitted cutoff mixes the velocity-bunching smoothing with
the texture's own short correlation (breakers), which a Gaussian fit over 3–150 m cannot
separate at 1 m resolution. Treat it as an indication, not a check. The coherence time τ_c in
the table is the mechanism's AR(1) speckle time, recomputed from the study's spectra:
λ / (2√2 π σ_v) over the unresolved bands. It spreads each patch over λR/(2Vτ_c) in azimuth,
which smooths the texture, not the speckle grain. The speckle grain is set by the processed
bandwidth (the "ACF 1/e" columns).

**Summary tables:**
- the mean σ⁰ against CMOD5.N (C) or XMOD2 (X), with HH through the Mouche (C) or
  TerraSAR-X (X) ratio (`scripts/references.py`, transcribed from the mechanism's
  `empirical_mean.cuh` and checked against the digitized XMOD2 Fig. 6.3 at every run);
- the HH/VV ratios, the upwind/crosswind contrasts and the component on/off deltas;
- the K shapes, the speckle correlation lengths, the coherence time τ_c, the azimuth cutoff
  and the calibration check.

The ship case leaves a 100 m × 140 m box around the ship out of its statistics. Its section
also gives the box's integrated σ⁰ (ship and sea) against the sea alone at the mean σ⁰ of the rest
of the image.

**K shape reference.** Ward, Tough and Watts (*Sea Clutter: Scattering, the K Distribution
and Radar Performance*, IET 2006, 2nd ed. 2013) give the empirical shape log₁₀ ν =
(2/3) log₁₀ φ_gr + (5/8) log₁₀ A_c − k_pol (k_pol 1.39 VV, 2.09 HH, no swell term). It was fitted
at grazing angles of 0.1–10°, so at the review's 40–75° grazing it is only an indication, and
the table labels it extrapolated. The cell area A_c is the calibration's integrated
response area.

**Real X-band scene.** A qualitative side-by-side with a real X-band ocean scene would
help. No real X-band ocean image exists in the repository, and none was downloaded, so the
page leaves a marked slot for one.

## Ship

With single-bounce PO the feeder hardly shows: its echo integrates to 5.9 dBsm over the ship box
(100 m × 140 m), against 28.6 dBsm of sea in the same box. That is the physics of PO, not a fault:

- **Geometry:** toward the radar is 35° from vertical, 30° off the beam in azimuth. The decks
  and container tops reflect away from the radar, and the hull, deckhouse and container sides are
  close to vertical. No face above the waterline has its normal within 5° of that direction.
- **Mesh:** in meters, 90.0 m long, waterline at z = 0 (keel −5.0 m, mast top 26.3 m), closed
  shells with outward normals (37,398 triangles, 263,248 tiles at 1 m). Without shadowing, PO gives
  10.2 dBsm, so shadowing removes hidden faces, not lit ones.
- **Scatter stage:** the ship+sea image minus the sea-only image equals the ship-only image
  to −145 dB (SBR). The stage neither drops nor scales the ship.

So the ship uses SBR: the PO tiles plus two-bounce paths, with the discovery of the
complex-scene boat example (65,536 launch nodes, 2 refinement levels).

| Ship alone, X VV 35°, heading 30° | Ship box (dBsm) |
|---|---|
| PO | 5.9 |
| PO, no shadowing | 10.2 |
| SBR, 2 bounces (the case) | 49.5 |
| SBR, 2 bounces, 2^20 launch nodes, 4 facet seeds | 49.5 |
| SBR, 3 bounces | 49.6 |

- **Discovery:** 28,968 candidates (40,990 with 2^20 nodes and 4 facet seeds; 57,349 with three
  bounces). The denser discovery changes the ship box total by 0.02 dB, so the two-bounce
  discovery has converged.
- **Three bounces:** the third bounce adds 0.2 dB, so the box total comes from single and double
  bounces; which corners return it (container walls against the hatch covers, the deckhouse
  against the deck) was not isolated. The case keeps two bounces.
- **In the sea:** the ship box then integrates to 49.5 dBsm, against 28.6 dBsm for the sea
  alone. The ship's brightest pixels, all from two-bounce paths (PO alone peaks at −7.0 dB),
  reach 39.6 dB σ⁰ in the single look and 32.2 dB in the multilook.
- **Scale check:** Skolnik's empirical median for ships at low grazing,
  σ = 52 √f D^{3/2} (σ in m², f in MHz, D the displacement in kilotons; M. I. Skolnik,
  "An empirical formula for the radar cross section of ships at grazing incidence", IEEE Trans.
  AES-10(2), 1974), gives 45.2 dBsm for the feeder's 3.49 kt (3,405 m³ below the waterline). The
  formula describes real ships near grazing, where the hull–sea double bounce dominates; this
  scene lacks that bounce and looks down at 55° grazing, so the agreement within 5 dB is a check
  of scale only.
- **Cost:** the case peaked at 7.7 GB of device memory.

## Limits

- **Validity:** at 15° and 50° the X-band cases lie outside XMOD2's 20–45°. There the mechanism
  blends to its physics level or carries the calibration from the edge, so the empirical
  value is a reference, not an expectation.
- **Ship:** no ship–sea interaction (no hull–sea double bounce, wake or shadow on the sea), and
  the ship does not move. SBR is limited to two bounces, as in the complex-scene boat example; three
  bounces add 0.2 dB for the feeder ("Ship" above).
- **Timing:** the collections have no receive look-back (the mechanism refuses look-back).
