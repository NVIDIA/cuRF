<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Ships on a moving sea: SAR review

See [Ship motion and sea interaction](../../../../../../docs/explanation/simulation/physics/ship-motion-and-ship-sea.md) for the physics behind this example.

The review example for ships on a moving sea. It images ships on a moving sea with every
ship-sea model switched on together:

- ship–sea and ship–ship shooting and bouncing rays: `curf.complex_scene.scene_sbr` with its
  `surface` slot bound to the sea;
- wave-driven heave, roll and pitch: `curf.simulation.platform.seakeeping`;
- sea clutter that knows where the hulls are: `curf.sea_clutter.ocean` with `hulls`.

## Layout

| Path | What |
|---|---|
| `config/common.yaml` | every shared setting: collection, sea, ships, scene_sbr, seakeeping, clutter, pose runs |
| `scripts/ss5.py` | the fixed case matrix (78 runs) and the pipeline builders |
| `scripts/build_run.py` | writes one run's `pipeline.yaml` and `case.json` |
| `scripts/size_collections.py` | the wide collections, from the pose runs |
| `scripts/poses.py` | pose-run records, ship poses, the G10 box |
| `scripts/make_review.py` | the checks G1–G11, the quantities R1–R12, the images, plots and page |
| `run_review.sh` | runs everything in order and builds the review |
| `review/reference/` | the physics checker's FP64 references (`ss5_reference.py`, `.json`) |
| `study/` | the ship-sea study that sets the defaults |

## Running it

Inside the development container, with the review GPU's CUDA mask, from the checkout:

```bash
CURF_SDK=<install-prefix> \
  examples/simulation/scenarios/maritime/ship-sea-sar/run_review.sh 20261125-feeder-review
```

- Outputs go to `data/output/<run>/`: one directory per run (`case.json`, `pipeline.yaml`, logs,
  the final image and the phase history), `status.txt`, `paths.json`, `collections.json` and
  `review/` (`index.html`, `summary.md`, `summary.json`, PNGs).
- `RESUME=1` continues an interrupted run directory; `REDUCE=1..3` drops runs to shorten the matrix (`ss5.reduction`);
  `REVIEW=0` skips the page. Named runs (`run_review.sh NAME t-30-none ...`) run only those.
- `BASE_RUN=<old run> run_review.sh <new run> RUN...` reruns only the named runs (or a set,
  `@g10`, `@sea-10`, `@sea`; `scripts/ss5.py` RERUN_SETS) into a new run directory, links every other run
  of the old one, and rebuilds the whole review there.
- A run whose block does not fit the device budget is rerun with half the rows per block (the
  pulses stay).
- Raw per-pulse and carrier records are deleted after each run (the image and phase history stay);
  pose runs keep `poses.npz` only.
- Every ship is the container feeder
  (`examples/simulation/assets/feeder/feeder.obj`), a closed mesh read in place. It is PEC
  (no material table), as in sea-clutter-sar.

## The ship

One hull serves every case: the container feeder
([`assets/feeder`](../../../../assets/feeder/README.md)), 90.0 m × 13.2 m overall, 31.3 m from keel to
mast top. Its seakeeping particulars are defined in [`study/ships.py`](../study/ships.py) (`FEEDER`), which
checks each against the mesh; `review/reference/ss5_reference.py` writes them to
`ss5_reference.json` (`particulars`), and the tests and the Simulator examples copy them from
there.

| Particular | Value | From |
|---|---:|---|
| Waterline length L | 86.03 m | the z = 0 section of the mesh |
| Waterline beam B | 13.20 m | the z = 0 section |
| Draft T | 5.00 m | the keel |
| Displaced volume | 3405 m³ (C_b 0.60) | the wetted surface |
| KB, BM_T | 2.73 m, 2.36 m | center of buoyancy; waterplane moment 8040 m⁴ over the volume |
| GM_T | 0.90 m (0.068 B) | chosen: a loaded cargo ship, 0.06 B to 0.08 B |
| Center of gravity | (−0.01, 0, −0.81) m, mesh coordinates | KG = KB + BM_T − GM_T = 4.19 m, over the center of the waterline section |
| Natural periods | heave 5.33 s, roll 9.77 s, pitch 4.62 s | T₃ = 2π √(C_b T / 0.425 g), T₄ = 2π 0.35 B / √(g GM_T), T₅ = 2π √(1.5 C_b T / 0.85 g) |
| Damping ratios | 0.25, 0.08, 0.25 | the reference wave-follower model's |
| Speed under way | 7 m/s | Froude number 0.24, a feeder's service speed (14 kn) |

The seakeeping model's spin-up is max(5, 1.1 / 0.08) = 13.75 roll periods, 134.4 s.

## Collection and scene

- **Collection:** sea-clutter-sar's stepped-frequency spotlight (`sar_case.py` there, reused for
  the scenario expansion, the scatter stage and the antennas): X band 9.65 GHz, 1 m ground
  resolution with Hamming windows, 4000 m altitude, 150 m/s along +x looking +y, SRP on the mean
  sea at 30° grazing (slant 8 km) or 10° (23 km). 1008 pulses, 768 m unambiguous azimuth extent,
  448 m × 448 m image at 0.5 m, noise-free, HH (plus one VV pair).
- **Wide collections:** a group whose G10 azimuth envelope half-width from its pose run
  (+30 m, about the SRP) exceeds 0.4 × 768 m gets more pulses (X_u = 2.5 × the envelope
  half-width, rounded up to 256 m) and a wider image for its moving runs, with its own
  calibration and a no-hull clutter run in the same collection.
- **Sea:** `curf.ocean_surface.sea` as in sea-clutter-sar (seed 7, 0.5 m, 640 m region, choppiness 1,
  second order); sea states 3 and 5, and a swell (sea state 3 with T_p 14 s, γ 7, s_max 75,
  3 m/s wind). Upwind: waves toward the radar; crosswind: along the flight. One sea model per run,
  bound to scene_sbr, the clutter and the seakeeping.
- **Ships:** heading 180° (port toward the radar), 7 m/s, the center of gravity over the SRP at
  mid-aperture. Alongside: one feeder over the SRP and a second (`feeder2`, the same mesh with mesh
  id 2) on its starboard side, 10 m between the waterline sides (also between the widest parts
  of the hulls: the sides are vertical amidships), midships abreast. Moored: the feeder at rest in the swell.
- **scene_sbr:** 3 bounces, 1 m tiles (263,248 per feeder), `diagnostics: true`. With the sea bound, scene_sbr's own
  defaults (2²³ slots over the per-row anchor windows, 2²¹ launch nodes, refinement 2,
  one facet seed ray, the receiver's launches). Without a sea the same discovery is set
  explicitly with 2¹⁷ slots, doubled after a work_limit refusal (`status.txt` records every
  attempt).
- **Clutter:** sea-clutter-sar's (seed 3, 1 m patches, 512 m region), with `hulls` at rest on the track,
  moving with the seakeeping model, or without hulls.
- **Pose runs:** the PD pipeline with four body targets per ship (the seakeeping observable), 10 Hz over
  1800 s centered on the aperture plus 100 Hz over the aperture ± 1 s, with the SAR runs' sea,
  track and seakeeping blocks.

## Reading the review

`review/index.html` starts with the check table (every G row with the measured value, the bound
and the verdict) and the R tables, then the images per run. G10 also has a report-only slow-time
measure (the ship energy outside the box's azimuth band over the whole unambiguous extent), and
G6b's continuity criterion is listed per run. The images:

- `<run>-ship.png`: the ship-only image around the G10 box; `<run>-combined.png` and
  `-combined-zoom.png`: ship plus its clutter (the complex sum of the two runs, checked by G3);
- `<run>-increment.png` (multipath runs): σ⁰ with the sea minus without, red where the sea adds
  power; the hull–sea line sits at the waterline;
- `<run>-rd.png`: range–Doppler maps of four sub-apertures;
- `neither-<sea>-<grazing>-<heading>-combined[-zoom].png`: the static ship without the sea on
  each group's clutter, the baseline for the group's other variants;
- `rcs-<group>.png`, `rcs-vv.png`: the RCS against time of the variants of a group and of the
  VV pair;
- `c-<group>-*.png`: the clutter-only images; `<run>-profile.png`: the dark-region profile
  behind the hull against its geometric prediction;
- `p-<group>-<ship>-motion.png`: heave, roll and pitch around the aperture; `p-m-spectra.png`:
  the moored ship's heave and roll periodograms.

## As a scenario and through `curf::Simulator`

The ships' tracks and seakeeping models are also scenario keys: a `kinematics` entry with
`type: seakeeping` and a `base` track, a hull mesh on it (`meshes`, its rotation center the hull's
center of gravity) and a `sea` that it rides, with or without `clutter`
([scenario reference](../../../../../../docs/reference/simulation/scenario.md#kinematics)); `curf::Simulator` offers
them as `MotionKind::seakeeping` ([ship motion](../../../../../../docs/reference/simulation/simulator-config.md#ship-motion-setup-checks)).
`tests/scenario/ship_sea_case.py` writes this example's runs with `scripts/ss5.py`: the pose run
`p-ss3-30-up` and the run `c-ss3-30-up-rest` equal the Simulator byte for byte
(`simulator.seakeeping.pose`, `pose_full`, `example`). The SAR runs with ship motion are in the
frequency domain, where the Simulator refuses a seakeeping model.
