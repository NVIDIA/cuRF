<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Ship-sea study: sea-water reflection, roughness, extent, spacing, budgets, hull closure

These scripts set the defaults of ships on a moving sea: the sea-water reflection, the
roughness factors, the extent of the sea patch, the sea spacing, the budgets and the hull
closure. The seakeeping references in `reference/seakeeping/` belong to the seakeeping
checker; the published reference values are in `reference/` (see its README).

| Script | Topic | What it computes |
|---|---|---|
| `permittivity.py` | reflection | Meissner–Wentz (2004 with the 2012 update) ε, checks E1–E3, the E4 grid, H/V Fresnel against grazing, checks F1–F4 |
| `roughness.py` | roughness | σ_h of the band above k_max, Ament and Miller–Brown against grazing, checks R1–R3, the sea-patch Monte Carlo numbers |
| `extent.py` | extent | The patch rule for the review cases, the `max_extent_m` default and its memory check, the sea-update interpolation bound |
| `spacing.py` | spacing | The spacing study (the `spacing_m` default) and the extent check |
| `budgets.py` | budgets | Path counts by type, launch-node completeness, dropout and its recovery rings, the hull-held-still control (`--dropout-control`), anchors per second, carriers per row, GPU memory |
| `extent_residual.py` | extent | The slope-aware extent against a large reference patch; chooses k and the floor |
| `adopted.py` | budgets | Whole-aperture candidate unions and capacity estimates for 3 and 2 bounces over the T_min/40 anchor schedule. Per-row limits use the candidate union for each row's anchor window. |
| `hull_closure.py` | hull closure | Open edges after bitwise welding, keel and triangle counts of the review hulls |
| `prototype.py` | spacing, budgets | The prototype scene: the sea realization, the rule rectangle, the probe runner |
| `ships.py` | extent, budgets, hull closure | OBJ parsing as `load_obj`, hull particulars, the steady wave-follower response |
| `ss0_common.py` | all | Paths, constants and the review geometry; imports the sea-clutter study's spectrum port (`../../sea-clutter-sar/study/sea_spectrum.py`) |
| `probe/ss0_probe.cpp` | spacing, budgets | Study tooling: the existing complex_scene `SbrSolver` on a joined hull and sea scene, face sequences by type |

## Running

Run inside the development container, with `CUDA_DEVICE_ORDER=PCI_BUS_ID` and `CUDA_VISIBLE_DEVICES`
selecting one GPU, from the checkout:

```bash
examples/simulation/scenarios/maritime/ship-sea-sar/study/run_study.sh --smoke     # numpy checks only, no GPU
examples/simulation/scenarios/maritime/ship-sea-sar/study/run_study.sh RUN_NAME    # the full study
```

- **Before a full run:** the probe links the complex-scene solver library of a build of this
  checkout, `build/ship-sea/src/simulation/complex_scene/libcurf_complex_scene_core.a`, and
  uses that build's install at `build/ship-sea-sdk` (configure `build/ship-sea` with
  `-DCMAKE_INSTALL_PREFIX=build/ship-sea-sdk`, build and install it; `probe/build_probe.sh` takes
  another library as its second argument). The smoke run needs neither.
- **Full run:** writes `<script>.md`, `.json` and `.log` per script to
  `examples/simulation/scenarios/maritime/ship-sea-sar/data/output/RUN_NAME/`, with the commit, the study's
  `git status` and the probe build. It refuses a run directory that is not empty.
- **GPU work:** only the probe. Its scratch
  inputs (sea grids, radar positions) and outputs are deleted as soon as they are read. The
  joined scene is built in memory from the hull OBJ (read in place) and the sea grid;
  no joined OBJ is written.
- **Running time:** about 80 minutes on an idle GPU: spacing about 7 minutes (16 seeds), budgets about 50 minutes (completeness over 5
  launch-node budgets, dropout over 8 start times, the control), the extent follow-up about
  2 minutes and the adopted budgets about 20 minutes.
- **Provenance:** the run directory keeps `commit.txt`, `study_status.txt`,
  `study_manifest.sha256` (sha256 of every study file), `study_hash.txt` and
  `probe_provenance.txt`; the probe binary and library copy are deleted at the end.

## The probe

`probe/build_probe.sh OUTPUT_DIR` compiles `ss0_probe.cpp` with the complex_scene unit-test
flags. It links a copy of `build/ship-sea/src/simulation/complex_scene/libcurf_complex_scene_core.a`
(the build that produced `build/ship-sea-sdk`) and the SDK's core and contracts. The headers
come from the checkout's `src/simulator/plugins/complex_scene` and the SDK's include directory, so the library
must be built from the same checkout. `OUTPUT_DIR/provenance.txt` records the library's sha256,
the commit and the status of `src/simulator/plugins/complex_scene`.

The probe calls only the public solver interface: `SbrSolver::discover`, `use_candidates` and
`paths`. Hull faces come first in the joined mesh and sea faces
after, so each face sequence's type follows from its face indices.

## Conventions

- **Sea synthesis:** the FFT period is the next power of two of 0.25 m cells above the larger of
  the patch side plus 1 m and two peak wavelengths (the swell's λ_p is 306 m).

- **Frame:** x along the ships (bow +x), y toward the radar (port), z up; z = 0 is the hulls'
  design waterline and the mean sea level.
- **Radar:** the sea-clutter-sar platform, 4000 m altitude, 150 m/s along +x, broadside on the
  +y side. The integration angle is 1.30 λ/2 at 9.65 GHz (1.16°), sampled by 64 transmissions
  evenly spread in look angle.
- **Seas:** upwind means the waves travel toward the radar (+y, 90°); crosswind means head seas
  for the ships (toward −x, 180°).
- **Permittivity:** ε = ε′ − jε″ with ε″ ≥ 0; the probe's `constant_complex` sea material gets
  `eps_imag` = −ε″, the catalog's sign.
