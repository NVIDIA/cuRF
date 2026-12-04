<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Simulate mesh targets from scatterer tables

A scatterer table holds a mesh target's scattering centers for a grid of look directions, baked
once with `curf-bake-scatterers`. A pulse-Doppler run then reads the bin for the target's look
direction instead of tracing the mesh. This example runs a truck from a checked-in table and
compares a baked aircraft with full SBR over a pass. The truck runs on any Simulation SDK with a
CUDA GPU, including one built without the OptiX headers; the comparison bakes a table and runs
SBR, so it needs an SDK built with them.

## Run the truck

Set `SDK` to a Simulation-enabled install. From the checkout root:

```bash
E=examples/simulation/scenarios/pulse-doppler/scatterer-table
OUT="$PWD/build/pd-scatterer-table"
plugins=()
for plugin in "$SDK"/lib/curf/plugins/*.so; do plugins+=(--plugin "$plugin"); done
"$SDK/bin/curf-run" "$E/config/truck-table.yaml" "${plugins[@]}" --set "output.dir=$OUT/truck"
```

The truck stands 3.2 km from the radar and drives at 15 m/s. Expect its return in
`truck/detections/` near 3.2 km and in the Doppler bin nearest +707 Hz. The table is the
[generic box truck](../../../assets/generic-box-truck/README.md)'s 5° table, which is
deliberately coarse to stay small; bake your own for studies.

## Compare a baked aircraft with SBR

```bash
python3 "$E/scripts/compare.py" --sdk "$SDK" --run study --size test
```

The script bakes the [generic transport](../../../assets/generic-transport/README.md) over the
aspects of its pass, then runs [transport-sbr.yaml](config/transport-sbr.yaml) and
[transport-table.yaml](config/transport-table.yaml) at each dwell. The transport flies at
150 m/s, 3 km abeam and 1 km up, past a ground radar at 10 GHz.
`--size test` runs 83 dwells with each method, and `--size full` runs 181. Each dwell is one
`curf-run`, so the full size takes a while.

A table reproduces SBR only for the radar it was baked with: along a bin's centre direction, at
the bake distance. The script sets both up so that the comparison tests the table where it is
exact, and separately where it is not:

- The transport is only 3.2 km from the radar, far inside its far-field distance (about 64 km),
  so the table is baked with `--far-field-m` at the pass's closest range rather than at the
  baker's far-field default.
- The **sweep** dwells sample the pass every 2.5° of aspect. Each is moved to the centre of the
  table bin that holds its aspect, at the bake distance.
- The **dense** dwells stay on the pass at broadside, wherever in their bins they fall. Between
  bin centres the merged centers carry up to π/4 of phase error, so single dwells there differ
  from SBR by about 2 dB rms; their mean and their distribution still match.

It writes `data/output/study/summary.json`, and `comparison.png` when matplotlib is installed.
Use `--analyze-only` to analyze the saved dwells again. The summary compares:

| Dwells | Check | Tolerance |
|---|---|---|
| Sweep | Mean RCS per 10° aspect sector: each dwell's received energy times R⁴, so a change of range does not weight near dwells more | within 1 dB |
| Sweep | Mean received energy per sector | reported only |
| Sweep | Range-profile peak of every dwell | within one range bin |
| Sweep | Mean range–Doppler peak power per sector, compensated the same way | within 1 dB |
| Sweep | Strongest range–Doppler cell of every dwell (Doppler bin and range bin) | within one bin of SBR's |
| Sweep | Largest single-dwell peak power difference | reported only; that dwell's two maps are saved as `worst-dwell-*.npy`, and plotted side by side on one dB scale as `worst-dwell-*.png` when matplotlib is installed |
| Dense | Mean RCS over the 50 or more dwells | within 1 dB |
| Dense | Dwell-to-dwell RCS distribution | two-sample KS test at 5 % |
| Dense | RMS and largest single-dwell RCS difference, largest peak-cell offset | reported only |
| All | Wall time per dwell | reported only |

The script exits with status 1 when a check fails. The test
`physics.pipeline.scatterer_table_validation` runs the test size.

## Learn more

- [Bake a scatterer table](../../../../../docs/how-to/simulation/bake-a-scatterer-table.md)
- [Scatterer table file format](../../../../../docs/reference/simulation/scatterer-table-format.md)
