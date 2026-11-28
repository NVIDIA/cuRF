<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# TODO: name of the model

TODO: two sentences on what the model produces and where the original code
came from.

This is a cuRF scatterer plug-in. It was created with the `curf-plugin`
skill from the original code in `original/`, and checked against it.

## Use

Model type name: see `plugin.json` (`type_name`). Bind it in the `mechanism`
list of a `curf.simulation.stage.scatter` stage and load the library with
`curf-run --plugin <project>/build/install/lib/curf/plugins/<library>`.

Rebuild after every rebuild or update of the cuRF SDK; the loader refuses a
plug-in built against another SDK build:

```bash
python3 <skill>/scripts/build.py --project <project> --sdk <sdk>
python3 <skill>/scripts/check.py --project <project> --sdk <sdk>
```

## Parameters

| Name | Unit | Meaning |
|---|---|---|
| TODO | TODO | TODO |
| `seed` | | Seed of every random draw. |
| `max_scatterers` | | Most scatterers per transmission; the run stops if the model produces more. |

## Conventions and conversions

The plug-in gives cuRF scene-frame positions in meters, velocities in
meters per second and complex amplitudes in sqrt(m^2).

| Quantity | In the original code | Conversion, and where it is made |
|---|---|---|
| Position frame and unit | TODO | TODO |
| Velocity | TODO | TODO |
| Reflection strength | TODO | TODO |
| Random numbers | TODO | TODO |

## Check results

From `build/check/result.json` on TODO (date), SDK TODO (prefix).

| Check | Result | Measured |
|---|---|---|
| Model against the original code | TODO | TODO |
| Type and parameters listed by `curf-run --describe` | TODO | |
| Raw IQ against cuRF's point mechanism | TODO | TODO |

Check case: `check/case.yaml`. Tolerances: `check/tolerances.yaml`.

## Known gaps

- No truth output: a pipeline whose only mechanism is this plug-in needs
  `execution.truth_enabled: false`.
- One scalar amplitude per scatterer: no polarization or frequency dependence.
- No re-arm between collections.
<!-- TRACK GAPS -->
- TODO: anything specific to this model that was not checked.
