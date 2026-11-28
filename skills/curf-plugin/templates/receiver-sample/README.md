<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# TODO: name of the effect

TODO: two sentences on what the effect does to the received signal and where
the original code came from.

This is a cuRF receiver-effect plug-in. It was created with the
`curf-plugin` skill from the original code in `original/`, and checked
against it.

## Use

Model type name: see `plugin.json` (`type_name`). Bind it in the `effects`
list of a `curf.simulation.stage.receive` stage, at the position given
below, and load the library with
`curf-run --plugin <project>/build/install/lib/curf/plugins/<library>`.

Position in the receive chain: TODO (for example: after thermal noise, before
the ADC).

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
| `seed` | | Seed passed to the effect with every sample. |

## What the effect reports about its output

cuRF records the noise power, noise bandwidth and quantization step of a
signal, and whether it is still balanced, linear and free of DC. Later effects
rely on these.

| Statistic | After this effect | Source of the formula |
|---|---|---|
| Noise power | TODO | TODO |
| Noise bandwidth | TODO | TODO |
| Quantization step | TODO | TODO |
| Balanced I and Q noise, complex-linear, DC-free | TODO | TODO |

## Check results

From `build/check/result.json` on TODO (date), SDK TODO (prefix).

| Check | Result | Measured |
|---|---|---|
| Effect against the original code on the fixed sample file | TODO | TODO |
| Type and parameters listed by `curf-run --describe` | TODO | |
| Plug-in in the base pipeline against the original code | TODO | TODO |
| Reported against measured noise power | TODO | TODO |

Check case: `check/case.yaml`. Signal: `check/signal.yaml`. Tolerances:
`check/tolerances.yaml`.

## Known gaps

- The effect acts on each sample alone: no filtering and no memory between
  samples or pulses.
- Time-domain signals only (pulsed and dechirped FMCW), not stepped-frequency.
- It cannot change the sample rate, the number of samples or the data type.
- TODO: anything specific to this effect that was not checked.
