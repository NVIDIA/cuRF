<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
SPDX-License-Identifier: Apache-2.0
-->

# TDM-MIMO FMCW: several transmit antennas, one per ramp

See the [scenario radar settings](../../../../../docs/reference/simulation/scenario.md#radar) for the YAML inputs and [Scheduled TDM and virtual snapshots](../../../../../docs/reference/core/tdm-and-snapshots.md) for Core SDK decoding.

One radar with one ramp generator, two transmit antennas and four receive
elements. Exactly one transmit antenna is active on each ramp; all receive
elements listen on every ramp. `tdm-mimo-scenario.yaml` simulates three point
targets and writes the dechirped signal of every chirp. It also runs the range
FFT, which is an output port and is not written to disk.

| Setting | Where | Meaning |
| --- | --- | --- |
| `radar.array.tx_offsets_body_m` | scenario | One `[x, y, z]` body-frame offset in metres per transmit antenna. |
| `radar.array.rx_offsets_body_m` | scenario | One offset per receive element; each is one output channel. |
| `radar.ramp.tx_sequence` | scenario | Repeating list of transmit antenna indices: ramp `k` (counted from the first ramp) uses `tx_sequence[k mod length]`. |
| `radar.pulses` | scenario | Ramp count; a whole number of repetitions of `tx_sequence`. |

The antennas differ in position only: they share `radar.tx_antenna` and the
peak power. Switching does not change the ramp timing, so the ramps of one
antenna are `length(tx_sequence) / prf_hz` apart.

Every array antenna must appear in `tx_sequence`, and every index must name an
antenna: `tx_sequence: [0, 1]` with one antenna, or two antennas with no
`tx_sequence`, is refused before the first block. The run logs the resolved
array once:

```text
[curf] [info] array: 4 receive elements, 2 transmit antennas, order 0,1
```

## Run

From the repository root, with `SDK` the installed SDK:

```bash
"$SDK/bin/curf-run" examples/simulation/scenarios/fmcw/tdm-mimo/tdm-mimo-scenario.yaml \
  --plugin "$SDK/lib/curf/plugins/libcurf_simulation_plugin.so" \
  --plugin "$SDK/lib/curf/plugins/libcurf_dsp_fmcw_fft_plugin.so" \
  --plugin "$SDK/lib/curf/plugins/libcurf_signal_io_plugin.so" \
  --set "output.dir=$PWD/examples/simulation/scenarios/fmcw/tdm-mimo/data/output/run-1"
```

Use a new `output.dir` for each run. `--expand OUT.yaml` writes the expanded
pipeline config instead of running it.

## Output

`raw/block-0.c64` holds the dechirped signal as c64 `[element, chirp, ADC]` =
`[4, 16, 64]`, with the shape and frame record in `raw/frames.jsonl`. Chirps
are in the order they were transmitted, so chirp `k` belongs to transmit
antenna `tx_sequence[k mod 2]`:

```python
import json, numpy as np
frame = json.loads(open("raw/frames.jsonl").readline())
iq = np.fromfile("raw/" + frame["file"], np.complex64).reshape(frame["shape"])
tx0, tx1 = iq[:, 0::2, :], iq[:, 1::2, :]        # [element, chirp of that antenna, ADC]
virtual = np.concatenate([tx0, tx1], axis=0)     # [virtual element, chirp, ADC]
```

Here the transmit antennas are four receive spacings apart, so `virtual` is a
uniform line array of eight elements at half-wavelength spacing. The echo of a
target at position `P` in chirp `k` on receive element `n` has the two-way delay
`(|P - tx[tx_sequence[k mod 2]]| + |P - rx[n]|) / c`, evaluated at the start of
ramp `k`. A moving target therefore also advances in phase between the two
antennas' chirps (they are one ramp interval apart); TDM processing has to
remove that Doppler phase before it combines the virtual elements.

The scenario also runs the range FFT of every chirp (`range.array` in the
pipeline's outputs). No stage writes that array: `curf-run` prints the
port, and a program that drives the pipeline reads it. The scenario's built-in beamformer, Doppler FFT and CFAR
treat all chirps as one sequence from one antenna, so with several transmit
antennas the scenario does not add them and refuses `processing.beam`,
`processing.doppler` and `processing.cfar`. Form the virtual array from the
written signal as above.

## Checked by

`physics.pipeline.fmcw` (`tests/physics_pipeline/test_fmcw.py`) runs this
scenario and compares every sample with the closed-form dechirped echoes of the
three targets.
