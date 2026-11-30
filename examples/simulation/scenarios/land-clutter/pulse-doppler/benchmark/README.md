<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Land-clutter benchmark

Time, device memory and block size of `curf.land_clutter.clutter` at the design
point of 100,000 patches per transmission, with 25,000 and
400,000 to show the scaling. Performance is measured, not optimized.

## Scenarios

- `stationary-pd.yaml`: X band, 20 m mast, 1 us / 10 MHz LFM at 20 MHz, 2048
  samples, PRF 2 kHz, one CPI of 64 pulses, K clutter (nu = 1) in a 10 m/s wind
  over a 90 degree sector from 500 m on the automatic 15 m grid. The outer range
  sets the patch count: 2725 m, 5376 m and 10717 m give 25,180, 100,384 and
  401,088 patches.
- `airborne-pd.yaml`: example (b)'s look-down geometry (3 km, 150 m/s,
  broadside sinc beam, eight receive channels, Weibull farmland over the 12 km
  half disc, 20 kHz PRF, `history_pulses: 1`), one CPI of 64 pulses. The patch
  spacing sets the count: 95 m, 47.5 m and 23.75 m give 25,054, 100,270 and
  401,002 patches.

## Run

From the repository root, inside the development container, with
`CUDA_DEVICE_ORDER=PCI_BUS_ID`, `CUDA_VISIBLE_DEVICES` set to one physical GPU
index and no other work on that GPU:

```bash
python examples/simulation/scenarios/land-clutter/pulse-doppler/benchmark/benchmark.py \
  --sdk SDK_PREFIX --run my-benchmark
```

The script waits
before each run until the GPU has had no compute process for 20 s, and repeats a run
during which another process appeared. It writes beneath
`../data/output/my-benchmark/`: the generated configs (`configs/`), per-run
logs (`logs/`), the ncu kernel CSV files (`ncu/`) and `benchmark.json` with
every measurement. The raw and detection outputs are deleted at the end unless
`--keep-outputs` is given; `--skip-ncu` leaves out the stage profiles. It needs
`ncu` (Nsight Compute) on the path for the stage profiles; the run takes a few
minutes plus any wait for the GPU.

Runs:

| Kind | What | Measured |
|---|---|---|
| `pd` | full PD chain (simulation, receiver, compression, beamforming with the array, range-Doppler, CFAR), one CPI, one block | wall time, peak device memory, the memory plan (stationary; with history there is none), ncu GPU time per stage (100k and 400k) |
| `sim` | the same scenario with 704 pulses in eleven blocks of 64 and the PD processing stages removed (they need the whole collection in one block) | steady time per block (block 1 to 10), so time per transmission |
| `cpi` | stationary 100k, 16 to 256 pulses per CPI | planned device memory |
| `planner` | stationary 100k simulation chain, 512 pulses, automatic block size, device budget 0.5 to 16 GiB | the block size the planner chooses |
