<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Ship–sea benchmark

The benchmark of the ship–sea layer: cases B1–B5, metrics M1–M10, repeats, the diagnostics-off
check, the item shares (K0–K11, the cost each candidate optimization addresses) and the
evaluation of an optimization attempt (before and after SDKs).

Run it inside the development container with `CUDA_DEVICE_ORDER=PCI_BUS_ID` and
`CUDA_VISIBLE_DEVICES` set to one physical GPU, from the checkout root:

```bash
python examples/simulation/scenarios/maritime/ship-sea-sar/study/benchmark/benchmark.py prepare  NAME --sdk build/ss6-bench/install
python examples/simulation/scenarios/maritime/ship-sea-sar/study/benchmark/benchmark.py baseline NAME --sdk build/ss6-bench/install
python examples/simulation/scenarios/maritime/ship-sea-sar/study/benchmark/benchmark.py compare  NAME --before SDK_A --after SDK_B --baseline BASELINE
python examples/simulation/scenarios/maritime/ship-sea-sar/study/benchmark/benchmark.py report   NAME
```

`--cases B2,B4` limits a session to some cases (or configs such as `B5-p-a`). A session
resumes in its directory: runs with a `run.json` are not repeated.

## Cases

The review builders (`scripts/ss5.py`, `scripts/build_run.py`) build every case, with the tile
counts and collections of the review (`data/output/20261121-feeder-review/`, copied to
`NAME/inputs/`). `cases.py` holds the configs:

| Config | Run | Edits |
|---|---|---|
| B1 | `b1-a-nosea` | alongside pair (two feeders), no sea, track only; `max_paths_per_row` from 2^17, doubled after a work_limit refusal and frozen |
| B2 | `t-ss3-30-up-both` | none |
| B3 | `t-ss5-10-cross-both` | none |
| B4-moving, B4-nohull | `c-a-moving`, `c-a-nohull` | none |
| B5-p-a, B5-p-ss5-10-cross | the pose runs | none |
| B5-…-track | their twins | each seakeeping model replaced by its base track |

Every run variant changes only this: the timed and diagnostics runs drop the
SAR image stage, its three flows and its output; diagnostics are off on every `scene_sbr`,
seakeeping and sea-clutter model except in the diagnostics run; the end-to-end run is the full
review pipeline with diagnostics off.

## Measurement

- **Exclusivity:** a comparison runs wholly on one GPU. Two
  `nvidia-smi` loops sample that GPU over the session: clocks,
  memory and power every 100 ms, compute processes every 20 ms. Each run waits for 20 s
  without a compute process; a run during which a process outside its own process tree used
  the GPU is repeated, up to 10 times, and otherwise marked `shared_gpu`. Pids listed in
  `CURF_BENCH_RESIDENT_PIDS` (an idle context kept resident on the GPU) are logged and ignored.
- **Short comparisons:** `compare --blocks N` stops every run once N blocks are out
  (the block file or the marker record, whichever comes first), so M1 is the median of N-1
  steady intervals and M10 covers blocks 0..N-1. These runs make no ncu profile; time the
  final state against the baseline with a full comparison.
- **M1, M2:** `curf-run` under `stdbuf -oL`; each block's last output record is stamped on
  arrival; the writer's `block-<k>-signal-data.c64le` files are polled every 1 ms as the
  cross-check.
- **M3:** `ncu --metrics gpu__time_duration.sum,sm__cycles_elapsed.avg.per_second
  --cache-control none --clock-control none --target-processes all --csv --page raw`. Blocks
  start at each run of schedule-stage kernels; kernels map to groups in `kernels.py` (OptiX
  ray launches and cub/thrust kernels by context, blockage refinement by the state of the SBR
  pass). `benchmark.json` lists every kernel name with its group.
- **M5:** `syncs.py` enumerates the host waits of the per-block path from the code, evaluated
  with each case's events (anchors from M9, passes, compactions and ray launches from ncu). For
  B2 a `cuda-gdb` run counts the driver's wait and copy entry points, with marks at
  `SceneCarriers::compute_poses` and `SceneCarriers::write` so the per-block counts come out.
- **M7(b):** the diagnostics run passes `--memory-plan`.
- **M10:** the sha256 of every phase-history block file, or of each array of `poses.npz`
  (`scripts/poses.py`). The first timed run of each config keeps its phase history in
  `arrays/` for the comparison's epsilon. The raw records are deleted after hashing.

## Outputs

`data/output/NAME/`: `environment.json` (GPU identity, commit), `sdk-*.json` (runner and
plug-in hashes), `configs/<config>/` (the built pipelines), `runs/<state>/<config>/<run>/`
(`run.json`, logs, `manifest.sha256`, `ncu.csv.gz`), `arrays/`, `benchmark.json`,
`tables.md`, and for a comparison `attempt.json`.
