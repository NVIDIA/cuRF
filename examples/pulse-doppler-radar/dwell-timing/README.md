<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Dwell timing: PD, time-domain synthesis, phase codes, targets and land clutter

How much pulse-Doppler simulation fits in one second once the pipeline is running?
Startup (plug-in load, configure, prepare) and file writing are excluded. Each dwell's
uncompressed IQ goes to another object in the same process.

## Method

- **Scenario** (`scenarios.py`):
  - **Radar:** `mode: pd`, `domain: td`. X band, 20 m mast, PRF 2 kHz.
  - **Waveform:** Barker-13 by default, also P4 polyphase and LFM. One sample per chip.
  - **Receive window:** 0 to 40 µs (6 km), so the samples per pulse are 40 µs / chip.
  - **Targets:** N Swerling-1 point targets of 10 m² over a 90° sector.
  - **Clutter:** K-distributed land clutter (ν = 1, 10 m/s wind, γ = −20 dB) on that
    sector, from 500 to 5800 m. The patch spacing is set from the requested patch
    count, so the clutter amount does not depend on chip size.
- **Pipeline:**
  - The expanded scenario keeps schedule → scatter → synthesize → receive.
  - The DSP and writer stages are removed.
  - `receive.signal` ([Ch, W, S] c64 on the device) is the uncompressed IQ.
  - One dwell is one block of `pulses` pulses.
- **Driver** (`bench/dwell_bench.cpp`), built against the installed SDK:
  - Loads plug-ins, configures, then prepares a `Session` with a run context. None of
    this is in the dwell times.
  - Pushes 12 dwells and spins on `step` and `pull`, with no sleeps.
  - For each dwell: `wait_ready` on a consumer stream, a device-to-device copy of the IQ
    into the consumer's buffer, `record_use`, and a CUDA event.
  - **Steady time per dwell:** the median interval between consecutive events, after 2
    warm-up dwells. It is measured on the GPU clock and includes host gaps.
- **Runs:** `sweep.py --plan axes|chips|overlap|grid|retry|targets`.
  - Run `sweep-3`, on one H100 NVL.
  - An unrelated idle process held 518 MiB on that GPU throughout.
  - Results are in `data/output/sweep-3/results.jsonl`.

## Results (steady state, startup excluded)

The tables in this section are from `sweep-3`, before the point-target work described
below. `sweep-4` re-times the same points after the launch fix and `sweep-5` after the
device target evaluation; the PDF report uses `sweep-5`.

Startup excluded from the dwell times: plug-in load 0.01 s, configure 0.01 to 0.2 s,
prepare 0.2 to 0.6 s.

"Real time" means the radar time of a dwell (pulses / 2 kHz) divided by the measured time.

**One axis at a time** around 64 pulses, 25 ns chips (1601 samples), 10 targets and 100k
patches. That base point takes **6.7 ms per dwell: 150 dwells/s, 4.8× real time**.

| Axis | Values → ms per dwell |
|---|---|
| Pulses per dwell | 16 → 1.86, 32 → 3.49, 64 → 6.72, 128 → 13.2, 256 → 26.4, 512 → 54.1 |
| Chip (samples per pulse) | 10 ns (4001) → 7.34, 25 ns → 6.71, 50 ns → 6.46, 100 ns → 5.71, 200 ns (201) → 5.04 |
| Targets | 0 → 6.46, 1 → 6.67, 10 → 6.71, 100 → 8.40, 1000 → 24.5, 3000 → 61.3 |
| Clutter patches | 0 → 0.58, 10k → 1.69, 30k → 2.82, 100k → 6.71, 300k → 16.5, 1M → 41.0, 3M → 111 |
| Code length (P4, 25 ns chips) | 13 → 6.72, 64 → 9.73, 256 → 17.8, 1024 → 30.7 |
| LFM of equal length and bandwidth | 13 chips → 6.17, 256 chips → 12.1 |
| 2 blocks in flight / CUDA graphs / both | 6.68 / 6.72 / 6.59 (no gain: GPU bound) |

**Grid** at 100 targets, in ms per dwell (dwells per second):

| Chip | Pulses | No clutter | 10k patches | 100k patches | 1M patches |
|---|---|---|---|---|---|
| 10 ns | 16 | 0.65 (1539) | 1.10 (909) | 2.34 (426) | 12.8 (78) |
| 10 ns | 64 | 2.66 (375) | 3.96 (252) | 9.03 (110) | 50.4 (19) |
| 10 ns | 256 | 15.6 (64) | 20.1 (49) | 40.4 (24) | 210 (4) |
| 25 ns | 16 | 0.63 (1581) | 0.95 (1052) | 2.20 (454) | 10.9 (91) |
| 25 ns | 64 | 2.42 (413) | 3.34 (299) | 8.39 (119) | 42.7 (23) |
| 25 ns | 256 | 14.4 (69) | 17.8 (56) | 37.8 (26) | 179 (5) |
| 50 ns | 16 | 0.63 (1593) | 0.89 (1121) | 2.15 (464) | 10.2 (98) |
| 50 ns | 64 | 2.31 (432) | 3.13 (319) | 8.08 (123) | 39.7 (25) |
| 50 ns | 256 | 14.0 (71) | 17.0 (58) | 36.6 (27) | 166 (6) |
| 100 ns | 16 | 0.63 (1587) | 0.87 (1145) | 1.98 (506) | 9.80 (102) |
| 100 ns | 64 | 2.33 (429) | 3.08 (324) | 7.38 (135) | 37.7 (26) |
| 100 ns | 256 | 13.8 (72) | 16.4 (61) | 33.4 (29) | 159 (6) |
| 200 ns | 16 | 0.64 (1561) | 0.85 (1179) | 1.81 (552) | 9.48 (105) |
| 200 ns | 64 | 2.32 (430) | 3.03 (329) | 6.69 (149) | 36.1 (27) |
| 200 ns | 256 | 13.8 (72) | 16.1 (62) | 30.6 (32) | 150 (6) |

### What fits in one second

- **Clutter cost:** about 0.6 to 0.8 ns per patch per pulse, so roughly 1.3 to 1.6 × 10⁹
  patch-pulses per second. Examples of one second's work:
  - 100k patches × about 9,000 pulses (140 dwells of 64);
  - 1M patches × about 1,500 pulses (6 dwells of 256).
  
  With 1M patches the simulation runs slower than a 2 kHz radar (0.6 to 0.9×). At 100k
  patches it runs 3 to 5× faster than real time.
- **Chip size:** samples per pulse barely matter. 10 ns against 200 ns chips (20× the
  samples and IQ bytes) costs 1.0 to 1.4×, because the synthesis sums by sample
  recurrence.
- **Code length:** this does matter. A 1024-chip P4 code costs 4.6× a 13-chip one at
  100k patches.
- **Point targets** are the expensive item per scatterer.
  - The cost is about 0.26 µs per target per pulse, so roughly 17 µs per target per
    64-pulse dwell: 1,000 targets add about 18 ms, and 3,000 add 55 ms.
  - That is roughly 350× the cost of a clutter patch.
  - It also has a term in pulses² × targets: 100 targets alone take 2.4 ms at 64 pulses
    and 14 ms at 256.
  - The cause is how they are launched, not physics. See the next section.
- **Floor:** a dwell with few targets and no clutter takes 0.6 ms, about 1,600 dwells or
  25,000 pulses per second.
- **Largest single dwell measured:** every tested dwell finishes well under one second.
  The largest, 256 pulses × 1M patches at 10 ns chips, takes 210 ms.
- **Hand-off to the consumer:** the device-to-device copy of 0.02 to 7.8 MiB per dwell is
  included in all of these numbers and is small.

### Why point targets are costly (profile)

**Runs** (`profile-targets`):
- The `targets` plan: no clutter, 25 ns chips, pulses ∈ {16, 64, 256} × targets ∈ {10,
  100, 1000}.
- Kernel times from `ncu --metrics gpu__time_duration.sum` at 64 and 256 pulses, plus
  `ncu --set full` on one launch.
- Results are in `data/output/profile-targets/` (`results.jsonl`, `kernel-summary.txt`,
  `detail*.txt`).

| Pulses | 10 targets | 100 targets | 1000 targets |
|---|---|---|---|
| 16 | 0.20 ms | 0.64 ms | 4.99 ms |
| 64 | 0.57 ms | 2.41 ms | 21.0 ms |
| 256 | 2.42 ms | 14.4 ms | 134 ms |

A three-term model fits all nine points. It is within 1% at 64 and 256 pulses, and within
10 to 40% at 16 pulses, where the dwells are shortest:

```text
dwell ≈ 4.5 µs × P  +  0.26 µs × P × T  +  1.0 ns × P² × T      (P pulses, T targets)
```

Each term has one cause in the code.

1. **0.26 µs per target per pulse: one tiny kernel per 64 targets per pulse.**
   - **Where:** `Points::evaluate` (`src/simulator/plugins/simulation/synthesis/scattering_kernels.cu:385-400`).
   - **What the host does:** it evaluates each target's state and Swerling RCS on the
     host, one 64-target tile at a time.
   - **What it launches:** `points_kernel<<<1, 64>>>` for every tile of every pulse,
     with about 6 KB of target rows passed as a kernel argument.
   - **Launch count:** 100 targets × 64 pulses make 128 launches per dwell. 1,000 targets
     make 1,024.
   - **Cost per launch:** about 15 µs, whether the tile holds 36 or 64 targets.
     - The kernel runs 306 instructions in 14,000 cycles.
     - About 80% of the stall time waits on the loads of each thread's own row from the
       argument struct. Those loads serialize across the warp.
   - **Share of GPU time:** 70 to 80% in every targets-only profile.
   - **Synthesis by comparison:** the work that turns those carriers into IQ is 0.05 µs
     per target per pulse, in one launch per dwell.
2. **1.0 ns per target × pulse × receive window: host validation.**
   - **Where:** `Points::evaluate` (`scattering_kernels.cu:318-345`).
   - **What it does:** for every receive window, it checks the receive leg of every
     target at every transmission time in the block, on the host. Each block has P
     transmissions and P windows, so the work is P² × T.
   - **Cost:** at 256 pulses × 1000 targets it is about 65 ms of the 134 ms dwell.
   - **Why it costs dwell time:** the GPU waits for it, because the launches come after
     it.
   - **Why the earlier probe missed it:** it runs on the executor's worker thread, so
     host time inside `step()` stays at 2 to 11% of the dwell.
   - **Why this is the term:** the per-kernel GPU times grow linearly with the number of
     pulses, and this loop is the only P² × T work on the path.
3. **4.5 µs per pulse: one single-thread kernel per pulse in the schedule stage.**
   - **Where:** `schedule_stage.cu:611`, `cache_row<<<1, 1>>>`.
   - **Cost:** 6.9 µs each under ncu (322 instructions).
   - **Effect:** this sets the floor of about 0.6 ms per 64-pulse dwell.

**Fix** (`src/simulator/plugins/simulation`, bit-identical output):
1. **Points:** carrier rows are filled on the host in whole TX rows and copied into the
   reservation, a few copies per dwell instead of one launch per 64 targets per pulse
   (`scattering_kernels.cu`).
2. **Receive-leg check:** a bounding sphere of the block's receivers settles each target
   in O(1). Only targets near a receiver take the per-receiver test. The result equals the
   exact test's (`synthesis/receiver_sphere.hpp`, unit tests in `tests/point_legs`).
3. **Schedule stage:** `cache_rows` writes 64 rows per launch instead of one row per
   launch (`schedule_stage.cu`).

**Checks:**
- Full ctest: 342 unit tests and 17 pipeline tests.
- The regression is bit-identical to the unmodified SDK on all 31 cases (`dt-base`
  against `dt-fix`).

**Re-timed in `sweep-4`, targets-only, 25 ns chips, ms per dwell (before → after):**

| Pulses | 10 targets | 100 targets | 1000 targets |
|---|---|---|---|
| 16 | 0.20 → 0.14 | 0.64 → 0.43 | 4.99 → 3.33 |
| 64 | 0.57 → 0.24 | 2.41 → 1.12 | 21.0 → 10.1 |
| 256 | 2.42 → 0.64 | 14.4 → 4.26 | 134 → 38.9 |

- **The P² × T term is gone.** What remained was linear, about 0.15 µs per target per
  pulse, from the host evaluating each target's motion and Swerling draw at every pulse.
- **Mixed dwells:**
  - Clutter-dominated points barely move (≤ 6%).
  - The floor falls from 0.57 to 0.24 ms per 64-pulse dwell.
  - 3000 targets with 100k patches drop from 61 to 30 ms.

**Device target evaluation** (device methods in the contracts, 1-ulp RCS drift allowed,
checks on the device with a fault word):
- **Contracts:**
  - `IPointScene::evaluate` (1.1) places every target at every TX time on the device,
    bit-identical to `snapshot`.
  - `IRcsModel::sample_device` (1.1) draws on the device, within 2 ulp of the host
    `sample` (device logarithm).
  - `IScatteringMechanism::drained_status` reports device-check faults when the run
    drains.
- **Points:**
  - Takes one host snapshot per block.
  - Per chunk of TX rows, it queues the scene, the RCS draw and one kernel. The kernel
    checks the states, the legs (receiver sphere, with the exact test near a receiver)
    and the RCS, and writes the carriers.
  - A failed check sets a mapped fault word, reported at the next block or when the run
    drains, with the host reference's message.
  - FD SAR row validation and truth still use the host queries.
- **Checks:**
  - Full ctest: 345 unit tests, and 20 pipeline tests including the `radar-effects`
    example plugin. A new PD test checks that a target on the radar, or one beyond f32
    range, fails the run with the reference message.
  - `tests/point_legs`: device states equal the host's bit for bit; Swerling draws
    are within 2 ulp (96 of 128,000 differ).
  - The regression is bit-identical to the launch-fix SDK on all 31 cases.

**Re-timed in `sweep-5`, targets-only, 25 ns chips, ms per dwell (original → launch fix →
device):**

| Pulses | 10 targets | 100 targets | 1000 targets |
|---|---|---|---|
| 16 | 0.20 → 0.14 → 0.13 | 0.64 → 0.43 → 0.22 | 4.99 → 3.33 → 1.21 |
| 64 | 0.57 → 0.24 → 0.17 | 2.41 → 1.12 → 0.36 | 21.0 → 10.1 → 2.27 |
| 256 | 2.42 → 0.64 → 0.34 | 14.4 → 4.26 → 0.99 | 134 → 38.9 → 7.50 |

- **Targets cost about 28 ns per target per pulse.** Most of that is now synthesis, so in
  target-only dwells the chip size shows: 256 pulses × 100 targets take 0.38 ms at
  200 ns chips and 2.0 ms at 10 ns.
- **Clutter:** points dominated by clutter are unchanged (within a few percent).
- **Waveforms:** pulsed synthesis evaluates waveform 0 only (`waveform_form` reads
  `form(0)`; other IDs are refused). Changing the code per dwell would need a per-ID form
  table, as dechirped FMCW has, or a code-replacement call between blocks.

## CPI maps

One CPI longer than a block, turned into one range-Doppler map.

- **Scenario** (`scenarios.cpi_scenario`): the timeline is one CPI of P_cpi pulses, cut into
  blocks of 64 or 512. 10 Swerling-1 targets, Barker-13 at 25 ns (1601 samples), PRF 2 kHz,
  no clutter or 100k patches. Receiver noise is on.
- **Pipeline** (`scenarios.processing_only`): the full PD chain without the file writers.
  Pulse compression runs per block; the CPI's last block runs the Doppler FFT (Hamming) and
  CA-CFAR and publishes the one map.
- **Driver** (`dwell_bench --iq-bytes N --map cfar.frame_out --map-bytes N`):
  - The IQ path is unchanged. Its consumer buffer is allocated before the first push, so no
    allocation falls inside the timed CPI.
  - On the CPI's last block, a second consumer stream leases the CFAR block, records a "map
    ready" event, and copies its four maps into a buffer, also allocated before the first
    push. The maps are the map itself, power, noise and detections: 20 bytes per cell, 2.1 GB
    at 65,536 pulses.
- **What is reported per CPI:**
  - **CPI time:** from the first push to the map being ready, every block included, block 0
    too.
    - **What "ready" means:** the Session hands out a block only after every stage's fence
      has completed. So "map ready" is when the host observes that completion, read on the
      GPU clock through an event on an idle consumer stream.
    - **Wall time:** the host wall time to the same point agrees within 0.09 ms, but by
      construction rather than as an independent check, so the table leaves it out.
  - **First-block excess:** block 0's interval less the median interval of the CPI's other
    blocks, leaving out the last block, which also forms the map.
    - For CPIs of two blocks there are no such blocks (marked * in the table). The
      simulation-only run's excess stands in there, which misses any cold start in
      processing.
  - **Real-time factor:** (P_cpi / PRF) / CPI time. The **steady** real-time factor divides
    by the CPI time less the first-block excess.
  - **Map delay:** how much longer the CPI's last block takes than the same block in the
    simulation-only run: the Doppler FFT, CFAR and the last block's compression.
    - Why it is not measured directly: the Session hands out a block only when all of its
      stages are complete, so a consumer cannot see the last block's IQ before its map.
    - The table gives the median and the min–max of the 3 repeats.
  - **Processing share:** the same CPI through the simulation-only pipeline, timed to its
    last block's IQ, is synthesis; processing is the rest of the CPI time.
    - It is a difference of medians across separate processes.
    - Shares below about 0.5% are not resolved.
- **Runs:** `sweep.py --plan cpi`.
  - Each point runs 3 repeats, each as two processes (processing, then simulation only).
  - Every quantity is the median of the 3 repeats.
  - CPI times varied by at most 3% between repeats, except one repeat of 65,536 pulses in
    blocks of 64 without clutter, which was 6% slower.
- **Run `cpi-sweep-2`:** one H100 NVL. An unrelated CPU-bound ctest
  ran on the host at the same time. Results are in
  `data/output/cpi-sweep-2/results.jsonl`, with each process's JSON next to it.

| Pulses / CPI | Block | Clutter | CPI (ms) | Map delay (ms), median (min–max) | First-block excess (ms) | Processing | Real time | Steady real time |
|---|---|---|---|---|---|---|---|---|
| 1,024 | 64 | none | 4.65 | 0.37 (0.37–0.38) | 0.89 | 35% | 110× | 136× |
| 4,096 | 64 | none | 15.5 | 1.19 (1.19–1.21) | 0.95 | 29% | 132× | 141× |
| 16,384 | 64 | none | 59.1 | 4.47 (4.47–4.49) | 0.89 | 28% | 139× | 141× |
| 65,536 | 64 | none | 228.5 | 18.1 (18.07–18.11) | 0.71 | 27% | 143× | 144× |
| 1,024 | 512 | none | 2.75 | 0.42 (0.40–0.43) | 0.48* | 38% | 186× | 226×* |
| 4,096 | 512 | none | 7.69 | 1.24 (1.21–1.24) | 1.02 | 31% | 266× | 307× |
| 16,384 | 512 | none | 27.2 | 4.54 (4.54–4.56) | 1.04 | 28% | 301× | 313× |
| 65,536 | 512 | none | 104.4 | 18.1 (18.12–18.13) | 0.84 | 26% | 314× | 317× |
| 1,024 | 64 | 100k | 102.5 | 0.37 (0.36–0.38) | 0.51 | 1.3% | 4.99× | 5.02× |
| 4,096 | 64 | 100k | 408.7 | 1.20 (1.20–1.21) | 0.52 | 1.2% | 5.01× | 5.02× |
| 16,384 | 64 | 100k | 1,633 | 4.49 (3.87–4.51) | 0.54 | 1.1% | 5.02× | 5.02× |
| 65,536 | 64 | 100k | 6,532 | 18.1 (18.09–18.14) | 0.45 | 1.0% | 5.02× | 5.02× |
| 1,024 | 512 | 100k | 98.0 | 0.42 (0.31–0.43) | 0.30* | 0.6% | 5.22× | 5.24× |
| 4,096 | 512 | 100k | 391.1 | 1.26 (1.25–1.48) | 0.41 | < 0.5% | 5.24× | 5.24× |
| 16,384 | 512 | 100k | 1,566 | 4.55 (4.30–4.64) | 0.34 | < 0.5% | 5.23× | 5.23× |
| 65,536 | 512 | 100k | 6,284 | 18.3 (18.15–18.67) | 0.03 | < 0.5% | 5.21× | 5.21× |

\* Two-block CPI: the first-block excess comes from the simulation-only run.

**What it shows:**

- **The first block pays a cold start of about 0.3 to 1.0 ms.** That is about 19% of the
  1,024-pulse, 64-per-block CPI, and it alone makes the real-time factor seem to rise with
  the CPI length.
  - Without it, the real-time factor is 136 to 144× in blocks of 64 and 307 to 317× in
    blocks of 512 (no clutter) at every CPI length with more than two blocks.
  - **Lazy module loading explains most of it.** Probe at 1,024 pulses, blocks of 64, no
    clutter, 3 repeats each: the excess falls from 0.93 ms by default to 0.12 ms with
    `CUDA_MODULE_LOADING=EAGER`. The CPI time falls from 4.77 to 3.93 ms, which is 130×
    real time, against 134× steady from the default run. Results:
    `data/output/cpi-probe-lazy` and `cpi-probe-eager`.
  - The CUDA modules (kernels) load on their first launch, inside block 0. With clutter, the
    excess is smaller (0.3 to 0.5 ms), and it is lost in blocks of 50 to 400 ms.
- **The map costs little after the last pulse.** The delay grows linearly with the CPI:
  about 0.28 ms per 1,000 pulses, 18 ms at 65,536 pulses × 1,589 range bins. It is the same
  with and without clutter, and for either block size.
- **With 100k patches, synthesis is the whole story.**
  - Processing is about 1% of the CPI in blocks of 64; in blocks of 512 it is below what the
    method resolves.
  - The real-time factor stays at 5.0 to 5.2× from 1,024 to 65,536 pulses, as for the
    one-block dwells above.
- **Without clutter, processing is 26 to 38% of the CPI.**
  - Most of it is per-block work: about 42 µs per 64-pulse block (compression and the copy
    into the CPI buffer), on top of the Doppler FFT and CFAR on the last block.
  - Blocks of 512 run up to 2.2× faster than blocks of 64, because both synthesis and
    compression pay a cost per block.
- **The 65,536-pulse CPI fits easily.**
  - The plan declares 9.7 GiB without clutter, and 22.0 GiB with 100k patches in blocks of
    512, against the 80 GiB budget.
  - At most 25.1 GiB was in use on the device, including the consumer's copy of the maps.
  - Range-Doppler holds about five CPI-sized c64 arrays (0.8 GB each at 65,536 × 1,589), and
    CFAR f64 grids of the same size.
- **A 65,536-pulse CPI composes at the default config limits.**
  - The expanded timeline gives its pulses as a rule (`timing: {mode: fixed_prf, ...}` and
    `timing.first_transmission_id`), not as per-pulse lists; the pipeline is about 34 KB.

**Re-run `cpi-sweep-3`** (a later build): the same plan, for the PDF's CPI page.
Run `cpi-sweep-2`'s per-process files were removed in a disk cleanup.
- Every CPI time is within 4% of the table above, and every rerun is slower.
- The largest differences are in blocks of 512 without clutter: 4,096 pulses +3.7% (7.97
  against 7.69 ms), 16,384 +3.0% and 65,536 +3.2% (107.7 against 104.4 ms). Also 65,536 in
  blocks of 64 without clutter is +2.8%. The later build is therefore about 3% slower on long
  no-clutter CPIs in blocks of 512. This was not investigated: the GPU's load from other work
  could differ too.
- Every point with clutter is within 0.7%, and 1,024 pulses in blocks of 512 without clutter
  within 0.7%.

## Closed-loop dwells

One prepared Session runs dwell after dwell. Each dwell is one CPI.

- **Driver** (`dwell_bench --closed-loop N --warm W --period-ns NS --targets FILE`, with the
  CPI mode's `--map` and buffers). Dwell 0 is the prepared collection. Before each later dwell
  the bench calls `Session::rearm` with:
  - the start time: the previous epoch plus the collection duration (back to back, with no
    gap; only the verify check below adds one);
  - every target moved on the host: constant velocity to the new start, then a seeded Gaussian
    step (2 m in position, 0.5 m/s in velocity, in x and y; a target leaving 1.0 to 5.6 km
    turns back);
  - on odd dwells, a new 13-chip code: P4 and Barker-13 in turn. Even dwells keep the code.

  It then pushes the CPI's blocks and leases the map from the last one, copying it on the
  device as in the CPI mode. It waits for that copy and for the IQ consumer, then computes the
  next targets. The IQ consumer copy per block is kept, as in the open-loop runs. No file
  writers.
- **What is reported:**
  - **Re-arm host time:** host time inside `rearm`.
  - **Dwell time:** from an event recorded on the idle consumer stream just before `rearm` to
    the map being ready (GPU clock).
  - **Dwell rate:** timed dwells per second of host wall time. It includes waiting for the map
    copy and moving the targets.
  - **Real time:** CPI duration (P_cpi / 2 kHz) over the median dwell time.
  - **Open loop:** the same point with one CPI per process, the CPI-maps method (`--plan cpi-open`,
    run `cpi-open-1`). That is the CPI time from the first push to the map, with prepare
    excluded. It includes the first block's cold start, as in "CPI maps".
- **Sweep** (`sweep.py --plan closed-loop --open-loop cpi-open-1`, run `closed-loop-1`,
  the build of `cpi-sweep-3`):
  - P_cpi ∈ {256, 1,024, 4,096} in blocks of 64, 10 or 100 Swerling-1 targets, no clutter or
    100k patches, Barker-13 at 25 ns.
  - 5 warm-up dwells, then 50 timed dwells. 3 processes per point; every figure is the median
    of the 3.
  - The dwell medians of the 3 processes differ by at most 4.4%.
- **Check** (`sweep.py --plan verify`, run `verify-1`): closed-loop maps against fresh sessions at this
  configuration.
  - The bench runs 5 dwells closed loop. Each start is the previous epoch plus the collection
    duration plus a 1.25 ms gap, so the starts are explicit and non-default, unlike the timed
    sweep's back-to-back dwells. P4 comes at dwell 1 and Barker-13 at dwell 3. The bench dumps
    each map's four CFAR tensors and the dwell's settings.
  - 5 fresh processes each prepare the original pipeline with only that dwell's collection
    changed (`scenarios.fresh_dwell`, as `tests/session_rearm/check_rearm.py` does):
    - the timeline epoch, `collection_id + k` and the IDs offset by `k·max`
      (`timing.first_transmission_id` or each listed ID);
    - the block epochs;
    - the scene epoch and targets;
    - the code in effect as an authored `phase_code`;
    - the land-clutter motion reference pinned to dwell 0's epoch.
  - **Result: passes** for both points, which are at P_cpi = 1,024 only (10 targets with 100k
    patches, and 100 targets without clutter):
    - every map is byte-identical to its fresh run (32.5 MB each), with the same epoch, block
      index and tnow;
    - consecutive dwells differ;
    - a fresh dwell 1 that keeps Barker-13 differs (negative control).

| Pulses / CPI | Targets | Clutter | Re-arm host (µs), median: same code / new code | Re-arm host (µs), p90 / max | Dwell (ms), median / p90 | Dwells / s | Real time | Open loop (ms / CPI) | Open-loop real time (steady) |
|---|---|---|---|---|---|---|---|---|---|
| 256 | 10 | none | 10.4 / 17.2 | 17 / 22 | 0.95 / 0.98 | 1,002 | 135× | 1.95 | 66× (130×) |
| 1,024 | 10 | none | 11.7 / 18.6 | 19 / 22 | 3.71 / 3.77 | 267 | 138× | 4.66 | 110× (135×) |
| 4,096 | 10 | none | 16.3 / 23.5 | 24 / 29 | 14.7 / 15.0 | 67.6 | 140× | 15.5 | 132× (140×) |
| 256 | 100 | none | 10.8 / 17.6 | 18 / 20 | 1.76 / 1.79 | 550 | 73× | 2.50 | 51× (70×) |
| 1,024 | 100 | none | 12.2 / 19.3 | 20 / 21 | 6.95 / 7.00 | 143 | 74× | 7.56 | 68× (74×) |
| 4,096 | 100 | none | 17.2 / 24.5 | 26 / 39 | 27.8 / 27.9 | 35.8 | 74× | 28.2 | 73× (74×) |
| 256 | 10 | 100k | 11.2 / 18.1 | 19 / 49 | 25.6 / 25.6 | 39.0 | 5.00× | 26.0 | 4.92× (5.02×) |
| 1,024 | 10 | 100k | 13.5 / 21.3 | 23 / 61 | 102.2 / 102.3 | 9.8 | 5.01× | 102.6 | 4.99× (5.02×) |
| 4,096 | 10 | 100k | 19.2 / 29.3 | 37 / 59 | 408.8 / 409.5 | 2.4 | 5.01× | 408.8 | 5.01× (5.02×) |
| 256 | 100 | 100k | 11.6 / 18.5 | 19 / 52 | 25.6 / 25.6 | 39.0 | 5.00× | 26.1 | 4.90× (4.99×) |
| 1,024 | 100 | 100k | 13.5 / 20.6 | 23 / 43 | 102.3 / 102.5 | 9.8 | 5.00× | 102.7 | 4.99× (5.01×) |
| 4,096 | 100 | 100k | 20.9 / 29.0 | 38 / 78 | 409.3 / 409.4 | 2.4 | 5.00× | 409.5 | 5.00× (5.01×) |

- **Re-arm columns:** "same code" is the median over the 25 timed re-arms that keep the code,
  and "new code" over the 25 that replace it. p90 and max are over all 50; the max is the
  largest of the 3 processes' maxima.
- **Open-loop steady:** the open-loop CPI time less its first-block cold start.

**What it shows:**

- **Re-arm costs 10 to 21 µs of host time without a code change and 17 to 29 µs with one
  (medians), 78 µs at most.** That is well under the 1 ms aim, so no profile was needed.
  - The distribution is bimodal. A code change adds about 7 µs: the chip upload and its stream
    synchronization.
  - Both classes grow slowly with the CPI length and a little with clutter. The timeline
    restaging every pulse time and ID is the likely per-pulse term; it was not profiled.
  - Moving 100 targets on the host takes 6 µs and 10 targets under 1 µs. This is outside the
    dwell time but inside the rate.
- **A re-armed dwell runs at the open-loop steady-state rate.** The dwell time, re-arm
  included, matches the open-loop CPI time less its first-block cold start:
  - 140× against 140× steady at 4,096 pulses, 10 targets, no clutter;
  - 135× against 130× steady at 256 pulses.
- **The re-armed Session is warm.** The process's first dwell pays the 0.49 to 0.92 ms
  first-block cold start seen in "CPI maps" (lazy module loading). In re-armed dwells the first
  block's excess over the later blocks is within ±30 µs, so there is none.
- **Most of the closed loop's gain over one CPI per process is that cold start.**
  - One CPI per process takes 2.06× the re-armed dwell at 256 pulses with 10 targets, 1.26× at
    1,024 and 1.06× at 4,096 (no clutter).
  - Against the open loop's steady real-time factor, the gain is 1.04× at 256 pulses (135×
    against 130×) and nothing at 4,096. So at 256 pulses almost all of the 2.06× comes from
    running in a warm process: about 0.97 ms of the 1.95 ms one-CPI time is block 0's cold
    start.
  - A new process also pays plug-in load, configure and prepare. Prepare alone is about
    0.25 s (0.23 to 0.27 s in `cpi-open-1`), excluded above.
  - With 100k patches, synthesis dominates, and both run at 5.0× real time.
- **The dwell rate tracks the dwell time.** The rate's real-time factor (CPI duration × dwells
  per second) is within 6% of the dwell-time one at every point. The host work per dwell
  outside the dwell time adds 0.04 to 0.32 ms (median dwell rate against median dwell time).
  That work is waiting for the map copy and the IQ consumer, and moving the targets. It grows
  with the map copy: 0.04 to 0.05 ms at 256 and 1,024 pulses, and 0.10 to 0.32 ms at 4,096
  (a 127 MB map).

The PDF report (`data/output/dwell-timing-report-v2.pdf`) has a closed-loop page with these
results: dwell rate and re-arm time against P_cpi, with the open-loop rate for comparison.

## Findings

1. **The memory plan selects the fast synthesis.** Without `execution.memory_plan`, the
   synthesize stage has no planned scratch rows and falls back from the sample
   recurrence to a direct per-sample sum.
   - The fallback is 23× slower at the base point (157 ms against 6.7 ms) and scales with
     samples per pulse.
   - Run `sweep-1` measured the fallback.
   - The land-clutter benchmark helper `simulation_only(..., memory_plan=None)` removes the plan,
     so pipelines edited by hand should keep it.
2. **Targets-only scenarios are under-sized by the expansion.**
   - With no clutter, `work_limits.max_carriers` stays at its default of 4096, so 100
     targets × 64 pulses fail at push with "work exceeds the configured limits". The
     sweep raises the limit to 8 × targets × pulses.
   - With that limit raised, 3,000 targets with no clutter prepare and run (an earlier
     build refused them at prepare with "actual prepare storage exceeds its declared
     memory plan").
3. **Teardown crash.** An earlier build crashed (exit 139) with 1,000 targets after `main`
   returned, during Session and plug-in destruction, after a clean `close()`; so
   `dwell_bench` flushes its results and calls `_Exit`. On the current build the same run
   with `_Exit` replaced by `return` exits 0.
4. **Target count limit for scenarios.** A YAML scenario's default config limits (1 MiB
   input, 65,536 nodes) stop at roughly 5,000 targets. 10,000 targets fail at expansion.
5. **The device budget sets the clutter ceiling.** At 16 GiB, 1M patches × 256 pulses and
   3M × 64 do not fit (`--memory-plan`: 58.4 GB and 43.4 GB), at about 227 B per patch per pulse. The sweep uses 80 GiB.

## Run

From the checkout root, inside the development container with the GPU mask set:

```bash
cmake -S examples/pulse-doppler-radar/dwell-timing/bench -B build/dt-bench -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER=/usr/bin/g++-13 \
  -DCMAKE_PREFIX_PATH="SDK_PREFIX;/opt/curf/deps"
cmake --build build/dt-bench
python examples/pulse-doppler-radar/dwell-timing/sweep.py --sdk SDK_PREFIX \
  --bench build/dt-bench/dwell_bench --run RUN --plan axes
```

One CPI per process through the processing chain (`--plan cpi`, or `cpi-probe` for one small
point):

```bash
python examples/pulse-doppler-radar/dwell-timing/sweep.py --sdk SDK_PREFIX \
  --bench build/dt-bench/dwell_bench --run CPI_RUN --plan cpi
```

Closed-loop dwells through one re-armed Session: first the same points one CPI per process
(`--plan cpi-open`), then the closed loop compared with them, and the bit-identity check
(`--plan verify`; `closed-loop-probe` is one small closed-loop point):

```bash
python examples/pulse-doppler-radar/dwell-timing/sweep.py --sdk SDK_PREFIX \
  --bench build/dt-bench/dwell_bench --run OPEN_RUN --plan cpi-open
python examples/pulse-doppler-radar/dwell-timing/sweep.py --sdk SDK_PREFIX \
  --bench build/dt-bench/dwell_bench --run LOOP_RUN --plan closed-loop --open-loop OPEN_RUN
python examples/pulse-doppler-radar/dwell-timing/sweep.py --sdk SDK_PREFIX \
  --bench build/dt-bench/dwell_bench --run VERIFY_RUN --plan verify
```

Example range-Doppler maps (one dwell each, through the full PD chain) and the PDF report
(`--cpi CPI_RUN` adds the CPI page, `--closed-loop LOOP_RUN` the closed-loop page):

```bash
python examples/pulse-doppler-radar/dwell-timing/rdm_gallery.py --sdk SDK_PREFIX \
  --run RDM_RUN
# Needs numpy, matplotlib and reportlab; reads results only, no GPU.
python examples/pulse-doppler-radar/dwell-timing/make_report.py --timing sweep-5 \
  --before profile-targets --middle sweep-4 --cpi CPI_RUN --closed-loop LOOP_RUN \
  --rdm RDM_RUN --out examples/pulse-doppler-radar/dwell-timing/data/output/REPORT.pdf
```
