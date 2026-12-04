<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Custom CFAR stage example

This out-of-tree plugin replaces a whole pipeline stage, not just a model. It
swaps a third-party cell-averaging CFAR detector, `example.cfar.cell_averaging`,
in for the shipped `curf.dsp_cfar.cfar` by changing one `type:` line, and adds a
new stage, `example.detection.gate`, after it. It builds against an installed
SDK only: it includes installed headers and links no cuRF plugin library.

[Write a model](../../../../docs/how-to/simulation/plugins/write-a-model.md) and [radar-effects](../radar-effects/README.md) cover
writing models. See [Write a stage](../../../../docs/how-to/simulation/plugins/write-a-stage.md) for the interface this example uses. Read `src/cell_averaging_cfar.cu`
first; the gate is the same shape.

## What a stage implements

| Piece | Where | What it is |
| --- | --- | --- |
| `IStage` | `curf/simulator/stage.hpp` | `info`, `configure`, `prepare`, `execute`, `finish`; all `noexcept`, all return `Status`. |
| Ports | `StageInfo` in `info()` | `PortInfo{name, contract id, optional}`. The detector has input `array_in` (optional) and output `frame_out`, the shipped CFAR's ports, so existing flows connect unchanged. The gate has `frame` and `frame_out`. |
| Parameters | `ParamSchema` in the registration | The detector takes the shipped stage's names: `doppler_train`, `doppler_guard`, `range_train`, `range_guard` and `fa_prob`. |
| Output sizes | `IStageCapacity` (`curf/simulator/runtime/capacity.hpp`) | The runtime owns output memory and needs its size at composition. Both stages derive it from the input's capacity, and forward the input's `axes` so the writer and cluster stage can still label the bins. |
| Output memory | `BlockContext::output_tensor(port, tensor, view)` | Borrow the four maps (`rdmap`, `power`, `noise_estimate`, `rdmap_detects`), write them on `BlockContext::stream()`, then `Outputs::publish`. |
| Memory planning | `IStagePlanning` (`curf/simulator/runtime/planning.hpp`) | Required when the config has `execution.memory_plan`. `src/window_independent_planning.hpp` is the whole contract for a stage with no private storage that ignores the block's window count. |
| Registration | `Registry::add_stage`, `create_stage<T>`, `delete_stage`, `CURF_DEFINE_PLUGIN` | `src/plugin.cpp` and the `register_*` functions. Both registrations set `derives_capacity` to `true`, because both stages implement `IStageCapacity`; composition refuses a stage whose declaration disagrees. |

The record both stages exchange is `DetectionMapBlock`. An input has
`presence == 0` and only `rdmap`. An output sets `kDetectionMapsPresent` and
carries four `[batch, Doppler, range]` maps (`rdmap` complex float, the other
three float), `policy`, `tnow`, and the `doppler_window` and `range_taper`
records passed through. A detection is any non-zero value in `rdmap_detects`.
A block whose producer published nothing arrives as an absent input; both
stages publish nothing for it. The `swap-gate-split` run exercises that path:
with `memory_plan.pulses_per_block: 16` the 32-pulse CPI spans two blocks, the
detector gets no map on block 0 and publishes on block 1, and the gate (which
receives nothing for block 0 either) does the same.

## Build

Run the build and simulation commands from the repository root. Set `SDK` and
`DEPS` to the SDK and dependency prefixes. Set `PLUGIN_PREFIX` to an absolute
install destination for this plug-in and `OUT` to a fresh absolute run directory.

The SDK must be installed first (`cmake --install`). The plugin loader needs
the plugin built against the same installed SDK, so rebuild after any SDK
reinstall.

```bash
cmake -S examples/simulation/plugins/custom-cfar -B build/custom-cfar -G Ninja \
  -DCMAKE_PREFIX_PATH="$SDK;$DEPS" \
  -DCMAKE_INSTALL_PREFIX="$PLUGIN_PREFIX"
cmake --build build/custom-cfar
cmake --install build/custom-cfar
```

`SDK` is where the SDK was installed. `DEPS` is the
directory that holds the third-party packages the SDK was built against (CCCL
and MatX, found through `find_package`); it is whatever was passed as
`CMAKE_PREFIX_PATH` when the SDK itself was configured.

This installs two plugins to `$PLUGIN_PREFIX/lib/curf/plugins/`:
`libcustom_cfar_plugin.so` (the detector and the gate) and
`libcustom_cfar_override_plugin.so` (the same detector under the shipped name,
see "Override").

## The configs

A stage swap is made in a pipeline config, not a scenario file: scenario files
cannot name a stage type from a plugin. `config/` holds pipeline configs
derived from `examples/simulation/scenarios/pulse-doppler/point-target/config/pd.yaml`.

All of them change the scene the same way: all five targets are
`swerling_0` (deterministic), each `rcs_sqm` is proportional to range^4 so all
five return the same power (target 100 at 30 m keeps 1), thermal noise is on
(`complex_rms_sqrt_w: 9.3e-5`), and a `curf.dsp_cluster.detection_cluster` stage
follows the detector next to the detection writer.

`baseline.yaml` keeps `type: curf.dsp_cfar.cfar`. The swap changes that one line:

```diff
   cfar:
-    type: curf.dsp_cfar.cfar
+    type: example.cfar.cell_averaging
```

`swap-gate.yaml` adds the gate and moves the flows behind it:

```yaml
  gate:
    type: example.detection.gate
    params: {range_bin_min: 18, range_bin_max: 57, doppler_bin_min: 14, doppler_bin_max: 28}
flows:
- [cfar.frame_out, gate.frame]
- [gate.frame_out, clusters.frame]
- [gate.frame_out, detections.frame]
```

`noise-only.yaml` is the swap config with every `rcs_sqm: 1.0e-12` and
`fa_prob: 0.01`. `swap-planned.yaml` is the swap config with
`execution.memory_plan: {pulses_per_block: 32}` and nothing else changed;
`swap-gate-split.yaml` is `swap-gate.yaml` with `pulses_per_block: 16`. Both
leave out the cluster stage.

### Override

To replace the shipped stage without editing the config, register the detector
under the shipped name. `libcustom_cfar_override_plugin.so` is the same source
compiled with `CUSTOM_CFAR_STAGE_NAME="curf.dsp_cfar.cfar"`. Load it after the
plugin that registers that name, as an override:

```bash
"$SDK/bin/curf-run" examples/simulation/plugins/custom-cfar/config/baseline.yaml ... \
  --plugin "$SDK/lib/curf/plugins/libcurf_dsp_cfar_plugin.so" \
  --plugin "$PLUGIN_PREFIX/lib/curf/plugins/libcustom_cfar_override_plugin.so" --plugin-override
```

The config's `plugins:` list takes the same thing as
`{path: <absolute path>, override: true}`; plugin paths must be absolute, or a bare file name found
through `--plugin-dir`, or through `CURF_PLUGIN_PATH` with `--plugin-env-path` ([CLI reference](../../../../docs/reference/simulation/cli.md)).

## Run

Plugin paths on the command line must be absolute (or bare names with `--plugin-dir`). For the swap (the shipped
CFAR plugin does not need to be loaded: nothing in the swap config uses it):

```bash
"$SDK/bin/curf-run" examples/simulation/plugins/custom-cfar/config/swap.yaml \
  --plugin "$SDK/lib/curf/plugins/libcurf_simulation_plugin.so" \
  --plugin "$SDK/lib/curf/plugins/libcurf_dsp_pc_rd_plugin.so" \
  --plugin "$SDK/lib/curf/plugins/libcurf_dsp_cluster_plugin.so" \
  --plugin "$SDK/lib/curf/plugins/libcurf_signal_io_plugin.so" \
  --plugin "$PLUGIN_PREFIX/lib/curf/plugins/libcustom_cfar_plugin.so" \
  --set "stages.pd_output.params.output_dir=$OUT/swap/raw" \
  --set "stages.detections.params.output_dir=$OUT/swap/detections"
```

The baseline run uses the shipped detector, so it also needs the shipped CFAR
plugin; the same command with `baseline.yaml` and
`--plugin "$SDK/lib/curf/plugins/libcurf_dsp_cfar_plugin.so"` in place of
the example plugin:

```bash
"$SDK/bin/curf-run" examples/simulation/plugins/custom-cfar/config/baseline.yaml \
  --plugin "$SDK/lib/curf/plugins/libcurf_simulation_plugin.so" \
  --plugin "$SDK/lib/curf/plugins/libcurf_dsp_pc_rd_plugin.so" \
  --plugin "$SDK/lib/curf/plugins/libcurf_dsp_cluster_plugin.so" \
  --plugin "$SDK/lib/curf/plugins/libcurf_dsp_cfar_plugin.so" \
  --plugin "$SDK/lib/curf/plugins/libcurf_signal_io_plugin.so" \
  --set "stages.pd_output.params.output_dir=$OUT/baseline/raw" \
  --set "stages.detections.params.output_dir=$OUT/baseline/detections"
```

## Check

`python3 examples/simulation/plugins/custom-cfar/check.py "$OUT" [--all]` needs only numpy. `<out>` holds one directory per run named
`baseline`, `swap`, `swap-gate`, `swap-planned`, `swap-gate-split`, `override` and
`noise-only`,
each with the detection writer's output under `detections/`: `frames.jsonl`
(one row per block: `shape`, `axes`, and `files.<role>.{file,dtype}`) and raw
little-endian files, `block-<n>-rdmap.c64` (`dtype` `<c8`) and
`block-<n>-<role>.f32` (`dtype` `<f4`) with `<role>` being `power`, `noise_estimate` and
`rdmap_detects`, each `[Doppler, range]` for one batch.

| Check | Run | Passes when |
| --- | --- | --- |
| 1 | `swap` | each of the 5 targets has a detection within one bin of its expected cell |
| 2 | `swap` | at most 5 detections outside the exclusion regions around the targets: range bins within +/-13 of the target's on the Doppler rows within +/-1 of its own, plus every Doppler row on the range bins within +/-1 (2872 of 3712 cells are counted) |
| 3 | `noise-only` | over cells with a full training window, the detection fraction is between 0.005 and 0.02 (nominal 0.01) |
| 4 | `baseline` | the shipped detector also finds all 5 targets within one bin |
| 5 | `swap-gate` | targets 100-102 are detected, nothing outside the gate, and `rdmap`, `power`, `noise_estimate` equal `swap`'s exactly |
| 6 | `override` | `rdmap_detects` equals `swap`'s exactly |
| 7 | `swap-planned` | all four maps equal `swap`'s exactly |
| 8 | `swap`, `noise-only` | the measured peak-cell signal-to-noise ratio of every target is between 20 and 30 dB (computed value printed next to it) |
| 9 | `swap-gate-split` | only block 1 is written (block 0 had no map) and all four maps equal `swap-gate`'s exactly |

A check whose run directories are absent is skipped, not failed, unless `--all`
is given; with `--all` any absent run fails the script. The ctest wiring uses `--all`.

In this repository `ctest -L custom_cfar` builds the example out of tree,
performs the runs and calls `check.py`.

### Expected cells

Computed in `check.py` from the geometry. The pulse-compressed fast-time axis
has a 1e-8 s step and the Doppler axis 32 pulses at 50 microsecond spacing, at
77 GHz (wavelength 3.8935 mm).

- Range bin = `ceil(2 R / c / 1e-8 s)`. This is the simulator's sampling
  convention: the matched-filter peak lands on the first sample at or after the
  two-way delay. No installed file documents it; it was confirmed with a
  noise-free run, whose peaks sit at exactly these bins. Rounding to the nearest
  sample would be off by one bin for three of the five targets.
  R = 30, 55, 80, 105, 130 m gives bins 21, 37, 54, 71, 87.
- Doppler bin = `16 + round(f_D * 32 * 50e-6)` with `f_D = -2 v / wavelength`
  and `v` the range rate (negative when closing); bin 16 is zero Doppler.
  v = -12, -6, 0, 6, 12 m/s gives f_D = 6164, 3082, 0, -3082, -6164 Hz and
  bins 26, 21, 16, 11, 6.

### Signal-to-noise ratio

`check.py` computes the expected peak-cell signal-to-noise ratio from the
configuration. The received power per sample is the radar equation
`Pt Gt Gr lambda^2 rcs / ((4 pi)^3 R^4)` with `Pt = 1 W`, both power gains 1000
and `rcs` scaled with range^4, which is 9.43e-9 W for every target. The noise is
`(9.3e-5 sqrt(W))^2 = 8.65e-9 W` per sample, so the per-sample ratio is 0.37 dB.
Pulse compression of the 13-chip Barker code adds a factor 13 (11.1 dB) and the
Hamming-windowed Doppler FFT of 32 pulses adds `(sum w)^2 / sum w^2` = 22.95
(13.6 dB); the gains do not depend on how either stage scales its output. That
gives **25.12 dB** for each target. The measured values (peak of the power map
within one bin of the expected cell, over the mean power of the `noise-only` run)
are 24.8 to 25.5 dB, within the 1 dB the check allows before it prints a note,
and inside the required 20 to 30 dB.

## The detector

On `power = |rdmap|^2`, for each cell the training cells are the window of
`train + guard` cells on each side in both axes, minus the guard block
(`guard` cells each side) and so the cell itself.
`noise_estimate` is the mean power over the training cells. With `N` training
cells, `alpha = N * (fa_prob^(-1/N) - 1)` and a cell is a detection when
`power > alpha * noise_estimate`.

Edge cells use only the training cells that exist: the window is not wrapped,
and `N` (and so `alpha`) shrinks to match. A cell with no training cells is
never a detection. `rdmap` is copied unchanged, `rdmap_detects` is 0 or 1, and
`policy` is `strict`. The maps are single precision; the kernel sums in double.
Only a complex-float `rdmap` is supported. It does not match the shipped
detector value for value.

## Left out

- Session re-arm (`ICollectionStart`): the stages are not re-armed for a new
  collection.
- `fa_prob_bits`: only `fa_prob` is accepted.
