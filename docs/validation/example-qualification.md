<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Publication example qualification

This record covers example qualification. The example README is the source of the
public build and run commands. Mode names below identify the arguments or YAML
files to use when a README contains several commands. Use a fresh output
directory for each run.

## Candidate and environment

- Candidate revision `b39a1dbf8c3ed0b7f6a4c50902536546095fb7de`, SDK 0.1.0.
- Linux x86-64, GCC 13.3.0, CUDA Toolkit 13.2.51, CMake 4.4.5, NVIDIA H100 NVL
  (SM90), and driver 610.57.04.
- **Processing** uses `CURF_BUILD_SIMULATOR=OFF` and the relocated install.
  Standalone consumers need only the SDK and CUDA development kit.
- **Simulation** enables the CLI, embedded Simulator, and shipped plug-ins.
  The combined qualification build includes OptiX, CPHD, SICD, MatX 1.1.0,
  CCCL 3.3.4, static tinyxml2 11.0.0, and both test suites. The relocated
  Simulation tests used static yaml-cpp 0.8.0.
- The checkout and Simulation install were under a directory chain trusted
  by the loader. Public GPU workflows ran with one visible H100 per run.
  Analysis drivers used Python 3.12, NumPy, SciPy, and PyYAML.

Results refer to executed runs or the named CTest numerical checks. A config
validation or an unavailable optional feature does not qualify an execution.

## Processing and Simulation-to-Processing

| Example and command | Profile and input | Output checked | Result |
| --- | --- | --- | --- |
| [First GPU buffer](../how-to/core/pass-your-own-data.md) | Processing, embedded C11 snippet with two generated IQ samples | `25 5` from `curf_power` | Pass |
| [Pulse-Doppler](../../examples/core/pulse-doppler/README.md) | Processing, C++20, generated Barker-13 IQ | Lag and Doppler bins, reference status, 149.90 m and +2.81 m/s | Pass |
| [FMCW range–Doppler](../../examples/core/fmcw-range-doppler/README.md) | Processing, C++20, generated dechirped tone | Both peak bins, 7.49 m and +7.30 m/s | Pass |
| [SAR synthetic first image](../tutorials/core/first-sar-image.md) | CPHD and MatX, bundled generator | Complex 128 × 128 image, preview and diagnostics | Pass |
| [SAR recorded collection](../../examples/core/sar/README.md#form-one-image), default and `--propagation explicit_tx_rx` | CPHD and MatX, published 4.19 GiB Umbra Kourou collection | Complex 256 × 256 images and reported propagation model | Pass |
| [SAR autofocus](../../examples/core/sar/README.md#apply-phase-gradient-autofocus), default and `--backend direct_fp64` | CPHD and MatX, same recorded collection | Complex image, finite phase diagnostics, PGA outcome. A documented sharpness refusal is allowed on this focused input. | Pass. Both modes retained the original phase. |
| [SAR slant-plane output](../../examples/core/sar/README.md#write-a-slant-plane-sicd) | CPHD, MatX, SICD, same recorded collection | SICD/NITF product at the documented dimensions, supplemented by `curf.cphd_slant_plane` | Pass. The SICD reader reopened the 128 × 128 image. |
| [SICD inspect and crop](../../examples/core/sicd/README.md#try-a-generated-product) | SICD, Python generator, host buffers | 64 × 128 source and 20 × 20 crop at (10, 10) | Pass |
| [DDM replay](../../examples/simulation-to-processing/ddm-mimo/README.md), `--triangle` | Simulation and Processing, generated linear and nonlinear captures and triangle up ramps, NumPy | Analytic IQ and NumPy reference checks, range, signed radial velocity and four complex virtual channels | Pass. The published standalone build and all three modes ran. |
| [Borrow an embedded dwell](../../examples/simulation-to-processing/pulse-doppler/README.md), default and both weighted switches | Embedded Simulation and Processing, generated Barker-13 and LFM inputs | `simulator.installed.example.pulse_doppler*` checks the physical peak. Weighted modes report sidelobes and width. | Pass |

## Simulation scenarios, pipelines, tools, and plug-ins

The scenario runs use `curf-run` at the installed prefix and the plug-ins
selected by the README or driver. Outputs from hand-authored YAML use
explicit, absolute writer paths. Base cases use generated scenes unless an
asset is listed.

| Example and command | Profile or extra input | Output checked | Result |
| --- | --- | --- | --- |
| [FMCW point target](../../examples/simulation/scenarios/fmcw/point-target/README.md), scenario and raw-IQ pipeline | FMCW FFT, beamforming, CFAR, signal I/O | Complex dechirped IQ, detections and writer metadata, including complete manifests | Pass |
| [FMCW TDM-MIMO](../../examples/simulation/scenarios/fmcw/tdm-mimo/README.md) | FMCW FFT and signal I/O, two TX and four RX | Dechirped IQ with frame metadata and range FFT output port | Pass |
| [Pulse-Doppler point target and variations](../../examples/simulation/scenarios/pulse-doppler/point-target/README.md), baseline, array, polarized and both shared-scene pipelines | PD DSP, beamforming, CFAR, signal I/O and FMCW FFT as applicable | Complete baseline/array manifests, polarized raw blocks and both chains' outputs | Pass |
| [Receiver hardware](../../examples/simulation/scenarios/pulse-doppler/receiver-hardware/README.md), ideal, ADC and full chain | Receiver hardware plug-in, Python and NumPy | Raw/detection products, clipping and Doppler-spur comparisons | Pass |
| [Bistatic PD](../../examples/simulation/scenarios/pulse-doppler/bistatic/README.md), all driver cases | Python, NumPy, PyYAML | Range-sum, range-rate-sum, and received-power metrics, including direct path and forward scatter | Pass |
| [Land clutter in PD](../../examples/simulation/scenarios/land-clutter/pulse-doppler/README.md), surveillance and airborne | Land-clutter plug-in, NumPy and SciPy | Raw/detection products and clutter-to-noise or Doppler-ridge metrics | Pass |
| [Land clutter in FMCW](../../examples/simulation/scenarios/land-clutter/fmcw/README.md) | Land-clutter plug-in, NumPy and shipped reflectivity table | Clutter ridge, target attribution and completed outputs | Pass |
| [Spotlight SAR](../../examples/simulation/scenarios/sar/spotlight/README.md), FD and TD scenarios and FD expansion | Simulation block writer | Complex output and expanded pipeline. The first scenario tutorial inspects the reference-point peak. | Pass. Both images peaked at the reference point. |
| [Complex-scene SAR](../../examples/simulation/scenarios/sar/complex-scene/README.md), PO/SBR and diffuse on/off pairs | OptiX, checked-in tug, yard mesh and materials | Images and trace diagnostics, with physics comparisons in `physics.pipeline.complex_scene` | Pass. The complex-scene suite passed on retry. |
| [Rural terrain](../../examples/simulation/scenarios/sar/rural-scene/README.md), smoke, no-shadow and repeat | Terrain, NumPy, SciPy and PyYAML | Complex outputs and procedural layer metadata for three named cases | Pass. The repeated image was identical. Disabling shadows changed it. |
| [Calibrated sea clutter](../../examples/simulation/scenarios/maritime/sea-clutter-sar/README.md), `x-ss3-upwind-vv` | Ocean surface and sea clutter, NumPy, SciPy and PyYAML | Calibration and clutter images plus backscatter review | Pass |
| [Coupled ship–sea SAR](../../examples/simulation/scenarios/maritime/ship-sea-sar/README.md), `t-ss3-10-up-both` | OptiX and ocean surface, checked-in feeder, Python | Complex image, phase history and successful coupled run | Pass. The scratch-output retry took 482 s. |
| [Wake comparison](../../examples/simulation/scenarios/maritime/wake-sar/README.md), plain sea and `fdr7-u3-xvv30` | OptiX, wake and sea clutter, checked-in feeder, Python | Two successful cases with complex images and case metadata | Pass. The two cases produced distinct images. |
| [Session rearm](../../examples/simulation/pipelines/dwell-timing/README.md), `closed-loop-probe` | Runtime and Simulation plug-ins, native C++ build, Python | JSONL row with rearm and dwell timing and a map per completed dwell | Pass |
| [Ocean raster](../../examples/simulation/tools/ocean-surface/README.md) | Build-tree `ocean_dump` | `meta.json` and a 262,144-byte float32 elevation raster | Pass |
| [Custom CFAR plug-in](../../examples/simulation/plugins/custom-cfar/README.md) | Out-of-tree stage build, native dependencies and NumPy | `custom_cfar.build` and `custom_cfar.runs` check baseline, swap, gate, planning, split, noise and override | Pass |
| [Radar-effects plug-in](../../examples/simulation/plugins/radar-effects/README.md#load-and-use-it) | Out-of-tree model build, native dependencies, PD pipeline | ADC output plus model fixtures for antenna, loss, scattering, RCS, waveform and timeline | Pass. Both public ADC manifests were complete. |

## Embedded Simulation

Each program uses the installed Simulator C++ component, CUDA, matching native
dependencies, and generated input. Use the
[shared build instructions](../../examples/simulation/embedded/README.md#build-and-run)
and the target below. The installed tests copy and relocate the SDK without
its plug-in directory.

| Target | cuRF capability and self-check | Result |
| --- | --- | --- |
| [`embedded_simulator`](../../examples/simulation/embedded/closed-loop/README.md) | Dwell lifecycle, waveform, beam, timing updates and caller-owned storage. Checks range against geometry. | Pass |
| [`sar`](../../examples/simulation/embedded/sar/README.md) | Fast-time and stepped-frequency configuration and `collection()`. Checks reflector focus and contrast. | Pass |
| [`fmcw_mimo`](../../examples/simulation/embedded/fmcw-mimo/README.md) | Ramp and TDM configuration. Checks range, velocity and angle. | Pass |
| [`bistatic`](../../examples/simulation/embedded/bistatic/README.md) | Receiver and per-side beam updates. Checks range sum and Doppler. | Pass |
| [`land_clutter`](../../examples/simulation/embedded/land-clutter/README.md) | Moving-platform clutter. Checks clutter-to-noise and centroid. | Pass |
| [`motion_models`](../../examples/simulation/embedded/motion-models/README.md) | Built-in motion bindings and staggered pulse timing. Checks ranges by model. | Pass |
| [`terrain_sar`](../../examples/simulation/embedded/terrain-sar/README.md) | Procedural terrain and aperture updates. Checks contrast across the configured patch. | Pass |
| [`sea_clutter`](../../examples/simulation/embedded/sea-clutter/README.md) | PD and SAR clutter. Checks in-patch power and PD centroid. | Pass |
| [`meshes`](../../examples/simulation/embedded/meshes/README.md) | OptiX and generated meshes. Checks plate/corner RCS and object range. | Pass with OptiX enabled |
| [`vessel_wake`](../../examples/simulation/embedded/vessel-wake/README.md) | OptiX and generated wake vessel. Checks patch darkening against plain sea. | Pass with OptiX enabled |
| [`ship_motion`](../../examples/simulation/embedded/ship-motion/README.md) | Seakeeping and moving reference frames. Checks range and signed radial velocity. | Pass |

## Evidence and scope

- Source, rendered-site, and relocated installed documentation checks passed. The site rendered 146 pages with zero link errors. `curf-auto-check` and the same checks on the two new standalone sources passed.
- Of 48 selected groups, 47 passed through CTest. The complex-scene test
  passed after its outputs moved to scratch storage. For scatter, the CTest
  fixture staged its test-only plug-in under the build directory in `/tmp`.
  The loader rejected the world-writable ancestor as designed. All 31 cases
  passed when invoked directly with the same SDK and the same plug-in binary
  placed under a trusted directory.
- Raw qualification logs were retained outside Git. The named revision
  identifies the SDK binaries. Subsequent example, documentation, and
  harness edits have their own verification results below.
- Full study and benchmark sweeps stay outside the publication gate. The small
  runs above are the public execution paths. Checked detection and spatial
  processing are follow-up example coverage.

## Review follow-up verification

- Built each copied-out C++20 example with optional packages disabled and ran
  it on an H100 against the relocated Core-only candidate SDK. The
  default outputs matched the README values. Also checked the pulse-Doppler
  upper lag boundary and centered Nyquist bin, plus the FMCW zero beat bin
  and highest positive Doppler bin.
- Ruff lint and format checks matched the CI commands. The source and installed
  Markdown link checks passed, and the rendered site had 146 pages with zero
  link errors. The C++ auto checks passed.
- Checked pipeline output ownership for example-level, benchmark, study, and
  generated configurations, plus a test fixture outside the examples tree.
  The named SDK revision and original qualification results above cover the
  full example sweep.
- The full sweep predates the switch to `python3` in the sea-clutter, ship–sea,
  wake, rural terrain, and ocean-surface review launchers. It also predates
  command edits in the custom CFAR, radar-effects, TDM-MIMO, land-clutter, and
  DDM replay guides. The original results cover the earlier commands. See the
  checks below for the scope of the latest follow-up.

## Latest review checks

- Rebuilt and ran the copied-out Core examples on H100 with optional
  packages disabled. The installed-SDK check asserted the full printed
  result for each example. An out-of-range delay and beat bin each failed
  compilation with the expected diagnostic.
- The writer suite's output-directory regression cases passed for an external
  config and a config under an example's `scripts/` directory.
- Ran TDM-MIMO and the surveillance land-clutter scenario on H100 and checked
  their raw output manifests. Validated both wake quickstart configs with
  `CUDA_VISIBLE_DEVICES` initially unset. The wake check used validation mode.
  These follow-up checks used the candidate SDK named above. The other
  edited Simulation commands retain their original qualification scope.
