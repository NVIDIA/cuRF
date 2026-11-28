<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Native CPHD format profile

Use the installed `cphd` component and `cuRF::cphd` for indexed access and
bounded authoring of uncompressed CPHD 1.1.0 files. The same format operations
apply to FX and TOA and preserve the declared Fourier sign. See the
[SAR guide](sar.md#native-cphd-profile) for image formation.

## Supported format and evidence

| Surface | Supported profile | Qualification |
| --- | --- | --- |
| Container | CPHD 1.1.0, uncompressed FX and TOA, big-endian CF8, CI4 and CI2. Preserve SGN of either sign. | `cphd_profiles`, `cphd_compatibility` and `cphd_interoperability` exercise all six domain/encoding combinations, both signs across the suite, and independent emitted/consumed data. |
| Channel and vector placement | Zero-based contiguous whole-vector selections on positive channel/vector/sample dimensions. Signal, PVP and support extents must be in bounds and disjoint within their blocks. Count zero is an empty selection. Sizes and offsets must fit checked signed 64-bit file arithmetic. | `cphd_cpp`, `cphd_compatibility` and `cphd_authoring` cover selected channels/chunks, multiple channel layouts, empty selections, malformed or truncated extents, and limits. |
| Metadata and native PVP | Borrow ordered, structured XML entries and paths while the file is open. Read stored PVP records or decode homogeneous F8, I8 and U8 scalars/compounds to matching typed host views. Preserve native keys, units and precision. The grouped standard SAR read returns FX geometry/frequencies and optional native SIGNAL. | `cphd_cpp`, `cphd_metadata` and `cphd_compatibility` cover nested paths, compound field decoding, native preservation and grouped selects. Mixed or unsupported compound formats are refused for numeric decoding. |
| Support arrays | Read the declared raw payload by array index and preserve its dimensions, element width and references. Author the declared bytes and include complete coverage at finalization. | `cphd_cpp`, `cphd_authoring` and `cphd_interoperability` exercise payload links, placement and validation. Interpretation of application-specific elements stays with the caller. |
| Signal reading | Raw reads preserve stored bytes. Host and CUDA decoding produce caller-owned complex64 or complex128 outputs, with supported aligned offsets and injective positive strides. Decode APIs accept explicit scaling. File read-and-decode applies declared AmpSF once, with unit scaling when absent. | `cphd_c`, `cphd_cpp`, `cphd_device_c`, `cphd_device` and independent compatibility cover encodings, scaling, offsets, capacities, aliases and context/lifetime handling. |
| Signal authoring | Write stored vectors or encode finite complex64/128 host or device input. For scaled encoding write PVPs first, divide by native finite nonzero AmpSF in float64, then convert once. Exact is the default. Integer ties-even quantization and CF8 narrowing require permission. Overflow fails without clipping. | `cphd_authoring`, `cphd_authoring_host`, `cphd_authoring_c` and `cphd_interoperability` cover exact copies, conversions, rounding and overflow. |
| Publication and SDK | The writer validates metadata and extents before publishing. Finalize requires declared signal, PVP and support payloads, and checks coverage before publishing the temporary file. Pending device work and private staging follow the CUDA context/stream contract. | Authoring tests cover overlap, PVP rewrite restrictions, incomplete finalization and bounded failures. `cphd_installed_sdk` rebuilds host and CUDA consumers against a relocated SDK. With CPHD disabled, requesting the component fails at CMake configuration. |

For file-backed CUDA reads, query staging with
`curf_cphd_signal_read_requirements` before submission. The file may retain
larger staging from a previous call. Its first device read binds the private staging
to a CUDA context. Keep the caller output live through stream completion and serialize
close against file reads. Grouped host SAR metadata uses request-local staging and
limits a single PVP record to 64 MiB. Finite AmpSF factors and representable scaled
values are payload preconditions for CUDA decoding.

Compressed payloads, other CPHD versions, universal vendor conformance and
automatic scientific sign/domain conversions are outside this profile. Reading
TOA or positive-sign FX is a format capability. The current image path requires
negative-sign FX and performs separate suitability checks.

## Format qualification

The CPHD library under test came from the main branch, with the package refusal check
added. The standalone Release builds used GB10 (aarch64, SM 121), driver 580.173.02,
CUDA 13.0.88, GCC 13.3.0, MatX 1.1.0 with 64-bit indices, and CCCL 3.3.4.
The enabled build passed the 14 selected CTest entries, including the relocated
CPHD SDK and both independent suites using SARkit 1.12.0, NumPy 2.2.4 and
lxml 6.1.3. The disabled build passed the relocated processing SDK check and
refused the `cphd` CMake component. CUDA memcheck and synccheck reported zero
errors on the device decode suite with `--show-backtrace no`.

## Reproduce

Use the [standalone CMake configuration](sar.md#build-and-package-targets), set
`CURF_BUILD_CPHD=ON` and point `CURF_CPHD_INTEROP_PYTHON` at a Python
environment with SARkit, NumPy and lxml. Build and run from the repository root.

```sh
cmake --build build/processing
ctest --test-dir build/processing --output-on-failure \
  -R '^curf\.cphd_(c$|cpp$|device(_c)?$|profiles$|metadata$|authoring(_host|_c)?$|compatibility$|interoperability$|installed_sdk$)'
```

For the disabled check, configure a separate standalone processing test build with
`CURF_BUILD_CPHD=OFF` and `CURF_BUILD_IMAGE_FORMATION=OFF`, build it, and
run `ctest --test-dir <disabled-build> --output-on-failure -R '^curf\.installed_sdk$'`.
The verifier checks the relocated package and explicitly requests the unavailable
`cphd` component.

## Image formation subset

The installed C11 and C++20 examples form an affine ECEF grid from a bounded
channel and vector selection. Both paths require FX and SGN = −1, and require
SIGNAL = 1 on selected vectors when that field is present. They decode the
samples with the file's declared AmpSF and apply no second amplitude scale.
They use backward-normalized compression, the matching MatX-centred profile
origin, and the carrier derived from the observed frequency history.

| Path | Geometry and sampling | Formation |
| --- | --- | --- |
| Installed affine midpoint | Derive effective centres from TxPos and RcvPos, preserve SRPPos, and apply the example's explicit common-axis policy | Supply `--holoscan-common-axis-midpoint` and an explicit midpoint backend. TaylorFast is the recommended starting point for suitable geometry. |
| Installed affine explicit Tx/Rx | Use native TxPos, RcvPos and SRPPos in ECEF metres. Require positive, finite and exactly matching SC0 and SCSS in hertz across the selected vectors. | Supply `--explicit-tx-rx` with `direct_fp64` or `block_taylor_two_leg_fp64`. For anchored formation supply `--minimum-leg-range-m` as a conservative lower bound on either sensor-to-pixel distance throughout the grid and selected aperture. |
| Public curved-surface CLI | Apply the documented midpoint, common-axis and autofocus setup assessments on the auxiliary and curved WGS84 product domains. | Auxiliary formation uses `block_taylor_fast`, which is also the default for final formation. Select `--backend direct_fp64` to use Double for final formation. |

Native position fields are the fixed transmitter and receiver locations for
each selected pulse. The examples do not derive positions from TxTime or
RcvTime, model target-dependent receive motion, resample per-vector frequency
axes, or apply atmosphere, waveform or DEM corrections. File access and
caller-owned profile, image and geometry storage are part of eager execution.

### Image qualification

The standalone GB10
(aarch64, SM 121, driver 580.173.02) validation used CUDA 13.0.88, GCC 13.3.0,
MatX 1.1.0 and CCCL 3.3.4. The independent fixture writes a noncoincident
nine-vector scene with an off-centre point target and nonunit pulse amplitudes.
The reference independently decodes the stored signal and PVPs, applies
AmpSF, evaluates a direct DFT and interpolates using the two independent
reference-subtracted path lengths. The checked C and C++ output arrays agreed
for every pixel.

| Explicit Tx/Rx backend | Selection and FFT | Max absolute complex error | Max error if midpoint were substituted |
| --- | --- | ---: | ---: |
| `direct_fp64` | 9 vectors, 63 bins | 7.81e-8 | 7.11 |
| `block_taylor_two_leg_fp64` | 7 vectors from index 1, 64 bins | 1.29e-7 | 5.60 |

The acceptance bounds multiply `max(1, sum(abs(decoded history)) / FFT length)`
by `3e-7` for direct and `7e-5` for anchored. The direct bound allows
complex64 decode, FFT and output rounding. The larger anchored bound also
allows the admitted geometry approximation. The interpolated DFT is the
reference, so these gates isolate execution error from linear interpolation's
difference from a direct physical frequency sum.

The relocated SDK exercises both explicit routes, midpoint Double and
TaylorFast, and the public CLI with omitted and explicit backend selection.
CUDA memcheck and synccheck passed for the explicit direct C consumer,
explicit anchored C++ consumer, and default TaylorFast CLI. The GB10 runs
used `--show-backtrace no` to avoid a host unwinder crash under instrumentation.
Use the same standalone build as above with image formation enabled.

```sh
ctest --test-dir build/processing -V -R '^curf\.(cphd_image.*|image_formation|cphd_installed_sdk)$'
```

With TaylorFast in both stages, the 127- and 128-pulse injected-error
fixtures recovered phase to at most `0.02391` rad RMS after removing the
affine phase term. The final images retained at least `99.996%` of the
clean-image focus metric. With Double auxiliary formation the maximum
phase error was `0.02373` rad. The relocated CLI and CUDA memcheck and
synccheck passed with the new auxiliary backend.

The documented Umbra Kourou collection, SHA-256
`022f59d30a37768e6b00186a476fdd812503edaf155bdbc01f94b71d18124887`, also
ran through the current CLI with 512 vectors starting at 11431 and a 256×256
image. Default TaylorFast and explicit direct FP64 differed by
`2.85e-4` full-image complex NRMSE. The combined midpoint/common-axis phase
bound was `0.00558` rad and PGA accepted zero corrections in both runs.
Switching the auxiliary stage to TaylorFast left both final images bitwise
identical to their respective Double-auxiliary runs.
The real-data comparison measures backend agreement on this selection. The current
examples cover [curved product formation with either model](../../examples/synthetic-aperture-radar/image_formation/README.md#form-one-image)
and [midpoint autofocus using one backend for both passes](../../examples/synthetic-aperture-radar/image_formation/README.md#apply-phase-gradient-autofocus).
