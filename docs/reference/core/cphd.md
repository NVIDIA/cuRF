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

See the [CPHD format qualification](../../explanation/core/validation.md#cphd-format-qualification) for the tested profiles and limits.

## Image formation subset

The [public CPHD image-formation example](../../../examples/core/sar/README.md)
selects a channel and a bounded pulse aperture. It requires FX, SGN = −1,
and SIGNAL = 1 when that field is present. The reader applies the declared
AmpSF once. The CLI forms a curved WGS84 image by default. Choose
`--propagation explicit_tx_rx` for separate legs with the direct backend,
or `--backend direct_fp64` for a direct midpoint calculation. SICD output
requires the optional SICD component. The separate autofocus executable
uses the midpoint model.

Applications can read native phase history and metadata with the
[CPHD interfaces](io.md#cphd-interface-and-supported-profile), then call
the [checked SAR interfaces](sar.md#recommended-eager-tensor-to-image-path)
with their chosen geometry and output storage.
