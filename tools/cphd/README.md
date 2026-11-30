<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Manual CPHD qualification

See [CPHD format profile](../../docs/reference/core/cphd.md).

Run these tools against an explicitly supplied local product. They never download data and are
not library APIs or installed SDK dependencies. Use a Python environment with the qualification-only
versions in requirements-cphd.txt. Ordinary C11/C++20 SDK consumers remain independent of Python,
MatX headers and XML development headers.

## Compatibility checker

From the repository root, supply matching built or installed I/O/processing libraries and the
generated contract header. Keep the input immutable throughout the run. The processing library
libcurf_core.so must be beside libcurf_cphd.so. Both fingerprints are checked before ctypes layouts
are used.

```bash
python tools/cphd/cphd_compat.py \
  --library BUILD/libcurf_cphd.so \
  --contract BUILD/include/curf/contract.h \
  --file INPUT.cphd --report REPORT.json
```

This reads the product and exclusively creates the requested report. To also create a complete
native cuRF read/write round trip, explicitly add a new output filename:

```bash
python tools/cphd/cphd_compat.py \
  --library BUILD/libcurf_cphd.so \
  --contract BUILD/include/curf/contract.h \
  --file INPUT.cphd --report REPORT.json --roundtrip OUTPUT.cphd
```

There is no overwrite option. Input, report and output must be distinct. Existing files and symlinks
are refused. The native writer uses exclusive publication even if the destination appears during
writing. Failed or independently invalid outputs can remain available for diagnosis; an output path
alone does not establish successful qualification. No scientific metadata is repaired.

The readable summary and versioned JSON distinguish source validation, cuRF profile support,
bounded comparisons, output validation, inherited source defects and new output defects. JSON
records independent tool versions, skipped checks, byte counts and native status codes when opening
fails. The report contains diagnostic messages; review it before sharing. Do not commit reports,
products or local paths.

| Exit | Meaning |
| --- | --- |
| 0 | All requested checks passed within their reported scope |
| 2 | Invalid CLI/path choices, overwrite refusal or report access failure; a report is not guaranteed |
| 3 | Source schema/consistency defects, malformed structure or unreadable input; preservation can still pass |
| 4 | Unsupported native profile or qualification resource/schema limit, with no known source defects |
| 5 | Tool/ABI failure, comparison failure, new output defect or cleanup failure |

Output/comparison failures take precedence over source defects; known source defects take precedence
over unsupported profiles/resource limits. JSON retains separate findings. A SARkit internal check
exception is recorded separately from a failed source assertion and returns 5.

## What is checked

- XSD validation uses SARkit's bundled version-specific schema. Its metadata/header consistency
  checks run without whole-channel PVP arrays or a file handle. The report explicitly lists skipped
  checks: full-PVP scientific checks, signal data and file-padding checks are not certified.
  SARkit's from_file convenience is deliberately avoided because it loads every PVP record.
- cuRF open distinguishes NOT_SUPPORTED from malformed input and other native failures. The
  implemented profile is uncompressed CPHD 1.1.0 CF8/CI4/CI2, FX/TOA, SGN ±1. Native I/O support does
  not imply TOA imaging support or numerical decoding of every possible AddedPVP format.
- Up to --vectors complete vectors at each end of every channel and rows at each end of each support
  array are checked (default 8). These selections shrink to fit --max-bytes. Native signal/PVP/support
  bytes are compared exactly against independent file reads. Every supported homogeneous F8/I8/U8
  field in the selection is compared in native precision against SARkit's PVP interpretation;
  other numeric field forms are listed as skipped, with their raw bytes still compared.
- SARkit supplies independent native signal components and declared AmpSF. Both complex64 and
  complex128 decoding are compared exactly to the documented component arithmetic: cast samples
  and AmpSF to the destination component precision, then multiply once in that precision. AmpSF
  defaults to 1 only when absent. No conjugation, FFT, sign normalization or FX/TOA conversion occurs.
- An opted-in round trip streams every declared signal/PVP/support row through cuRF's native
  reader and writer. Every declared payload byte is then compared against the original through
  independent bounded file reads. Gaps and padding are not payloads. Rewritten metadata is opened
  independently by SARkit and checked with the same XSD/consistency scope as the source.
- XML semantic comparison retains expanded names, attributes, ordered children, scalar values,
  significant mixed text and comments. It ignores indentation between elements and only the native
  writer's regenerated Data fields: channel SignalArrayByteOffset/PVPArrayByteOffset, support
  ArrayByteOffset, NumCPHDChannels and NumSupportArrays. ASCII block sizes/offsets are regenerated;
  all other header values are compared. XML declaration/spelling, namespace prefix spelling and
  whole-file serialization are not preservation promises.

--max-bytes defaults to 64 MiB and bounds each explicit payload buffer and the XML block, not total
process RSS. Several buffers, XML trees, native metadata and independent library overhead coexist;
memory does not scale with the collection's vector count. Requests require complete rows/vectors;
a single oversized row or decoded vector produces a qualification-limit result. The native library
also applies its own metadata/profile limits. This is a manual diagnostic, not a hostile-input
resource-isolation service.

This tool does not establish focus, calibration, geolocation, complete scientific consistency,
universal vendor compatibility or acceptance by downstream vendor software. The new checker has
synthetic qualification only. See the [historical product comparison](#historical-product-comparison) for the earlier manual run.

## Historical product comparison

The November 17, 2026 comparison predates the current checker.

A one-time full-product read/write comparison of the following collections verified 8,200,270,712
native signal/PVP/support bytes and unchanged semantic metadata. SARkit 1.12.0 independently read
every signal/PVP vector identically and passed seventeen selected container checks. Separate bounded
host/GPU float/double decoding checks had zero component error. These are historical qualification
results, not prerequisites or fixtures for automated tests.

| Dataset identifier | Profile | Native payloads compared |
| --- | --- | --- |
| CAPELLA_C14_SM_CPHD_VV_20241129025546_20241129025602 | CI4/FX/SGN=+1, AmpSF | 3,664,535,040 signal bytes; 41,989,464 PVP bytes |
| 2023-06-24-13-22-56_UMBRA-05_CPHD | CF8/FX/SGN=-1 | 4,487,813,000 signal bytes; 5,610,000 PVP bytes; 323,208 antenna support bytes |

Each original/rewritten payload was compared byte-for-byte; both copies share the following SHA-256
values. These identify native payloads, not whole-file serialization or a requirement to obtain data.

| Dataset | Payload | SHA-256 |
| --- | --- | --- |
| Capella C14 | Signal | 250b6b8ed22f463dddfb18290283e9706e84a870bb90a2f99f2b962dca1bdec7 |
| Capella C14 | PVP | 63a00681e8017e8415c20401f44dc6cb09913b220c6dfb6427b12548a7cf52c5 |
| Umbra-05 | Signal | cfe5005a67ef9b4847b5b45b93a066e2e3254d14f93a01a6aeb64fb429a85d3d |
| Umbra-05 | PVP | f4a16a166ec4b6341ea9bc26a3fd6801c505eb3c60f2fdd5e14e28a4df2d05f9 |
| Umbra-05 | Antenna support | 9ca61fd81698d3fce283369061b0151e96e2417c07a3ad96c4974f2b47d316f2 |

The Umbra metadata passed XSD validation in both copies. The Capella input
and rewrite retained the same negative `TxTime1` schema violation.

## Other tooling and contained CI

cphd_decode_probe.py is the relocated older ElementTree/struct subset diagnostic. It retains explicit
--channel/--first/--count and optional --device checks for diagnosing the CUDA ingestion path. It shares
qualification ABI definitions with the generic checker; it does not validate XSD, author products or
issue a compatibility verdict. Use cphd_compat.py for manual host compatibility qualification.
The synthetic authoring interoperability utility remains under tests/ because it drives automatic
fixtures and validates the bidirectional encoding matrix; it shares schema selection with the checker.

Enable CURF_CPHD_INTEROP_PYTHON with the qualification environment to register both synthetic
interoperability and checker tests. The checker CTest generates inputs from checked-in ingredients,
including a consistent support grid, empty release metadata, a declared opaque compressed profile,
malformed/truncated files and a preserved negative timeline. It injects corrupted payloads and new
metadata defects, verifies exclusive destinations and checks report/exit behavior. It needs no
vendor files, downloads or particular directory layout.
