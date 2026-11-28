<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Processing foundation and public boundaries

Status: implemented bounded interface; inspect matching public headers for exact declarations. The [development contract](../../include/curf/abi.h), [errors](../../include/curf/error.h), [precision](../../include/curf/precision.h), [tensor arguments](../../include/curf/tensor_argument.hpp) and [requirements](../../include/curf/requirements.h) are focused interfaces.

## Entry points and dependencies

| Consumer | Boundary | Responsibility |
| --- | --- | --- |
| Ordinary processing | `cuRF::processing`, or compatibility `cuRF::curf` | C11 exports and checked header-only C++20; CUDA runtime where required, canonical DLPack; no MatX headers required |
| Native format processing | `cuRF::cphd` | Optional CPHD component and its I/O contract; no simulation dependency |
| Explicit MatX integration | `cuRF::matx` and `curf/interop/matx.hpp` | Opt into the single qualified MatX profile and shared tensor conversion |
| Native SDK/simulation | Existing domain/fine-grained targets | Native Tensor/lease/Status/ExecCtx and specialized scientific/resource contracts; dependencies differ from the narrow interface |

Use the [callable API map](../api/callable-domains.md) to choose recommended, native,
specialized and compatibility entry points and explicit tensor/status/geometry/resource crossings. Similar names do not imply equivalent layouts, ownership, physical models or status meanings. Never reinterpret one record as another or insert an implicit synchronization bridge. Shared constants/windows/FFT mathematics have canonical owners where contracts match; separate Tx/Rx versus midpoint propagation is a real scientific distinction.

The implementation/dependency profile is MatX 1.1.0, CCCL 3.3.4, 64-bit MatX indices and the qualified CUB-cache feature setting, with CUDA 13/GCC 13 in the destination evidence. Native view admission may retain narrower index/span limits. The dependency upgrade does not remove those checks. Compilation, runtime testing and supported platforms are separate claims.

## Compatibility and errors

`curf_contract_digest()` returns a library-owned digest valid for the loaded library lifetime without reading caller layouts or requiring CUDA setup. Compare against matching header identity before layout-dependent access; C++ conveniences perform the check and throw `std::runtime_error` on mismatch. Processing and I/O expose separate bootstrap entry points, but currently return the same combined contract digest. The manifest includes I/O C headers and generated feature metadata, so build-option/interface changes can also change processing identity; independent component identities remain a reviewed follow-up, not a delivered property. C linkage alone is not a drop-in binary compatibility guarantee.

Fingerprint inputs are the installed public C contract, canonical DLPack and explicit semantic revision, not wrapper-only C++ source. Toolchain/runtime compatibility remains separately qualified. Version, architecture and archive policy is not yet set; the development ABI is not stable.

C status is signed 32-bit: success, invalid argument, not supported, out of memory, CUDA, backend, I/O and internal (0–7). An optional disjoint caller `curf_error` stores native domain/flags, signed 64-bit code, operation[64] and message[512]. Supplied diagnostics clear on success, text is NUL-terminated and byte truncation has explicit flags. Filling diagnostics needs no allocation. No exception crosses C.

Checked C++ translates observed call failure into `curf::Error` retaining status and bounded diagnostics. Native Status/diagnostic-sink APIs retain their distinct contract. Successful host submission, completed CUDA execution and scientifically valid numerical outputs are three different conditions. Callers observe completion/errors through their streams/events and inspect operation-specific status/count/overflow outputs. Partial submission is not cancellation or rollback.

## Precision and host controls

Generic C numerical operations dispatch from documented DLPack dtypes. C++ keeps explicit template precision checks. Tensor-free creation/requirements use fixed-width component selectors 32 and 64; complex64 samples select component width 32. Unknown selectors fail; retained precision stays bound to creation. SAR sample/geometry pairs are float/float, float/double and double/double subject to backend restrictions, not blanket accuracy guarantees.

Precision-dependent double host controls validate the original value, reject nonfinite/out-of-finite-range values, round once to nearest ties-to-even independently of caller rounding mode, preserve representable subnormals and validate the converted value. Nonzero may become zero only where zero is allowed. Explicitly double SAR physical controls remain double. Do not infer internal computation width from storage dtype or reopen these accepted rules because old sketches omit their exact syntax.

## Descriptors and requirements

The C numerical boundary borrows `DLTensor`. Per-call descriptors and shape/stride arrays must be host-readable through the host call; payload allocations survive all GPU uses and graph retirement. Descriptors do not prove capacity, device readiness, ownership or scientific compatibility. The caller chooses a compatible device and stream; no implicit upload or device switch.

Metadata helpers accept the reviewed float32/64, complex64/128, signed/unsigned 8/16/32/64 and bool8 lanes=1 profile. Rank-zero and representable empty/broadcast/reversed descriptions do not promise execution support. Explicit C helpers borrow arrays; compact helpers borrow shape and generate caller-buffer strides right-to-left using max(extent,1), with checked stored-stride/span arithmetic. Empty payloads normalize to null/zero; nonempty reachable addresses must be representable. Failed initialization preserves destination metadata. Writable metadata storage must be disjoint as documented. C++ descriptor helpers copy metadata and rebind on copy/move.

Each numerical API enforces its supported shape/dtype/device/positive-injective-layout/alignment/alias subset. Complex GPU execution/requirements use 8-byte complex64 and 16-byte complex128 alignment; host codec alignment may differ. Metadata-only requirements return exact output/status layouts and capacities without GPU sizing reads. Query success is not value validation.

## Bounded collections and resources

Capacity is not valid length. Valid-row, valid-look, assumed source-model and written-result counts have independent meanings. Count-aware consumers guard counts before payload/index reads and honor their documented padding/outcomes; they do not force CPU sizing readback. Overflow preserves incompleteness, even when an explicit partial-result policy permits consuming the written prefix.

Caller outputs stay caller-owned. Real files, calibration and retained images justify owners; optional preparation requires actual retained work. Prefer MatX and existing qualified mechanisms. No universal context/workspace or second allocator/cache framework is required for consistency.

The current bounded SAR replay profile uses same-stream completed warm-up, fixed signatures/addresses, process-lived contexts, graph-owned scratch and resource-generation pins. CPU metadata/export lifetime differs from GPU payload/graph lifetime. User-object callbacks hand cleanup off; destruction must not deadlock waiting on external graph destruction. Explicit close is the error-observing path where provided. Read the [SAR lifecycle restrictions](sar.md#resource-and-replay-limits) rather than assuming generic cloneability, hot unload, context recycling or arbitrary concurrency.
