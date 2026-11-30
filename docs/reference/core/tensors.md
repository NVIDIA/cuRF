<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# DLPack and optional MatX tensor arguments

Status: implemented shared C++ argument boundary. Exact declarations are in [tensor_argument.hpp](../../../include/curf/tensor_argument.hpp) and optional [interop/matx.hpp](../../../include/curf/interop/matx.hpp). One shared argument adapter replaces per-function MatX overloads.

## One operation surface

C borrows `DLTensor*`. C++ operations use framework-independent `TensorInput` and `TensorOutput`; each argument can independently be DLPack or an opted-in materialized MatX tensor/view. A single declaration therefore supports all-DLPack, all-MatX and mixed calls. Grouped metadata and accumulator methods use the same mechanism; adding an operation must not require a signature copy in the MatX header.

Ordinary C/C++ consumers include no MatX headers. Explicit users include `curf/interop/matx.hpp` and link `cuRF::matx`. The registration is constrained to actual `matx::tensor_t` specializations, not arbitrary duck-typed objects with a similarly named method. Expressions must be materialized as supported tensors/views before use. Preserve the existing compile-time rejection of unsafe temporary/const-output forms and explicit precision checks.

## Ownership and compatibility

A DLPack argument is borrowed directly. Each converted argument owns only its required export metadata for the host call, using MatX `ToDlPackVersioned`; move operations preserve correct ownership/deletion and optional/null arguments remain absent. Metadata must not be exported or read before compatibility checking. Writable output adaptation respects producer read-only flags and element constness; descriptor constness alone does not make payloads read-only.

No sample copy, implicit upload, allocation-ownership transfer or synchronization is introduced by adaptation. The caller retains payloads through GPU completion and graph retirement, even after descriptor/export metadata disappears. Conversion does not establish shape/dtype/layout/backend admissibility; each operation validates its own domain. Native lease-backed views retain their separate explicit ownership boundary.

MatX 1.1.0 and 64-bit indices are checked by the integration header. The scalar export uses a storage-sharing one-element MatX view before describing rank-zero metadata because the pinned upstream scalar stride export has a concrete limitation. This does not copy the sample or justify rebuilding all descriptors manually. Qualified dependency/cache feature settings and both DLPack include orders remain consumer checks.

## Crossing native and checked tensor boundaries

The native [Tensor/TensorView](../../../include/curf/core/tensor.hpp) and checked
[TensorDescriptor](../../../include/curf/tensor.hpp) are different objects.
A native `TensorView` is dense, carries no strides or byte offset, has rank at most
5 and requires 256-byte alignment for CUDA data. A native `Tensor` can own a
strided view with a lease. A checked descriptor owns host axes, not the allocation;
its metadata can describe layouts that a particular numerical operation rejects.

| Crossing | Supported procedure | What remains the caller's responsibility |
| --- | --- | --- |
| Existing DLPack to checked C/C++ | Borrow the descriptor through C or shared `TensorInput`/`TensorOutput`; use `TensorDescriptor` when owned host axes are useful | Contract match before layout access; operation shape/dtype/layout/alias validation; payload lifetime and stream dependencies |
| Native `Tensor` to optional checked MatX arguments | In a CUDA translation unit, include `core/matx.hpp` and `interop/matx.hpp`; call `Tensor::matx<T, Rank>` or `make_matx_view`, handle its native `Status`, then pass the materialized lvalue `MatXView::tensor()` to the existing checked operation | Retain the native lease/view, establish readiness and producer dependencies, register every consuming stream, and obey both APIs' restrictions. Passing the MatX tensor does not pass the lease to the checked owner |
| Native `TensorView` plus its real storage lease | `make_matx_view<T, Rank>(view, lease, output)` checks dtype/rank, dense view/device and span against the lease before exposing the same materialized MatX route | The lease must cover the actual storage. `TensorView` alone has no ownership; do not manufacture a lease from a pointer |
| Native storage to a hand-built borrowed `DLTensor` | Explicitly map dtype and device, describe dense or actual strided layout, and account for the view's offset once. Use the checked C metadata helpers or C++ descriptor factories only for their supported types | Prove element representation, reachable span, capacity and alignment. Keep the original owner alive; successful metadata construction is not a generic native-storage conversion or execution qualification |
| Borrowed DLPack to native `TensorView` | Reconstruct fields only for a proven dense, supported-rank/type/device view satisfying native alignment and size limits; validate the reconstructed view and the native operation | No SDK reverse ownership adapter exists. When a native operation needs a pool-backed owner/lease, use real leased storage or an explicit checked copy; a borrowed DLPack pointer cannot become a native lease |

For example, an existing native caller can keep its complex64 allocation and
replace just the consuming operation with a checked call. In a CUDA translation
unit including both MatX headers and `signal/conditioning.hpp`, with valid
coefficient/output tensors and all producer work on `stream`, the crossing is:

```cpp
// native_ok is the application's handler for native Status failures.
curf::MatXView<curf::c64, 1> samples;
native_ok(native_samples.matx<curf::c64, 1>(samples));
native_ok(native_samples.wait_ready(stream));
native_ok(samples.lease().record_use(stream));
curf::signal::apply_window<float>(
    samples.tensor(), coefficients, output, 0, stream.handle());
native_ok(stream.synchronize());  // Explicit completion for this example.
```

The bridge and lease calls report native `Status`; the checked operation can throw
`curf::Error`. Keep the native owner/view and coefficient/output payloads alive
through their required uses. The example chooses an explicit completion wait;
production callers can use their documented event/lease completion protocol.
The [automated crossing consumer](../../../tests/processing/test_native_interop.cu)
provides a complete runnable example, including strided storage and owner release.

Native `DType` values are not DLPack dtype codes. Use an explicit mapping of
code/bits/lanes: for example native `f32` corresponds to float/32/1 and native
`c64` to complex/64/1, after verifying actual complex representation. Do not cast
between `cuda::std::complex`, `std::complex`, integer-I/Q pairs or byte buffers
merely because their sizes match. Native `f16` and `ci16` do not establish checked
float16 or generic packed-I/Q support; native bool and checked bool8 still require
the documented element representation. A typed descriptor factory's accepted C++
types are narrower than every possible native type.

Likewise map memory categories explicitly: native host/host-pinned IDs are -1,
whereas DLPack CPU/CUDA-host descriptors use their DLPack device convention.
CUDA device/managed memory still needs the actual accessible device identity.
Apply `byte_offset` once with checked address/span arithmetic before building a
native pointer. Noncompact or reversed DLPack descriptions cannot be made dense
by discarding strides. A checked operation may accept a view that native
`dense_view` refuses.

The native MatX bridge deliberately retains its own 32-bit element/shape/stride/span
admission limits even with 64-bit MatX indices. It rejects empty leased storage
and unsupported types; the checked operation applies its own independent bounds.
There is no promise that every tensor accepted by one surface crosses to the other.

For GPU crossings, native `wait_ready` orders allocation readiness, not arbitrary
later producer work. Use the producer/consumer stream or explicit events for that
work, and register the consumer with `record_use`. Check registration failure;
lease retention alone does not establish ordering. During capture keep leases
through every graph launch and destruction of graph/executable references, as
required by the native lease contract. Checked argument adaptation adds no host
synchronization, transfer, lease registration or graph ownership on the caller's
behalf. See the [ownership map](../api/callable-domains.md#ownership-and-resource-crossings).

## Maintenance and qualification

Installed C11/C++20/CUDA-host consumers and optional mixed MatX calls verify the boundary separately from numerical truth. Test metadata moves/destruction, read-only/null restrictions, compatibility-before-access and capture with payload storage still valid. Passing an exporter or compiling an overload is not capture/resource or backend numerical qualification. See [processing qualification](../../explanation/core/validation.md).


## Checked separated stride rule

Spectral stages, complex conditioning, counted gains, power, clutter and notch stages
admit **separated positive strides**. This is a conservative sufficient condition
for an injective layout, not a promise to accept every mathematically injective
view. Both execution and metadata-only queries apply the same input rule.

For an explicit element-stride array, callers can predict this part of admission:

1. Ignore axes with extent zero or one; their strides do not participate. Every
   remaining stride must be positive.
2. Sort the remaining `(extent, stride)` pairs by increasing stride.
3. Set `occupied = 1`. For each pair, require `stride >= occupied`, then set
   `occupied = occupied + (extent - 1) * stride`, using checked integer arithmetic.
4. Check the operation's separate rank, shape, dtype, byte-span, alignment and
   alias requirements. Passing the stride rule alone does not establish these.

Absent strides mean compact row-major storage. Permutations, pitched rows and
padding/holes are supported when they satisfy the rule. For shape `[3, 2]`,
strides `[2, 1]`, `[1, 3]` and `[5, 2]` pass; `[2, 3]` is rejected even though
its six offsets are distinct. Its first axis occupies a span of five elements,
so the next stride of three cannot pass the sufficient separation check.

Where a stage provides a requirements query, use it to preflight input metadata
without a CUDA context or payload access; invalid stride metadata returns
`CURF_ERROR_INVALID_ARGUMENT` before publication. Apply the rule above to
prospective output views as well; sizing queries describe compact allocation
requirements rather than validate a supplied execution output. Descriptor
construction alone does not qualify an execution layout. Existing SAR rank
limits and numerical conventions are unchanged.
