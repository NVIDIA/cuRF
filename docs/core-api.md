<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Core library API

`cuRF::core` is the shared library every other SDK library and every
plug-in links. It holds the status type, budgeted memory pools and leases,
tensors, CUDA stream and event owners, the MatX bridge, the counter-based
random number generator, shared math, logging and the SDK build identity.
`cuRF::strict_math` is an interface target that applies strict
floating-point compile options. Headers are under `<install-prefix>/include/curf/core/` and
`<install-prefix>/include/curf/sdk/`; every signature on this page is
copied from those installed headers.

Inside a pipeline, a stage or model does not create pools: it allocates in
`prepare` with `prepare_tensor(run, dtype, device, shape, tensor)` and
`prepare_stream(run, stream)` (`<curf/simulator/runtime/executor.hpp>`), which draw from
the run's budgeted pools and return the `Tensor` and `Stream` types below
([stage-author-guide.md](extending/stage-author-guide.md),
[model-author-guide.md](extending/model-author-guide.md)). The pool classes
are documented here because those tensors carry their leases, and because a
standalone program or test uses them directly.

## Linking

```cmake
find_package(cuRF 0.1 CONFIG REQUIRED COMPONENTS core strict_math)
target_link_libraries(my_target PRIVATE cuRF::core cuRF::strict_math)
```

`cuRF::core` exports the compile definition `_GLIBCXX_USE_CXX11_ABI=1`,
C++20, and links `CUDA::cudart`, `matx::matx` and
`CCCL::CCCL` publicly. spdlog is a private dependency. Linking
`cuRF::strict_math` adds `-ffp-contract=off` to host C++ and, for CUDA,
`--fmad=false --ftz=false --prec-div=true --prec-sqrt=true
-Xcompiler=-ffp-contract=off` (`src/common/strict_math/CMakeLists.txt`). These
apply only to translation units of targets that link it. Do not add
fast-math, reassociation or flush-to-zero options to such a target.
Configuring the SDK itself fails when a fast-math flag appears in the compiler
flags ([build-reference.md](build-reference.md#compiler-and-flag-checks)); the
installed package configuration does not repeat that check. A plug-in built with
`curf_add_plugin` links `cuRF::runtime`, which brings `core`
([extending/plugin-packaging.md](extending/plugin-packaging.md)).

MatX must be exactly 1.1.0 with 64-bit indices (`MATX_INDEX_32_BIT` undefined)
and `MATX_DISABLE_CUB_CACHE` enabled. The dependency header probe checks these
requirements during SDK and installed native-consumer configuration.

## Status and errors

`<curf/core/types.hpp>`, `<curf/core/status.hpp>`. The native core calls
documented here return `Status` rather than throwing. The separate checked
processing C++ conveniences throw `curf::Error` on observed failure; see the
[API and error boundary map](api/callable-domains.md#tensor-and-error-crossings).
`Status` is `[[nodiscard]]`: a caller that cannot act on a failure (a destructor or a best-effort cleanup) discards it explicitly with `static_cast<void>`.

```cpp
struct [[nodiscard]] Status {
  StatusCode code;
  const char* message;  // Static or registry-owned storage.
};
enum class StatusCode : std::int32_t {
  ok, invalid_argument, not_supported, work_limit, out_of_memory, cuda_error, io_error, internal,
  stopped
};
```

| Code | Used for |
| --- | --- |
| `ok` | Success. |
| `invalid_argument` | A malformed argument, a wrong lifecycle state, a mismatched device or stream. |
| `not_supported` | A valid request the implementation does not support (for example acquisition on a capturing stream, a negative stride, an unsupported MatX type). |
| `work_limit` | A budget, capacity or count limit; also "busy" from a nonblocking call that would otherwise wait. |
| `out_of_memory` | A failed host allocation, or `cudaErrorMemoryAllocation`. |
| `cuda_error` | Any other CUDA error. |
| `io_error` | A file or output failure. |
| `internal` | A broken internal invariant. |
| `stopped` | A run stopped before its last block (`Composition::stop`, `Session::stop`): a block offered after the stop, and the status an `IRunFaultObserver` stage receives when the run has no fault. |

| Helper | Signature | Effect |
| --- | --- | --- |
| `success` | `constexpr Status success() noexcept` | `{ok, "ok"}` |
| `failure` | `constexpr Status failure(StatusCode code, const char* message) noexcept` | `{code, message}`; `message` must be static storage. |
| `is_ok` | `constexpr bool is_ok(Status value) noexcept` | `value.code == ok` |
| `invalid` | `constexpr Status invalid(const char* message) noexcept` | `failure(invalid_argument, message)` |
| `unsupported` | `constexpr Status unsupported(const char* message) noexcept` | `failure(not_supported, message)` |
| `work_limit` | `constexpr Status work_limit(const char* message) noexcept` | `failure(work_limit, message)` |
| `cuda_status` | `inline Status cuda_status(cudaError_t error) noexcept` | `success()` for `cudaSuccess`; `out_of_memory` for `cudaErrorMemoryAllocation`; `cuda_error` otherwise, with `cudaGetErrorString` as the message. |
| `launch_status` | `inline Status launch_status() noexcept` | `cuda_status(cudaGetLastError())`: the status of the last kernel launch on the calling host thread. |
| `check_work_limits` | `Status check_work_limits(const WorkLimits& limits, std::int64_t carriers, std::int64_t paths, std::int64_t bytes) noexcept` | A negative limit or count gives `invalid_argument`; a count above its limit gives `work_limit`. A zero limit allows no work. |

`WorkLimits {max_carriers, max_paths, max_bytes}` (`std::int64_t` each) is the
record a call receives in `ExecCtx::limits`.

## Build identity

`<curf/sdk/version.hpp>`:

```cpp
namespace curf::sdk {
  const char* version() noexcept;          // "0.1.0" in this release
  const char* build_config_id() noexcept;  // 64 hex digits
}
```

Both return static library storage, valid while the library is loaded.

`<curf/sdk/build_config.hpp>` is generated at configure time and installed.
It defines `CURF_SDK_VERSION`, `CURF_SDK_ABI_MAJOR` (1),
`CURF_SDK_CONFIG_ID`, `CURF_SDK_SOURCE_REVISION`,
`CURF_SDK_CUDA_VERSION`, `CURF_SDK_CUDA_ARCHITECTURES`,
`CURF_SDK_MATX_VERSION`, `CURF_SDK_CCCL_VERSION`,
`CURF_SDK_COMPILER_VERSION`, `CURF_SDK_COMPILER_ID`,
`CURF_SDK_MATX_INDEX_BITS` (64) and `CURF_SDK_LIBSTDCXX_ABI` (1). The
configuration ID is the SHA-256 of these settings joined with `|` (SDK version,
`nativeabi1`, source revision, CUDA version, compiler ID and version, CUDA
architectures, MatX and CCCL versions, `index64`, `cxx11abi1`;
`CURF_SDK_CONFIG_ID_INPUT` in `CMakeLists.txt`). It identifies the build
settings, not the binary contents.

A translation unit that includes the header (`<curf/sdk/version.hpp>`,
`<curf/core/status.hpp>` and `<curf/core/rng.hpp>` include it) fails to
compile with an `#error` when: the language is older than
C++20; nvcc's host compiler is not GCC 13; the active CCCL headers are not
3.3.4; `MATX_INDEX_32_BIT` is defined; or
`_GLIBCXX_USE_CXX11_ABI` is defined to anything but 1.

## Memory pools and leases

`<curf/core/allocator.hpp>`.

```cpp
struct PoolOptions {
  Device device = Device::cuda;
  int device_id = 0;  // -1 for host and host_pinned; a logical CUDA device otherwise.
  std::size_t budget_bytes = 0;
};

class MemoryPool final : public IAllocator {
 public:
  static Status create(const PoolOptions& options, MemoryPool& output) noexcept;
  Status acquire(std::size_t bytes, const Stream& stream, AllocationLease& output) noexcept;
  Status acquire(std::size_t bytes, AllocationLease& output) noexcept;
  Status collect() noexcept;
  Status trim() noexcept;
  Status close() noexcept;
  Status drain() noexcept;
  PoolStats stats() const noexcept;
  Device device() const noexcept;
  int device_id() const noexcept;
  void* allocate(std::size_t bytes, cudaStream_t stream) noexcept override;
  void deallocate(void* pointer, std::size_t bytes, cudaStream_t stream) noexcept override;
  Status last_status() const noexcept;
};
```

- **One category per pool.** `Device` is `host`, `host_pinned`, `cuda` or
  `cuda_managed`. Host and pinned pools need `device_id = -1` ("host pools
  require device ID -1"). A `cuda` pool allocates with
  `cudaMallocFromPoolAsync` from its own `cudaMemPool_t`, not the process's
  default pool; `host` uses `aligned_alloc(256, ...)`, `host_pinned`
  `cudaHostAlloc`, `cuda_managed` `cudaMallocManaged`. Copies of a
  `MemoryPool` share one pool.
- **Budget.** Every request is rounded up to a multiple of 256 bytes, and the
  rounded capacity is charged to `budget_bytes` before storage is allocated.
  Leased, pending and cached blocks all count. A request that does not fit
  returns `work_limit` ("memory budget is charged by leases, pending work or
  cache") at once; the pool never grows and never waits. The CUDA pool's own
  page granularity is not counted.
- **Reuse.** A cached block is reused only for a request with exactly the same
  rounded capacity.
- **Zero bytes.** `acquire(0, ...)` succeeds without a lease and charges
  nothing.
- **Streams.** `cuda` and `cuda_managed` pools need the overload with an
  explicit, nondefault `Stream` on the pool's device. Host pools may use the
  overload without a stream.
- **Setup only.** Acquisition on a stream that is being captured into a CUDA
  graph returns `not_supported` ("allocation acquisition is setup outside
  capture"); an invalidated capture returns `cuda_error`. The check sees only
  the target stream, not a global capture on another stream.
- **Thread safety.** Setup, `collect`, `trim`, `drain` and capture
  transitions on one pool need external serialization.

| Call | Effect |
| --- | --- |
| `collect()` | Polls pending blocks and moves completed ones to the reusable cache. Never waits on the host. |
| `trim()` | Frees reusable cached blocks. |
| `close()` | Refuses new reservations ("memory pool is closed"); existing leases stay valid. |
| `drain()` | Host wait for pending blocks. Returns `work_limit` ("cannot drain while allocation leases remain") while any lease is held. |

```cpp
class AllocationLease {
 public:
  void* data() const noexcept;
  std::size_t capacity_bytes() const noexcept;   // rounded or reused backing capacity
  std::size_t requested_bytes() const noexcept;  // the original request
  Device device() const noexcept;
  int device_id() const noexcept;
  bool valid() const noexcept;
  Status record_use(const Stream& stream) const noexcept;
  Status record_use(cudaStream_t stream) const noexcept;
  Status wait_ready(const Stream& stream) const noexcept;
  void reset() noexcept;
  void cancel() noexcept;
};
```

Lease rules:

- Copies of a lease (and of a `Tensor`) share one reservation. `reset()` and
  `cancel()` drop one reference.
- `record_use(stream)` **registers** a consumer stream; call it before or
  after enqueuing the work, while the lease is held. When the last copy is
  released, the pool records an event on every registered stream, including the
  allocation stream. The block becomes reusable only after all those events
  complete. Do not enqueue new use after the last release.
- `record_use(const Stream&)` keeps the stream alive until its recorded uses
  complete. `record_use(cudaStream_t)` borrows the handle: its owner must keep
  it alive until the final release has completed. The default and per-thread
  streams are refused ("explicit nondefault CUDA stream required"), and a raw
  stream must belong to the allocation's device.
- A failed registration or event record quarantines the block: it is never
  reused, and its storage is kept rather than freed while completion is
  unknown.
- `wait_ready(stream)` makes `stream` wait until the storage is ready
  (allocated on its allocation stream). It does not order your own producer
  and consumer work; use `Event` or `Completion` for that. On a stream under
  graph capture it adds an external event wait; the graph does not own the
  storage, so keep the lease until every launch has finished and the graph and
  its executable are destroyed.
- None of these calls waits on the host.
- Destroying a `MemoryPool` handle does not free live allocations; leases keep
  the pool state alive. Destructors do not throw; an unrecoverable completion
  failure quarantines storage and logs an error.

`PoolStats`:

| Field | Meaning |
| --- | --- |
| `budget_bytes` | The configured budget. |
| `reserved_bytes` | All backing capacity. Equals `leased_bytes + pending_bytes + reusable_bytes + quarantined_bytes`. |
| `leased_bytes`, `pending_bytes`, `reusable_bytes`, `quarantined_bytes` | Capacity held by leases, released but waiting for GPU completion, cached for reuse, and quarantined. |
| `live_allocations` | Reservations (not lease copies). |
| `cuda_reserved_bytes`, `cuda_used_bytes` | The CUDA memory pool's own reservation and use, separate from lease capacity. |
| `cuda_stats_valid` | True only for a `cuda` pool whose two CUDA queries succeeded. |

`IAllocator` (`allocate(bytes, stream)` / `deallocate(pointer, bytes,
stream)`) is the raw interface the runtime passes in `RunContext::alloc` and
`ExecCtx::alloc`. On a `MemoryPool`, each raw allocation holds a lease until
the matching `deallocate` with the same pointer and original byte count; a
mismatched release keeps the reservation and is reported by `last_status()`
("raw release pointer or byte count mismatch"). Release every raw allocation
before destroying the allocator. In a pipeline the allocator is sealed when
preparation ends: `allocate` then returns null
([conventions.md](conventions.md#device-and-host-memory)).

## Tensors

`<curf/core/tensor.hpp>`.

```cpp
struct TensorLayout {
  std::uint8_t rank = 0;
  std::array<std::int64_t, kMaxTensorRank> shape{};
  std::array<std::int64_t, kMaxTensorRank> strides{};  // elements; zero broadcasts
  std::size_t elements = 0;
  std::size_t bytes = 0;
};

std::size_t dtype_size(DType dtype) noexcept;
Status dense_layout(DType dtype, std::span<const std::int64_t> shape, TensorLayout& output) noexcept;
Status validate_dense_view(const TensorView& view) noexcept;

class Tensor {
 public:
  static Status allocate(MemoryPool& pool, DType dtype, std::span<const std::int64_t> shape,
                         const Stream& stream, Tensor& output) noexcept;
  static Status allocate(MemoryPool& pool, DType dtype, std::span<const std::int64_t> shape,
                         Tensor& output) noexcept;
  Status view(std::span<const std::int64_t> shape, std::span<const std::int64_t> strides,
              std::size_t byte_offset, Tensor& output) const noexcept;
  Status dense_view(TensorView& output, AllocationLease& lease) const noexcept;
  Status record_use(const Stream& stream) const noexcept;
  Status record_use(cudaStream_t stream) const noexcept;
  Status wait_ready(const Stream& stream) const noexcept;
  AllocationLease lease() const noexcept;
  void* data() const noexcept;
  DType dtype() const noexcept;
  Device device() const noexcept;
  int device_id() const noexcept;
  const TensorLayout& layout() const noexcept;
  bool dense() const noexcept;
  bool valid() const noexcept;
  template <typename T, int Rank>
  Status matx(MatXView<T, Rank>& output) const noexcept;
  void reset() noexcept;
};
```

- **Checked layout.** `dense_layout` builds a dense row-major layout and
  refuses an unknown dtype, rank above 5 ("tensor rank exceeds five"), a
  negative dimension, and a shape or byte product that overflows. Rank 0 is a
  scalar. A dimension of 0 gives an empty tensor whose acquisition charges no
  storage.
- **Allocation.** `Tensor::allocate` acquires `layout.bytes` from the pool;
  the stream rules are the pool's. Supported dtypes are all `DType` values
  (`f32`, `f64`, `c64`, `c128`, `ci16`, `i8` to `i64`, `u8` to `u64`,
  `f16`, `boolean`).
- **Views.** `view(shape, strides, byte_offset, out)` shares the storage and
  checks that the whole strided span lies inside the requested allocation.
  Strides are in elements; 0 broadcasts a dimension; negative strides return
  `not_supported`. `byte_offset` is relative to this tensor's data and must
  fall on an element boundary.
- **Public views.** `dense_view(view, lease)` fills a `TensorView` for a
  contract field and the lease that keeps its storage alive. It refuses a
  non-dense tensor ("public tensor boundaries must be dense row-major") and a
  CUDA or managed pointer that is not 256-byte aligned. It copies nothing and
  does not synchronize.
- `validate_dense_view(view)` checks a public view: rank and reserved field,
  dtype and shape (as `dense_layout`), device ID (−1 for host and pinned, a
  valid CUDA device otherwise), memory category, 256-byte alignment of CUDA and
  managed data (`not_supported` otherwise), a non-null pointer for a nonempty
  view, and zero extents in the dimensions above the rank. An all-zero view
  (`TensorView{}`) is a valid absent tensor.
- `dense()` is true when every dimension of extent above 1 has its dense
  stride.

## Streams and events

`<curf/core/completion.hpp>`, `<curf/core/stream_pool.hpp>`.

```cpp
class Stream {
 public:
  static Status create(int device_id, Stream& output) noexcept;
  static Status borrow(cudaStream_t stream, int device_id, Stream& output) noexcept;
  cudaStream_t handle() const noexcept;
  int device_id() const noexcept;
  bool valid() const noexcept;
  bool owns_handle() const noexcept;
  Status synchronize() const noexcept;
  void reset() noexcept;
};

class Event {
 public:
  static Status create(int device_id, Event& output) noexcept;
  Status record(const Stream& stream) noexcept;
  Status record_after_completion(const Stream& stream) noexcept;
  Status query(bool& complete) const noexcept;
  Status wait(const Stream& stream) const noexcept;
  Status synchronize() const noexcept;
  cudaEvent_t handle() const noexcept;
  bool valid() const noexcept;
  void reset() noexcept;
};

class Completion {
 public:
  static Status record(std::span<const Stream> streams, Completion& output) noexcept;
  Status query(bool& complete) const noexcept;
  Status wait(const Stream& stream) const noexcept;
  Status synchronize() const noexcept;
  bool empty() const noexcept;
};
```

- `Stream::create` makes a nonblocking stream it owns. `Stream::borrow` wraps
  an external stream; the default and per-thread streams are refused, and the
  stream must belong to `device_id` ("CUDA stream belongs to another device").
  The device of a stream under capture is not checked, here or in
  `record_use(cudaStream_t)`: some drivers (seen with 595.91) refuse
  `cudaStreamGetDevice` on a capturing stream and invalidate the capture.
  A borrowed stream must outlive every use recorded on it. Copies share one
  stream.
- `Event::create` makes an event with timing disabled. An event is recorded
  once ("event is already recorded"); copies share that fence.
  `record_after_completion` re-records without allocating only when this is
  the only copy and the previous record has completed; otherwise it returns
  `work_limit` and leaves the fence unchanged. `wait(stream)` adds a device-side
  dependency on the same device; `query` never waits; `synchronize` is the
  host wait.
- `Completion::record` records one event per stream after the work queued so
  far; nothing waits on the host unless `synchronize` is called.

```cpp
class StreamPool {
 public:
  static Status create(int device_id, std::size_t capacity, StreamPool& output) noexcept;
  Status acquire(StreamLease& output) noexcept;
  Status collect() noexcept;
  std::size_t capacity() const noexcept;
  std::size_t leased() const noexcept;
};
class StreamLease {
 public:
  Stream stream() const noexcept;
  bool valid() const noexcept;
  void reset() noexcept;
  void cancel() noexcept;
};
```

`acquire` never waits: when every stream is leased or still has pending work
it returns `work_limit` ("all stream pool entries are leased or pending").
Releasing the last copy of a `StreamLease` (`reset` or `cancel`) records the
stream's tail; the stream is handed out again only after that work completes.
Do not enqueue on a copied `Stream` after its lease is released. A capacity of
0 is refused.

### Owner groups and the fault latch

`<curf/core/stream_owners.hpp>` (header only) helps a model that queues GPU
work on caller tensors.

- `StreamOwners` holds up to `StreamOwners::kCapacity` (10) `Tensor` copies
  (`add` skips an invalid tensor; the caller keeps the count within
  `kCapacity`) and the `Stream` they are used on.
- `register_and_wait(owners)` first calls `record_use(owners.stream)` on every
  nonempty tensor, then `wait_ready` on each, and returns the first failure.
  Because every use is registered before any wait, a failure part way still
  leaves the earlier uses registered; keep the whole group after a failure.
  Empty tensors are skipped. It does not order the producers of the content.
- `FaultLatch` keeps a model's first terminal fault and a nonblocking gate for
  one host submission at a time. `enter(busy_message)` returns the published
  fault if there is one, `work_limit` with `busy_message` if the gate is held,
  and success otherwise; `leave()` releases the gate; `publish(status)` stores
  the first fault and returns it (later calls return the first one);
  `status()` and `fault()` read it. `FaultLatchGate` releases the gate at scope
  end; create it after a successful `enter`.

## MatX bridge

`<curf/core/matx.hpp>`. Include it only from CUDA translation units; the
core library itself does not need MatX.

```cpp
template <typename T, int Rank>
Status make_matx_view(const TensorView& view, const AllocationLease& lease,
                      MatXView<T, Rank>& output) noexcept;
template <typename T, int Rank>
Status make_matx_view(const Tensor& tensor, MatXView<T, Rank>& output) noexcept;

template <typename T, int Rank>
class MatXView {  // move-only
 public:
  using Native = matx::tensor_t<T, Rank>;
  bool valid() const noexcept;
  Native& tensor() noexcept;
  const Native& tensor() const noexcept;
  AllocationLease lease() const noexcept;
  void reset() noexcept;
};
```

- `MatXView` holds a non-owning MatX tensor and the lease that keeps the
  storage alive. MatX never owns the storage. Keep the `MatXView` alive until
  the MatX work is enqueued, and register every consumer stream on `lease()`.
- Supported element types: `float`, `double`, `c64`, `c128`, `int8_t` to
  `int64_t`, `uint8_t` to `uint64_t`. `ci16` is not a MatX arithmetic
  type: the bridge returns `not_supported` ("dtype is not a supported MatX
  arithmetic type").
- Checks: the dtype and rank match `T` and `Rank`; the storage is nonempty and
  leased; the element count, every dimension and stride, every stride product
  and the whole span fit the native bridge's retained signed 32-bit admission
  limit (`not_supported` otherwise), even though `matx::index_t` is now 64-bit;
  the pointer lies inside the lease and is aligned for `T`; the
  span fits the lease's requested bytes. The `TensorView` overload also runs
  `validate_dense_view` and requires the view and lease to share a memory
  category and device.
- `make_matx_view(const Tensor&, ...)` (and `Tensor::matx`) accepts strided
  internal tensors.

## Random numbers

`<curf/core/rng.hpp>`, namespace `curf::rng`. Every draw is a pure
function of an `RngKey` and a `DrawIndex`, so it does not depend on block size,
launch shape or device. The conventions for seeds and run keys are in
[conventions.md](conventions.md#random-numbers-seeds-and-run-identity).

| Function | Signature | Effect |
| --- | --- | --- |
| `namespace_hash` | `constexpr std::uint64_t namespace_hash(const char* name, std::size_t bytes) noexcept` | FNV-1a-64 of the name bytes, no terminator. |
| `make_key` | `constexpr RngKey make_key(std::uint64_t run_seed, std::uint64_t namespace_id, std::uint64_t entity_id) noexcept` | Mixes the seed with two fixed constants, then the namespace ID and the entity ID (formula in the header comment). |
| `make_index` | `constexpr bool make_index(std::int64_t transmission_id, std::uint64_t carrier_index, std::uint64_t draw_index, DrawIndex& output) noexcept` | False (output unchanged) for a negative transmission, a carrier index above $2^{32}-1$ or a draw index above $2^{34}-1$. |
| `valid` | `constexpr bool valid(DrawIndex index) noexcept` | Transmission ≥ 0 and draw index ≤ $2^{34}-1$. |
| `philox4x32_10` | `inline Words philox4x32_10(Words counter, std::uint64_t key) noexcept` | One raw Philox4x32-10 block. |
| `counter_for` | `constexpr bool counter_for(RngKey key, DrawIndex index, Words& counter, std::uint32_t& lane) noexcept` | The counter and lane a draw uses. |
| `raw` | `inline bool raw(RngKey key, DrawIndex index, std::uint32_t& output) noexcept` | One 32-bit word. |
| `uniform_from_word` | `inline float uniform_from_word(std::uint32_t word) noexcept` | $\lfloor w/2^8 \rfloor \cdot 2^{-24}$, in $[0, 1)$. |
| `open_uniform_from_word` | `inline float open_uniform_from_word(std::uint32_t word) noexcept` | $(\lfloor w/2^9 \rfloor + 0.5) \cdot 2^{-23}$, in $[2^{-24}, 1 - 2^{-24}]$. |
| `uniform` | `inline bool uniform(RngKey key, DrawIndex index, float& output) noexcept` | Uniform on $[0, 1)$. |
| `normal_pair` | `inline bool normal_pair(RngKey key, DrawIndex even_index, float& even, float& odd) noexcept` | Box-Muller on open uniforms from raw draws $2p$ and $2p+1$; `even_index.draw_index` must be even. |
| `normal` | `inline bool normal(RngKey key, DrawIndex index, float& output) noexcept` | The even or odd member of the pair that contains `index`. |

All functions are `__host__ __device__` in CUDA code. The `bool` functions
return false and leave their outputs unchanged for an invalid index. Normal
and uniform draws share raw draw indices, so draw independent distributions
from separate namespaces. Raw words and uniforms are bit-identical on host and
device; normals can differ by the float transcendentals.

`NamespaceRegistry` is a setup-time registry of namespace names:

```cpp
class NamespaceRegistry {
 public:
  static Status create(std::size_t capacity, NamespaceRegistry& output) noexcept;
  Status register_namespace(const char* name, std::size_t bytes, std::uint64_t& namespace_id) noexcept;
  std::size_t size() const noexcept;
  std::size_t capacity() const noexcept;
};
```

Names are 1 to 255 non-NUL bytes; at most 4096 entries (`kMaxNamespaces`).
`create` reserves all storage, so registration never allocates. A duplicate
name, and a different name with the same hash, are refused; a full registry
returns `work_limit`. Callers serialize mutations.

`<curf/core/rng_matx.hpp>` (CUDA translation units only) adds a MatX
operator over an array of `Sample {RngKey key; DrawIndex index;}` records:

```cpp
enum class Distribution { raw, uniform, normal };
template <Distribution Kind>
Status make_generator(const Sample* samples, std::size_t count, Generator<Kind>& output) noexcept;
```

`Generator<Kind>` is a rank-1 MatX operator; element $i$ evaluates
`samples[i]` (`std::uint32_t` for `raw`, `float` otherwise). The records are
borrowed, may be in CUDA memory, and must stay valid until execution
completes. `count` must be 1 to `INT32_MAX`. An invalid `DrawIndex` gives 0
(`raw`) or NaN.

## Shared math and constants

- `<curf/core/constants.hpp>`: `kSpeedOfLight` (299792458 m/s),
  `kBoltzmann` (1.380649e-23 J/K), `kStandardGravity` (9.80665 m/s²), `kPi`
  (binary64).
- `<curf/coordinates/math.hpp>` (host and device): `Vec3` with `subtract`, `dot`,
  `cross`; `fraction(x)` $= x - \mathrm{nearbyint}(x)$; `reduced_product(a, b)`,
  the fractional cycles of $a b$ keeping the FMA residual of the product;
  `phase_value(cycles)` $= e^{+j 2\pi\,\mathrm{fraction}(cycles)}$ as `c128`;
  `compensated(value, sum, correction)`, one Kahan update. Window weights are in
  `<curf/signal/taper.hpp>` (`taper_weights`).
- `<curf/core/host_device.hpp>`: `CURF_HOST_DEVICE`, which is
  `__host__ __device__` under nvcc and empty otherwise.

The core include directory also installs two sets of model support headers
that this page does not cover: `<curf/simulation/sar/fd_sar_support.hpp>` (host-only
outward-rounded interval checks of a frequency-domain SAR row's Doppler and a
point's delay, shared by the scattering mechanisms) and
`<curf/core/sea_surface/*.hpp>` (sea-water permittivity, reflectivity,
short-wave spectrum and film damping; see
[physics/sea-clutter.md](physics/sea-clutter.md) and
[physics/wake.md](physics/wake.md)).

## Logging

`<curf/core/diagnostics.hpp>`:

```cpp
enum class LogLevel : std::uint8_t { trace, debug, info, warning, error, off };
void set_log_level(LogLevel level) noexcept;
void log(LogLevel level, std::string_view message) noexcept;
```

`log` writes to stderr through spdlog and does not throw.

## Tests

| Test | What it checks |
| --- | --- |
| `core.public_type_layout` | Compile-time sizes and offsets of the shared ABI types (`TensorView` is 56 bytes, `Status` 16) and that `TensorView{}` is empty. |
| `core.checked_tensor` | `dense_layout` shape checks, host tensor ownership and views, public view validation and the raw `IAllocator` adapter. |
| `core.cuda_lifetime` | Pool, lease, stream and event lifetime: release with pending work, a delayed producer, completion before release, memory categories and teardown, the stream pool and events. |
| `core.matx_lease_bridge` | `make_matx_view` checks and lease retention. |
| `core.registration_failure` | A consumer-stream registration whose metadata allocation fails after work was enqueued: the storage is quarantined and preserved. It logs two expected error lines ("untracked consumer; unsafe storage must be retained", "CUDA teardown failed; unsafe allocation retained") while passing. |
| `rng.host` | Philox known answers, index and counter rules, namespace registry, and statistics over 262144 draws: uniform mean error ≤ 0.003 and variance error ≤ 0.002, normal mean ≤ 0.015 and variance error ≤ 0.025, cross correlations ≤ 0.015. The test prints the measured statistics, for example uniform mean 0.500605, variance 0.0833139; normal mean −0.00227658, variance 1.00021. |
| `rng.registry_failure` | Registry allocation failure. |
| `rng.device` | Raw and uniform draws on the GPU equal the host bit for bit; normals within 0.00001. |
| `rng.matx` | The MatX generator operator. |
| `sdk.build_metadata`, `sdk.plugin_build_load_cuda` | Linked build metadata, and a CUDA plug-in built with `curf_add_plugin` loading through the loader. |

Run one with
`ctest --test-dir <build> -R '^core\.checked_tensor$' --output-on-failure`.
