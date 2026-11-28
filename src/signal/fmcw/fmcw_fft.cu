// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Implements the FMCW range and Doppler FFT: views, plans and execution.
 *
 * Host code validates every view against its allocation lease, plans one
 * cuFFT C2C transform and binds caller storage. Apply packs the windowed
 * input, runs the FFT, divides by sqrt(F) and, for Doppler, applies fftshift.
 * The first CUDA or cuFFT fault is sticky and keeps every owner alive.
 */

#include <array>
#include <curf/core/status.hpp>
#include <curf/core/stream_owners.hpp>
#include <curf_internal/cufft_status.hpp>
#include <curf_internal/native_stream.hpp>
#include <curf_internal/native_tensor.hpp>
#include <curf_internal/prepared_fft.hpp>
#include <curf_internal/processing_status.hpp>
#include <fmcw/fmcw_fft.hpp>
#include <limits>
#include <new>
#include <utility>

#include "privatekernels.cuh"

namespace curf::dsp::fmcw_detail {
  constexpr std::int64_t kMaxIndex = std::numeric_limits<std::int64_t>::max();
  constexpr std::int64_t kMinIndex = std::numeric_limits<std::int64_t>::min();

  // Overflow-checked signed addition; result is unchanged on failure.
  bool add(std::int64_t left, std::int64_t right, std::int64_t& result) noexcept {
    if ((right > 0 && left > kMaxIndex - right) || (right < 0 && left < kMinIndex - right))
      return false;
    result = left + right;
    return true;
  }

  // Overflow-checked count * value for a nonnegative count; safe for INT64_MIN.
  bool multiply(std::int64_t count, std::int64_t value, std::int64_t& result) noexcept {
    if (count < 0) return false;
    if (count &&
        ((value > 0 && count > kMaxIndex / value) || (value < 0 && value < kMinIndex / count)))
      return false;
    result = count * value;
    return true;
  }

  // Input dtypes the pack kernels can read.
  bool supported_read_dtype(DType dtype) noexcept {
    return dtype == DType::c64 || dtype == DType::f32 || dtype == DType::f16 ||
           dtype == DType::boolean || dtype == DType::i8 || dtype == DType::i16 ||
           dtype == DType::u8 || dtype == DType::u16;
  }

  std::size_t natural_alignment(DType dtype) noexcept {
    if (dtype == DType::c64) return alignof(c64);
    if (dtype == DType::c128) return alignof(c128);
    if (dtype == DType::f64 || dtype == DType::i64 || dtype == DType::u64) return 8;
    if (dtype == DType::f32) return alignof(float);
    if (dtype == DType::i32 || dtype == DType::u32) return 4;
    if (dtype == DType::f16 || dtype == DType::i16 || dtype == DType::u16) return 2;
    return 1;
  }

  // Dense row-major layout with checked counts. Zero extents are allowed here;
  // the fixed views separately require positive axes.
  Status logical_layout(DType dtype,
                        std::span<const std::int64_t> shape,
                        TensorLayout& output) noexcept {
    const std::size_t width = dtype_size(dtype);
    if (!width || shape.size() > kMaxTensorRank) return invalid("FMCW dtype or rank is invalid");

    TensorLayout value;
    value.rank = static_cast<std::uint8_t>(shape.size());
    std::int64_t count = 1, bytes = 0;
    for (std::size_t i = shape.size(); i > 0; --i) {
      if (shape[i - 1] < 0) return invalid("FMCW dimension is negative");
      value.shape[i - 1] = shape[i - 1];
      value.strides[i - 1] = count;
      if (!multiply(count, shape[i - 1], count))
        return invalid("FMCW logical element count overflows");
    }
    if (!multiply(count, static_cast<std::int64_t>(width), bytes))
      return invalid("FMCW logical byte count overflows");

    value.elements = static_cast<std::size_t>(count);
    value.bytes = static_cast<std::size_t>(bytes);
    output = value;
    return success();
  }

  // Half-open byte interval covered by a view, including stride gaps.
  using Span = internal::ByteSpan;

  Status tensor_span(const Tensor& tensor, Span& output) noexcept {
    const Status status =
        internal::native_tensor_span(tensor, natural_alignment(tensor.dtype()), output);
    if (!is_ok(status)) return status;
    if (tensor.device() == Device::host || tensor.device() == Device::host_pinned)
      return unsupported("FMCW requires CUDA or managed storage");
    if (!internal::gpu_memory(tensor.device()) || tensor.device_id() < 0)
      return invalid("FMCW tensor device metadata is invalid");
    return success();
  }

  struct ReadSpan {
    Span span{};
    std::uintptr_t logical_origin = 0;
  };

  // Check a signed-stride view: its lowest and highest addressed bytes must
  // lie inside the backing lease's requested size. The view may reach outside
  // the backing Tensor's own logical extent.
  Status read_span(const Tensor& backing,
                   const TensorLayout& layout,
                   std::int64_t origin,
                   ReadSpan& output) noexcept {
    if (!supported_read_dtype(backing.dtype()) || layout.rank < 1 || layout.rank > kMaxTensorRank)
      return invalid("FMCW read dtype or rank is invalid");
    for (std::size_t i = 0; i < layout.rank; ++i)
      if (layout.shape[i] <= 0) return invalid("FMCW read axes must be positive");
    Span backing_span;
    Status status = tensor_span(backing, backing_span);
    if (!is_ok(status)) return status;
    const AllocationLease lease = backing.lease();
    if (!lease.valid()) return invalid("FMCW read needs an actual nonempty lease");
    TensorLayout logical;
    status = logical_layout(backing.dtype(), {layout.shape.data(), layout.rank}, logical);
    if (!is_ok(status)) return status;
    if (layout.elements != logical.elements || layout.bytes != logical.bytes)
      return invalid("FMCW read logical counts differ");
    for (std::size_t i = layout.rank; i < kMaxTensorRank; ++i)
      if (layout.shape[i] || layout.strides[i]) return invalid("FMCW read unused axes are nonzero");

    // Lowest and highest element offsets reached from the origin.
    std::int64_t low = 0, high = 0;
    for (std::size_t i = 0; i < layout.rank; ++i) {
      std::int64_t part = 0;
      if (!multiply(layout.shape[i] - 1, layout.strides[i], part) ||
          (part < 0 ? !add(low, part, low) : !add(high, part, high)))
        return invalid("FMCW signed read span overflows");
    }
    if (!add(origin, low, low) || !add(origin, high, high))
      return invalid("FMCW signed read origin overflows");

    const auto width = static_cast<std::int64_t>(dtype_size(backing.dtype()));
    std::int64_t low_bytes = 0, high_bytes = 0, origin_bytes = 0;
    if (!multiply(width, low, low_bytes) || !multiply(width, high, high_bytes) ||
        !multiply(width, origin, origin_bytes))
      return invalid("FMCW signed read byte offsets overflow");
    const auto base = reinterpret_cast<std::uintptr_t>(lease.data());
    const auto pointer = reinterpret_cast<std::uintptr_t>(backing.data());
    const auto offset = static_cast<std::int64_t>(pointer - base);
    std::int64_t first = 0, end = 0, logical_start = 0;
    if (!add(offset, low_bytes, first) || !add(offset, high_bytes, end) || !add(end, width, end) ||
        !add(offset, origin_bytes, logical_start) || first < 0 || end < first ||
        static_cast<std::uint64_t>(end) > lease.requested_bytes() || logical_start < first ||
        logical_start > end - width)
      return invalid("FMCW read extends beyond requested lease bytes");

    const std::uintptr_t address = base + static_cast<std::uintptr_t>(logical_start);
    if (address % natural_alignment(backing.dtype()))
      return invalid("FMCW read origin is not naturally aligned");
    output = {{base + static_cast<std::uintptr_t>(first), static_cast<std::size_t>(end - first)},
              address};
    return success();
  }

  Status workspace_span(const Tensor& workspace,
                        std::size_t needed,
                        int device,
                        Span& output) noexcept {
    if (!workspace.valid()) {
      if (workspace.lease().valid()) return invalid("FMCW invalid workspace retains a lease");
      if (needed) return failure(StatusCode::work_limit, "FMCW workspace capacity is short");
      output = {};
      return success();
    }

    if (workspace.dtype() != DType::u8 || workspace.layout().rank != 1 || !workspace.dense())
      return invalid("FMCW workspace must be dense rank1 u8");
    Status status = tensor_span(workspace, output);
    if (!is_ok(status)) return status;
    if (workspace.device_id() != device) return invalid("FMCW workspace device differs");
    return workspace.layout().bytes < needed
               ? failure(StatusCode::work_limit, "FMCW workspace capacity is short")
               : success();
  }

  bool same_shape(const TensorLayout& left, const TensorLayout& right) noexcept {
    return left.rank == right.rank && left.shape == right.shape;
  }

  // A storage role must be exactly the planned dense dtype, shape and strides.
  Status dense_role(const Tensor& tensor,
                    DType dtype,
                    const TensorLayout& wanted,
                    int device,
                    Span& output) noexcept {
    if (!tensor.valid() || tensor.dtype() != dtype || !tensor.dense() ||
        !same_shape(tensor.layout(), wanted) || tensor.layout().strides != wanted.strides)
      return invalid("FMCW provided dense role differs from its planned metadata");
    Status status = tensor_span(tensor, output);
    if (is_ok(status) && tensor.device_id() != device)
      status = invalid("FMCW provided role device differs");
    return status;
  }

  // Spans of mean, packed, fft and workspace. Range transforms straight into
  // the output, so its fft role must be empty; Doppler needs it for fftshift.
  Status storage_spans(const FmcwFftShape& shape,
                       const FmcwFftStorage& storage,
                       std::size_t needed,
                       int device,
                       std::array<Span, 4>& spans) noexcept {
    Status status = dense_role(storage.mean, DType::f32, shape.mean, device, spans[0]);
    if (is_ok(status))
      status = dense_role(storage.packed, DType::c64, shape.packed, device, spans[1]);
    if (is_ok(status) && shape.config.mode == FmcwFftMode::doppler)
      status = dense_role(storage.fft, DType::c64, shape.fft, device, spans[2]);
    if (is_ok(status) && shape.config.mode == FmcwFftMode::range &&
        (storage.fft.valid() || storage.fft.lease().valid()))
      status = invalid("FMCW Range has no separate FFT storage role");
    if (is_ok(status)) status = workspace_span(storage.workspace, needed, device, spans[3]);
    return status;
  }

  template <std::size_t N>
  Status disjoint(const std::array<Span, N>& spans) noexcept {
    for (std::size_t i = 0; i < N; ++i)
      for (std::size_t j = i + 1; j < N; ++j)
        if (internal::overlap(spans[i], spans[j]))
          return invalid("FMCW provided write spans overlap");
    return success();
  }

  void storage_owners(StreamOwners& owners,
                      const FmcwFftView& window,
                      const FmcwFftStorage& storage) noexcept {
    owners.add(window.backing());
    owners.add(storage.mean);
    owners.add(storage.packed);
    owners.add(storage.fft);
    owners.add(storage.workspace);
  }

  // Rank-1 and rank-2 inputs gain leading singleton axes so the kernel always
  // sees at least rank 3.
  KernelInput kernel_input(const FmcwFftView& input, std::uintptr_t origin) noexcept {
    KernelInput result{};
    result.pointer = reinterpret_cast<const void*>(origin);
    const TensorLayout& layout = input.layout();
    result.rank = layout.rank;
    const auto rank = static_cast<std::size_t>(layout.rank < 3 ? 3 : layout.rank);
    const std::size_t leading = rank - layout.rank;
    for (std::size_t i = 0; i < rank; ++i) {
      result.shape[i] = i < leading ? 1 : layout.shape[i - leading];
      result.strides[i] = i < leading ? 0 : layout.strides[i - leading];
    }
    return result;
  }

}  // namespace curf::dsp::fmcw_detail

namespace curf::dsp {
  Status FmcwFftView::create(const Tensor& backing,
                             std::span<const std::int64_t> shape,
                             std::span<const std::int64_t> strides,
                             std::int64_t origin_elements,
                             FmcwFftView& output) noexcept {
    using namespace fmcw_detail;
    if (output.valid() || output.backing_.lease().valid())
      return invalid("FMCW view output slot must be invalid and lease-free");
    if (shape.size() != strides.size() || shape.empty() || shape.size() > kMaxTensorRank)
      return invalid("FMCW view shape and stride ranks differ");
    TensorLayout layout;
    Status status = logical_layout(backing.dtype(), shape, layout);
    if (!is_ok(status)) return status;
    for (std::size_t i = 0; i < strides.size(); ++i) layout.strides[i] = strides[i];
    ReadSpan bounds;
    status = read_span(backing, layout, origin_elements, bounds);
    if (!is_ok(status)) return status;

    FmcwFftView value;
    value.backing_ = backing;
    value.layout_ = layout;
    value.origin_elements_ = origin_elements;
    output = std::move(value);
    return success();
  }

  Status FmcwFftView::from_tensor(const Tensor& backing, FmcwFftView& output) noexcept {
    const TensorLayout& layout = backing.layout();
    if (layout.rank < 1 || layout.rank > kMaxTensorRank)
      return invalid("FMCW view Tensor rank is invalid");
    return create(backing,
                  {layout.shape.data(), layout.rank},
                  {layout.strides.data(), layout.rank},
                  0,
                  output);
  }

  Status describe_fmcw_fft(const FmcwFftConfig& config, FmcwFftShape& output) noexcept {
    using namespace fmcw_detail;
    const bool range = config.mode == FmcwFftMode::range;
    if ((!range && config.mode != FmcwFftMode::doppler) ||
        (config.window_mode != FmcwWindowMode::default_hamming &&
         config.window_mode != FmcwWindowMode::supplied &&
         config.window_mode != FmcwWindowMode::supplied_as_given) ||
        !supported_read_dtype(config.input_dtype) || config.input_rank < 1 ||
        config.input_rank > kMaxTensorRank || (!range && config.input_rank != 3) ||
        config.num_rx_channels <= 0 || config.total_chirps <= 0 || config.nfft_range <= 0 ||
        config.window_length <= 0 ||
        (range ? (config.adc_samples_per_chirp <= 0 || config.nfft_doppler != 0)
               : (config.adc_samples_per_chirp != 0 || config.nfft_doppler <= 0)))
      return invalid("FMCW config is outside the first component domain");
    for (std::size_t i = 0; i < config.input_rank; ++i)
      if (config.input_shape[i] <= 0) return invalid("FMCW actual input axes must be positive");
    for (std::size_t i = config.input_rank; i < config.input_shape.size(); ++i)
      if (config.input_shape[i]) return invalid("FMCW unused input axes must be zero");

    FmcwFftShape shape;
    shape.config = config;
    shape.source_length = range ? config.adc_samples_per_chirp : config.total_chirps;
    shape.fft_length = range ? config.nfft_range : config.nfft_doppler;
    const std::int64_t window_length = config.window_length;
    if ((config.window_mode == FmcwWindowMode::default_hamming &&
         window_length != shape.source_length) ||
        (window_length != shape.source_length && window_length != 1 && shape.source_length != 1))
      return invalid("FMCW window does not match original initialization broadcast");

    // Left-pad the input to rank 3, move Doppler chirps last, then broadcast
    // the last axis against the [1, 1, W] window.
    const auto rank = static_cast<std::size_t>(config.input_rank < 3 ? 3 : config.input_rank);
    const std::size_t last = rank - 1;
    std::array<std::int64_t, kMaxTensorRank> transformed{};
    for (std::size_t i = 0; i < rank; ++i) transformed[i] = 1;
    for (std::size_t i = 0; i < config.input_rank; ++i)
      transformed[rank - config.input_rank + i] = config.input_shape[i];
    if (!range) std::swap(transformed[1], transformed[2]);
    if (transformed[last] != window_length && transformed[last] != 1 && window_length != 1)
      return invalid("FMCW actual input and window cannot broadcast");
    transformed[last] = transformed[last] > window_length ? transformed[last] : window_length;

    // The flattened prefix must equal the planned batch.
    std::int64_t expected_batch = 0;
    if (!multiply(config.num_rx_channels,
                  range ? config.total_chirps : config.nfft_range,
                  expected_batch))
      return invalid("FMCW FFT batch product overflows");
    shape.fft_batch = 1;
    for (std::size_t i = 0; i < last; ++i)
      if (!multiply(shape.fft_batch, transformed[i], shape.fft_batch))
        return invalid("FMCW FFT batch product overflows");
    if (shape.fft_batch != expected_batch)
      return invalid("FMCW actual total batch differs from the original prepared plan");

    Status status = logical_layout(config.input_dtype,
                                   {config.input_shape.data(), config.input_rank},
                                   shape.input);
    if (is_ok(status)) status = logical_layout(DType::f32, {&window_length, 1}, shape.window);
    const std::int64_t one = 1;
    if (is_ok(status)) status = logical_layout(DType::f32, {&one, 1}, shape.mean);
    const DType windowed_dtype = config.input_dtype == DType::c64 ? DType::c64 : DType::f32;
    if (is_ok(status))
      status = logical_layout(windowed_dtype, {transformed.data(), rank}, shape.windowed);
    transformed[last] = shape.fft_length;
    if (is_ok(status))
      status = logical_layout(DType::c64, {transformed.data(), rank}, shape.packed);
    if (!is_ok(status)) return status;

    shape.physical_output = shape.packed;
    shape.result = shape.physical_output;
    if (!range) {
      // Doppler returns [a, D, q] as a strided view of the dense [a, q, D] output.
      shape.fft = shape.packed;
      const std::array<std::int64_t, 3> result_shape{transformed[0],
                                                     transformed[2],
                                                     transformed[1]};
      status = logical_layout(DType::c64, result_shape, shape.result);
      if (!is_ok(status)) return status;
      shape.result.strides[0] = shape.physical_output.strides[0];
      shape.result.strides[1] = 1;
      shape.result.strides[2] = shape.fft_length;
    }

    std::int64_t fixed = 0;
    if (!add(static_cast<std::int64_t>(shape.mean.bytes),
             static_cast<std::int64_t>(shape.packed.bytes),
             fixed) ||
        !add(fixed, static_cast<std::int64_t>(shape.fft.bytes), fixed))
      return invalid("FMCW fixed storage byte sum overflows");
    output = shape;
    return success();
  }

  // One cuFFT plan, caller storage and window, stream, and owners kept after a fault.
  struct FmcwFft::State {
    FmcwFftRequirements requirements{};
    FmcwFftStorage storage{};
    FmcwFftView window;
    Stream stream;
    bool planned = false, prepared = false, finished = false;
    detail::PreparedFftPlan fft;
    FaultLatch latch;
    StreamOwners failed;

    // Create the cuFFT plan for an already described shape.
    Status plan_native(const FmcwFftShape&, const Stream&) noexcept;

    // Register owners, pack the input, then transform.
    Status execute(StreamOwners,
                   const FmcwFftView&,
                   const fmcw_detail::ReadSpan&,
                   const fmcw_detail::ReadSpan&,
                   Tensor&) noexcept;

    // Forward FFT, divide by sqrt(F), then fftshift for Doppler.
    Status transform(StreamOwners, Tensor&) noexcept;

    // Refuse an actively capturing stream or a device mismatch before any
    // work; those refusals are retryable. Other failures become the fault.
    Status admit(StreamOwners& owners) noexcept {
      bool active = false;
      Status status = internal::refuse_capture(owners.stream, active);
      if (active) return status;
      if (!is_ok(status)) return fail(status, std::move(owners));
      status = internal::require_current_stream_device(owners.stream);
      if (!is_ok(status) && status.code != StatusCode::invalid_argument)
        return fail(status, std::move(owners));
      return status;
    }

    // admit, then record and wait on every owner's lease.
    Status admit_and_register(StreamOwners& owners) noexcept {
      Status status = admit(owners);
      if (!is_ok(status)) return status;
      status = register_and_wait(owners);
      return is_ok(status) ? status : fail(status, std::move(owners));
    }

    // Take the gate once without blocking. A published fault wins over
    // contention, which returns work_limit.
    Status enter() noexcept { return latch.enter("FMCW host submission is busy"); }

    // Publish the first fault and keep its owners; later faults return it.
    Status fail(Status status, StreamOwners owners = {}) noexcept {
      if (const Status* value = latch.fault()) return *value;
      failed = std::move(owners);
      return latch.publish(status);
    }

    static Status fft_status(detail::FftPlanResult result) noexcept {
      return internal::cufft_status(result.code, result.operation);
    }
  };

  FmcwFft::FmcwFft() noexcept : state_(new(std::nothrow) State) {}

  // A failed finish leaks State on purpose so in-flight work keeps its owners.
  FmcwFft::~FmcwFft() noexcept {
    if (!state_) return;
    const Status status = finish();
    State* state = state_;
    state_ = nullptr;
    if (is_ok(status)) delete state;
  }

  Status FmcwFft::last_status() const noexcept {
    if (!state_) return failure(StatusCode::out_of_memory, "FMCW State allocation failed");
    return state_->latch.status();
  }

  // Create a C2C plan with auto-allocation off and record the estimated and
  // actual workspace. Capture and device refusals happen before any cuFFT
  // call and can be retried; a partly created plan stays in State.
  Status FmcwFft::State::plan_native(const FmcwFftShape& shape, const Stream& selected) noexcept {
    using namespace fmcw_detail;
    StreamOwners owners;
    owners.stream = selected;
    Status status = admit(owners);
    if (!is_ok(status)) return status;

    requirements.shape = shape;
    requirements.fixed_storage_bytes = shape.mean.bytes + shape.packed.bytes + shape.fft.bytes;
    stream = selected;

    FmcwFftPlanWorkspace& info = requirements.fft_plan;
    status = internal::processing_call(
        [&] {
          return fft_status(fft.prepare(shape.fft_length,
                                        shape.fft_batch,
                                        CUFFT_C2C,
                                        info.workspace_bytes,
                                        &info.estimate_bytes,
                                        &info.has_estimate));
        },
        "FMCW compact FFT planning failed");
    if (fft.planned())
      info.disposition = FmcwFftPlanDisposition::planned;
    else if (fft.created())
      info.disposition = FmcwFftPlanDisposition::created_unplanned;
    if (!is_ok(status)) return fail(status, std::move(owners));
    requirements.workspace_bytes = info.workspace_bytes;
    planned = true;
    return success();
  }

  Status FmcwFft::plan(const FmcwFftConfig& config,
                       const Stream& stream,
                       FmcwFftRequirements& output) noexcept {
    using namespace fmcw_detail;
    if (!state_) return last_status();
    Status status = state_->enter();
    if (!is_ok(status)) return status;
    FaultLatchGate lock{state_->latch};
    if (state_->planned || state_->fft.created() || state_->finished)
      return invalid("FMCW is already planned or finished");

    FmcwFftShape shape;
    status = describe_fmcw_fft(config, shape);
    if (is_ok(status)) status = internal::require_owning_stream(stream, stream.device_id());
    if (!is_ok(status)) return status;
    status = state_->plan_native(shape, stream);
    if (!is_ok(status)) return status;
    output = state_->requirements;
    return success();
  }

  // Validate every span, alias and device first; then bind the workspace and
  // stream to the plan and enqueue window normalization.
  Status FmcwFft::prepare(const FmcwFftView& writable_window,
                          const FmcwFftStorage& storage) noexcept {
    using namespace fmcw_detail;
    if (!state_) return last_status();
    Status status = state_->enter();
    if (!is_ok(status)) return status;
    FaultLatchGate lock{state_->latch};
    if (!state_->planned || state_->prepared || state_->finished)
      return invalid("FMCW is not open and planned for prepare");

    const FmcwFftShape& shape = state_->requirements.shape;
    if (!writable_window.valid() || writable_window.dtype() != DType::f32 ||
        !same_shape(writable_window.layout(), shape.window))
      return invalid("FMCW writable window differs from planned metadata");
    // Hamming writes every coefficient, so the target must not repeat addresses.
    if (shape.config.window_mode == FmcwWindowMode::default_hamming &&
        shape.config.window_length > 1 && writable_window.layout().strides[0] == 0)
      return invalid("FMCW default Hamming target must be injective");
    ReadSpan window_bounds;
    status = read_span(writable_window.backing(),
                       writable_window.layout(),
                       writable_window.origin_elements(),
                       window_bounds);
    std::array<Span, 4> bounds{};
    if (is_ok(status))
      status = storage_spans(shape,
                             storage,
                             state_->requirements.workspace_bytes,
                             state_->stream.device_id(),
                             bounds);
    if (is_ok(status) && writable_window.backing().device_id() != state_->stream.device_id())
      status = invalid("FMCW writable window device differs");
    if (is_ok(status))
      status = disjoint(
          std::array<Span, 5>{window_bounds.span, bounds[0], bounds[1], bounds[2], bounds[3]});
    if (!is_ok(status)) return status;

    StreamOwners owners;
    owners.stream = state_->stream;
    storage_owners(owners, writable_window, storage);
    status = state_->admit_and_register(owners);
    if (!is_ok(status)) return status;

    state_->storage = storage;
    state_->window = writable_window;
    status = State::fft_status(state_->fft.bind(state_->stream.handle(), storage.workspace.data()));
    if (!is_ok(status)) return state_->fail(status, std::move(owners));
    status = initialize_window(shape,
                               window_bounds.logical_origin,
                               writable_window.layout().strides[0],
                               writable_window.backing(),
                               storage.mean,
                               state_->stream.handle());
    if (!is_ok(status)) return state_->fail(status, std::move(owners));
    state_->prepared = true;
    return success();
  }

  Status FmcwFft::State::execute(StreamOwners owners,
                                 const FmcwFftView& input,
                                 const fmcw_detail::ReadSpan& input_bounds,
                                 const fmcw_detail::ReadSpan& window_bounds,
                                 Tensor& physical_output) noexcept {
    using namespace fmcw_detail;
    const FmcwFftShape& shape = requirements.shape;
    const Stream& stream = owners.stream;
    Status status = admit_and_register(owners);
    if (!is_ok(status)) return status;

    const auto* window = reinterpret_cast<const float*>(window_bounds.logical_origin);
    status = pack_input(shape,
                        kernel_input(input, input_bounds.logical_origin),
                        window,
                        this->window.layout().strides[0],
                        storage.packed,
                        stream.handle());
    if (!is_ok(status)) return fail(status, std::move(owners));
    return transform(std::move(owners), physical_output);
  }

  // cuFFT's forward transform is unnormalized, so divide by sqrt(F) in a
  // shared output pass. Doppler combines normalization and shift; Range transforms
  // straight into its output and normalizes exactly in place.
  Status FmcwFft::State::transform(StreamOwners owners, Tensor& physical_output) noexcept {
    using namespace fmcw_detail;
    const FmcwFftShape& shape = requirements.shape;
    const Stream& stream = owners.stream;
    const bool range = shape.config.mode == FmcwFftMode::range;
    Tensor& transformed = range ? physical_output : storage.fft;
    Status status =
        fft_status(fft.submit(storage.packed.data(), transformed.data(), CUFFT_FORWARD));
    if (!is_ok(status)) return fail(status, std::move(owners));
    status = finalize_fft(transformed, physical_output, shape.fft_length, !range, stream.handle());
    if (!is_ok(status)) return fail(status, std::move(owners));
    return success();
  }

  // Input and window may alias each other (both are read-only); no write
  // role may overlap either. result_view is set only after a successful enqueue.
  Status FmcwFft::apply(const FmcwFftView& input,
                        Tensor& physical_output,
                        Tensor& result_view,
                        const Stream& stream) noexcept {
    using namespace fmcw_detail;
    if (!state_) return last_status();
    Status status = state_->enter();
    if (!is_ok(status)) return status;
    FaultLatchGate lock{state_->latch};
    if (!state_->prepared || state_->finished) return invalid("FMCW is not open and prepared");

    const FmcwFftShape& shape = state_->requirements.shape;
    if (result_view.valid() || result_view.lease().valid())
      return invalid("FMCW result slot must be invalid and lease-free");
    if (!input.valid() || input.dtype() != shape.config.input_dtype ||
        !same_shape(input.layout(), shape.input))
      return invalid("FMCW input differs from planned actual metadata");
    ReadSpan input_bounds, window_bounds;
    Span output_bounds;
    std::array<Span, 4> bounds{};
    status = read_span(input.backing(), input.layout(), input.origin_elements(), input_bounds);
    if (is_ok(status))
      status = read_span(state_->window.backing(),
                         state_->window.layout(),
                         state_->window.origin_elements(),
                         window_bounds);
    if (is_ok(status))
      status = storage_spans(shape,
                             state_->storage,
                             state_->requirements.workspace_bytes,
                             state_->stream.device_id(),
                             bounds);
    if (is_ok(status))
      status = dense_role(physical_output,
                          DType::c64,
                          shape.physical_output,
                          state_->stream.device_id(),
                          output_bounds);
    if (is_ok(status) && input.backing().device_id() != state_->stream.device_id())
      status = invalid("FMCW input device differs");
    const std::array<Span, 5> writes{bounds[0], bounds[1], bounds[2], bounds[3], output_bounds};
    if (is_ok(status)) status = disjoint(writes);
    if (is_ok(status))
      for (const Span span : writes)
        if (internal::overlap(span, input_bounds.span) ||
            internal::overlap(span, window_bounds.span)) {
          status = invalid("FMCW write span overlaps an actual reader");
          break;
        }
    if (is_ok(status)) status = internal::require_owning_stream(stream, state_->stream.device_id());
    if (is_ok(status) && stream.handle() != state_->stream.handle())
      status = invalid("FMCW apply Stream differs from plan");
    if (!is_ok(status)) return status;

    Tensor candidate;
    status = physical_output.view({shape.result.shape.data(), shape.result.rank},
                                  {shape.result.strides.data(), shape.result.rank},
                                  0,
                                  candidate);
    if (!is_ok(status)) return status;

    StreamOwners owners;
    owners.stream = stream;
    storage_owners(owners, state_->window, state_->storage);
    owners.add(input.backing());
    owners.add(physical_output);
    status =
        state_->execute(std::move(owners), input, input_bounds, window_bounds, physical_output);
    if (!is_ok(status)) return status;
    result_view = std::move(candidate);
    return success();
  }

  Status FmcwFft::record_external_failure(Status status) noexcept {
    if (!state_) return last_status();
    if (is_ok(status)) return status;
    Status entered = state_->enter();
    if (!is_ok(entered)) return entered;
    FaultLatchGate lock{state_->latch};
    StreamOwners owners;
    owners.stream = state_->stream;
    fmcw_detail::storage_owners(owners, state_->window, state_->storage);
    return state_->fail(status, std::move(owners));
  }

  // Synchronize the stream, destroy the plan, then release the window,
  // storage and stream. Repeating finish after success is a no-op.
  Status FmcwFft::finish() noexcept {
    using namespace fmcw_detail;
    if (!state_) return last_status();
    Status status = state_->enter();
    if (!is_ok(status)) return status;
    FaultLatchGate lock{state_->latch};
    if (state_->finished) return success();
    if (!state_->planned) {
      state_->finished = true;
      return success();
    }

    StreamOwners owners;
    owners.stream = state_->stream;
    storage_owners(owners, state_->window, state_->storage);
    status = state_->admit(owners);
    if (!is_ok(status)) return status;
    status = state_->stream.synchronize();
    if (!is_ok(status)) return state_->fail(status, std::move(owners));
    status = State::fft_status(state_->fft.close());
    if (!is_ok(status)) return state_->fail(status, std::move(owners));

    state_->window = FmcwFftView{};
    state_->storage = FmcwFftStorage{};
    state_->stream.reset();
    state_->finished = true;
    return success();
  }
}  // namespace curf::dsp
