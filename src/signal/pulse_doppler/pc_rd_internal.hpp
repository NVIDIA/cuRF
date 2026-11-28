// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Private helpers shared by the PC and RD cores and their stages.
 *
 * Layout helpers check caller tensors against their leases and each other's
 * byte spans. Runtime helpers register tensor use
 * before waiting, wrap cuFFT plans with caller workspace and keep the first
 * fault together with every resource it may still touch.
 */
#pragma once
#include <cufft.h>
#include <sys/syscall.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <cstdint>
#include <curf/core/status.hpp>
#include <curf/core/stream_owners.hpp>
#include <curf_internal/cufft_status.hpp>
#include <curf_internal/native_stream.hpp>
#include <curf_internal/native_tensor.hpp>
#include <curf_internal/prepared_fft.hpp>
#include <curf_internal/processing_status.hpp>
#include <initializer_list>
#include <limits>
#include <new>
#include <pulse_doppler/pc_rd.hpp>
#include <utility>

namespace curf::dsp::pc_rd_detail {
  using internal::gpu_memory;
  constexpr unsigned kThreadsPerBlock = 256;

  // Smallest power of two >= length, refusing int64 overflow.
  inline Status next_power(std::int64_t length, std::int64_t& result) noexcept {
    if (length <= 0) return invalid("PC/RD FFT length must be positive");
    std::uint64_t power = 1;
    while (power < static_cast<std::uint64_t>(length)) {
      if (power > static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max()) / 2)
        return invalid("PC/RD FFT length overflows");
      power *= 2;
    }
    result = static_cast<std::int64_t>(power);
    return success();
  }

  inline Status fft_axes(std::int64_t length, std::int64_t batch) noexcept {
    if (length > std::numeric_limits<int>::max() || batch > std::numeric_limits<int>::max())
      return unsupported("PC/RD FFT length or batch exceeds cuFFT limits");
    return success();
  }

  // Describe a dense role; this never allocates storage.
  inline Status layout(DType dtype,
                       std::initializer_list<std::int64_t> shape,
                       TensorLayout& out) noexcept {
    return dense_layout(dtype, {shape.begin(), shape.size()}, out);
  }

  using Span = internal::ByteSpan;

  inline Status tensor_span(const Tensor& tensor, int device, Span& result) noexcept {
    if (!gpu_memory(tensor.device()) || device < 0 || tensor.device_id() != device)
      return invalid("PC/RD requires a CUDA or managed tensor on its device");
    return internal::native_tensor_span(tensor, dtype_size(tensor.dtype()), result);
  }

  // Require a private role with exactly the described dense layout.
  inline Status dense_role(const Tensor& tensor,
                           DType dtype,
                           const TensorLayout& wanted,
                           int device,
                           Span& result) noexcept {
    if (tensor.dtype() != dtype || tensor.layout().rank != wanted.rank || !tensor.dense())
      return invalid("PC/RD provided role dtype, rank or dense layout differs");
    if (tensor.layout().shape != wanted.shape) return invalid("PC/RD provided role shape differs");
    return tensor_span(tensor, device, result);
  }

  // Empty spans never overlap; checked nonempty endpoints cannot overflow.
  inline Status disjoint(std::span<const Span> bounds) noexcept {
    for (std::size_t i = 0; i < bounds.size(); ++i)
      for (std::size_t j = 0; j < i; ++j)
        if (internal::overlap(bounds[i], bounds[j])) return invalid("PC/RD active roles overlap");
    return success();
  }

  // Check the u8 cuFFT work area by its requested byte count.
  inline Status workspace(const Tensor& tensor,
                          std::size_t needed,
                          int device,
                          Span& result) noexcept {
    if (!tensor.valid()) {
      if (tensor.lease().valid()) return invalid("PC/RD invalid workspace retains a lease");
      if (needed)
        return failure(StatusCode::work_limit, "PC/RD workspace logical capacity is short");
      result = {};
      return success();
    }
    if (tensor.dtype() != DType::u8 || tensor.layout().rank != 1 || !tensor.dense())
      return invalid("PC/RD workspace must be dense rank1 u8");

    Span span{};
    const Status status = tensor_span(tensor, device, span);
    if (!is_ok(status)) return status;
    if (span.bytes < needed)
      return failure(StatusCode::work_limit, "PC/RD workspace logical capacity is short");
    result = span;
    return success();
  }

  // Require dense rank-three output backing with the exact FFT axes. A short
  // capacity is a work limit; any other shape difference is invalid.
  inline Status output_role(const Tensor& tensor,
                            DType dtype,
                            const TensorLayout& wanted,
                            int device,
                            Span& result) noexcept {
    if (tensor.dtype() != dtype || tensor.layout().rank != 3 || !tensor.dense())
      return invalid("PC/RD full output dtype, rank or dense layout differs");
    const Status status = tensor_span(tensor, device, result);
    if (!is_ok(status)) return status;
    if (tensor.layout().elements < wanted.elements)
      return failure(StatusCode::work_limit, "PC/RD provided output logical capacity is short");
    return tensor.layout().shape == wanted.shape ? success()
                                                 : invalid("PC/RD actual output shape differs");
  }

  // The result slot receives a view, not data. It must be a distinct, empty
  // Tensor so publishing into it cannot drop a live owner.
  inline Status empty_result(const Tensor& input,
                             const Tensor& full,
                             const Tensor& result) noexcept {
    if (&result == &input || &result == &full || result.valid() || result.lease().valid())
      return invalid("PC/RD result slot must be a distinct invalid lease-free Tensor");
    return success();
  }

  // Lifecycle, entry gate and first fault shared by both models. After a
  // fault, failed keeps the operation's owners. fault_owner is a borrowed
  // retirement record that is told about the fault.
  struct Control {
    Stream stream;
    bool planned = false, prepared = false;
    FaultLatch latch;
    StreamOwners failed;
    // Borrowed; a bound retirement record owns this payload and outlives it.
    void* fault_owner = nullptr;
    void (*publish_fault)(void*, Status) noexcept = nullptr;

    // Try once without blocking; a published fault wins over a busy refusal.
    Status enter() noexcept { return latch.enter("PC/RD host submission is busy"); }

    // Record only the first terminal failure, with this operation's owners.
    Status fail(Status status, StreamOwners owners = {}) noexcept {
      if (const Status* fault = latch.fault()) return *fault;
      failed = std::move(owners);
      if (publish_fault) publish_fault(fault_owner, status);
      return latch.publish(status);
    }

    // Refuse work during capture or on the wrong device. An active capture or
    // a wrong current device is returned for retry; any other error becomes
    // the first fault, kept with *owners when given.
    Status admit(const Stream& work_stream, StreamOwners* owners = nullptr) noexcept {
      bool active = false;
      Status status = internal::refuse_capture(work_stream, active);
      if (active) return status;
      if (!is_ok(status)) return fail(status, owners ? std::move(*owners) : StreamOwners{});
      status = internal::require_current_stream_device(work_stream);
      if (!is_ok(status))
        return status.code == StatusCode::invalid_argument
                   ? status
                   : fail(status, owners ? std::move(*owners) : StreamOwners{});
      return success();
    }

    Status close_producer() noexcept;
  };

  // Complete the producer's queued work only; a bound retirement record keeps
  // the storage alive for consumers afterward.
  inline Status Control::close_producer() noexcept {
    Status status = enter();
    if (!is_ok(status)) return status;
    FaultLatchGate lock{latch};
    status = admit(stream);
    if (!is_ok(status)) return status;
    status = stream.synchronize();
    return is_ok(status) ? status : fail(status);
  }

  struct Plan {
    detail::PreparedFftPlan fft;
    PcRdPlanWorkspace info{};
  };

  inline Status fft_status(detail::FftPlanResult result) noexcept {
    return internal::cufft_status(result.code, result.operation);
  }

  inline Status make_plan(Plan& plan, std::int64_t length, std::int64_t batch) noexcept {
    const Status status = internal::processing_call(
        [&] {
          return fft_status(plan.fft.prepare(length, batch, CUFFT_C2C, plan.info.workspace_bytes));
        },
        "PC/RD FFT planning failed");
    if (is_ok(status))
      plan.info.disposition = plan.fft.planned() ? PcRdPlanDisposition::planned
                                                 : PcRdPlanDisposition::created_unplanned;
    return status;
  }

  inline Status attach_plan(Plan& plan, const Tensor& workspace, const Stream& stream) noexcept {
    return fft_status(plan.fft.bind(stream.handle(), workspace.data()));
  }

  inline Status execute_plan(Plan& plan, void* input, void* output, int direction) noexcept {
    return fft_status(plan.fft.submit(input, output, direction));
  }

  inline Status destroy_plan(Plan& plan) noexcept { return fft_status(plan.fft.close()); }

  // Precondition: count is positive.
  inline unsigned blocks(std::size_t count) noexcept {
    return static_cast<unsigned>(
        std::min(count / kThreadsPerBlock + (count % kThreadsPerBlock != 0), std::size_t{65535}));
  }

  // Nonowning rank-three source [batch,pulse,sample] with element strides.
  // The host has checked its span.
  template <typename T>
  struct Input3 {
    const T* data;
    std::int64_t batches, pulses, samples;
    std::int64_t batch_stride, pulse_stride, sample_stride;

    __device__ T get(std::int64_t batch, std::int64_t pulse, std::int64_t sample) const {
      return data[batch * batch_stride + pulse * pulse_stride + sample * sample_stride];
    }
  };

  template <typename T>
  Input3<T> input3(const Tensor& tensor) noexcept {
    const TensorLayout& tensor_layout = tensor.layout();
    return {static_cast<const T*>(tensor.data()),
            tensor_layout.shape[0],
            tensor_layout.shape[1],
            tensor_layout.shape[2],
            tensor_layout.strides[0],
            tensor_layout.strides[1],
            tensor_layout.strides[2]};
  }
}  // namespace curf::dsp::pc_rd_detail

namespace curf::dsp {
  // Shared by the PcRdRetirement facade and its bound model (two references).
  // The payload is the model's State and holds no back link. A record whose
  // last reference drops before a clean drain is kept alive on purpose.
  struct PcRdRetirement::State {
    std::atomic<std::size_t> references{2};
    FaultLatch latch;
    bool uncertain = false, closed = false, drained = false, pools_bound = false;
    std::array<MemoryPool, 10> pools{};
    std::size_t pool_count = 0;
    pc_rd_detail::Control* control = nullptr;
    void* payload = nullptr;
    Status (*close_payload)(void*) noexcept = nullptr;
    Status (*clean_payload)(void*, State&) noexcept = nullptr;
    void (*delete_payload)(void*) noexcept = nullptr;

    // CPU-only; success does not mean the GPU has finished.
    Status status() const noexcept { return latch.status(); }

    // Keep the first fault and note whether CUDA state became uncertain.
    Status fail(Status value) noexcept {
      uncertain |= value.code == StatusCode::cuda_error;
      return latch.publish(value);
    }

    // Try once without blocking; a published fault wins over a busy refusal.
    Status enter() noexcept { return latch.enter("PC/RD retirement operation is busy"); }

    // Import any model fault before releasing the gate.
    void leave() noexcept {
      if (control)
        // fail() latches the fault, which later calls return.
        if (const Status* value = control->latch.fault()) static_cast<void>(fail(*value));
      latch.leave();
    }

    // Read the pools' CPU status only. Never collect or query CUDA, and do not
    // treat a healthy pool as proof that all consumers have finished.
    Status scan_pools() noexcept {
      Status observed = success();
      for (std::size_t i = 0; i < pool_count; ++i) {
        const Status value = pools[i].last_status();  // CPU only, never stats().
        uncertain |= value.code == StatusCode::cuda_error;
        if (is_ok(observed) && !is_ok(value)) observed = value;
      }
      return is_ok(observed) ? status() : fail(observed);
    }

    // Write one fixed line to stderr without allocating; preserve errno.
    static void report_retained() noexcept {
      constexpr char message[] = "cuRF: PC/RD retirement was not drained; real state retained\n";
      const int saved_errno = errno;
      (void)::syscall(SYS_write, STDERR_FILENO, message, sizeof(message) - 1);
      errno = saved_errno;
    }

    // Drop one reference. Delete only a cleanly drained record; otherwise
    // keep the record, payload and owners alive.
    void release() noexcept {
      if (references.fetch_sub(1, std::memory_order_acq_rel) != 1) return;
      if (drained && is_ok(status()))
        delete this;
      else
        report_retained();
    }
  };
}  // namespace curf::dsp

namespace curf::dsp::pc_rd_detail {
  // Scoped entry into an optional retirement record, including a pool scan.
  template <typename Record>
  struct RetirementGate {
    Record* record;
    bool acquired = false;

    // A null record means the model has no retirement record.
    explicit RetirementGate(Record* value) noexcept : record(value) {}

    // The destructor leaves even when the pool scan fails.
    Status enter() noexcept {
      if (!record) return success();
      const Status status = record->enter();
      acquired = is_ok(status);
      return acquired ? record->scan_pools() : status;
    }

    ~RetirementGate() noexcept {
      if (acquired) record->leave();
    }
  };

  // Hand a new model State to its retirement record: the record closes,
  // cleans and deletes it, and the model reports faults to the record.
  // Record is PcRdRetirement::State, deduced because that type is private.
  template <typename Record, typename Payload>
  void attach_retirement(Record* record, Payload* payload) noexcept {
    record->payload = payload;
    record->control = payload;
    payload->fault_owner = record;
    payload->publish_fault = [](void* owner, Status value) noexcept {
      (void)static_cast<Record*>(owner)->fail(value);
    };
    record->close_payload = [](void* value) noexcept {
      return static_cast<Payload*>(value)->close_producer();
    };
    record->clean_payload = [](void* value, Record& owner) noexcept {
      return static_cast<Payload*>(value)->clean(owner);
    };
    record->delete_payload = [](void* value) noexcept { delete static_cast<Payload*>(value); };
  }
}  // namespace curf::dsp::pc_rd_detail
