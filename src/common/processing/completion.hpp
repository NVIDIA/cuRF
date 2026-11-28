// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <new>
#include <thread>

#include "common/processing/cuda_tensor.hpp"

namespace curf::detail {
  /// @brief Track the last submitted resource use; uncertain completion prevents safe retirement.
  struct Completion {
    cudaEvent_t event{};
    bool recorded = false, poisoned = false;
    cudaStream_t recorded_stream{};
    std::thread::id recorded_thread;

    /// @brief Check a static same-stream prerequisite without querying CUDA during capture.
    /// The caller must complete the successful eager warm-up before beginning capture.
    bool ordered_on(cudaStream_t stream) const noexcept {
      return recorded && !poisoned && recorded_stream == stream &&
             (stream != cudaStreamPerThread || recorded_thread == std::this_thread::get_id());
    }

    /// @brief Recover a lost event only when the same live caller stream proves all uses complete.
    void recover_on(cudaStream_t stream) {
      if (!poisoned || recorded_stream != stream ||
          (stream == cudaStreamPerThread && recorded_thread != std::this_thread::get_id()))
        return;
      const auto status = cudaStreamQuery(stream);
      if (status == cudaErrorNotReady) return;
      cuda_check(status);
      poisoned = false;
      recorded = false;
    }

    /// @brief Create an untimed dependency event in the current context.
    Completion() { cuda_check(cudaEventCreateWithFlags(&event, cudaEventDisableTiming)); }

    ~Completion() {
      if (event) {
        static_cast<void>(cudaEventDestroy(event));
      }
    }

    Completion(const Completion&) = delete;
    Completion& operator=(const Completion&) = delete;

    /// @brief Query completion without blocking; a poisoned record is never considered ready.
    bool ready() const {
      if (poisoned) {
        return false;
      }
      if (!recorded) {
        return true;
      }
      const auto status = cudaEventQuery(event);
      if (status == cudaErrorNotReady) {
        return false;
      }
      cuda_check(status);
      return true;
    }

    /// @brief Order reuse on the GPU, keeping the submitting host thread asynchronous.
    void wait(cudaStream_t stream) const {
      if (poisoned) {
        throw std::bad_alloc();
      }
      if (recorded) {
        cuda_check(cudaStreamWaitEvent(stream, event, 0));
      }
    }

    /// @brief Record the latest use and propagate any observed recording failure.
    void record(cudaStream_t stream) {
      const auto result = cudaEventRecord(event, stream);
      poisoned = result != cudaSuccess;
      recorded = true;
      recorded_stream = stream;
      recorded_thread = std::this_thread::get_id();
      cuda_check(result);
    }

    /// @brief Guard partially submitted work during unwinding without throwing again.
    void record_nothrow(cudaStream_t stream) noexcept {
      poisoned = cudaEventRecord(event, stream) != cudaSuccess;
      recorded = true;
      recorded_stream = stream;
      recorded_thread = std::this_thread::get_id();
    }

    /// @brief Perform the conservative completion check needed by destructors.
    bool ready_nothrow() noexcept {
      return !poisoned && (!recorded || cudaEventQuery(event) == cudaSuccess);
    }

    /// @brief Wait only during teardown when completion tracking remains usable.
    void drain() noexcept {
      if (!poisoned && recorded) {
        static_cast<void>(cudaEventSynchronize(event));
      }
    }
  };
}  // namespace curf::detail
