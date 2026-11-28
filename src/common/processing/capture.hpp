// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#ifndef CURF_SRC_DETAIL_COMMON_CAPTURE_HPP_
#define CURF_SRC_DETAIL_COMMON_CAPTURE_HPP_

#include <cuda_runtime_api.h>

#include <atomic>
#include <cstdint>
#include <memory>
#include <utility>

#include "common/processing/cuda_tensor.hpp"
#include "common/processing/retirement.hpp"

namespace curf::detail {
  /** @brief Identify a live stream capture; all numerical parameters remain fixed in its nodes. */
  struct CaptureInfo {
    cudaGraph_t graph = nullptr;
    unsigned long long identity = 0;  // NOLINT(runtime/int): CUDA's capture-ID representation.

    bool active() const noexcept { return graph != nullptr; }
  };

  /// @brief Query the actual capture graph without creating a CUDA resource or submitting work.
  inline CaptureInfo capture_info(cudaStream_t stream) {
    CaptureInfo info;
    cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
    cuda_check(cudaStreamGetCaptureInfo(stream, &status, &info.identity, &info.graph));
    if (status == cudaStreamCaptureStatusInvalidated)
      unsupported("The CUDA capture is invalidated; discard it before further processing");
    if (status == cudaStreamCaptureStatusNone) info.graph = nullptr;
    return info;
  }

  /**
   * @brief Retain a private resource generation until every graph/executable/clone retires.
   * @details The CUDA callback only updates host bookkeeping; it never calls CUDA or frees GPU
   * resources. An explicit close, owning cache or deferred host task performs CUDA cleanup.
   */
  class CaptureReference {
   public:
    /// @brief Test whether CUDA still retains this resource generation, including idle graphs.
    bool live() const noexcept { return state_->count.load() != 0; }

    /// @brief Await callback acknowledgement after the caller retires every external graph
    /// reference.
    void wait() const noexcept {
      auto value = state_->count.load();
      while (value != 0) {
        state_->count.wait(value);
        value = state_->count.load();
      }
    }

    /// @brief Relinquish the owner without waiting for an unfinished or externally owned graph.
    /// Sequential consistency closes the race between the final callback and this handoff.
    void defer(DeferredRetirement* task) noexcept {
      state_->deferred.store(task);
      if (state_->count.load() == 0) enqueue_deferred(*state_);
    }

    /// @brief Allow repeated uses within one capture, never rebinding another live graph's plan.
    bool belongs_to(const CaptureInfo& capture) const noexcept {
      return live() && identity_ == capture.identity;
    }

    /// @brief Attach one host-only lifetime token to the capture graph, inherited by its clones.
    void retain(const CaptureInfo& capture) {
      if (belongs_to(capture)) return;
      if (live()) unsupported("A different live capture owns this resource generation");
      // A callback can still be returning after publishing count=0. Give the next generation
      // separate bookkeeping so that old callback cannot consume its eventual cleanup task.
      auto generation = std::make_shared<State>();
      auto payload = std::make_unique<Payload>(generation);
      state_ = std::move(generation);
      state_->count.fetch_add(1);
      cudaUserObject_t object{};
      const auto created =
          cudaUserObjectCreate(&object, payload.get(), release, 1, cudaUserObjectNoDestructorSync);
      if (created != cudaSuccess) {
        state_->count.fetch_sub(1);
        cuda_check(created);
      }
      // CUDA owns the callback payload even if graph attachment fails below.
      static_cast<void>(payload.release());
      const auto retained =
          cudaGraphRetainUserObject(capture.graph, object, 1, cudaGraphUserObjectMove);
      if (retained != cudaSuccess) {
        static_cast<void>(cudaUserObjectRelease(object, 1));
        cuda_check(retained);
      }
      identity_ = capture.identity;
    }

   private:
    struct State {
      std::atomic<unsigned> count{0};
      std::atomic<DeferredRetirement*> deferred{nullptr};
    };

    struct Payload {
      explicit Payload(std::shared_ptr<State> value) : state(std::move(value)) {}

      std::shared_ptr<State> state;
    };

    static void enqueue_deferred(State& state) noexcept {
      if (auto* task = state.deferred.exchange(nullptr)) enqueue_retirement(task);
    }

    /// @brief Signal retirement from CUDA's callback thread without CUDA calls or blocking.
    static void CUDART_CB release(void* value) {
      std::unique_ptr<Payload> payload(static_cast<Payload*>(value));
      if (payload->state->count.fetch_sub(1) == 1) enqueue_deferred(*payload->state);
      payload->state->count.notify_all();
    }

    std::shared_ptr<State> state_ = std::make_shared<State>();
    unsigned long long identity_ = 0;  // NOLINT(runtime/int): match the CUDA capture identity.
  };
}  // namespace curf::detail
#endif  // CURF_SRC_DETAIL_COMMON_CAPTURE_HPP_
