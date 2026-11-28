// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "common/processing/retirement.hpp"

#include <atomic>
#include <cstdint>
#include <thread>

namespace curf::detail {
  namespace {

    /**
     * @brief Move cleanup from CUDA user-object callbacks to an ordinary host thread.
     * @details Only ready generations enter the queue. A live graph never makes the worker wait
     * for external graph destruction. The callback publishes an intrusive node and notifies an
     * atomic; it performs no allocation, CUDA call or mutex wait.
     */
    class RetirementQueue {
     public:
      RetirementQueue() : worker_([this] { run(); }) {}

      void push(DeferredRetirement* task) noexcept {
        auto* head = pending_.load(std::memory_order_relaxed);
        do {
          task->next = head;
        } while (!pending_.compare_exchange_weak(head,
                                                 task,
                                                 std::memory_order_release,
                                                 std::memory_order_relaxed));
        signal();
      }

      /// @brief Drain ready cleanup before MatX static teardown; never await a still-live graph.
      void stop() noexcept {
        stopping_.store(true, std::memory_order_release);
        signal();
        worker_.join();
      }

     private:
      void signal() noexcept {
        epoch_.fetch_add(1, std::memory_order_release);
        epoch_.notify_one();
      }

      void run() noexcept {
        for (;;) {
          const auto observed = epoch_.load(std::memory_order_acquire);
          auto* task = pending_.exchange(nullptr, std::memory_order_acquire);
          while (task) {
            auto* next = task->next;
            task->destroy(task->owner);
            task = next;
          }
          if (stopping_.load(std::memory_order_acquire)) {
            // Cleanup can publish more ready work while this snapshot is being drained. Stop only
            // at an empty queue. This does not wait for graphs whose callbacks have not arrived.
            if (!pending_.load(std::memory_order_acquire)) return;
          } else {
            epoch_.wait(observed, std::memory_order_acquire);
          }
        }
      }

      std::atomic<DeferredRetirement*> pending_{nullptr};
      std::atomic<std::uint64_t> epoch_{0};
      std::atomic<bool> stopping_{false};
      std::thread worker_;
    };

    /// @brief Keep callback bookkeeping valid even during late CUDA/process teardown.
    RetirementQueue& queue() {
      static auto* instance = new RetirementQueue;

      struct Shutdown {
        ~Shutdown() { instance->stop(); }
      };

      static Shutdown shutdown;
      return *instance;
    }

  }  // namespace

  void prepare_deferred_retirement() { static_cast<void>(queue()); }

  void enqueue_retirement(DeferredRetirement* task) noexcept { queue().push(task); }

}  // namespace curf::detail
