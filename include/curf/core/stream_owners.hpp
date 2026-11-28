// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Owner groups and a first-fault latch for models that queue GPU work.
 *
 * A StreamOwners group holds copies of the tensors one operation uses and its
 * stream, so a failed call can keep them alive while queued work may still
 * read them. A FaultLatch keeps a model's first terminal fault and the gate
 * that admits one host submission at a time. Header only.
 */
#pragma once

#include <array>
#include <atomic>
#include <cstddef>
#include <curf/core/completion.hpp>
#include <curf/core/status.hpp>
#include <curf/core/tensor.hpp>

namespace curf {
  /** Copies of the tensors one operation uses and the stream it runs on. */
  struct StreamOwners {
    static constexpr std::size_t kCapacity = 10;  ///< Most tensors one group holds.

    std::array<Tensor, kCapacity> tensors{};  ///< The first `count` entries are in use.
    std::size_t count = 0;
    Stream stream;  ///< Stream the operation runs on; register_and_wait records uses on it.

    /** Keeps a valid tensor, including an empty one. Callers add at most `kCapacity`. */
    void add(const Tensor& tensor) noexcept {
      if (tensor.valid()) tensors[count++] = tensor;
    }
  };

  /**
   * Record every nonempty tensor's use on the stream before any readiness
   * wait, so a failure midway still leaves the earlier uses registered; after
   * a failure the caller keeps the whole group. An empty tensor is skipped: no
   * work touches it, and a zero-byte allocation has no lease to register. The
   * caller still orders the producers of the content.
   */
  inline Status register_and_wait(const StreamOwners& owners) noexcept {
    for (std::size_t i = 0; i < owners.count; ++i) {
      if (!owners.tensors[i].layout().elements) continue;
      const Status status = owners.tensors[i].record_use(owners.stream);
      if (!is_ok(status)) return status;
    }
    for (std::size_t i = 0; i < owners.count; ++i) {
      if (!owners.tensors[i].layout().elements) continue;
      const Status status = owners.tensors[i].wait_ready(owners.stream);
      if (!is_ok(status)) return status;
    }
    return success();
  }

  /**
   * A model's first terminal fault and the nonblocking gate for its host
   * submissions. Once a fault is published every later entry returns it.
   * Publication uses release and every read acquire, so a thread that sees
   * the fault pointer also sees the Status.
   */
  class FaultLatch {
   public:
    /** The published fault, or null. CPU only. */
    const Status* fault() const noexcept { return published_.load(std::memory_order_acquire); }

    /** The published fault, or success. */
    Status status() const noexcept {
      const Status* value = fault();
      return value ? *value : success();
    }

    /**
     * Takes the gate once without blocking. A published fault wins over a busy
     * gate, which returns work_limit with busy_message (static text).
     */
    Status enter(const char* busy_message) noexcept {
      if (const Status* value = fault()) return *value;
      if (gate_.test_and_set(std::memory_order_acquire)) {
        if (const Status* value = fault()) return *value;
        return failure(StatusCode::work_limit, busy_message);
      }
      if (const Status* value = fault()) {
        gate_.clear(std::memory_order_release);
        return *value;
      }
      return success();
    }

    /** Releases the gate taken by a successful enter(). */
    void leave() noexcept { gate_.clear(std::memory_order_release); }

    /**
     * Publishes `value` as the first fault and returns it. Once a fault is
     * published, returns that fault instead. The stored Status is written
     * without a lock, so callers serialize publications.
     */
    Status publish(Status value) noexcept {
      if (const Status* previous = fault()) return *previous;
      first_ = value;
      published_.store(&first_, std::memory_order_release);
      return first_;
    }

   private:
    std::atomic_flag gate_ = ATOMIC_FLAG_INIT;
    Status first_ = success();
    std::atomic<const Status*> published_{nullptr};
  };

  /** Releases a FaultLatch gate when the scope ends; create it after enter() succeeds. */
  class FaultLatchGate {
   public:
    /** Borrows `latch`, which must outlive the gate. */
    explicit FaultLatchGate(FaultLatch& latch) noexcept : latch_(latch) {}
    ~FaultLatchGate() noexcept { latch_.leave(); }
    FaultLatchGate(const FaultLatchGate&) = delete;
    FaultLatchGate& operator=(const FaultLatchGate&) = delete;

   private:
    FaultLatch& latch_;
  };
}  // namespace curf
