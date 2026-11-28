// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdlib>
#include <curf/core/allocator.hpp>
#include <future>
#include <memory>
#include <mutex>
#include <new>
#include <thread>
#include <utility>

#include "test_support.hpp"

// Replace the real allocation entry point only in this test executable. The failure is
// local to the calling thread and is disabled before teardown, CUDA callbacks or assertions.
namespace allocation_failure {
  thread_local int remaining = -1;
  thread_local int triggered = 0;
  class Scope {
   public:
    explicit Scope(int successful_allocations) noexcept {
      remaining = successful_allocations;
      triggered = 0;
    }
    ~Scope() noexcept { remaining = -1; }
  };
}  // namespace allocation_failure
void* operator new(std::size_t bytes) {
  if (allocation_failure::remaining == 0) {
    allocation_failure::remaining = -1;
    ++allocation_failure::triggered;
    throw std::bad_alloc();
  }
  if (allocation_failure::remaining > 0) --allocation_failure::remaining;
  if (void* pointer = std::malloc(bytes ? bytes : 1)) return pointer;
  throw std::bad_alloc();
}
void operator delete(void* pointer) noexcept { std::free(pointer); }
void operator delete(void* pointer, std::size_t) noexcept { std::free(pointer); }
void* operator new[](std::size_t bytes) { return ::operator new(bytes); }
void operator delete[](void* pointer) noexcept { ::operator delete(pointer); }
void operator delete[](void* pointer, std::size_t) noexcept { ::operator delete(pointer); }

namespace {
  class Gate {
    struct State {
      std::mutex mutex;
      std::condition_variable condition;
      bool entered = false;
      bool open = false;
    };
    std::shared_ptr<State> state_ = std::make_shared<State>();
    static void CUDART_CB callback(void* argument) {
      std::unique_ptr<std::shared_ptr<State>> owner(static_cast<std::shared_ptr<State>*>(argument));
      auto state = *owner;
      std::unique_lock lock(state->mutex);
      state->entered = true;
      state->condition.notify_all();
      state->condition.wait(lock, [&] { return state->open; });
    }

   public:
    void enqueue(const curf::Stream& stream) {
      auto owner = std::make_unique<std::shared_ptr<State>>(state_);
      test::cuda_ok(cudaLaunchHostFunc(stream.handle(), callback, owner.get()));
      owner.release();
      std::unique_lock lock(state_->mutex);
      test::require(state_->condition.wait_for(lock,
                                               std::chrono::seconds(10),
                                               [&] { return state_->entered; }),
                    "CUDA registration-failure callback did not enter its gate");
    }
    void open() noexcept {
      std::lock_guard lock(state_->mutex);
      state_->open = true;
      state_->condition.notify_all();
    }
    ~Gate() { open(); }
  };

  void failure_after_enqueue(int successful_allocations, bool raw) {
    using namespace curf;
    Stream producer, consumer;
    test::ok(Stream::create(0, producer));
    test::ok(Stream::create(0, consumer));
    MemoryPool pool;
    test::ok(MemoryPool::create({Device::cuda, 0, 256}, pool));
    AllocationLease lease;
    test::ok(pool.acquire(64, producer, lease));
    test::ok(producer.synchronize());
    // Warm up event creation before the scoped failure targets owner/vector metadata.
    Event warm;
    test::ok(Event::create(0, warm));
    warm.reset();
    Gate gate;
    gate.enqueue(consumer);
    test::cuda_ok(cudaMemsetAsync(lease.data(), 0x5a, 64, consumer.handle()));
    Status status;
    {
      allocation_failure::Scope failure(successful_allocations);
      status = raw ? lease.record_use(consumer.handle()) : lease.record_use(consumer);
    }
    test::require(allocation_failure::triggered == 1,
                  "the registration allocation failure was not injected");
    test::require(status.code == StatusCode::out_of_memory,
                  "registration failure did not return out_of_memory");
    const auto stats = pool.stats();
    test::require(stats.reserved_bytes == 256 && stats.quarantined_bytes == 256 &&
                      stats.live_allocations == 1 && stats.reusable_bytes == 0,
                  "registration failure did not quarantine and charge live storage");
    AllocationLease next;
    test::require(!is_ok(pool.acquire(64, producer, next)),
                  "registration failure permitted another reservation");
    lease.reset();
    test::require(!is_ok(pool.collect()) && pool.stats().quarantined_bytes == 256,
                  "last release made a failed registration reusable");
    test::ok(pool.close());
    if (!raw) consumer.reset();  // Only the allocation's fallback retains the owning stream.
    std::atomic<bool> entered = false;
    auto teardown = std::async(std::launch::async, [owner = std::move(pool), &entered]() mutable {
      entered.store(true, std::memory_order_release);
      owner = MemoryPool{};
    });
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
    while (!entered.load(std::memory_order_acquire) && std::chrono::steady_clock::now() < deadline)
      std::this_thread::yield();
    const bool started = entered.load(std::memory_order_acquire);
    const auto completion = teardown.wait_for(std::chrono::milliseconds(50));
    // Always unblock the callback before an assertion can destroy a waiting future.
    gate.open();
    teardown.get();
    test::require(started && completion == std::future_status::timeout,
                  "teardown freed storage before the failed consumer's queued work completed");
  }

  void multiple_failed_consumers_preserve_storage() {
    using namespace curf;
    Stream producer, first, second;
    test::ok(Stream::create(0, producer));
    test::ok(Stream::create(0, first));
    test::ok(Stream::create(0, second));
    MemoryPool pool;
    test::ok(MemoryPool::create({Device::cuda, 0, 256}, pool));
    AllocationLease lease;
    test::ok(pool.acquire(64, producer, lease));
    test::ok(producer.synchronize());
    void* pointer = lease.data();
    for (const auto& stream : {first, second}) {
      Status status;
      {
        allocation_failure::Scope failure(0);
        status = lease.record_use(stream);
      }
      test::require(status.code == StatusCode::out_of_memory && allocation_failure::triggered == 1,
                    "distinct consumer registration did not fail as injected");
    }
    lease.reset();
    test::require(!is_ok(pool.collect()) && pool.stats().quarantined_bytes == 256,
                  "multiple registration failures allowed reuse");
    pool = MemoryPool{};
    // Completion cannot be proved for an untracked consumer. Teardown must preserve storage,
    // even if these particular streams have no pending work. The process CUDA context owns
    // this intentionally quarantined test allocation until process exit.
    cudaPointerAttributes attributes{};
    test::cuda_ok(cudaPointerGetAttributes(&attributes, pointer));
    test::require(attributes.type == cudaMemoryTypeDevice,
                  "teardown freed storage with untracked consumers");
  }
}  // namespace
int main() {
  return test::run([] {
    failure_after_enqueue(0, false);  // Event owner allocation.
    failure_after_enqueue(1, false);  // Uses-vector growth after event owner allocation.
    failure_after_enqueue(0, true);   // Borrowed Stream owner allocation.
    multiple_failed_consumers_preserve_storage();
  });
}
