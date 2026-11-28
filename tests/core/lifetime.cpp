// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include <array>
#include <chrono>
#include <condition_variable>
#include <curf/core/stream_pool.hpp>
#include <curf/core/tensor.hpp>
#include <memory>
#include <mutex>
#include <utility>

#include "test_support.hpp"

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
                    "CUDA callback did not enter gate");
    }
    void open() noexcept {
      std::lock_guard lock(state_->mutex);
      state_->open = true;
      state_->condition.notify_all();
    }
    ~Gate() { open(); }
  };
  void pending_release(bool cancel) {
    using namespace curf;
    Stream producer, consumer;
    test::ok(Stream::create(0, producer));
    test::ok(Stream::create(0, consumer));
    MemoryPool pool;
    test::ok(MemoryPool::create({Device::cuda, 0, 256}, pool));
    AllocationLease lease;
    test::ok(pool.acquire(64, producer, lease));
    test::ok(lease.wait_ready(consumer));
    test::ok(lease.record_use(consumer));  // Deliberately register before later work.
    auto* address = lease.data();
    test::cuda_ok(cudaMemsetAsync(address, 0x31, 64, producer.handle()));
    test::ok(producer.synchronize());
    Gate consumer_gate;
    consumer_gate.enqueue(consumer);
    // Separate consumer work protects the allocation even after producer completion.
    test::cuda_ok(cudaMemsetAsync(address, 0x42, 64, consumer.handle()));
    if (cancel)
      lease.cancel();
    else
      lease.reset();
    test::ok(pool.collect());
    test::require(pool.stats().pending_bytes == 256, "release ignored pending GPU work");
    AllocationLease next;
    test::require(pool.acquire(64, producer, next).code == StatusCode::work_limit,
                  "pending allocation reused before either stream completed");
    test::ok(producer.synchronize());
    test::ok(pool.collect());
    test::require(pool.acquire(64, producer, next).code == StatusCode::work_limit,
                  "allocation reused before second stream completed");
    consumer_gate.open();
    test::ok(consumer.synchronize());
    test::ok(pool.collect());
    test::ok(pool.acquire(64, producer, next));
    test::require(next.data() == address, "completed allocation was not reused");
    next.reset();
    test::ok(pool.drain());
    const auto stats = pool.stats();
    test::require(stats.cuda_stats_valid && stats.cuda_reserved_bytes >= stats.cuda_used_bytes,
                  "CUDA backend accounting unavailable");
    test::ok(pool.trim());
    test::require(pool.stats().reserved_bytes == 0, "CUDA trim lost capacity accounting");
  }
  void delayed_producer() {
    using namespace curf;
    Stream stream;
    test::ok(Stream::create(0, stream));
    MemoryPool pool;
    test::ok(MemoryPool::create({Device::cuda, 0, 256}, pool));
    AllocationLease lease;
    test::ok(pool.acquire(64, stream, lease));
    auto* address = lease.data();
    Gate gate;
    gate.enqueue(stream);
    test::cuda_ok(cudaMemsetAsync(address, 1, 64, stream.handle()));
    lease.reset();
    test::ok(pool.collect());
    AllocationLease next;
    test::require(pool.acquire(64, stream, next).code == StatusCode::work_limit,
                  "producer allocation reused before queued write completed");
    gate.open();
    test::ok(stream.synchronize());
    test::ok(pool.collect());
    test::ok(pool.acquire(64, stream, next));
    test::require(next.data() == address, "producer storage not reused after completion");
    next.reset();
    test::ok(pool.drain());
  }
  void completion_before_release() {
    using namespace curf;
    Stream stream;
    test::ok(Stream::create(0, stream));
    MemoryPool pool;
    test::ok(MemoryPool::create({Device::cuda, 0, 256}, pool));
    Tensor tensor;
    test::ok(Tensor::allocate(pool, DType::f32, std::array<std::int64_t, 1>{8}, stream, tensor));
    TensorView boundary{};
    AllocationLease retained;
    test::ok(tensor.dense_view(boundary, retained));
    test::cuda_ok(cudaMemsetAsync(boundary.data, 0, 32, stream.handle()));
    test::ok(stream.synchronize());
    tensor.reset();
    test::ok(pool.collect());
    test::require(pool.stats().leased_bytes == 256, "completion released a retained consumer");
    AllocationLease next;
    test::require(pool.acquire(32, stream, next).code == StatusCode::work_limit,
                  "lease budget was not bounded");
    test::require(pool.drain().code == StatusCode::work_limit, "drain ignored retained lease");
    retained.reset();
    test::ok(pool.drain());
    test::ok(pool.acquire(32, stream, next));
    next.reset();
    test::ok(pool.drain());
  }
  void categories_and_teardown() {
    using namespace curf;
    Stream stream;
    test::ok(Stream::create(0, stream));
    for (auto device : {Device::host, Device::host_pinned, Device::cuda, Device::cuda_managed}) {
      MemoryPool pool;
      test::ok(MemoryPool::create(
          {device, device == Device::host || device == Device::host_pinned ? -1 : 0, 256},
          pool));
      AllocationLease lease;
      test::ok(pool.acquire(19, stream, lease));
      test::require(lease.requested_bytes() == 19 && lease.capacity_bytes() == 256,
                    "rounded capacity mismatch");
      test::require(reinterpret_cast<std::uintptr_t>(lease.data()) % 256 == 0,
                    "category alignment missed");
      test::ok(lease.record_use(stream));
      if (device == Device::cuda || device == Device::cuda_managed)
        test::cuda_ok(cudaMemsetAsync(lease.data(), 3, 19, stream.handle()));
      else
        static_cast<unsigned char*>(lease.data())[0] = 3;
      test::ok(pool.close());
      pool = MemoryPool{};  // A retained lease keeps the pool and backing memory alive.
      test::ok(lease.wait_ready(stream));
      test::ok(stream.synchronize());
      if (device != Device::cuda)
        test::require(static_cast<unsigned char*>(lease.data())[0] == 3,
                      "retained storage changed at pool close");
      lease.reset();
    }
    MemoryPool pool;
    test::require(
        MemoryPool::create({Device::cuda, -1, 256}, pool).code == StatusCode::invalid_argument,
        "invalid CUDA device accepted");
    test::require(
        MemoryPool::create({Device::cuda, 99, 256}, pool).code == StatusCode::invalid_argument,
        "masked-out CUDA device accepted");
    test::ok(MemoryPool::create({Device::cuda, 0, 256}, pool));
    AllocationLease lease;
    test::require(pool.acquire(16, lease).code == StatusCode::invalid_argument,
                  "default CUDA allocation stream accepted");
    test::ok(pool.acquire(128, stream, lease));
    test::require(lease.record_use(nullptr).code == StatusCode::invalid_argument,
                  "default consumer stream accepted");
    lease.reset();
    test::ok(pool.drain());
  }
  // A raw-handle use and a borrow on a stream under capture leave the capture valid: the
  // stream's device is not queried there, which some drivers refuse.
  void use_under_capture() {
    using namespace curf;
    Stream stream, consumer;
    test::ok(Stream::create(0, stream));
    test::ok(Stream::create(0, consumer));
    for (auto device : {Device::cuda, Device::host_pinned}) {
      MemoryPool pool;
      test::ok(MemoryPool::create({device, device == Device::cuda ? 0 : -1, 256}, pool));
      AllocationLease lease;
      test::ok(pool.acquire(64, stream, lease));
      test::cuda_ok(cudaStreamBeginCapture(consumer.handle(), cudaStreamCaptureModeThreadLocal));
      const Status used = lease.record_use(consumer.handle());
      Stream borrowed;
      const Status wrapped = Stream::borrow(consumer.handle(), 0, borrowed);
      cudaGraph_t graph = nullptr;
      const cudaError_t ended = cudaStreamEndCapture(consumer.handle(), &graph);
      if (graph) test::cuda_ok(cudaGraphDestroy(graph));
      test::ok(used);
      test::ok(wrapped);
      test::cuda_ok(ended);
      test::require(borrowed.device_id() == 0, "borrowed capturing stream lost its device");
      lease.reset();
      test::ok(pool.drain());
    }
  }
  void stream_pool_and_events() {
    using namespace curf;
    StreamPool pool;
    test::ok(StreamPool::create(0, 1, pool));
    StreamLease lease;
    test::ok(pool.acquire(lease));
    Stream stream = lease.stream();
    StreamLease copy = lease;
    Gate gate;
    gate.enqueue(stream);
    lease.cancel();
    test::require(pool.leased() == 1, "copied stream lease lost ownership");
    copy.reset();
    StreamLease next;
    test::require(pool.acquire(next).code == StatusCode::work_limit,
                  "stream reused before its tail completed");
    gate.open();
    test::ok(stream.synchronize());
    test::ok(pool.collect());
    test::ok(pool.acquire(next));
    test::require(next.stream().handle() == stream.handle(), "stream was not reused");
    next.reset();
    test::ok(stream.synchronize());
    test::ok(pool.collect());
    Event event;
    test::ok(Event::create(0, event));
    bool complete = true;
    test::require(event.query(complete).code == StatusCode::invalid_argument && !complete,
                  "unrecorded event reported completion");
    test::ok(event.record(stream));
    test::require(event.record(stream).code == StatusCode::invalid_argument,
                  "event snapshot was overwritten");
    Stream other;
    test::ok(Stream::create(0, other));
    test::ok(event.wait(other));
    test::ok(other.synchronize());
    test::ok(event.query(complete));
    test::require(complete, "event did not complete");
    Completion completion;
    test::ok(Completion::record(std::array<Stream, 2>{stream, other}, completion));
    test::ok(completion.synchronize());
    test::ok(completion.query(complete));
    test::require(complete, "completion failed");
  }
}  // namespace
int main() {
  return test::run([] {
    pending_release(false);
    pending_release(true);
    delayed_producer();
    completion_before_release();
    categories_and_teardown();
    use_under_capture();
    stream_pool_and_events();
  });
}
