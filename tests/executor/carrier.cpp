// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include <array>
#include <future>
#include <string>

#include "support.hpp"

using namespace curf;
namespace {
  struct SpectralOwner : test::Owner {
    Event readiness;
    Tensor cache;
    SpectralCurveDesc curve{CurveKind::constant, 0, 0, {}, 0, 0, 0};
    SpectralCurveStore store{&curve, 1, nullptr, 0};
    ContractOwner handle() noexcept {
      auto owner = test::Owner::handle();
      owner.wait_ready = [](void* p, cudaStream_t stream) noexcept {
        auto& state = *static_cast<SpectralOwner*>(p);
        ++state.waits;
        return cuda_status(cudaStreamWaitEvent(stream, state.readiness.handle(), 0));
      };
      // Test fixture keeps its base storage until explicit synchronization, so the
      // storage stays valid when registering a pending use fails.
      return owner;
    }
  };
  CarrierBatchHeader metadata() {
    CarrierBatchHeader h{};
    h.contract = kCarrierBatchId;
    h.n_tx = 1;
    h.n_ch = 1;
    h.n_carriers = 4;
    h.layout = CarrierLayout::static_c;
    h.amp_form = AmpForm::scalar_identity;
    h.freq_dep = FreqDep::component_curves;
    h.presence = kHasSpectralCurves;
    h.n_pol = 1;
    h.n_terms = 1;
    return h;
  }
  void reserve_submit_cancel() {
    test::Gate cache_gate, consumer_gate;
    Stream producer, cache_stream, consumer, unknown;
    test::ok(Stream::create(0, producer));
    test::ok(Stream::create(0, cache_stream));
    test::ok(Stream::create(0, consumer));
    test::ok(Stream::create(0, unknown));
    MemoryPool cache_pool;
    test::ok(MemoryPool::create({Device::cuda, 0, 256}, cache_pool));
    SpectralOwner owner;
    test::ok(Tensor::allocate(cache_pool,
                              DType::u8,
                              std::array<std::int64_t, 1>{4},
                              cache_stream,
                              owner.cache));
    test::ok(owner.cache.record_use(producer));
    test::ok(owner.cache.record_use(consumer));
    test::ok(Event::create(0, owner.readiness));
    test::ok(cache_gate.arm(cache_stream.handle()));
    test::cuda_ok(cudaMemsetAsync(owner.cache.data(), 9, 4, cache_stream.handle()));
    test::ok(owner.readiness.record(cache_stream));
    CarrierSink sink;
    auto unblock = test::on_exit([&] {
      cache_gate.open();
      consumer_gate.open();
    });
    auto header = metadata();
    CarrierCapacity capacity{header, DType::f32};
    CarrierSinkOptions options;
    options.device_budget_bytes = 4096;
    options.external_streams = &consumer;
    options.external_stream_count = 1;
    test::ok(sink.prepare(&capacity, 1, producer, options));
    ExecCtx context{producer.handle(), 0, nullptr, {}, {}, nullptr};
    header.block_index = 81;
    header.n_carriers = 2;
    SpectralCurveBinding binding{&owner.store, owner.handle()};
    CarrierReservation reservation{};
    owner.fail_retain = true;
    test::require(
        !is_ok(sink.reserve(header, binding, &reservation, context)) && reservation.token == 0,
        "failed reserve returned a live token");
    test::require(owner.refs == 1 && owner.releases == 0, "retain failure acquired a reference");
    owner.fail_retain = false;
    test::ok(sink.reserve(header, binding, &reservation, context));
    cache_gate.wait();
    const auto token = reservation.token;
    test::require(token != 0 && owner.refs == 2 && reservation.arrays.amplitude.shape[0] == 2,
                  "smaller reservation or owner was lost");
    CarrierReservation other{};
    test::require(sink.reserve(header, binding, &other, context).code == StatusCode::work_limit,
                  "live reservation was reused");
    auto bad = header;
    bad.mechanism_id = 9;
    test::require(!is_ok(sink.submit(bad, token, context)), "binding metadata was substituted");
    ExecCtx wrong = context;
    wrong.stream = unknown.handle();
    test::require(!is_ok(sink.cancel(token, wrong)), "unknown producer stream was accepted");
    test::cuda_ok(cudaMemsetAsync(reservation.arrays.amplitude.data,
                                  0x22,
                                  2 * sizeof(c64),
                                  producer.handle()));
    test::ok(sink.submit(header, token, context));
    test::require(
        !is_ok(sink.submit(header, token, context)) && !is_ok(sink.cancel(token, context)),
        "token terminated twice");
    CarrierLease lease;
    test::ok(sink.take(token, lease));
    test::require(lease.batch()->spectra == &owner.store, "reserved spectral store was replaced");
    test::require(!is_ok(lease.wait_ready(unknown)), "undeclared readiness stream was accepted");
    test::ok(lease.wait_ready(consumer));
    test::ok(lease.record_use(consumer));
    test::ok(consumer_gate.arm(consumer.handle()));
    test::cuda_ok(cudaMemsetAsync(lease.batch()->arrays.entry_pos.data,
                                  0x33,
                                  6 * sizeof(float),
                                  consumer.handle()));
    lease.reset();
    cache_gate.open();
    consumer_gate.wait();
    test::require(sink.reserve(header, binding, &other, context).code == StatusCode::work_limit &&
                      owner.refs == 2,
                  "submitted storage was reused before downstream completion");
    consumer_gate.open();
    test::ok(consumer.synchronize());
    test::ok(sink.poll());
    test::require(owner.refs == 1, "submitted spectral owner was not released");
    header.n_carriers = 0;
    test::ok(sink.reserve(header, binding, &other, context));
    test::require(other.token != token && other.arrays.amplitude.shape[0] == 0,
                  "empty reservation or unique token failed");
    test::ok(sink.cancel(other.token, context));
    test::require(
        !is_ok(sink.cancel(other.token, context)) && !is_ok(sink.submit(header, token, context)),
        "stale token was accepted");
    test::ok(producer.synchronize());
    test::ok(sink.drain());
    test::require(owner.refs == 1, "cancel lost spectral ownership");
  }
  void cancelled_pending_and_partial_setup() {
    test::Gate gate;
    Stream producer;
    test::ok(Stream::create(0, producer));
    test::Owner owner;
    SpectralCurveDesc curve{CurveKind::constant, 0, 0, {}, 0, 0, 0};
    SpectralCurveStore store{&curve, 1, nullptr, 0};
    auto h = metadata();
    CarrierCapacity capacity{h, DType::f32};
    CarrierSink sink;
    auto unblock = test::on_exit([&] { gate.open(); });
    test::ok(sink.prepare(&capacity, 1, producer, {0, 4096, nullptr, 0}));
    ExecCtx context{producer.handle(), 0, nullptr, {}, {}, nullptr};
    CarrierReservation reservation;
    test::ok(sink.reserve(h, {&store, owner.handle()}, &reservation, context));
    test::ok(gate.arm(producer.handle()));
    test::cuda_ok(
        cudaMemsetAsync(reservation.arrays.amplitude.data, 1, 4 * sizeof(c64), producer.handle()));
    test::ok(sink.cancel(reservation.token, context));
    gate.wait();
    test::ok(sink.poll());
    test::require(owner.refs == 2, "cancel released a pending producer owner");
    CarrierReservation next;
    test::require(
        sink.reserve(h, {&store, owner.handle()}, &next, context).code == StatusCode::work_limit,
        "cancel reused pending storage");
    gate.open();
    test::ok(sink.drain());
    test::require(owner.refs == 1, "cancel owner survived safe completion");
    CarrierSink small;
    test::require(
        small.prepare(&capacity, 1, producer, {0, 256, nullptr, 0}).code == StatusCode::work_limit,
        "partial carrier setup exceeded the budget");
  }
  void reservation_failure_after_enqueue() {
    for (bool fail_wait : {false, true}) {
      test::Gate gate;
      test::Owner owner;
      Stream producer;
      test::ok(Stream::create(0, producer));
      MemoryPool pool;
      test::ok(MemoryPool::create({Device::cuda, 0, 256}, pool));
      Tensor cache;
      test::ok(Tensor::allocate(pool, DType::u8, std::array<std::int64_t, 1>{4}, producer, cache));
      SpectralCurveDesc curve{CurveKind::constant, 0, 0, {}, 0, 0, 0};
      SpectralCurveStore store{&curve, 1, nullptr, 0};
      auto h = metadata();
      CarrierCapacity capacity{h, DType::f32};
      CarrierSink sink;
      auto unblock = test::on_exit([&] { gate.open(); });
      test::ok(sink.prepare(&capacity, 1, producer, {0, 4096, nullptr, 0}));
      owner.fail_use = !fail_wait;
      owner.fail_wait = fail_wait;
      owner.wait_gate = &gate;
      owner.wait_payload = cache.data();
      owner.wait_bytes = 4;
      if (!fail_wait) {
        test::ok(gate.arm(producer.handle()));
        test::cuda_ok(cudaMemsetAsync(cache.data(), 4, 4, producer.handle()));
      }
      ExecCtx context{producer.handle(), 0, nullptr, {}, {}, nullptr};
      CarrierReservation reservation;
      const auto status = sink.reserve(h, {&store, owner.handle()}, &reservation, context);
      const auto expected = fail_wait ? StatusCode::io_error : StatusCode::out_of_memory;
      test::require(status.code == expected && reservation.token == 0,
                    "failed carrier setup returned a live reservation");
      gate.wait();
      const auto before_refs = owner.refs.load();
      auto task = std::async(std::launch::async, [&] { return sink.drain(); });
      const auto pending = task.wait_for(std::chrono::milliseconds(30));
      const auto pending_refs = owner.refs.load();
      gate.open();
      const auto drained = task.get();
      test::require(before_refs == 2 && pending_refs == 2 && owner.refs == 1 &&
                        owner.retains == 1 && owner.releases == 1 &&
                        pending == std::future_status::timeout && drained.code == expected,
                    "failed carrier setup released its owner before producer completion");
    }
  }
  void readiness_failure_after_enqueue() {
    test::Gate gate;
    test::Owner owner;
    auto diagnostic = std::make_unique<std::string>("owner callback diagnostic storage");
    const auto original = reinterpret_cast<std::uintptr_t>(diagnostic->c_str());
    owner.error_text = diagnostic->c_str();
    Stream producer, consumer;
    test::ok(Stream::create(0, producer));
    test::ok(Stream::create(0, consumer));
    SpectralCurveDesc curve{CurveKind::constant, 0, 0, {}, 0, 0, 0};
    SpectralCurveStore store{&curve, 1, nullptr, 0};
    auto h = metadata();
    CarrierCapacity capacity{h, DType::f32};
    CarrierSink sink;
    auto unblock = test::on_exit([&] { gate.open(); });
    test::ok(sink.prepare(&capacity, 1, producer, {0, 4096, &consumer, 1}));
    ExecCtx context{producer.handle(), 0, nullptr, {}, {}, nullptr};
    CarrierReservation reservation;
    test::ok(sink.reserve(h, {&store, owner.handle()}, &reservation, context));
    test::ok(sink.submit(h, reservation.token, context));
    CarrierLease lease;
    test::ok(sink.take(reservation.token, lease));
    owner.fail_wait = true;
    owner.wait_gate = &gate;
    owner.wait_payload = lease.batch()->arrays.amplitude.data;
    owner.wait_bytes = 4 * sizeof(c64);
    const auto readiness_status = lease.wait_ready(consumer);
    test::require(readiness_status.code == StatusCode::io_error &&
                      reinterpret_cast<std::uintptr_t>(readiness_status.message) != original,
                  "carrier readiness callback failure was hidden");
    gate.wait();
    test::require(sink.poll().code == StatusCode::io_error,
                  "carrier readiness callback failure did not fault the sink");
    CarrierReservation other;
    test::require(
        sink.reserve(h, {&store, owner.handle()}, &other, context).code == StatusCode::io_error,
        "failed readiness allowed carrier reuse");
    lease.reset();
    auto task = std::async(std::launch::async, [&] { return sink.drain(); });
    const auto pending = task.wait_for(std::chrono::milliseconds(30));
    const auto refs = owner.refs.load();
    gate.open();
    auto status = task.get();
    diagnostic.reset();
    test::require(pending == std::future_status::timeout && refs == 2 &&
                      status.code == StatusCode::io_error && owner.refs == 1 &&
                      std::strlen(readiness_status.message) != 0,
                  "failed carrier readiness released queued consumer storage");
  }
  void undeclared_consumer_failure() {
    for (bool destroy_first : {false, true}) {
      test::Gate first, second;
      test::Owner owner;
      Stream producer, known, unknown1, unknown2;
      test::ok(Stream::create(0, producer));
      test::ok(Stream::create(0, known));
      test::ok(Stream::create(0, unknown1));
      test::ok(Stream::create(0, unknown2));
      SpectralCurveDesc curve{CurveKind::constant, 0, 0, {}, 0, 0, 0};
      SpectralCurveStore store{&curve, 1, nullptr, 0};
      auto h = metadata();
      CarrierCapacity capacity{h, DType::f32};
      auto sink = std::make_unique<CarrierSink>();
      auto unblock = test::on_exit([&] {
        first.open();
        second.open();
      });
      test::ok(sink->prepare(&capacity, 1, producer, {0, 4096, &known, 1}));
      ExecCtx context{producer.handle(), 0, nullptr, {}, {}, nullptr};
      CarrierReservation reservation;
      test::ok(sink->reserve(h, {&store, owner.handle()}, &reservation, context));
      test::ok(sink->submit(h, reservation.token, context));
      CarrierLease lease;
      test::ok(sink->take(reservation.token, lease));
      test::ok(lease.wait_ready(known));
      test::ok(known.synchronize());
      const auto bytes = sink->stats().reserved_bytes;
      if (destroy_first) sink.reset();
      auto* payload = lease.batch()->arrays.amplitude.data;
      test::ok(first.arm(unknown1.handle()));
      test::cuda_ok(cudaMemsetAsync(payload, 1, 4 * sizeof(c64), unknown1.handle()));
      test::require(!is_ok(lease.record_use(unknown1)), "undeclared consumer stream was accepted");
      test::ok(second.arm(unknown2.handle()));
      test::cuda_ok(cudaMemsetAsync(payload, 2, 4 * sizeof(c64), unknown2.handle()));
      test::require(lease.record_use(unknown2).code == StatusCode::invalid_argument,
                    "second undeclared carrier stream was accepted");
      first.wait();
      if (sink) {
        CarrierReservation other;
        test::require(sink->poll().code == StatusCode::invalid_argument &&
                          sink->reserve(h, {&store, owner.handle()}, &other, context).code ==
                              StatusCode::invalid_argument &&
                          sink->stats().reserved_bytes == bytes,
                      "unknown carrier consumer allowed normal reuse or capacity growth");
      }
      auto task = std::async(std::launch::async, [&] {
        lease.reset();
        return sink ? sink->drain() : success();
      });
      const auto pending = task.wait_for(std::chrono::milliseconds(30));
      const auto first_refs = owner.refs.load();
      first.open();
      second.wait();
      const auto second_pending = task.wait_for(std::chrono::milliseconds(30));
      const auto second_refs = owner.refs.load();
      second.open();
      auto status = task.get();
      test::require(pending == std::future_status::timeout &&
                        second_pending == std::future_status::timeout && first_refs == 2 &&
                        second_refs == 2 && owner.refs == 1 &&
                        (destroy_first || status.code == StatusCode::invalid_argument),
                    "unknown carrier storage was released before a safe device drain");
    }
  }
  void default_consumer_failure() {
    for (bool destroy_first : {false, true}) {
      test::Gate gate;
      test::Owner owner;
      Stream producer, known;
      test::ok(Stream::create(0, producer));
      test::ok(Stream::create(0, known));
      SpectralCurveDesc curve{CurveKind::constant, 0, 0, {}, 0, 0, 0};
      SpectralCurveStore store{&curve, 1, nullptr, 0};
      auto h = metadata();
      CarrierCapacity capacity{h, DType::f32};
      auto sink = std::make_unique<CarrierSink>();
      auto unblock = test::on_exit([&] { gate.open(); });
      test::ok(sink->prepare(&capacity, 1, producer, {0, 4096, &known, 1}));
      ExecCtx context{producer.handle(), 0, nullptr, {}, {}, nullptr};
      CarrierReservation reservation;
      test::ok(sink->reserve(h, {&store, owner.handle()}, &reservation, context));
      test::ok(sink->submit(h, reservation.token, context));
      CarrierLease lease;
      test::ok(sink->take(reservation.token, lease));
      test::ok(lease.wait_ready(known));
      test::ok(known.synchronize());
      const auto bytes = sink->stats().reserved_bytes;
      if (destroy_first) sink.reset();
      test::ok(gate.arm(nullptr));
      test::cuda_ok(
          cudaMemsetAsync(lease.batch()->arrays.amplitude.data, 3, 4 * sizeof(c64), nullptr));
      test::require(lease.record_use(Stream{}).code == StatusCode::invalid_argument,
                    "empty carrier consumer stream was accepted");
      gate.wait();
      if (sink) {
        CarrierReservation other;
        test::require(sink->poll().code == StatusCode::invalid_argument &&
                          sink->reserve(h, {&store, owner.handle()}, &other, context).code ==
                              StatusCode::invalid_argument &&
                          sink->stats().reserved_bytes == bytes,
                      "default carrier consumer allowed normal reuse or capacity growth");
      }
      auto task = std::async(std::launch::async, [&] {
        lease.reset();
        return sink ? sink->drain() : success();
      });
      const auto pending = task.wait_for(std::chrono::milliseconds(30));
      const auto refs = owner.refs.load();
      gate.open();
      auto status = task.get();
      test::require(pending == std::future_status::timeout && refs == 2 && owner.refs == 1 &&
                        (destroy_first || status.code == StatusCode::invalid_argument),
                    "default carrier storage was released before a safe device drain");
    }
  }
}  // namespace
int main() {
  return test::run([] {
    Stream warm;
    test::ok(Stream::create(0, warm));
    test::warm_callback(warm);
    test::warm_default_callback();
    reserve_submit_cancel();
    cancelled_pending_and_partial_setup();
    reservation_failure_after_enqueue();
    readiness_failure_after_enqueue();
    undeclared_consumer_failure();
    default_consumer_failure();
  });
}
