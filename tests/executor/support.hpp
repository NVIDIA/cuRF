// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <curf/contracts/validation.hpp>
#include <curf/simulator/runtime/executor.hpp>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>

namespace test {
  inline std::atomic<bool> gate_timeout{false};
  inline void require(bool value, const char* message) {
    if (!value) throw std::runtime_error(message);
  }
  inline void ok(curf::Status value) { require(curf::is_ok(value), value.message); }
  inline void cuda_ok(cudaError_t value) { ok(curf::cuda_status(value)); }
  template <class F>
  int run(F function) {
    try {
      function();
      require(!gate_timeout, "GPU gate callback timed out");
      return 0;
    } catch (const std::exception& error) {
      std::fprintf(stderr, "%s\n", error.what());
      return 1;
    }
  }
  template <class F>
  struct OnExit {
    F function;
    ~OnExit() { function(); }
  };
  template <class F>
  OnExit<F> on_exit(F function) {
    return {function};
  }
  class Gate {
    std::mutex mutex_;
    std::condition_variable condition_;
    bool entered_ = false, open_ = false;
    static void CUDART_CB callback(void* opaque) {
      auto& gate = *static_cast<Gate*>(opaque);
      std::unique_lock lock(gate.mutex_);
      gate.entered_ = true;
      gate.condition_.notify_all();
      if (!gate.condition_.wait_for(lock, std::chrono::seconds(10), [&] { return gate.open_; })) {
        gate_timeout = true;
        std::fputs("GPU gate callback timed out\n", stderr);
      }
    }

   public:
    curf::Status arm(cudaStream_t stream) noexcept {
      return curf::cuda_status(cudaLaunchHostFunc(stream, callback, this));
    }
    void wait() {
      std::unique_lock lock(mutex_);
      require(condition_.wait_for(lock, std::chrono::seconds(10), [&] { return entered_; }),
              "GPU gate did not start");
      require(!gate_timeout, "GPU gate callback timed out");
    }
    void open() noexcept {
      std::lock_guard lock(mutex_);
      open_ = true;
      condition_.notify_all();
    }
    ~Gate() { open(); }
  };
  inline void warm_callback(const curf::Stream& stream) {
    Gate gate;
    gate.open();
    ok(gate.arm(stream.handle()));
    ok(stream.synchronize());
  }
  inline void warm_default_callback() {
    Gate gate;
    gate.open();
    ok(gate.arm(nullptr));
    cuda_ok(cudaStreamSynchronize(nullptr));
  }
  inline curf::SignalBlock signal(curf::TensorView view, std::int64_t index) {
    curf::SignalBlock block{};
    auto& h = block.header;
    h.contract = curf::kSignalBlockId;
    h.block_index = static_cast<std::uint64_t>(index);
    h.domain = curf::Domain::fast_time;
    h.unit = curf::SampleUnit::sqrt_w;
    h.dtype = curf::DType::c64;
    h.n_ch = static_cast<std::int32_t>(view.shape[0]);
    h.n_win = static_cast<std::int32_t>(view.shape[1]);
    h.n_samp = static_cast<std::int32_t>(view.shape[2]);
    h.axis_step = 1;
    h.nesz_m2 = std::numeric_limits<double>::quiet_NaN();
    h.cal_constant = 1;
    h.phase_sgn = -1;
    block.data = view;
    return block;
  }
  inline curf::BlockHeader header(std::int64_t index) {
    curf::BlockHeader h{};
    h.contract = curf::kPulseBlockId;
    h.run_id = 7;
    h.block_index = index;
    h.window_begin = index;
    return h;
  }
  inline curf::ExecutorOptions options(std::size_t streams,
                                       const curf::Stream* external = nullptr) {
    curf::ExecutorOptions out;
    out.stream_capacity = streams;
    out.device_budget_bytes = 4096;
    out.host_budget_bytes = 4096;
    out.pinned_budget_bytes = 4096;
    out.external_streams = external;
    out.external_stream_count = external ? 1 : 0;
    return out;
  }
  inline void completed(curf::OneSlotExecutor& executor) {
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
    while (std::chrono::steady_clock::now() < deadline) {
      auto result = executor.poll();
      require(result.state != curf::StepState::failed, result.status.message);
      if (result.state == curf::StepState::completed) return;
      std::this_thread::yield();
    }
    require(false, "executor did not complete");
  }
  struct Owner {
    std::atomic<int> refs{1}, retains{0}, releases{0}, waits{0}, uses{0};
    bool fail_retain = false, fail_use = false, fail_wait = false;
    const char* error_text = nullptr;
    Gate* wait_gate = nullptr;
    void* wait_payload = nullptr;
    std::size_t wait_bytes = 0;
    curf::Status wait(cudaStream_t stream) noexcept {
      ++waits;
      if (!fail_wait) return curf::success();
      auto status = wait_gate->arm(stream);
      if (!curf::is_ok(status)) return status;
      status = curf::cuda_status(cudaMemsetAsync(wait_payload, 0, wait_bytes, stream));
      return curf::is_ok(status)
                 ? curf::failure(curf::StatusCode::io_error,
                                 error_text ? error_text : "injected wait after enqueue")
                 : status;
    }
    curf::ContractOwner handle() noexcept {
      return {this,
              [](void* p) noexcept {
                auto& o = *static_cast<Owner*>(p);
                ++o.retains;
                if (o.fail_retain)
                  return curf::failure(curf::StatusCode::out_of_memory,
                                       o.error_text ? o.error_text : "injected retain failure");
                ++o.refs;
                return curf::success();
              },
              [](void* p) noexcept {
                auto& o = *static_cast<Owner*>(p);
                ++o.releases;
                --o.refs;
              },
              [](void* p, cudaStream_t stream) noexcept {
                return static_cast<Owner*>(p)->wait(stream);
              },
              [](void* p, cudaStream_t) noexcept {
                auto& o = *static_cast<Owner*>(p);
                ++o.uses;
                return o.fail_use
                           ? curf::failure(curf::StatusCode::out_of_memory,
                                           o.error_text ? o.error_text : "injected use failure")
                           : curf::success();
              }};
    }
  };
  template <class T>
  curf::StageObject stage(T* object) {
    return {object, {nullptr, nullptr, [](void*, curf::IStage* p) noexcept { delete p; }}, {}};
  }
}  // namespace test
