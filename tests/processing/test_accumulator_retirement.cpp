// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <cuda_runtime_api.h>
#include <dlfcn.h>

#include <array>
#include <atomic>
#include <chrono>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <thread>

#include "curf/signal/accumulator.hpp"
#include "tests/processing/sar_test_support.hpp"

namespace {
  using curf_test::Buffer;
  using curf_test::check;
  using curf_test::require;
  using Owner = curf::signal::BackprojectionAccumulator<float>;
  using Backend = curf::signal::BackprojectionBackend;

  std::atomic<bool> watch{false};
  std::array<std::atomic<void*>, 2> allocations{};
  std::array<std::atomic<bool>, 2> freed{};
  std::atomic<bool> pause_free{false}, entered_free{false}, proceed_free{false};

  /// @brief Observe real allocation retirement without exposing private library state.
  template <typename Function>
  Function original(const char* name) {
    auto result = reinterpret_cast<Function>(dlsym(RTLD_NEXT, name));
    if (!result) throw std::runtime_error("Cannot resolve CUDA retirement observation target");
    return result;
  }

  struct Graph {
    cudaGraph_t graph{};
    cudaGraphExec_t executable{};

    ~Graph() {
      if (executable) static_cast<void>(cudaGraphExecDestroy(executable));
      if (graph) static_cast<void>(cudaGraphDestroy(graph));
    }

    void retire() {
      if (executable) check(cudaGraphExecDestroy(executable));
      if (graph) check(cudaGraphDestroy(graph));
      executable = nullptr;
      graph = nullptr;
    }
  };

  /// @brief Discard unfinished recording on unexpected test failures before payload teardown.
  struct Capture {
    cudaStream_t stream;
    cudaStreamCaptureMode mode = cudaStreamCaptureModeThreadLocal;
    bool active = false;

    ~Capture() {
      if (active) {
        cudaGraph_t discarded{};
        static_cast<void>(cudaStreamEndCapture(stream, &discarded));
        if (discarded) static_cast<void>(cudaGraphDestroy(discarded));
      }
    }

    void begin() {
      check(cudaStreamBeginCapture(stream, mode));
      active = true;
    }

    void end(Graph& graph) {
      const auto status = cudaStreamEndCapture(stream, &graph.graph);
      active = false;
      check(status);
    }
  };

  struct Gate {
    std::atomic<bool> open{false};

    ~Gate() { release(); }

    void release() {
      open = true;
      open.notify_all();
    }
  };

  struct ApplicationException {};

  /// @brief Gate the ordinary cleanup thread, never a CUDA user-object callback.
  struct FreePause {
    FreePause() {
      entered_free = false;
      proceed_free = false;
      pause_free = true;
    }

    ~FreePause() { release(); }

    void release() {
      pause_free = false;
      proceed_free = true;
      proceed_free.notify_all();
    }
  };

  /// @brief Require actual image/point frees, not merely successful graph destruction.
  void await_cleanup(bool points) {
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
    while (!freed[0].load() || (points && !freed[1].load())) {
      require(std::chrono::steady_clock::now() < deadline, "Deferred accumulator storage leaked");
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
  }

  struct RetirementScenario {
    bool points = false;
    bool unwind = false;
    bool pending = false;
    bool cloned = false;
    bool unused = false;
    cudaStreamCaptureMode mode = cudaStreamCaptureModeThreadLocal;
    int previous_captures = 0;
    bool two_leg = false;
  };

  /// @brief Unwind inside capture or destroy before an idle graph, then replay the retained owner.
  void graph_outlives_owner(cudaStream_t stream, RetirementScenario scenario) {
    const auto [points, unwind, pending, cloned, unused, mode, previous_captures, two_leg] =
        scenario;
    Buffer<std::complex<float>> profiles(5), image(1);
    Buffer<double> positions(3), references(3), coordinates(3);
    for (int bin = 0; bin < 5; ++bin) profiles[bin] = {1, 0};
    positions[2] = 10;
    const auto input = curf_test::matrix(profiles, 1, 5, 5, 1);
    const auto output = curf_test::matrix(image, 1, 1, 1, 1);
    const auto trajectory = curf_test::matrix(positions, 1, 3, 3, 1);
    const curf::TensorInput rx(two_leg ? &trajectory.dl_tensor() : nullptr);
    const auto reference = curf_test::matrix(references, 1, 3, 3, 1);
    const auto lattice = curf::make_tensor_descriptor(coordinates.data,
                                                      std::array<std::int64_t, 3>{1, 1, 3},
                                                      DLDevice{kDLCUDAManaged, 0});
    const auto frame = curf_test::frame();
    const curf::coordinates::ImageGrid grid(frame, {0, 0, 0}, {1, 0, 0}, {0, 1, 0}, 1, 1);
    Graph graph, clone;
    for (int slot = 0; slot < 2; ++slot) {
      allocations[slot] = nullptr;
      freed[slot] = false;
    }
    Gate gate;
    Capture capture{stream, mode};
    try {
      watch = true;
      const curf::signal::BackprojectionConfig config{
          two_leg ? curf::signal::BackprojectionModel::explicit_tx_rx
                  : curf::signal::BackprojectionModel::effective_center,
          Backend::direct_fp64};
      auto owner = points ? std::make_unique<Owner>(lattice.dl_tensor(), frame, config, stream)
                          : std::make_unique<Owner>(grid, config, stream);
      watch = false;
      require(allocations[0].load() && (!points || allocations[1].load()),
              "Failed to observe retained numerical allocations");
      owner->add_pulses(input.dl_tensor(),
                        trajectory.dl_tensor(),
                        rx,
                        reference.dl_tensor(),
                        1,
                        -2,
                        1e6,
                        stream);
      // Checked two-leg adds use no allocation nodes, so a clone can replay the add itself.
      const bool record_add = !cloned || two_leg;
      if (record_add) owner->reset(stream);
      owner->copy_image(output.dl_tensor(), stream);
      check(cudaStreamSynchronize(stream));
      for (int repeat = 0; repeat < previous_captures; ++repeat) {
        Graph previous;
        Capture earlier{stream, mode};
        earlier.begin();
        owner->copy_image(output.dl_tensor(), stream);
        earlier.end(previous);
        check(cudaGraphInstantiate(&previous.executable, previous.graph, 0));
        check(cudaGraphLaunch(previous.executable, stream));
        check(cudaStreamSynchronize(stream));
        previous.retire();
        owner->wait_for_graph_retirement();
      }
      capture.begin();
      if (two_leg && cloned) {
        auto alias = output.dl_tensor();
        alias.data = allocations[0].load();
        alias.device = {kDLCUDA, alias.device.device_id};
        require(curf_backprojection_accumulator_copy_image(owner->native_handle(),
                                                           &alias,
                                                           stream,
                                                           nullptr) == CURF_ERROR_INVALID_ARGUMENT,
                "Captured snapshot accepted an alias of the retained image");
        require(!(owner->info().flags & CURF_ACCUMULATOR_CAPTURE_REFERENCES),
                "Rejected alias snapshot pinned the accumulator");
      }
      if (!unused) {
        if (record_add)
          owner->add_pulses(input.dl_tensor(),
                            trajectory.dl_tensor(),
                            rx,
                            reference.dl_tensor(),
                            1,
                            -2,
                            1e6,
                            stream);
        owner->copy_image(output.dl_tensor(), stream);
      }
      if (unwind) throw ApplicationException{};
      capture.end(graph);
      if (cloned) check(cudaGraphClone(&clone.graph, graph.graph));
      if (pending) {
        check(cudaGraphInstantiate(&graph.executable, graph.graph, 0));
        check(cudaLaunchHostFunc(
            stream,
            [](void* value) {
              auto& open = static_cast<Gate*>(value)->open;
              while (!open.load()) open.wait(false);
            },
            &gate));
        check(cudaGraphLaunch(graph.executable, stream));
      }
      // The graph was declared first, so the owner leaves scope before the graph.
    } catch (const ApplicationException&) {
      watch = false;
      if (!unwind) throw;
      capture.end(graph);
    }
    require(unused || (!freed[0].load() && (!points || !freed[1].load())),
            "A live graph lost its retained numerical storage");
    if (cloned) {
      graph.retire();
      require(!freed[0].load(), "A live clone lost the retained image");
      check(cudaGraphInstantiate(&clone.executable, clone.graph, 0));
      check(cudaGraphLaunch(clone.executable, stream));
    } else if (pending) {
      graph.retire();
      require(!freed[0].load(), "An outstanding launch lost the retained image");
      gate.release();
    } else {
      check(cudaGraphInstantiate(&graph.executable, graph.graph, 0));
      check(cudaGraphLaunch(graph.executable, stream));
    }
    check(cudaStreamSynchronize(stream));
    require(std::abs(image[0] - std::complex<float>{unused ? 0.0F : 1.0F, 0}) < 1e-6F,
            "Replay after owner destruction changed pulse contributions");
    graph.retire();
    clone.retire();
    await_cleanup(points);
  }

  /// @brief The owned event survives its completed stream; cleanup never queries a stale handle.
  void destroyed_stream() {
    cudaStream_t stream{};
    check(cudaStreamCreate(&stream));
    allocations[0] = nullptr;
    freed[0] = false;
    const curf::coordinates::ImageGrid grid(curf_test::frame(),
                                            {0, 0, 0},
                                            {1, 0, 0},
                                            {0, 1, 0},
                                            1,
                                            1);
    watch = true;
    auto owner = std::make_unique<Owner>(grid, Backend::direct_fp64, stream);
    watch = false;
    check(cudaStreamSynchronize(stream));
    check(cudaStreamDestroy(stream));
    owner.reset();
    await_cleanup(false);
  }

  /// @brief A proven-ready generation may retire while another thread records a global capture.
  void unrelated_global_capture(cudaStream_t stream) {
    Buffer<std::uint32_t> marker(1);
    marker[0] = 42;
    allocations[0] = nullptr;
    freed[0] = false;
    const curf::coordinates::ImageGrid grid(curf_test::frame(),
                                            {0, 0, 0},
                                            {1, 0, 0},
                                            {0, 1, 0},
                                            1,
                                            1);
    watch = true;
    auto owner = std::make_unique<Owner>(grid, Backend::direct_fp64, stream);
    watch = false;
    check(cudaStreamSynchronize(stream));
    FreePause gate;
    owner.reset();
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
    while (!entered_free.load()) {
      require(std::chrono::steady_clock::now() < deadline, "Cleanup did not reach the host gate");
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    Graph graph;
    Capture capture{stream, cudaStreamCaptureModeGlobal};
    capture.begin();
    check(cudaMemsetAsync(marker.data, 0, sizeof(std::uint32_t), stream));
    gate.release();
    await_cleanup(false);
    capture.end(graph);
    check(cudaGraphInstantiate(&graph.executable, graph.graph, 0));
    check(cudaGraphLaunch(graph.executable, stream));
    check(cudaStreamSynchronize(stream));
    require(marker[0] == 0, "Unrelated resource cleanup invalidated global capture");
  }
}  // namespace

/// @brief Identify only the image and copied point allocations made by public construction.
extern "C" cudaError_t cudaMalloc(void** output, std::size_t bytes) {
  static const auto function = original<decltype(&cudaMalloc)>("cudaMalloc");
  const auto status = function(output, bytes);
  if (status == cudaSuccess && watch.load()) {
    if (bytes == sizeof(std::complex<float>)) allocations[0] = *output;
    if (bytes == 3 * sizeof(double)) allocations[1] = *output;
  }
  return status;
}

/// @brief Acknowledge only successful frees of the observed generation.
extern "C" cudaError_t cudaFree(void* pointer) {
  static const auto function = original<decltype(&cudaFree)>("cudaFree");
  if (pointer && pointer == allocations[0].load() && pause_free.load()) {
    entered_free = true;
    while (!proceed_free.load()) proceed_free.wait(false);
  }
  const auto status = function(pointer);
  if (status == cudaSuccess) {
    for (int slot = 0; slot < 2; ++slot)
      if (pointer && pointer == allocations[slot].load()) freed[slot] = true;
  }
  return status;
}

int main() {
  try {
    curf_test::Stream stream;
    for (bool points : {false, true}) {
      graph_outlives_owner(stream.value, {.points = points, .unwind = true});
      graph_outlives_owner(stream.value, {.points = points});
      graph_outlives_owner(stream.value, {.points = points, .pending = true});
      graph_outlives_owner(stream.value, {.points = points, .cloned = true});
      graph_outlives_owner(stream.value, {.points = points, .unwind = true, .unused = true});
      graph_outlives_owner(
          stream.value,
          {.points = points, .unwind = true, .unused = true, .mode = cudaStreamCaptureModeGlobal});
      graph_outlives_owner(
          stream.value,
          {.points = points, .unwind = true, .unused = true, .mode = cudaStreamCaptureModeRelaxed});
      graph_outlives_owner(stream.value, {.points = points, .previous_captures = 100});
    }
    graph_outlives_owner(stream.value, {.points = true, .unwind = true, .two_leg = true});
    graph_outlives_owner(stream.value, {.points = true, .pending = true, .two_leg = true});
    graph_outlives_owner(stream.value, {.points = true, .cloned = true, .two_leg = true});
    destroyed_stream();
    unrelated_global_capture(stream.value);
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
