// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// These orders are the test inputs; formatting must not reorder them.
// clang-format off
#ifdef CURF_CANONICAL_FIRST
#include "curf/signal/conditioning.hpp"

#include <matx.h>  // NOLINT(build/include_order): test checked headers before MatX.
#else
#include <matx.h>

#include "curf/signal/conditioning.hpp"
#endif
// clang-format on

#include <cuda_runtime_api.h>

#include <atomic>
#include <chrono>
#include <cstdint>
#include <exception>
#include <iostream>
#include <stdexcept>
#include <thread>
#include <utility>

#include "curf/interop/matx.hpp"
#include "synthetic-aperture-radar/image_formation/cpp/cuda.hpp"

namespace {
  using Complex = cuda::std::complex<float>;
  using curf_example::check;

  template <class T>
  auto export_tensor(T& tensor) {
    return curf::TensorInput(tensor);
  }

  void require(bool result, const char* message) {
    if (!result) throw std::runtime_error(message);
  }

  /** @brief A producer-owned release counter also tests rejected exports without leaking them. */
  struct Producer {
    int releases = 0;
    std::uint32_t major = DLPACK_MAJOR_VERSION;
    std::uint64_t flags = 0;

    DLManagedTensorVersioned* ToDlPackVersioned() {
      auto* tensor = new DLManagedTensorVersioned{};
      tensor->version = {major, DLPACK_MINOR_VERSION};
      tensor->flags = flags;
      tensor->manager_ctx = this;
      tensor->deleter = [](DLManagedTensorVersioned* value) {
        ++static_cast<Producer*>(value->manager_ctx)->releases;
        delete value;
      };
      return tensor;
    }
  };

  /** @brief Export moves transfer ownership; validation failures still invoke the producer once. */
  void ownership() {
    Producer producer;
    {
      auto first = curf::detail::TensorExport::adopt(producer.ToDlPackVersioned());
      auto second = std::move(first);
      require(!first.get(false) && second.get(false) && producer.releases == 0,
              "Export move lost its owner");
      second = curf::detail::TensorExport{};
      require(producer.releases == 1, "Export was not released once");
    }
    for (bool read_only : {false, true}) {
      producer.major = read_only ? DLPACK_MAJOR_VERSION : DLPACK_MAJOR_VERSION + 1;
      producer.flags = read_only ? DLPACK_FLAG_BITMASK_READ_ONLY : 0;
      bool refused = false;
      try {
        auto invalid = curf::detail::TensorExport::adopt(producer.ToDlPackVersioned());
        if (read_only) static_cast<void>(invalid.get(true));
      } catch (const curf::Error&) {
        refused = true;
      }
      require(refused, "Incompatible or read-only export was accepted");
    }
    require(producer.releases == 3, "Rejected exports were leaked or released twice");
  }

  /** @brief MatX retains payloads and exports exact permuted strides without repacking. */
  void interoperability(cudaStream_t stream) {
    auto storage = matx::make_tensor<Complex>({3, 2});
    auto input = storage.Permute({1, 0});
    auto output = matx::make_tensor<Complex>({2, 3});
    auto phase = matx::make_tensor<float>({2});
    for (int row = 0; row < 2; ++row) {
      phase(row) = 0;
      for (int column = 0; column < 3; ++column)
        input(row, column) = Complex(static_cast<float>(row * 3 + column + 1), -2);
    }
    auto const_storage = matx::make_tensor<const Complex>({3, 2});
    // Initialize allocator-owned test storage before exposing its read-only producer view.
    for (int j = 0; j < 6; ++j) const_cast<Complex*>(const_storage.Data())[j] = storage.Data()[j];
    auto read_only = const_storage.Permute({1, 0});
    const auto source = export_tensor(read_only);
    curf_example::Completion completion(stream);
    const auto& d = source.tensor();
    require(d.dtype.code == kDLComplex && d.dtype.bits == 64 && d.dtype.lanes == 1 && d.ndim == 2 &&
                d.shape[0] == 2 && d.shape[1] == 3 && d.strides[0] == 1 && d.strides[1] == 2 &&
                d.data == read_only.Data() && d.device.device_type == kDLCUDA && d.byte_offset == 0,
            "MatX DLPack metadata changed or copied the payload");
    curf::signal::apply_phase<float>(read_only,
                                     phase,
                                     output,
                                     0,
                                     curf::signal::PhaseSign::add,
                                     stream);
    completion.wait();
    for (int row = 0; row < 2; ++row)
      for (int column = 0; column < 3; ++column)
        require(output(row, column) == input(row, column), "cuRF misread MatX strided storage");

    // Dropping a tensor must not invalidate an export's retained storage reference.
    auto retained = [] {
      auto tensor = matx::make_tensor<double>({1});
      tensor(0) = 42;
      auto value = export_tensor(tensor);
      static_cast<void>(value.tensor());
      return value;
    }();
    auto copied = retained;
    auto moved = std::move(copied);
    require(!copied.get(), "Moved-from argument was not absent");
    retained = curf::TensorInput{};
    require(moved.tensor().dtype.bits == 64 && *static_cast<double*>(moved.tensor().data) == 42,
            "Export did not retain MatX storage");
  }

  /** @brief Exception unwinding must complete queued writes while all borrowed owners still live.
   */
  void unwinding(cudaStream_t stream) {
    auto storage = matx::make_tensor<std::int32_t>({1});
    storage(0) = 0;
    // Hold the stream behind a host gate so the failure occurs with pending GPU work.
    std::atomic<bool> release = false;
    std::jthread releaser([&] {
      std::this_thread::sleep_for(std::chrono::milliseconds(25));
      release.store(true, std::memory_order_release);
    });
    bool threw = false;
    try {
      const auto owner = export_tensor(storage);
      curf_example::Completion completion(stream);
      check(cudaLaunchHostFunc(
          stream,
          [](void* pointer) {
            auto& gate = *static_cast<std::atomic<bool>*>(pointer);
            while (!gate.load(std::memory_order_acquire)) std::this_thread::yield();
          },
          &release));
      check(cudaMemsetAsync(owner.tensor().data, 0x2a, sizeof(std::int32_t), stream));
      throw std::runtime_error("injected post-submission failure");
    } catch (const std::runtime_error&) {
      threw = true;
    }
    require(threw && storage(0) == 0x2a2a2a2a, "Unwinding did not complete queued work");
  }
}  // namespace

int main() {
  try {
    ownership();
    curf_example::Stream stream;
    interoperability(stream.value);
    unwinding(stream.value);
    std::cout << "Example MatX export, layout and completion checks passed\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
