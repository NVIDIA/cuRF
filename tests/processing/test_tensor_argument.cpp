// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <type_traits>
#include <utility>

#include "curf/tensor_argument.hpp"

namespace fixture {
  /** @brief External counters remain valid after the producer object itself has retired. */
  struct State {
    int exports = 0;
    int releases = 0;
    std::uint32_t major = DLPACK_MAJOR_VERSION;
    std::uint64_t flags = 0;
  };

  /** @brief An explicitly registered test producer; method-name duck typing remains disabled. */
  struct Producer {
    State* state;
  };
}  // namespace fixture

namespace curf::detail {
  template <>
  struct TensorInterop<fixture::Producer> {
    static constexpr bool enabled = true;
    static constexpr bool writable = true;

    static TensorExport export_tensor(const fixture::Producer& producer) {
      auto& state = *producer.state;
      ++state.exports;
      auto* record = new DLManagedTensorVersioned{};
      record->version = {state.major, DLPACK_MINOR_VERSION};
      record->flags = state.flags;
      record->manager_ctx = &state;
      record->deleter = [](DLManagedTensorVersioned* value) {
        ++static_cast<fixture::State*>(value->manager_ctx)->releases;
        delete value;
      };
      return TensorExport::adopt(record);
    }
  };
}  // namespace curf::detail

namespace {
  void require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
  }

  template <class F>
  void invalid(F&& function) {
    try {
      function();
    } catch (const curf::Error& error) {
      require(error.status() == CURF_ERROR_INVALID_ARGUMENT, "Wrong adapter error category");
      return;
    }
    throw std::runtime_error("Invalid tensor argument was accepted");
  }

  /** @brief Borrowing is direct, optional bindings stay absent, and required access refuses null.
   */
  void borrowing() {
    DLTensor tensor{};
    const curf::TensorInput input(tensor), optional(nullptr);
    const curf::TensorOutput output(&tensor);
    require(input.get() == &tensor && output.get() == &tensor, "DLPack metadata was copied");
    require(optional.get() == nullptr, "Optional null changed meaning");
    invalid([&] { static_cast<void>(optional.tensor()); });
    static_assert(!std::is_constructible_v<curf::TensorInput, DLTensor&&>);
    static_assert(!std::is_constructible_v<curf::TensorOutput, const DLTensor&&>);
    static_assert(!std::is_constructible_v<curf::TensorInput, fixture::Producer&&>);
  }

  /** @brief Copy/move never resolve a producer; resolved copies retain one immutable export. */
  void ownership() {
    fixture::State state;
    curf::TensorInput retained;
    {
      fixture::Producer producer{&state};
      curf::TensorInput original(producer);
      auto lazy_copy = original;
      auto moved = std::move(original);
      require(state.exports == 0 && !original.get(), "Binding/copy/move touched the producer");
      const auto* first = moved.get();
      require(state.exports == 1 && state.releases == 0, "Producer was not resolved exactly once");
      auto* same_argument = &moved;
      moved = std::move(*same_argument);
      require(moved.get() == first, "Self move changed the binding");
      retained = moved;
      require(retained.get() == first && state.exports == 1, "Resolved copy re-exported metadata");
      require(lazy_copy.get() != first && state.exports == 2, "Lazy copy did not own its export");
    }
    require(state.releases == 1 && retained.get() != nullptr,
            "Resolved binding accessed the retired producer or lost its export");
    retained = curf::TensorInput{};
    require(state.releases == 2, "Export references leaked or were released twice");
  }

  /** @brief Failed resolution is retryable; flag rejection neither loses nor duplicates ownership.
   */
  void failure() {
    fixture::State state;
    fixture::Producer producer{&state};
    state.major = DLPACK_MAJOR_VERSION + 1;
    curf::TensorInput input(producer);
    invalid([&] { static_cast<void>(input.get()); });
    require(state.exports == 1 && state.releases == 1, "Rejected version leaked producer metadata");
    state.major = DLPACK_MAJOR_VERSION;
    state.flags = DLPACK_FLAG_BITMASK_READ_ONLY;
    require(input.get() != nullptr && state.exports == 2, "Failed export prevented later retry");
    {
      curf::TensorOutput output(producer);
      invalid([&] { static_cast<void>(output.get()); });
      invalid([&] { static_cast<void>(output.get()); });
      require(state.exports == 3, "Read-only flag failure exported repeatedly");
    }
    require(state.releases == 2, "Read-only output metadata was not released");
  }
}  // namespace

int main() {
  try {
    borrowing();
    ownership();
    failure();
    std::cout << "Shared tensor argument borrowing, ownership and failure checks passed\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
