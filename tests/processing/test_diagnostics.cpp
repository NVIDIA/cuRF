// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <dlpack/dlpack.h>

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <iostream>
#include <limits>
#include <new>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <type_traits>
#include <utility>

#include "common/processing/diagnostics.hpp"
#include "common/processing/layout_span.hpp"
#include "common/processing/payload_addresses.hpp"
#include "curf/abi.hpp"
#include "curf/detail/descriptor_metadata.hpp"
#include "curf/error.h"
#include "curf/error.hpp"
#include "curf/tensor.h"

namespace {
  std::atomic<bool> block_allocations{false};
  std::atomic<int> allocations_before_failure{-1};
}  // namespace

// Deny ordinary C++ allocations while exercising failure-diagnostic storage.
[[gnu::noinline]] void* operator new(std::size_t size) {
  if (block_allocations.load(std::memory_order_relaxed)) {
    throw std::bad_alloc();
  }
  const int remaining = allocations_before_failure.load(std::memory_order_relaxed);
  if (remaining >= 0 && allocations_before_failure.fetch_sub(1, std::memory_order_relaxed) == 0) {
    throw std::bad_alloc();
  }
  if (void* result = std::malloc(size == 0 ? 1 : size)) {
    return result;
  }
  throw std::bad_alloc();
}

void* operator new[](std::size_t size) { return ::operator new(size); }

// Keep the replacement boundary visible to GCC's mismatched-allocation checker.
[[gnu::noinline]] void operator delete(void* pointer) noexcept { std::free(pointer); }

void operator delete[](void* pointer) noexcept { ::operator delete(pointer); }

void operator delete(void* pointer, std::size_t) noexcept { ::operator delete(pointer); }

void operator delete[](void* pointer, std::size_t) noexcept { ::operator delete(pointer); }

static_assert(std::is_standard_layout_v<curf_error>);
static_assert(std::is_trivially_copyable_v<curf_error>);

static_assert(noexcept(curf::detail::clear_error(nullptr)));
static_assert(noexcept(curf::detail::write_error(nullptr, 0, 0, {}, {})));
static_assert(std::is_nothrow_copy_constructible_v<curf::Error>);
static_assert(std::is_nothrow_copy_assignable_v<curf::Error>);
static_assert(std::is_nothrow_move_constructible_v<curf::detail::DescriptorMetadata>);
static_assert(std::is_nothrow_move_assignable_v<curf::detail::DescriptorMetadata>);

namespace {

  void require(bool condition, const char* message) {
    if (!condition) {
      throw std::runtime_error(message);
    }
  }

  void check_zero(const curf_error& error) {
    require(error.domain == 0 && error.flags == 0 && error.native_code == 0,
            "Diagnostic scalar fields were not cleared");
    for (const char value : error.operation) {
      require(value == 0, "Stale operation bytes survived clear");
    }
    for (const char value : error.message) {
      require(value == 0, "Stale message bytes survived clear");
    }
  }

  void check_lengths() {
    constexpr std::uint64_t sentinel = 0x123456789abcdef0ull;

    struct Guarded {
      std::uint64_t before;
      curf_error error;
      std::uint64_t after;
    } guarded{sentinel, CURF_ERROR_INIT, sentinel};

    // Nonzero native domains are synthetic test values, not public constants.
    for (const auto op_length : {0u, 1u, 62u, 63u, 64u, 65u, 4096u}) {
      for (const auto text_length : {0u, 1u, 510u, 511u, 512u, 513u, 4096u}) {
        const std::string operation(op_length, 'o');
        const std::string message(text_length, 'm');
        curf::detail::write_error(&guarded.error,
                                  37,
                                  std::numeric_limits<std::int64_t>::min(),
                                  operation,
                                  message);
        require(guarded.before == sentinel && guarded.after == sentinel,
                "Diagnostic storage overwrote neighboring data");
        require(guarded.error.domain == 37 &&
                    guarded.error.native_code == std::numeric_limits<std::int64_t>::min(),
                "Native diagnostic details were lost");
        const std::uint32_t expected_flags =
            (op_length >= 64 ? CURF_ERROR_OPERATION_TRUNCATED : 0) |
            (text_length >= 512 ? CURF_ERROR_MESSAGE_TRUNCATED : 0);
        require(guarded.error.flags == expected_flags, "Incorrect diagnostic truncation flags");
        require(
            std::memchr(guarded.error.operation, 0, sizeof(guarded.error.operation)) != nullptr &&
                std::memchr(guarded.error.message, 0, sizeof(guarded.error.message)) != nullptr,
            "Diagnostic text is not NUL-terminated");
        require(std::string_view(guarded.error.operation) == operation.substr(0, 63),
                "Incorrect bounded operation text");
        require(std::string_view(guarded.error.message) == message.substr(0, 511),
                "Incorrect bounded diagnostic text");
      }
    }
    curf::detail::clear_error(&guarded.error);
    check_zero(guarded.error);
    curf::detail::write_error(&guarded.error, 1, 99, "previous operation", "previous message");
    curf::detail::write_error(&guarded.error,
                              2,
                              -99,
                              guarded.error.operation,
                              guarded.error.message);
    require(std::strcmp(guarded.error.operation, "previous operation") == 0 &&
                std::strcmp(guarded.error.message, "previous message") == 0,
            "Reusing previous diagnostic text was unsafe");
    curf::detail::write_error(&guarded.error, 0, 0, {}, {});
    check_zero(guarded.error);
  }

  void check_without_allocation() {
    curf_error result = CURF_ERROR_INIT;
    std::array<char, 1024> oversized;
    oversized.fill('x');
    bool denial_verified = false;
    block_allocations.store(true);
    try {
      void* unexpected = ::operator new(1);
      ::operator delete(unexpected);
    } catch (const std::bad_alloc&) {
      denial_verified = true;
    }
    curf::detail::write_error(&result, 1, -42, "failure", "diagnostic during allocation failure");
    const bool written = result.native_code == -42 &&
                         std::strcmp(result.operation, "failure") == 0 &&
                         std::strcmp(result.message, "diagnostic during allocation failure") == 0;
    const curf::Error owner(CURF_ERROR_CUDA, result);
    const curf::Error copied_error(owner);
    const bool owned = copied_error.status() == CURF_ERROR_CUDA &&
                       copied_error.diagnostic().native_code == -42 &&
                       std::strcmp(copied_error.what(), result.message) == 0 &&
                       copied_error.what() != owner.what();
    const std::string_view text(oversized.data(), oversized.size());
    const std::array<std::int64_t, 3> shape{2, 0, 3};
    std::array<std::int64_t, 3> strides{};
    curf::detail::make_compact_strides(shape, strides);
    const auto addresses = curf::detail::check_payload_addresses(16, 8, {false, 4, 8});
    const auto empty_addresses =
        curf::detail::check_payload_addresses(0,
                                              std::numeric_limits<std::uint64_t>::max(),
                                              {true, 0, 0});
    curf::detail::write_error(&result, 1, -42, text, text);
    const bool truncated =
        result.flags == (CURF_ERROR_OPERATION_TRUNCATED | CURF_ERROR_MESSAGE_TRUNCATED) &&
        result.operation[63] == '\0' && result.message[511] == '\0';
    curf::detail::clear_error(&result);
    curf::detail::write_error(nullptr, 1, -42, "omitted", "no storage requested");
    curf::detail::clear_error(nullptr);
    float payload[6]{};
    std::int64_t c_shape[]{2, 3};
    std::int64_t c_steps[]{3, 1};
    std::int64_t c_generated[2]{};
    DLTensor explicit_descriptor;
    DLTensor compact_descriptor;
    const auto explicit_status = curf_tensor_init(payload,
                                                  2,
                                                  c_shape,
                                                  c_steps,
                                                  {kDLFloat, 32, 1},
                                                  {kDLCPU, 0},
                                                  0,
                                                  &explicit_descriptor,
                                                  &result);
    const auto compact_status = curf_tensor_init_compact(payload,
                                                         2,
                                                         c_shape,
                                                         {kDLFloat, 32, 1},
                                                         {kDLCPU, 0},
                                                         0,
                                                         &compact_descriptor,
                                                         c_generated,
                                                         2,
                                                         &result);
    block_allocations.store(false);
    require(denial_verified && written && owned && truncated,
            "Allocation-failure diagnostics did not work");
    require(strides == std::array<std::int64_t, 3>{3, 3, 1},
            "Compact metadata generation required an allocation");
    require(addresses.data == 16 && addresses.byte_offset == 8 && addresses.reachable.first == 20 &&
                addresses.reachable.last == 31 && empty_addresses.data == 0 &&
                empty_addresses.byte_offset == 0 && empty_addresses.reachable.empty,
            "Payload preflight or empty normalization required allocation or changed addresses");
    require(explicit_status == CURF_SUCCESS && compact_status == CURF_SUCCESS &&
                explicit_descriptor.data == payload && explicit_descriptor.strides == c_steps &&
                compact_descriptor.strides == c_generated && c_generated[0] == 3 &&
                c_generated[1] == 1,
            "Public C tensor initialization allocated or returned incorrect metadata");
    check_zero(result);
    require(std::strcmp(copied_error.what(), "diagnostic during allocation failure") == 0,
            "C++ error retained a borrowed diagnostic pointer");
  }

  void check_owned_errors() {
    curf_error diagnostic = CURF_ERROR_INIT;
    for (curf_status status = CURF_SUCCESS; status <= CURF_ERROR_INTERNAL; ++status) {
      const curf::Error error(status, diagnostic);
      require(error.status() == status && error.what()[0] != '\0',
              "Missing static error description");
    }
    const curf::Error unknown(-99, diagnostic);
    require(unknown.status() == -99 && unknown.what()[0] != '\0', "Unknown status was lost");
    std::memset(diagnostic.operation, 'o', sizeof(diagnostic.operation));
    std::memset(diagnostic.message, 'm', sizeof(diagnostic.message));
    const curf::Error bounded(CURF_ERROR_BACKEND, diagnostic);
    require(std::strlen(bounded.what()) == 511 && bounded.diagnostic().operation[63] == '\0' &&
                bounded.diagnostic().flags ==
                    (CURF_ERROR_MESSAGE_TRUNCATED | CURF_ERROR_OPERATION_TRUNCATED),
            "Manually filled error text was not bounded");
    curf::Error copied_error = unknown;
    copied_error = bounded;
    require(copied_error.status() == CURF_ERROR_BACKEND && copied_error.what() != bounded.what() &&
                std::strcmp(copied_error.what(), bounded.what()) == 0,
            "Assigned C++ error does not own its diagnostic");
  }

  void check_independent_callers() {
    std::atomic<bool> valid{true};
    std::array<std::thread, 4> threads;
    for (std::size_t i = 0; i < threads.size(); ++i) {
      threads[i] = std::thread([i, &valid] {
        curf_error result = CURF_ERROR_INIT;
        for (int iteration = 0; iteration < 1000; ++iteration) {
          const auto code = static_cast<std::int64_t>(i * 1000 + iteration);
          curf::detail::write_error(&result, 37, code, "independent caller", "private storage");
          if (result.domain != 37 || result.native_code != code || result.flags != 0 ||
              std::strcmp(result.operation, "independent caller") != 0 ||
              std::strcmp(result.message, "private storage") != 0) {
            valid.store(false);
          }
        }
      });
    }
    for (auto& thread : threads) {
      thread.join();
    }
    require(valid.load(), "Independent diagnostic callers interfered");
  }

  void check_metadata_ownership() {
    using curf::detail::DescriptorMetadata;
    std::array<float, 32> payload{};
    std::int64_t shape[] = {2, 3};
    std::int64_t strides[] = {6, 2};
    const DLTensor borrowed{payload.data(), {kDLCPU, 0}, 2, {kDLFloat, 32, 1}, shape, strides, 4};
    DescriptorMetadata original(borrowed);
    require(original.dl_tensor().data == payload.data() && original.dl_tensor().byte_offset == 4 &&
                original.dl_tensor().device.device_type == kDLCPU &&
                original.dl_tensor().dtype.code == kDLFloat &&
                original.dl_tensor().dtype.bits == 32,
            "Metadata copy changed payload identity or scalar fields");
    require(original.dl_tensor().shape != shape && original.dl_tensor().strides != strides,
            "Metadata arrays were borrowed");
    shape[0] = 99;
    strides[1] = 99;
    require(original.dl_tensor().shape[0] == 2 && original.dl_tensor().strides[1] == 2,
            "Caller metadata mutation changed the owned arrays");

    DescriptorMetadata copied_metadata(original);
    require(copied_metadata.dl_tensor().shape != original.dl_tensor().shape &&
                copied_metadata.dl_tensor().strides != original.dl_tensor().strides,
            "Copy construction did not rebind metadata pointers");
    DescriptorMetadata moved_metadata(std::move(copied_metadata));
    require(
        moved_metadata.dl_tensor().shape[1] == 3 && moved_metadata.dl_tensor().strides[0] == 6 &&
            copied_metadata.dl_tensor().shape == nullptr && copied_metadata.dl_tensor().ndim == 0,
        "Move construction did not transfer and rebind metadata");
    DescriptorMetadata assigned;
    assigned = original;
    original = DescriptorMetadata{};
    require(assigned.dl_tensor().shape[0] == 2 && assigned.dl_tensor().strides[1] == 2,
            "Assignment retained pointers into the old owner");
    assigned = std::move(moved_metadata);
    require(assigned.dl_tensor().data == payload.data() && assigned.dl_tensor().shape[1] == 3 &&
                moved_metadata.dl_tensor().strides == nullptr,
            "Move assignment did not transfer metadata");
    auto* self = &assigned;
    assigned = *self;
    assigned = std::move(*self);
    assigned.swap(assigned);
    require(assigned.dl_tensor().shape[0] == 2 && assigned.dl_tensor().strides[0] == 6,
            "Self assignment or swap damaged metadata");
    DescriptorMetadata empty;
    assigned.swap(empty);
    require(empty.dl_tensor().shape[1] == 3 && assigned.dl_tensor().shape == nullptr,
            "Swap did not rebind metadata pointers");
    payload[0] = 42;
    require(static_cast<float*>(empty.dl_tensor().data)[0] == 42,
            "Metadata owner copied the payload");
  }

  void check_metadata_failure_preservation() {
    using curf::detail::DescriptorMetadata;
    std::int64_t source_shape[] = {2, 3, 4};
    std::int64_t source_strides[] = {12, 4, 1};
    const DLTensor source_tensor{nullptr,
                                 {kDLCUDA, 7},
                                 3,
                                 {kDLComplex, 128, 1},
                                 source_shape,
                                 source_strides,
                                 16};
    const DescriptorMetadata source(source_tensor);
    std::int64_t old_shape[] = {8};
    std::int64_t old_strides[] = {2};
    const DLTensor old_tensor{nullptr, {kDLCPU, 0}, 1, {kDLInt, 16, 1}, old_shape, old_strides, 8};
    DescriptorMetadata destination(old_tensor);
    const auto* preserved_shape = destination.dl_tensor().shape;
    const auto* preserved_strides = destination.dl_tensor().strides;
    for (const int successful_allocations : {0, 1}) {
      bool failed = false;
      allocations_before_failure.store(successful_allocations);
      try {
        destination = source;
      } catch (const std::bad_alloc&) {
        failed = true;
      } catch (...) {
        allocations_before_failure.store(-1);
        throw;
      }
      allocations_before_failure.store(-1);
      const auto& result = destination.dl_tensor();
      require(failed, "Metadata allocation failure was not exercised");
      require(result.shape == preserved_shape && result.strides == preserved_strides &&
                  result.ndim == 1 && result.shape[0] == 8 && result.strides[0] == 2 &&
                  result.byte_offset == 8 && result.dtype.code == kDLInt &&
                  result.dtype.bits == 16 && result.device.device_type == kDLCPU &&
                  result.device.device_id == 0,
              "Failed copy assignment changed existing descriptor metadata");
    }
    destination = source;
    require(destination.dl_tensor().ndim == 3 && destination.dl_tensor().shape[2] == 4 &&
                destination.dl_tensor().device.device_id == 7,
            "Assignment did not recover after allocation failure");
    for (const int invalid_kind : {0, 1, 2}) {
      DLTensor invalid = source_tensor;
      if (invalid_kind == 0) {
        invalid.ndim = -1;
      } else if (invalid_kind == 1) {
        invalid.shape = nullptr;
      } else {
        invalid.strides = nullptr;
      }
      bool rejected = false;
      try {
        destination = DescriptorMetadata(invalid);
      } catch (const std::invalid_argument&) {
        rejected = true;
      }
      require(
          rejected && destination.dl_tensor().ndim == 3 && destination.dl_tensor().shape[2] == 4,
          "Invalid canonical metadata changed its destination");
    }
    DLTensor scalar = source_tensor;
    scalar.ndim = 0;
    scalar.shape = nullptr;
    scalar.strides = nullptr;
    block_allocations.store(true);
    DescriptorMetadata scalar_metadata(scalar);
    const DescriptorMetadata scalar_copy(scalar_metadata);
    block_allocations.store(false);
    require(scalar_copy.dl_tensor().ndim == 0 && scalar_copy.dl_tensor().shape == nullptr &&
                scalar_copy.dl_tensor().strides == nullptr &&
                scalar_copy.dl_tensor().byte_offset == 16,
            "Rank-zero metadata copied axis arrays");
  }

}  // namespace

int main() {
  try {
    curf::check_contract();
    const curf_error initial = CURF_ERROR_INIT;
    check_zero(initial);
    check_lengths();
    check_without_allocation();
    check_owned_errors();
    check_independent_callers();
    check_metadata_ownership();
    check_metadata_failure_preservation();
    std::cout
        << "Diagnostics and copied descriptor metadata, including allocation failures, passed\n";
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
  return 0;
}
