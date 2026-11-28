// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <dlpack/dlpack.h>

#ifdef CURF_EXPECT_MISMATCH
#include <sys/mman.h>
#include <unistd.h>
#endif

#include <array>
#include <complex>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <iostream>
#include <limits>
#include <memory>
#include <span>
#include <stdexcept>
#include <string_view>
#include <type_traits>
#include <utility>

#include "curf/error.h"
#include "curf/error.hpp"
#include "curf/requirements.h"
#include "curf/requirements.hpp"
#include "curf/tensor.h"
#include "curf/tensor.hpp"

namespace {
  using curf::make_tensor_descriptor;
  using curf::TensorDescriptor;
  constexpr DLDevice cpu{kDLCPU, 0};

  template <typename T>
  concept Describable = requires(T* data, std::span<const std::int64_t> axes) {
    { make_tensor_descriptor(data, axes, cpu) } -> std::same_as<TensorDescriptor>;
    { make_tensor_descriptor(data, axes, axes, cpu, 0) } -> std::same_as<TensorDescriptor>;
  };

  template <typename T>
  constexpr bool mutable_only = [] {
    return Describable<T> && !Describable<const T> && !Describable<volatile T> &&
           !Describable<const volatile T>;
  }();

  static_assert(mutable_only<float> && mutable_only<double> && mutable_only<std::complex<float>> &&
                mutable_only<std::complex<double>> && mutable_only<std::int8_t> &&
                mutable_only<std::int16_t> && mutable_only<std::int32_t> &&
                mutable_only<std::int64_t> && mutable_only<std::uint8_t> &&
                mutable_only<std::uint16_t> && mutable_only<std::uint32_t> &&
                mutable_only<std::uint64_t> && mutable_only<bool>);
  static_assert(!Describable<void> && !Describable<char> && !Describable<long double> &&
                !Describable<std::byte> && !Describable<float*>);
  static_assert(!std::is_default_constructible_v<TensorDescriptor>);
  static_assert(!std::is_constructible_v<TensorDescriptor, DLTensor>);
  static_assert(!std::is_convertible_v<TensorDescriptor, DLTensor>);
  static_assert(std::is_nothrow_move_constructible_v<TensorDescriptor> &&
                std::is_nothrow_move_assignable_v<TensorDescriptor>);
  static_assert(
      std::is_same_v<decltype(std::declval<TensorDescriptor&>().dl_tensor()), const DLTensor&>);
  static_assert(
      noexcept(std::declval<TensorDescriptor&>().swap(std::declval<TensorDescriptor&>())));

  void require(bool condition, const char* message) {
    if (!condition) {
      throw std::runtime_error(message);
    }
  }

#ifndef CURF_EXPECT_MISMATCH
  void equivalent(const DLTensor& actual, const DLTensor& expected) {
    require(actual.data == expected.data && actual.ndim == expected.ndim &&
                actual.device.device_type == expected.device.device_type &&
                actual.device.device_id == expected.device.device_id &&
                actual.dtype.code == expected.dtype.code &&
                actual.dtype.bits == expected.dtype.bits &&
                actual.dtype.lanes == expected.dtype.lanes &&
                actual.byte_offset == expected.byte_offset,
            "C++ descriptor fields differ from C initializer output");
    if (expected.ndim == 0) {
      require(actual.shape == nullptr && actual.strides == nullptr,
              "Scalar retained axis pointers");
    }
    for (std::int32_t axis = 0; axis < expected.ndim; ++axis) {
      require(actual.shape[axis] == expected.shape[axis] &&
                  actual.strides[axis] == expected.strides[axis],
              "Copied axes differ from initialized axes");
    }
  }

  template <typename T>
  void check_dtype(DLDataType expected) {
    T payload[12]{};
    std::int64_t shape[]{3, 4};
    std::int64_t steps[]{4, 1};
    for (const auto device : {cpu,
                              DLDevice{kDLCUDA, std::numeric_limits<std::int32_t>::max()},
                              DLDevice{kDLCUDAHost, 0},
                              DLDevice{kDLCUDAManaged, 0}}) {
      DLTensor direct;
      curf_error diagnostic = CURF_ERROR_INIT;
      require(
          curf_tensor_init(payload, 2, shape, steps, expected, device, 0, &direct, &diagnostic) ==
              CURF_SUCCESS,
          "Direct C dtype/device fixture failed");
      const auto compact = make_tensor_descriptor(payload, shape, device);
      const auto explicit_view = make_tensor_descriptor(payload, shape, steps, device);
      equivalent(compact.dl_tensor(), direct);
      equivalent(explicit_view.dl_tensor(), direct);
      require(compact.dl_tensor().shape != shape && compact.dl_tensor().strides != steps &&
                  explicit_view.dl_tensor().shape != shape &&
                  explicit_view.dl_tensor().strides != steps,
              "Factory borrowed caller axis arrays");
    }
  }

  void check_dtypes() {
    check_dtype<float>({kDLFloat, 32, 1});
    check_dtype<double>({kDLFloat, 64, 1});
    check_dtype<std::complex<float>>({kDLComplex, 64, 1});
    check_dtype<std::complex<double>>({kDLComplex, 128, 1});
    check_dtype<std::int8_t>({kDLInt, 8, 1});
    check_dtype<std::int16_t>({kDLInt, 16, 1});
    check_dtype<std::int32_t>({kDLInt, 32, 1});
    check_dtype<std::int64_t>({kDLInt, 64, 1});
    check_dtype<std::uint8_t>({kDLUInt, 8, 1});
    check_dtype<std::uint16_t>({kDLUInt, 16, 1});
    check_dtype<std::uint32_t>({kDLUInt, 32, 1});
    check_dtype<std::uint64_t>({kDLUInt, 64, 1});
    check_dtype<bool>({kDLBool, 8, 1});
  }

  void check_views() {
    float payload[32]{};
    std::int64_t shape[]{2, 3};
    std::int64_t steps[]{6, -2};
    const auto reversed = make_tensor_descriptor(payload, shape, steps, cpu, 4 * sizeof(float));
    require(reversed.dl_tensor().byte_offset == 16 && reversed.dl_tensor().strides[1] == -2,
            "Reversed view lost element strides or byte origin");
    steps[0] = 0;
    steps[1] = 0;
    const auto broadcast = make_tensor_descriptor(payload, shape, steps, cpu);
    require(broadcast.dl_tensor().strides[0] == 0 && broadcast.dl_tensor().strides[1] == 0,
            "Broadcast description was rejected");
    const std::array<std::int64_t, 3> empty_shape{2, 0, 3};
    const auto empty = make_tensor_descriptor<float>(nullptr, empty_shape, cpu, UINT64_MAX);
    require(empty.dl_tensor().data == nullptr && empty.dl_tensor().byte_offset == 0 &&
                empty.dl_tensor().strides[0] == 3 && empty.dl_tensor().strides[1] == 3 &&
                empty.dl_tensor().strides[2] == 1,
            "Empty compact shape was not normalized");
    const auto scalar = make_tensor_descriptor(payload, {}, cpu, sizeof(float));
    const auto explicit_scalar = make_tensor_descriptor(payload, {}, {}, cpu, sizeof(float));
    equivalent(explicit_scalar.dl_tensor(), scalar.dl_tensor());
    require(scalar.dl_tensor().data == payload && scalar.dl_tensor().byte_offset == sizeof(float),
            "Scalar did not retain its nonempty payload");
    std::array<std::int64_t, 64> axes;
    axes.fill(1);
    const auto many_axes = make_tensor_descriptor(payload, axes, cpu);
    require(many_axes.dl_tensor().ndim == 64 && many_axes.dl_tensor().strides[0] == 1,
            "Descriptor helper imposed a backend rank limit");
  }

  template <typename Function>
  void expect_error(Function function, curf_status status, const char* operation) {
    bool rejected = false;
    try {
      function();
    } catch (const curf::Error& error) {
      const auto& diagnostic = error.diagnostic();
      require(error.status() == status && diagnostic.domain == CURF_ERROR_DOMAIN_NONE &&
                  diagnostic.native_code == 0 && diagnostic.flags == 0 &&
                  std::strcmp(diagnostic.operation, operation) == 0 && error.what()[0] != '\0',
              "Factory did not retain status and bounded diagnostic context");
      rejected = true;
    }
    require(rejected, "Invalid factory request did not throw curf::Error");
  }

  void check_errors() {
    float payload[12]{};
    const std::array<std::int64_t, 2> shape{3, 4};
    const std::array<std::int64_t, 1> short_steps{1};
    expect_error(
        [&] { static_cast<void>(make_tensor_descriptor(payload, shape, short_steps, cpu)); },
        CURF_ERROR_INVALID_ARGUMENT,
        "make_tensor_descriptor");
    const std::array<std::int64_t, 2> negative{-1, 4};
    const std::array<std::int64_t, 2> steps{4, 1};
    expect_error([&] { static_cast<void>(make_tensor_descriptor(payload, negative, cpu)); },
                 CURF_ERROR_INVALID_ARGUMENT,
                 "curf_tensor_init_compact");
    expect_error([&] { static_cast<void>(make_tensor_descriptor(payload, negative, steps, cpu)); },
                 CURF_ERROR_INVALID_ARGUMENT,
                 "curf_tensor_init");
    expect_error([&] { static_cast<void>(make_tensor_descriptor<float>(nullptr, shape, cpu)); },
                 CURF_ERROR_INVALID_ARGUMENT,
                 "curf_tensor_init_compact");
    expect_error([&] { static_cast<void>(make_tensor_descriptor<float>(nullptr, {}, cpu)); },
                 CURF_ERROR_INVALID_ARGUMENT,
                 "curf_tensor_init_compact");
    expect_error([&] { static_cast<void>(make_tensor_descriptor(payload, shape, {kDLCPU, 1})); },
                 CURF_ERROR_INVALID_ARGUMENT,
                 "curf_tensor_init_compact");
    expect_error([&] { static_cast<void>(make_tensor_descriptor(payload, shape, {kDLCUDA, -1})); },
                 CURF_ERROR_INVALID_ARGUMENT,
                 "curf_tensor_init_compact");
    expect_error([&] { static_cast<void>(make_tensor_descriptor(payload, shape, {kDLOpenCL, 0})); },
                 CURF_ERROR_NOT_SUPPORTED,
                 "curf_tensor_init_compact");
    expect_error(
        [&] { static_cast<void>(make_tensor_descriptor(payload, shape, cpu, UINT64_MAX)); },
        CURF_ERROR_INVALID_ARGUMENT,
        "curf_tensor_init_compact");
    const std::array<std::int64_t, 3> overflow{0, INT64_MAX, 2};
    expect_error([&] { static_cast<void>(make_tensor_descriptor(payload, overflow, cpu)); },
                 CURF_ERROR_INVALID_ARGUMENT,
                 "curf_tensor_init_compact");
  }

  void check_values() {
    float payload[16]{};
    auto original = [&] {
      std::int64_t shape[]{2, 3};
      std::int64_t strides[]{6, 2};
      auto result = make_tensor_descriptor(payload, shape, strides, cpu, sizeof(float));
      shape[0] = 15;
      strides[1] = 5;
      return result;
    }();
    require(original.dl_tensor().shape[0] == 2 && original.dl_tensor().strides[1] == 2,
            "Factory metadata did not outlive or isolate caller arrays");
    const auto copy = original;
    require(copy.dl_tensor().shape != original.dl_tensor().shape &&
                copy.dl_tensor().strides != original.dl_tensor().strides,
            "Copy shared metadata ownership");
    equivalent(copy.dl_tensor(), original.dl_tensor());
    auto moved = std::move(original);
    equivalent(moved.dl_tensor(), copy.dl_tensor());
    require(original.dl_tensor().data == nullptr && original.dl_tensor().ndim == 0 &&
                original.dl_tensor().shape == nullptr && original.dl_tensor().strides == nullptr &&
                original.dl_tensor().dtype.bits == 0 && original.dl_tensor().byte_offset == 0,
            "Move construction did not clear source");
    auto cleared_copy = original;
    require(cleared_copy.dl_tensor().data == nullptr && cleared_copy.dl_tensor().shape == nullptr,
            "Copying moved-from state invented a valid tensor");
    original = copy;
    equivalent(original.dl_tensor(), copy.dl_tensor());
    auto* original_address = &original;
    original = *original_address;
    original = std::move(*original_address);
    equivalent(original.dl_tensor(), copy.dl_tensor());
    original = std::move(moved);
    equivalent(original.dl_tensor(), copy.dl_tensor());
    require(moved.dl_tensor().data == nullptr && moved.dl_tensor().strides == nullptr,
            "Move assignment did not clear source");
    original.swap(moved);
    require(original.dl_tensor().data == nullptr, "Swap did not transfer cleared state");
    equivalent(moved.dl_tensor(), copy.dl_tensor());
    moved.swap(moved);
    equivalent(moved.dl_tensor(), copy.dl_tensor());
    payload[1] = 42;
    require(static_cast<float*>(moved.dl_tensor().data)[1] == 42, "Payload was copied or released");
  }

#else
  void check_mismatch_order() {
    const auto page_size = sysconf(_SC_PAGESIZE);
    require(page_size > 0, "Cannot determine page size");
    void* page = mmap(nullptr,
                      static_cast<std::size_t>(page_size),
                      PROT_READ | PROT_WRITE,
                      MAP_PRIVATE | MAP_ANONYMOUS,
                      -1,
                      0);
    require(page != MAP_FAILED, "Cannot allocate protected metadata fixture");

    struct Mapping {
      void* page;
      std::size_t bytes;

      ~Mapping() { static_cast<void>(munmap(page, bytes)); }
    } mapping{page, static_cast<std::size_t>(page_size)};

    auto* axis = std::construct_at(static_cast<std::int64_t*>(page), 1);
    require(mprotect(page, mapping.bytes, PROT_NONE) == 0, "Cannot protect metadata fixture");
    float payload{};
    for (const bool compact : {true, false}) {
      bool rejected = false;
      try {
        const std::span<const std::int64_t> axes(axis, 1);
        static_cast<void>(compact ? make_tensor_descriptor(&payload, axes, cpu)
                                  : make_tensor_descriptor(&payload, axes, axes, cpu));
      } catch (const std::runtime_error& error) {
        rejected = std::string_view(error.what()).starts_with("cuRF C contract mismatch");
      }
      require(rejected, "Mismatch was not rejected before metadata access");
    }
  }
#endif
}  // namespace

int main() {
  try {
#ifdef CURF_EXPECT_MISMATCH
    check_mismatch_order();
#else
    static_assert(std::is_aggregate_v<curf::TensorRequirements>);
    static_assert(std::is_standard_layout_v<curf_tensor_requirements>);
    static_assert(std::is_trivially_copyable_v<curf_tensor_requirements>);
    const curf::TensorRequirements requirements{{kDLFloat, 32, 1}, {2, 3}, 4, 24};
    auto requirements_copy = requirements;
    requirements_copy.shape[0] = 5;
    requirements_copy.minimum_alignment = 8;
    require(requirements.shape[0] == 2 && requirements.minimum_alignment == 4 &&
                requirements_copy.shape.data() != requirements.shape.data(),
            "Requirements values did not own independent shape metadata");
    check_dtypes();
    check_views();
    check_errors();
    check_values();
#endif
    std::cout << "Public C++ descriptor ownership, forwarding and failure checks passed\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
