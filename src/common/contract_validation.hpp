// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#pragma once
/**
 * @file
 * @brief Structural validation of the shared contract messages.
 *
 * Synchronous host checks of contract versions, dense tensor descriptors,
 * optional-field consistency and the readable host metadata each contract
 * requires. CUDA payloads are never dereferenced and no stream work is queued;
 * producers and consumers still check physical values and ownership.
 */
#include <algorithm>
#include <cmath>
#include <cstring>
#include <curf/contract_validation.hpp>
#include <curf/core/status.hpp>
#include <curf/core/tensor.hpp>
#include <initializer_list>
#include <iterator>
#include <limits>

namespace curf {
  namespace {
    // Read one element of an admitted host array with memcpy, so POD-backed
    // metadata need not meet the typed pointer's alignment. The caller has
    // already checked the bounds.
    template <class T>
    T raster_scalar(const TensorView& view, std::size_t index) noexcept {
      T value;
      std::memcpy(&value, static_cast<const std::byte*>(view.data) + index * sizeof(T), sizeof(T));
      return value;
    }

    // An absent optional field is exactly TensorView{}, unused fields included.
    // A zero-length but typed descriptor is a different representation.
    inline bool absent(const TensorView& view) noexcept {
      if (view.data != nullptr || view.dtype != DType::f32 || view.device != Device::host ||
          view.rank != 0 || view.reserved != 0 || view.device_id != 0)
        return false;
      return std::ranges::all_of(view.shape, [](std::int64_t extent) { return extent == 0; });
    }

    // Check dense extents and byte arithmetic, the memory category, the
    // device-ID convention, pointer presence and CUDA alignment, without reading
    // the data. The metadata may describe another process or device, so no CUDA
    // topology query is made; the consumer checks device availability.
    inline Status dense_metadata(const TensorView& view) noexcept {
      if (view.rank > kMaxTensorRank || view.reserved != 0)
        return failure(StatusCode::invalid_argument, "invalid tensor rank or reserved field");

      TensorLayout layout;
      const Status status = dense_layout(view.dtype, {view.shape, view.rank}, layout);
      if (!is_ok(status)) return status;

      if (view.device == Device::host || view.device == Device::host_pinned) {
        if (view.device_id != -1)
          return failure(StatusCode::invalid_argument, "host tensor requires device ID -1");
      } else if (view.device == Device::cuda || view.device == Device::cuda_managed) {
        if (view.device_id < 0 || reinterpret_cast<std::uintptr_t>(view.data) % 256 != 0)
          return failure(StatusCode::invalid_argument, "invalid CUDA device ID or alignment");
      } else {
        return failure(StatusCode::invalid_argument, "unknown tensor memory category");
      }

      if (layout.bytes != 0 && view.data == nullptr)
        return failure(StatusCode::invalid_argument, "nonempty tensor has null data");
      for (std::size_t i = view.rank; i < kMaxTensorRank; ++i)
        if (view.shape[i] != 0)
          return failure(StatusCode::invalid_argument, "unused tensor dimensions must be zero");
      return success();
    }

    // Match the exact dtype, memory category and shape (extents must fit the
    // signed 32-bit ABI), then apply the dense metadata checks. name is the
    // error message.
    inline Status expected(const TensorView& view,
                           DType dtype,
                           Device device,
                           std::initializer_list<std::int64_t> shape,
                           const char* name) noexcept {
      if (view.dtype != dtype || view.device != device || view.rank != shape.size())
        return failure(StatusCode::invalid_argument, name);

      std::size_t i = 0;
      for (const std::int64_t extent : shape) {
        if (extent < 0 || extent > std::numeric_limits<std::int32_t>::max() ||
            view.shape[i++] != extent)
          return failure(StatusCode::invalid_argument, name);
      }
      return dense_metadata(view);
    }

    inline Status absent_field(const TensorView& view, const char* name) noexcept {
      return absent(view) ? success() : failure(StatusCode::invalid_argument, name);
    }

    // Accept ordinary or pinned host storage with the exact layout.
    inline Status host_expected(const TensorView& view,
                                DType dtype,
                                std::initializer_list<std::int64_t> shape,
                                const char* name) noexcept {
      if (view.device != Device::host && view.device != Device::host_pinned)
        return failure(StatusCode::invalid_argument, name);
      return expected(view, dtype, view.device, shape, name);
    }

    // Every present view must share the anchor's device ID. The shape checks
    // establish each view's memory category separately.
    inline Status same_device(const TensorView& anchor,
                              std::initializer_list<const TensorView*> views) noexcept {
      for (const TensorView* view : views)
        if (!absent(*view) && view->device_id != anchor.device_id)
          return failure(StatusCode::invalid_argument,
                         "contract CUDA arrays have different devices");
      return success();
    }

    // Accept the same contract and major version, with a minor version no newer
    // than the known schema.
    inline Status contract(ContractId actual, ContractId expected_id) noexcept {
      if (actual.id != expected_id.id || actual.major != expected_id.major ||
          actual.minor > expected_id.minor)
        return failure(StatusCode::invalid_argument, "unsupported contract ID or version");
      return success();
    }

    // Coefficients per compact source scattering form. Projected forms use the
    // header's polarization count instead and return 0 here.
  }  // namespace

  // Field-check macros that return the first failure. The spelling of the
  // first argument (e.g. "tx.TxPos", "a.exit_pos", "*v") becomes the error
  // message, so the local names used with these macros are part of the
  // observable behavior.
#define CURF_EXPECT(field, dtype, device, ...)                                         \
  do {                                                                                 \
    const Status field_status = expected(field, dtype, device, {__VA_ARGS__}, #field); \
    if (!is_ok(field_status)) return field_status;                                     \
  } while (false)
#define CURF_ABSENT(field)                                   \
  do {                                                       \
    const Status field_status = absent_field(field, #field); \
    if (!is_ok(field_status)) return field_status;           \
  } while (false)
#define CURF_HOST(field, dtype, ...)                                                \
  do {                                                                              \
    const Status field_status = host_expected(field, dtype, {__VA_ARGS__}, #field); \
    if (!is_ok(field_status)) return field_status;                                  \
  } while (false)

}  // namespace curf
