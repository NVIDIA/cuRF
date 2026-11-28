// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/**
 * @file
 * @brief C++ descriptor values owning host axes while borrowing tensor payloads.
 */

#ifndef CURF_INCLUDE_CURF_TENSOR_HPP_
#define CURF_INCLUDE_CURF_TENSOR_HPP_

#include <dlpack/dlpack.h>

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <span>
#include <utility>
#include <vector>

#include "curf/abi.hpp"
#include "curf/detail/descriptor_metadata.hpp"
#include "curf/detail/dtype.hpp"
#include "curf/error.h"
#include "curf/error.hpp"
#include "curf/tensor.h"

namespace curf {
  namespace detail {
    struct TensorDescriptorFactory;
  }  // namespace detail

  /**
   * @brief Own descriptor shape/stride metadata while borrowing payload storage.
   *
   * Own host metadata only. Payload storage and its owner must survive queued GPU use.
   * Treat nested shape/stride pointers as read-only despite DLTensor's field types.
   */
  class TensorDescriptor {
   public:
    TensorDescriptor(const TensorDescriptor&) = default;
    TensorDescriptor& operator=(const TensorDescriptor&) = default;
    TensorDescriptor(TensorDescriptor&&) noexcept = default;
    TensorDescriptor& operator=(TensorDescriptor&&) noexcept = default;
    ~TensorDescriptor() = default;

    /**
     * @brief Borrow the descriptor until metadata mutation, move or destruction.
     *
     * References/pointers expire on owner mutation, move or destruction. A moved-from
     * value is cleared and inspectable, but cannot be used as an executable tensor.
     */
    const DLTensor& dl_tensor() const noexcept { return metadata_.dl_tensor(); }

    /// @brief Exchange metadata ownership without allocating or touching payloads.
    void swap(TensorDescriptor& other) noexcept { metadata_.swap(other.metadata_); }

   private:
    friend struct detail::TensorDescriptorFactory;

    explicit TensorDescriptor(detail::DescriptorMetadata&& metadata) noexcept
        : metadata_(std::move(metadata)) {}

    detail::DescriptorMetadata metadata_;
  };

  namespace detail {

    template <std::size_t Size>
    [[noreturn]] inline void descriptor_argument_error(const char (&message)[Size]) {
      constexpr char operation[] = "make_tensor_descriptor";
      static_assert(Size <= sizeof(curf_error{}.message));
      static_assert(sizeof(operation) <= sizeof(curf_error{}.operation));
      curf_error diagnostic = CURF_ERROR_INIT;
      std::memcpy(diagnostic.operation, operation, sizeof(operation));
      std::memcpy(diagnostic.message, message, Size);
      throw Error(CURF_ERROR_INVALID_ARGUMENT, diagnostic);
    }

    struct TensorDescriptorFactory {
      static TensorDescriptor make(void* data,
                                   std::span<const std::int64_t> shape,
                                   std::span<const std::int64_t> strides,
                                   DLDataType dtype,
                                   DLDevice device,
                                   std::uint64_t byte_offset,
                                   bool compact) {
        // This precedes span-element access, metadata allocation and layout-dependent C calls.
        check_contract();
        if (shape.size() > static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max())) {
          descriptor_argument_error("Tensor rank exceeds INT32_MAX");
        }
        if (!compact && strides.size() != shape.size()) {
          descriptor_argument_error("Shape and explicit strides must have equal lengths");
        }
        if (shape.size() > std::vector<std::int64_t>{}.max_size()) {
          descriptor_argument_error("Tensor metadata exceeds host storage limits");
        }
        std::vector<std::int64_t> owned_shape(shape.size());
        std::vector<std::int64_t> owned_strides(shape.size());
        if (!shape.empty()) {
          const auto bytes = shape.size() * sizeof(std::int64_t);
          std::memcpy(owned_shape.data(), shape.data(), bytes);
          if (!compact) {
            std::memcpy(owned_strides.data(), strides.data(), bytes);
          }
        }
        const auto rank = static_cast<std::int32_t>(shape.size());
        DLTensor descriptor;
        curf_error diagnostic = CURF_ERROR_INIT;
        const auto status = compact ? curf_tensor_init_compact(data,
                                                               rank,
                                                               owned_shape.data(),
                                                               dtype,
                                                               device,
                                                               byte_offset,
                                                               &descriptor,
                                                               owned_strides.data(),
                                                               shape.size(),
                                                               &diagnostic)
                                    : curf_tensor_init(data,
                                                       rank,
                                                       owned_shape.data(),
                                                       owned_strides.data(),
                                                       dtype,
                                                       device,
                                                       byte_offset,
                                                       &descriptor,
                                                       &diagnostic);
        if (status != CURF_SUCCESS) {
          throw Error(status, diagnostic);
        }
        return TensorDescriptor(
            DescriptorMetadata(descriptor, std::move(owned_shape), std::move(owned_strides)));
      }
    };

  }  // namespace detail

  /**
   * @brief Copy shape metadata and describe borrowed compact payload storage.
   *
   * Mutable, non-volatile supported T only; never cast away payload permissions.
   * Empty shape means scalar; empty axes normalize payload/offset through the C contract.
   * Host allocation failures propagate std::bad_alloc; C failures retain status/diagnostics.
   *
   * @tparam T Supported mutable, non-volatile scalar type determining the DLPack dtype.
   * @param data Borrowed payload; retain it through completion of queued GPU work.
   * @param shape Extents copied into the returned value; an empty shape denotes a scalar.
   * @param device Explicit declared payload placement.
   * @param byte_offset Byte displacement to the logical first element.
   * @throws Error If validation fails; std::runtime_error if the C contract mismatches.
   * @throws std::bad_alloc If owned host metadata cannot be allocated.
   */
  template <detail::DescriptorScalar T>
  [[nodiscard]] TensorDescriptor make_tensor_descriptor(T* data,
                                                        std::span<const std::int64_t> shape,
                                                        DLDevice device,
                                                        std::uint64_t byte_offset = 0) {
    return detail::TensorDescriptorFactory::make(data,
                                                 shape,
                                                 {},
                                                 detail::descriptor_dtype_for<T>(),
                                                 device,
                                                 byte_offset,
                                                 true);
  }

  /**
   * @brief Copy shape/stride metadata and describe a borrowed strided payload.
   *
   * @tparam T Supported mutable, non-volatile scalar type determining the DLPack dtype.
   * @param data Borrowed payload; retain it through completion of queued GPU work.
   * @param shape Copied extents; empty denotes a scalar.
   * @param strides Copied signed element strides, with one entry per axis.
   * @param device Explicit declared payload placement.
   * @param byte_offset Byte displacement to the logical first element.
   * @throws Error If validation fails; std::runtime_error if the C contract mismatches.
   * @throws std::bad_alloc If owned host metadata cannot be allocated.
   */
  template <detail::DescriptorScalar T>
  [[nodiscard]] TensorDescriptor make_tensor_descriptor(T* data,
                                                        std::span<const std::int64_t> shape,
                                                        std::span<const std::int64_t> strides,
                                                        DLDevice device,
                                                        std::uint64_t byte_offset = 0) {
    return detail::TensorDescriptorFactory::make(data,
                                                 shape,
                                                 strides,
                                                 detail::descriptor_dtype_for<T>(),
                                                 device,
                                                 byte_offset,
                                                 false);
  }

}  // namespace curf

#endif  // CURF_INCLUDE_CURF_TENSOR_HPP_
