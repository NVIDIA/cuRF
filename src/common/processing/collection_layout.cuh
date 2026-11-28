// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#ifndef CURF_COMMON_PROCESSING_COLLECTION_LAYOUT_CUH_
#define CURF_COMMON_PROCESSING_COLLECTION_LAYOUT_CUH_

#include <math_constants.h>

#include <algorithm>
#include <initializer_list>
#include <utility>
#include <vector>

#include "common/processing/requirements.hpp"
#include "common/processing/runtime_layout.hpp"

namespace curf::detail::collection {
  using Shape = std::vector<std::int64_t>;
  inline constexpr unsigned threads = 128;

  inline unsigned blocks(std::int64_t count) {
    return static_cast<unsigned>(std::min<std::int64_t>(1 + (count - 1) / threads, 65535));
  }

  inline std::int64_t elements(const Shape& shape) {
    const auto count = compact_storage_bytes(shape, 1);
    if (count > INT64_MAX) throw std::invalid_argument("Detection extent overflows");
    return static_cast<std::int64_t>(count);
  }

  inline int real_bits(const DLTensor* tensor) {
    if (!tensor || tensor->dtype.code != kDLFloat ||
        (tensor->dtype.bits != 32 && tensor->dtype.bits != 64))
      throw std::invalid_argument("Expected real float or double tensor");
    return tensor->dtype.bits;
  }

  inline RuntimeLayout role(const DLTensor* tensor, int code, int bits, const Shape& shape) {
    if (tensor && tensor->ndim == 0 && shape.empty()) {
      DLTensor scalar = *tensor;
      std::int64_t one = 1;
      scalar.ndim = 1;
      scalar.shape = &one;
      scalar.strides = &one;
      return runtime_layout(&scalar, code, bits);
    }
    auto result = runtime_layout(tensor, code, bits);
    if (result.shape != shape)
      throw std::invalid_argument("Detection tensor shape disagrees with its role");
    return result;
  }

  inline RuntimeLayout optional(const DLTensor* tensor, int code, int bits, const Shape& shape) {
    return tensor ? role(tensor, code, bits, shape) : RuntimeLayout{};
  }

  inline void disjoint(std::initializer_list<const RuntimeLayout*> inputs,
                       std::initializer_list<const RuntimeLayout*> outputs) {
    for (auto out = outputs.begin(); out != outputs.end(); ++out) {
      for (const auto* input : inputs) {
        if (metadata_regions_overlap((*out)->region, input->region))
          throw std::invalid_argument("Detection output overlaps input");
      }
      for (auto earlier = outputs.begin(); earlier != out; ++earlier) {
        if (metadata_regions_overlap((*out)->region, (*earlier)->region))
          throw std::invalid_argument("Detection outputs overlap");
      }
    }
  }

  inline void publish_shapes(const void* record,
                             std::size_t record_size,
                             const DLTensor* input,
                             std::initializer_list<const Shape*> shapes,
                             std::int64_t* output,
                             std::uint64_t capacity,
                             const DLTensor* other_input = nullptr,
                             std::initializer_list<MetadataRegion> controls = {}) {
    if (!record) throw std::invalid_argument("Requirements record is required");
    std::size_t size = 0;
    for (const auto* shape : shapes) size += shape->size();
    if ((!output && capacity) || (output && capacity < size))
      throw std::invalid_argument("Requirements shape capacity is invalid");
    const auto record_region =
        metadata_region_for(std::span(static_cast<const unsigned char*>(record), record_size));
    const auto shape_region = metadata_region_for(std::span(output, output ? size : 0));
    require_disjoint_metadata(record_region, shape_region);
    for (const auto* tensor : {input, other_input}) {
      if (!tensor) continue;
      const auto rank = static_cast<std::size_t>(std::max(tensor->ndim, 0));
      const MetadataRegion borrowed[] = {
          metadata_region_for(std::span(tensor, 1)),
          metadata_region_for(std::span(tensor->shape, tensor->shape ? rank : 0)),
          metadata_region_for(std::span(tensor->strides, tensor->strides ? rank : 0))};
      for (const auto region : borrowed) {
        require_disjoint_metadata(record_region, region);
        require_disjoint_metadata(shape_region, region);
      }
    }
    for (const auto region : controls) {
      require_disjoint_metadata(record_region, region);
      require_disjoint_metadata(shape_region, region);
    }
    if (output) {
      for (const auto* shape : shapes) output = std::copy(shape->begin(), shape->end(), output);
    }
  }

  inline curf_tensor_requirements requirement(const Shape& shape,
                                              std::uint8_t code,
                                              std::uint8_t bits) {
    const std::uint64_t bytes = bits / 8;
    return {{code, bits, 1},
            static_cast<std::int32_t>(shape.size()),
            bytes,
            compact_storage_bytes(shape, bytes)};
  }

  // The empty constructor measures the same aligned allocations as execution.
  class ScratchArena {
   public:
    ScratchArena() = default;
    explicit ScratchArena(const RuntimeLayout& workspace)
        : data_(static_cast<unsigned char*>(workspace.data)), capacity_(workspace.count) {
      if (workspace.shape.size() != 1 || workspace.strides[0] != 1 ||
          reinterpret_cast<std::uintptr_t>(data_) % alignment)
        throw std::invalid_argument(
            "Detection workspace must be a 256-byte aligned CUDA byte vector");
    }

    void* take(std::uint64_t bytes) {
      if (!bytes) return nullptr;
      const auto offset = checked_span_add(used_, alignment - 1) / alignment * alignment;
      used_ = checked_span_add(offset, bytes);
      if (used_ > capacity_) throw std::invalid_argument("Detection workspace is too small");
      return data_ ? data_ + offset : nullptr;
    }

    std::uint64_t used() const { return used_; }
    void require(std::uint64_t bytes) const {
      if (bytes > capacity_) throw std::invalid_argument("Detection workspace is too small");
    }

   private:
    static constexpr std::uint64_t alignment = 256;
    unsigned char* data_ = nullptr;
    std::uint64_t capacity_ = UINT64_MAX;
    std::uint64_t used_ = 0;
  };

  class Scratch {
   public:
    Scratch(std::uint64_t bytes, cudaStream_t stream, ScratchArena* arena = nullptr)
        : stream_(stream), owned_(!arena) {
      if (arena)
        data_ = arena->take(bytes);
      else if (bytes)
        cuda_check(cudaMallocAsync(&data_, bytes, stream));
    }
    ~Scratch() {
      if (data_ && owned_) static_cast<void>(cudaFreeAsync(data_, stream_));
    }
    Scratch(const Scratch&) = delete;
    Scratch& operator=(const Scratch&) = delete;

    template <typename T>
    T* as() const {
      return static_cast<T*>(data_);
    }

    void close() {
      if (data_ && owned_) cuda_check(cudaFreeAsync(data_, stream_));
      data_ = nullptr;
    }

   private:
    cudaStream_t stream_;
    bool owned_;
    void* data_ = nullptr;
  };

  template <typename T>
  __device__ T read(const RuntimeIndex& tensor, std::int64_t index) {
    return static_cast<const T*>(tensor.data)[tensor.offset(index)];
  }

  template <typename T>
  __device__ void write(const RuntimeIndex& tensor, std::int64_t index, T value) {
    static_cast<T*>(tensor.data)[tensor.offset(index)] = value;
  }

  __device__ inline void flag(const RuntimeIndex& status, std::int64_t item, std::uint32_t flags) {
    if (flags) atomicOr(static_cast<std::uint32_t*>(status.data) + status.offset(item), flags);
  }

  __device__ inline std::int64_t active_count(const RuntimeIndex& counts,
                                              std::int64_t item,
                                              std::int64_t capacity) {
    return counts.data ? read<std::int64_t>(counts, item) : capacity;
  }
}  // namespace curf::detail::collection
#endif
