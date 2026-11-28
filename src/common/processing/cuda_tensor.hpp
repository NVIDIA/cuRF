// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#ifndef CURF_SRC_DETAIL_COMMON_CUDA_TENSOR_HPP_
#define CURF_SRC_DETAIL_COMMON_CUDA_TENSOR_HPP_

#include <cuda.h>
#include <cuda_runtime_api.h>
#include <dlpack/dlpack.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <limits>
#include <span>
#include <stdexcept>

#include "common/processing/diagnostics.hpp"
#include "common/processing/driver_api.hpp"
#include "common/processing/layout_span.hpp"
#include "common/processing/payload_addresses.hpp"
#include "curf/error.hpp"

namespace curf::detail {

  /// @brief Translate an observed driver error while preserving its native code.
  inline void driver_check(CUresult code) {
    if (code == CUDA_SUCCESS) return;
    const char* message = "CUDA driver operation failed";
    static_cast<void>(driver::error_string(code, &message));
    curf_error error = CURF_ERROR_INIT;
    write_error(&error, CURF_ERROR_DOMAIN_CUDA_DRIVER, code, {}, message);
    throw Error(CURF_ERROR_CUDA, error);
  }

  /// @brief Translate an observed runtime error without waiting for GPU completion.
  inline void cuda_check(cudaError_t code) {
    if (code == cudaSuccess) {
      return;
    }
    curf_error error = CURF_ERROR_INIT;
    write_error(&error, CURF_ERROR_DOMAIN_CUDA_RUNTIME, code, {}, cudaGetErrorString(code));
    throw Error(code == cudaErrorMemoryAllocation ? CURF_ERROR_OUT_OF_MEMORY : CURF_ERROR_CUDA,
                error);
  }

  /// @brief Require the stream to belong to the current or lazily initialized runtime context.
  inline void check_stream_context(cudaStream_t stream) {
    CUcontext current = nullptr, owner = nullptr;
    driver_check(driver::context_current(&current));
    if (!current) {
      int ordinal = 0;
      cuda_check(cudaGetDevice(&ordinal));
      cuda_check(cudaSetDevice(ordinal));
      driver_check(driver::context_current(&current));
    }
    driver_check(driver::stream_context(stream, &owner));
    if (current != owner) throw std::invalid_argument("Stream belongs to a different CUDA context");
  }

  /// @brief Report a supported-contract boundary rather than an invalid numerical result.
  [[noreturn]] inline void unsupported(const char* message) {
    curf_error error = CURF_ERROR_INIT;
    write_error(&error, 0, 0, {}, message);
    throw Error(CURF_ERROR_NOT_SUPPORTED, error);
  }

  /// @brief Reject unqualified capture before accessing resources or submitting work.
  inline void reject_capture(cudaStream_t stream) {
    cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
    cuda_check(cudaStreamIsCapturing(stream, &status));
    if (status != cudaStreamCaptureStatusNone) {
      unsupported("This processing path is not capture-qualified");
    }
  }

  /// @brief Validate the rank, scalar type and named extents needed by a numerical role.
  inline void tensor_metadata(const DLTensor* tensor, int rank, int code, int bits) {
    if (!tensor || tensor->ndim != rank || !tensor->shape || tensor->dtype.code != code ||
        tensor->dtype.bits != bits || tensor->dtype.lanes != 1) {
      throw std::invalid_argument("Tensor rank or dtype does not match the SAR role");
    }
    std::int64_t count = 1;
    for (int i = 0; i < rank; ++i) {
      if (tensor->shape[i] < 0 ||
          (tensor->shape[i] > 0 &&
           count > std::numeric_limits<std::int64_t>::max() / tensor->shape[i])) {
        throw std::invalid_argument("Tensor extents or element count are invalid");
      }
      count *= tensor->shape[i];
    }
  }

  /// @brief Borrow a validated rank-one/two payload view with its conservative address hull.
  struct TensorView {
    void* data = nullptr;
    std::int64_t n0 = 0, n1 = 1, s0 = 1, s1 = 0;
    MetadataRegion region{0, 0, true};
  };

  /// @brief Normalize harmless strides and validate execution layout, alignment and device access.
  inline TensorView tensor_view(const DLTensor* tensor,
                                int rank,
                                int code,
                                int bits,
                                bool host = false) {
    tensor_metadata(tensor, rank, code, bits);
    std::array<std::int64_t, 2> strides{};
    std::int64_t compact = 1;
    for (int i = rank - 1; i >= 0; --i) {
      strides[i] = tensor->strides ? tensor->strides[i] : compact;
      if (tensor->shape[i] <= 1)
        strides[i] = 1;
      else if (strides[i] <= 0)
        throw std::invalid_argument("Non-singleton execution axes require positive strides");
      if (!tensor->strides && i > 0) {
        const auto extent = std::max<std::int64_t>(tensor->shape[i], 1);
        if (compact > std::numeric_limits<std::int64_t>::max() / extent)
          throw std::out_of_range("Compact execution strides overflow");
        compact *= extent;
      }
    }
    const auto span = analyze_layout_span(std::span(tensor->shape, rank),
                                          std::span(strides.data(), rank),
                                          bits / 8);
    if (span.after > static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max())) {
      throw std::out_of_range("Tensor byte span exceeds signed execution indexing");
    }
    if (rank == 2 && tensor->shape[0] > 1 && tensor->shape[1] > 1) {
      const int low = strides[0] <= strides[1] ? 0 : 1;
      if (checked_span_add(1, checked_span_multiply(tensor->shape[low] - 1, strides[low])) >
          static_cast<std::uint64_t>(strides[1 - low])) {
        throw std::invalid_argument("Tensor layout is not provably injective");
      }
    }
    const auto addresses = check_payload_addresses(reinterpret_cast<std::uintptr_t>(tensor->data),
                                                   tensor->byte_offset,
                                                   span);
    const auto address = span.empty ? 0 : addresses.data + addresses.byte_offset;
    const std::uint64_t alignment = host && code == kDLComplex ? bits / 16 : bits / 8;
    if (address % alignment) {
      throw std::invalid_argument("Tensor payload is misaligned");
    }
    if (host) {
      if ((tensor->device.device_type != kDLCPU && tensor->device.device_type != kDLCUDAHost) ||
          tensor->device.device_id != 0) {
        throw std::invalid_argument("Host window output requires CPU/pinned storage");
      }
    } else {
      int current = 0;
      cuda_check(cudaGetDevice(&current));
      if (tensor->device.device_type == kDLCUDA) {
        if (tensor->device.device_id != current) {
          throw std::invalid_argument("Tensor CUDA ordinal differs from current device");
        }
      } else if (tensor->device.device_type != kDLCUDAManaged || tensor->device.device_id != 0) {
        throw std::invalid_argument("CUDA execution requires CUDA or managed tensors");
      }
      if (!span.empty) {
        cudaPointerAttributes attributes{};
        cuda_check(cudaPointerGetAttributes(&attributes, reinterpret_cast<void*>(address)));
        if (tensor->device.device_type == kDLCUDAManaged &&
            attributes.type != cudaMemoryTypeManaged) {
          throw std::invalid_argument("Managed descriptor requires a managed allocation");
        }
        if (attributes.type != cudaMemoryTypeManaged &&
            (attributes.type != cudaMemoryTypeDevice || attributes.device != current)) {
          throw std::invalid_argument("Tensor payload is not accessible device memory");
        }
      }
    }
    return {reinterpret_cast<void*>(address),
            tensor->shape[0],
            rank == 2 ? tensor->shape[1] : 1,
            strides[0],
            rank == 2 ? strides[1] : 0,
            addresses.reachable};
  }

  /// @brief Conservatively reject input/output address-hull overlap before submission.
  inline void disjoint(TensorView input, TensorView output) {
    if (metadata_regions_overlap(input.region, output.region)) {
      throw std::invalid_argument("SAR output overlaps an input address span");
    }
  }
}  // namespace curf::detail
#endif  // CURF_SRC_DETAIL_COMMON_CUDA_TENSOR_HPP_
