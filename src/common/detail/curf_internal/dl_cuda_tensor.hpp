// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <dlpack/dlpack.h>

#include <cassert>
#include <curf_internal/native_tensor.hpp>

namespace curf::internal {
  // DLPack has no complex integer encoding for ci16.
  constexpr DLDataType dl_data_type(DType dtype) noexcept {
    switch (dtype) {
      case DType::f16:
        return {kDLFloat, 16, 1};
      case DType::f32:
        return {kDLFloat, 32, 1};
      case DType::f64:
        return {kDLFloat, 64, 1};
      case DType::c64:
        return {kDLComplex, 64, 1};
      case DType::c128:
        return {kDLComplex, 128, 1};
      case DType::i8:
        return {kDLInt, 8, 1};
      case DType::i16:
        return {kDLInt, 16, 1};
      case DType::i32:
        return {kDLInt, 32, 1};
      case DType::i64:
        return {kDLInt, 64, 1};
      case DType::u8:
        return {kDLUInt, 8, 1};
      case DType::u16:
        return {kDLUInt, 16, 1};
      case DType::u32:
        return {kDLUInt, 32, 1};
      case DType::u64:
        return {kDLUInt, 64, 1};
      case DType::boolean:
        return {kDLBool, 8, 1};
      case DType::ci16:
        return {};
    }
    return {};
  }

  // Wrap an admitted CUDA view. The caller owns the data, layout and strides.
  inline DLTensor dl_cuda_tensor(void* data,
                                 Device device,
                                 int ordinal,
                                 DLDataType dtype,
                                 int rank,
                                 const std::int64_t* shape,
                                 const std::int64_t* strides) noexcept {
    assert(gpu_memory(device) && ordinal >= 0 && dtype.bits > 0 && dtype.lanes > 0);
    const DLDevice placement =
        device == Device::cuda_managed ? DLDevice{kDLCUDAManaged, 0} : DLDevice{kDLCUDA, ordinal};
    return {data,
            placement,
            rank,
            dtype,
            const_cast<std::int64_t*>(shape),
            const_cast<std::int64_t*>(strides),
            0};
  }

  inline DLTensor dl_cuda_tensor(const Tensor& tensor,
                                 DLDataType dtype,
                                 bool scalar = false) noexcept {
    const TensorLayout& layout = tensor.layout();
    return dl_cuda_tensor(tensor.data(),
                          tensor.device(),
                          tensor.device_id(),
                          dtype,
                          scalar ? 0 : layout.rank,
                          scalar ? nullptr : layout.shape.data(),
                          scalar ? nullptr : layout.strides.data());
  }
}  // namespace curf::internal
