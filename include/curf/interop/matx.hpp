// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/**
 * @file
 * @brief Register materialized MatX tensors for the framework-independent C++ API.
 */
#ifndef CURF_INCLUDE_CURF_INTEROP_MATX_HPP_
#define CURF_INCLUDE_CURF_INTEROP_MATX_HPP_
#include <matx.h>
#include <matx/version_config.h>

#include <type_traits>

#include "curf/tensor_argument.hpp"

static_assert(MATX_VERSION_MAJOR == 1 && MATX_VERSION_MINOR == 1 && MATX_VERSION_PATCH == 0,
              "cuRF MatX integration requires MatX 1.1.0.");
static_assert(sizeof(matx::index_t) == 8, "cuRF MatX integration requires 64-bit indices.");

namespace curf::detail {
  template <class T, int Rank, class Desc>
  struct TensorInterop<::matx::tensor_t<T, Rank, Desc>> {
    static constexpr bool enabled = true;
    static constexpr bool writable = !std::is_const_v<T>;

    template <class Tensor>
    static TensorExport export_tensor(const Tensor& tensor) {
      if constexpr (Rank == 0) {
        // MatX 1.1's scalar exporter instantiates an unavailable indexed stride. Export a
        // storage-sharing one-element MatX view, then describe that same payload as a scalar.
        auto scalar = tensor;
        auto element = scalar.View({1});
        auto result = TensorExport::adopt(element.ToDlPackVersioned());
        result.describe_scalar();
        return result;
      } else {
        return TensorExport::adopt(tensor.ToDlPackVersioned());
      }
    }
  };

}  // namespace curf::detail
#endif  // CURF_INCLUDE_CURF_INTEROP_MATX_HPP_
