// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <matx.h>

#include <cmath>
#include <cuda/std/array>
#include <limits>
#include <stdexcept>

#include "common/processing/matx_guard.hpp"
#include "common/processing/matx_views.hpp"
#include "signal/sar/autofocus/phase_mapping.hpp"

namespace curf::detail {
  namespace {
    /// @brief Execute only MatX's allocation-free LINEAR value path, excluding spline preparation.
    /// The qualified Interp1Op PreRun instantiates unrelated cuSPARSE setup even for LINEAR. Its
    /// linear search/value evaluation uses only x/v/xq, so MatX apply_idx safely owns this launch.
    template <typename Operation>
    struct LinearValue {
      Operation interpolation;

      __host__ __device__ double operator()(cuda::std::array<matx::index_t, 1> index,
                                            [[maybe_unused]] auto shape) const {
        return interpolation.template operator()<matx::detail::DefaultCapabilities>(index[0]);
      }
    };

    /// @brief Preserve source host-resampling double arithmetic, with explicit sampling and GPU
    /// execution.
    template <typename T>
    void assign(const DLTensor* input,
                const DLTensor* output,
                double origin,
                double step,
                double pulse_origin,
                double pulse_step,
                cudaStream_t stream) {
      const auto in = device_layout(input, kDLFloat, sizeof(T) * 8);
      const auto out = device_layout(output, kDLFloat, sizeof(T) * 8);
      if (in.rank != 1 || out.rank != 1 || in.shape[0] < 2 || out.shape[0] < 1 ||
          !std::isfinite(origin) || !std::isfinite(step) || !(step > 0) ||
          !std::isfinite(pulse_origin) || !std::isfinite(pulse_step) || pulse_step == 0)
        throw std::invalid_argument("Phase transfer requires finite explicit uniform sampling");
      if (in.shape[0] > std::numeric_limits<int>::max() ||
          out.shape[0] > std::numeric_limits<int>::max())
        unsupported("Phase transfer lengths exceed the initial INT_MAX profile");
      if (metadata_regions_overlap(in.region, out.region))
        throw std::invalid_argument("Phase transfer input/output must be disjoint");
      // Extended host arithmetic keeps physical origins out of the device search and preflights
      // both query endpoints. The ordered source and linear target then bound every interior query.
      const long double source_last = origin + static_cast<long double>(in.shape[0] - 1) * step;
      const long double pulse_last =
          pulse_origin + static_cast<long double>(out.shape[0] - 1) * pulse_step;
      if (source_last > std::numeric_limits<double>::max() || pulse_origin < origin ||
          pulse_origin > source_last || pulse_last < origin || pulse_last > source_last)
        throw std::invalid_argument(
            "Phase transfer query lies outside finite closed source support");
      const double first =
          static_cast<double>((static_cast<long double>(pulse_origin) - origin) / step);
      const double increment = static_cast<double>(static_cast<long double>(pulse_step) / step);
      if (!std::isfinite(first) || !std::isfinite(increment) || increment == 0)
        throw std::invalid_argument("Phase transfer index coordinates are unrepresentable");
      check_stream_context(stream);
      invoke_matx([&] {
        auto destination = matx_view<T, 1>(out);
        const auto values = matx::as_double(matx_view<T, 1>(in));
        const auto x = matx::range<0>(cuda::std::array<matx::index_t, 1>{in.shape[0]}, 0.0, 1.0);
        const auto query =
            matx::range<0>(cuda::std::array<matx::index_t, 1>{out.shape[0]}, first, increment);
        const auto interpolation = matx::interp1(x, values, query, matx::InterpMethod::LINEAR);
        (destination =
             matx::apply_idx(LinearValue<decltype(interpolation)>{interpolation},
                             matx::zeros<int>(cuda::std::array<matx::index_t, 1>{out.shape[0]})))
            .run(stream);
      });
      cuda_check(cudaGetLastError());
    }
  }  // namespace

  void map_pga_phase(const DLTensor* input,
                     const DLTensor* output,
                     double source_origin,
                     double source_step,
                     double pulse_origin,
                     double pulse_step,
                     cudaStream_t stream) {
    if (!input || input->dtype.code != kDLFloat)
      throw std::invalid_argument("Phase transfer requires real float32/64 input");
    if (input->dtype.bits == 32)
      assign<float>(input, output, source_origin, source_step, pulse_origin, pulse_step, stream);
    else if (input->dtype.bits == 64)
      assign<double>(input, output, source_origin, source_step, pulse_origin, pulse_step, stream);
    else
      throw std::invalid_argument("Phase transfer requires real float32/64 input");
  }
}  // namespace curf::detail
