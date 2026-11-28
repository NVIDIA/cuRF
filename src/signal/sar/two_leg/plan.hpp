// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cufft.h>

#include <curf_internal/cufft_status.hpp>
#include <curf_internal/prepared_fft.hpp>
#include <sar/two_leg/image.hpp>
namespace curf::scene::detail::backprojection {
  // Owning batched 1-D Z2Z plan with a caller-owned work area.
  struct Plan {
    curf::detail::PreparedFftPlan fft;
    std::size_t workspace_bytes = 0;

    Status make(int length, int batch) noexcept {
      const curf::detail::FftPlanResult result =
          fft.prepare(length, batch, CUFFT_Z2Z, workspace_bytes);
      return internal::cufft_status(result.code, result.operation);
    }

    Status attach(void* workspace, cudaStream_t stream) noexcept {
      const curf::detail::FftPlanResult result = fft.bind(stream, workspace);
      return internal::cufft_status(result.code, result.operation);
    }

    // In place, unnormalized inverse transform (exponent +i2pi).
    Status inverse(c128* data) noexcept {
      const curf::detail::FftPlanResult result = fft.submit(data, data, CUFFT_INVERSE);
      return internal::cufft_status(result.code, result.operation);
    }

    static Status inverse_callback(void* context, c128* data) noexcept {
      if (!context) return invalid("SAR inverse transform requires a plan");
      return static_cast<Plan*>(context)->inverse(data);
    }

    bool created() const noexcept { return fft.created(); }

    // The caller proves retirement on the owning device before closing.
    Status close() noexcept {
      const curf::detail::FftPlanResult result = fft.close();
      if (result.code == CUFFT_SUCCESS) workspace_bytes = 0;
      return internal::cufft_status(result.code, result.operation);
    }
  };
}  // namespace curf::scene::detail::backprojection
