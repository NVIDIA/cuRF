// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include <cufftXt.h>

#include <curf_internal/compact_fft.hpp>
#include <curf_internal/prepared_fft.hpp>
#include <limits>

namespace curf::detail {
  cufftResult plan_compact_fft(cufftHandle handle,
                               std::int64_t length,
                               std::int64_t batch,
                               cufftType type,
                               std::size_t* workspace,
                               std::size_t* estimate,
                               bool* estimated) noexcept {
    if (estimated) *estimated = false;
    if (!workspace || length < 1 || batch < 1 || length > std::numeric_limits<int>::max() ||
        batch > std::numeric_limits<int>::max() ||
        (type != CUFFT_C2C && type != CUFFT_Z2Z && type != CUFFT_R2C && type != CUFFT_D2Z))
      return CUFFT_INVALID_VALUE;
    const bool real = type == CUFFT_R2C || type == CUFFT_D2Z;
    const bool wide = type == CUFFT_Z2Z || type == CUFFT_D2Z;
    const cudaDataType complex_type = wide ? CUDA_C_64F : CUDA_C_32F;
    const cudaDataType input_type = real ? (wide ? CUDA_R_64F : CUDA_R_32F) : complex_type;
    const long long output_length = real ? length / 2 + 1 : length;
    long long dimensions[]{length}, input_embed[]{length}, output_embed[]{output_length};
    if (estimate) {
      const cufftResult status = cufftXtGetSizeMany(handle,
                                                    1,
                                                    dimensions,
                                                    input_embed,
                                                    1,
                                                    length,
                                                    input_type,
                                                    output_embed,
                                                    1,
                                                    output_length,
                                                    complex_type,
                                                    batch,
                                                    estimate,
                                                    complex_type);
      if (status != CUFFT_SUCCESS) return status;
      if (estimated) *estimated = true;
    }
    return cufftXtMakePlanMany(handle,
                               1,
                               dimensions,
                               input_embed,
                               1,
                               length,
                               input_type,
                               output_embed,
                               1,
                               output_length,
                               complex_type,
                               batch,
                               workspace,
                               complex_type);
  }

  FftPlanResult PreparedFftPlan::prepare(std::int64_t length,
                                         std::int64_t batch,
                                         cufftType type,
                                         std::size_t& workspace,
                                         std::size_t* estimate,
                                         bool* estimated) noexcept {
    if (created()) return {CUFFT_INVALID_PLAN, "FFT plan already exists"};
    state_ = State::failed;
    workspace = 0;
    if (estimate) *estimate = 0;
    if (estimated) *estimated = false;
    if (length < 1 || length > std::numeric_limits<int>::max() || batch < 0 ||
        batch > std::numeric_limits<int>::max() ||
        (type != CUFFT_C2C && type != CUFFT_Z2Z && type != CUFFT_R2C && type != CUFFT_D2Z))
      return {CUFFT_INVALID_VALUE, "Invalid compact FFT signature"};
    cufftHandle candidate = CUFFT_PLAN_NULL;
    cufftResult code = cufftCreate(&candidate);
    if (code != CUFFT_SUCCESS) return {code, "cufftCreate failed"};
    handle_ = candidate;

    code = cufftSetAutoAllocation(handle_, 0);
    if (code != CUFFT_SUCCESS) return {code, "cufftSetAutoAllocation failed"};
    if (!batch) {
      state_ = State::zero_batch;
      return {};
    }
    code = plan_compact_fft(handle_, length, batch, type, &workspace, estimate, estimated);
    if (code != CUFFT_SUCCESS) return {code, "Compact cuFFT planning failed"};
    state_ = State::planned;
    workspace_bytes_ = workspace;
    return {};
  }

  FftPlanResult PreparedFftPlan::bind(cudaStream_t stream, void* workspace) const noexcept {
    if (state_ == State::zero_batch) return {};
    if (!planned()) return {CUFFT_INVALID_PLAN, "FFT plan is not prepared"};
    if (workspace_bytes_ && !workspace) return {CUFFT_INVALID_VALUE, "FFT workspace is required"};
    cufftResult code = cufftSetStream(handle_, stream);
    if (code != CUFFT_SUCCESS) return {code, "cufftSetStream failed"};
    if (!workspace_bytes_) return {};
    code = cufftSetWorkArea(handle_, workspace);
    return code == CUFFT_SUCCESS ? FftPlanResult{} : FftPlanResult{code, "cufftSetWorkArea failed"};
  }

  FftPlanResult PreparedFftPlan::submit(void* input, void* output, int direction) const noexcept {
    if (state_ == State::zero_batch) return {};
    if (!planned()) return {CUFFT_INVALID_PLAN, "FFT plan is not prepared"};
    const cufftResult code = cufftXtExec(handle_, input, output, direction);
    return code == CUFFT_SUCCESS ? FftPlanResult{} : FftPlanResult{code, "cufftXtExec failed"};
  }

  FftPlanResult PreparedFftPlan::close() noexcept {
    if (!created()) {
      state_ = State::empty;
      return {};
    }
    state_ = State::failed;
    const cufftResult code = cufftDestroy(handle_);
    if (code != CUFFT_SUCCESS) return {code, "cufftDestroy failed"};
    handle_ = CUFFT_PLAN_NULL;
    workspace_bytes_ = 0;
    state_ = State::empty;
    return {};
  }
}  // namespace curf::detail
