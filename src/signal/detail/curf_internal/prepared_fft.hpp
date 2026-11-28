// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cufft.h>
#include <driver_types.h>

#include <cstddef>
#include <cstdint>

namespace curf::detail {
  struct FftPlanResult {
    cufftResult code = CUFFT_SUCCESS;
    const char* operation = nullptr;
  };

  // Owns the vendor plan. Callers prove stream/graph retirement before close,
  // and choose whether to retain a handle whose retirement cannot be proven.
  class PreparedFftPlan {
   public:
    PreparedFftPlan() = default;
    PreparedFftPlan(const PreparedFftPlan&) = delete;
    PreparedFftPlan& operator=(const PreparedFftPlan&) = delete;

    FftPlanResult prepare(std::int64_t length,
                          std::int64_t batch,
                          cufftType type,
                          std::size_t& workspace,
                          std::size_t* estimate = nullptr,
                          bool* estimated = nullptr) noexcept;
    // Bind the execution stream and any required work area before submitting transforms.
    FftPlanResult bind(cudaStream_t stream, void* workspace) const noexcept;
    FftPlanResult submit(void* input, void* output, int direction) const noexcept;
    FftPlanResult close() noexcept;

    bool created() const noexcept { return handle_ != CUFFT_PLAN_NULL; }
    bool planned() const noexcept { return state_ == State::planned; }

   private:
    std::size_t workspace_bytes_ = 0;
    cufftHandle handle_ = CUFFT_PLAN_NULL;
    enum class State { empty, failed, zero_batch, planned };
    State state_ = State::empty;
  };
}  // namespace curf::detail
