// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief The opt-in check of a source's frame indices (OcclusionSettings::check_frames):
 * the fills' frame indices that are not below the posed frame count, counted on the device.
 */
#pragma once

#include <cuda_runtime_api.h>

#include <cstdint>
#include <curf/core/status.hpp>

namespace curf::complex_scene {
  // errors[0] += the number of frames[0, count) that are >= posed.
  Status launch_count_frame_errors(std::int64_t count,
                                   const std::uint32_t* frames,
                                   std::uint32_t posed,
                                   unsigned long long* errors,
                                   cudaStream_t stream) noexcept;
}  // namespace curf::complex_scene
