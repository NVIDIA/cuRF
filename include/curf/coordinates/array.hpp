// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <array>
namespace curf::radio {
  /**
   * Rotate body offset p into scene axes with unit quaternion q = [w,x,y,z]:
   * t = 2*(q_vec x p), result = p + q_w*t + q_vec x t. Rotation only, no
   * translation. The caller checks finite inputs and unit norm.
   */
  inline std::array<double, 3> rotate_array_offset(const double* q, const double* p) noexcept {
    const std::array<double, 3> t{2 * (q[2] * p[2] - q[3] * p[1]),
                                  2 * (q[3] * p[0] - q[1] * p[2]),
                                  2 * (q[1] * p[1] - q[2] * p[0])};
    return {p[0] + q[0] * t[0] + q[2] * t[2] - q[3] * t[1],
            p[1] + q[0] * t[1] + q[3] * t[0] - q[1] * t[2],
            p[2] + q[0] * t[2] + q[1] * t[1] - q[2] * t[0]};
  }
}  // namespace curf::radio
