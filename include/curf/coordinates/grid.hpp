// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cstdint>
namespace curf {
  /** A regular nx x ny scene-frame grid for IEnvironmentModel::grid(). */
  struct GridSpec {     // scene frame
    double origin[2];   ///< m
    double spacing[2];  ///< m
    std::int32_t nx, ny;
  };

}  // namespace curf
