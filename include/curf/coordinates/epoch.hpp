// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cstdint>

namespace curf {
  /** An absolute time as integer nanoseconds on the GPS time scale. */
  struct Epoch {
    std::int64_t gps_ns;
  };

}  // namespace curf
