// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <curf/simulator/config/params.hpp>

#include "clutter/regions.hpp"

namespace curf::land_clutter {
  /**
   * Read and check the params (already validated against the schema). Throws a Status
   * (from formatted()) naming the offending `$.params...` path.
   */
  ClutterSpec parse_clutter(const Params& params);

}  // namespace curf::land_clutter
