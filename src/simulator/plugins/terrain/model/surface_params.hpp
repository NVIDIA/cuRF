// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <curf/simulator/config/schema.hpp>

#include "../../../../simulation/terrain/model/surface_params.hpp"
namespace curf::terrain {
  /**
   * Resolves a schema-normalized configuration: the preset's values, then the style's
   * shape when terrain.style is set, then each explicit key. Throws ParamError
   * (curf/simulator/config/params.hpp) with a static message naming the key and its allowed
   * range. Logs a warning for roughness below 4 and for an elevation range outside the one that
   * keeps the style's landform class.
   */
  SurfaceParams resolve_surface_params(const Params& params);

}  // namespace curf::terrain
