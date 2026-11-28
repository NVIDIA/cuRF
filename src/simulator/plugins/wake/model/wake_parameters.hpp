// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <curf/simulator/config/params.hpp>
#include <curf/simulator/config/schema.hpp>

#include "model/wake_values.hpp"

namespace curf::wake {
  const ParamSchema& wake_schema() noexcept;

  // Reads parameters that passed wake_schema(); throws ParamError with a static message for
  // a value out of range, a frozen epoch without frozen evaluation, a repeated mesh_id, or a
  // film that never fades (fade_threshold_db 0) without max_age_s.
  // The schema and reader are the shared extension point of the wake components: each
  // component adds its keys to wake_fields and reads them here.
  WakeParameters read_wake_parameters(const Params& params);

}  // namespace curf::wake
