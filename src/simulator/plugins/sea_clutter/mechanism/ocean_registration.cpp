// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Registration of curf.sea_clutter.ocean: the mechanism's identity, schema, factory
 * and model slots.
 */
#include "mechanism/ocean_registration.hpp"

#include <curf/simulator/stage.hpp>
#include <iterator>

#include "mechanism/ocean_mechanism.hpp"

namespace curf::sea_clutter {
  namespace {
    // The sea, and the optional hulls: curf.complex_scene.mesh models.
    constexpr ModelSlotInfo kOceanSlots[] = {{"sea", "IEnvironmentModel", 1, 0, kRequiredSeaFields},
                                             {"hulls", kHullInterface, 1, 0, 0, true, true}};
  }  // namespace

  Status register_ocean_mechanism(Registry& registry) noexcept {
    return registry.add_model({kOceanMechanismInfo,
                               &ocean_mechanism_schema(),
                               {nullptr,
                                [](void*, const Params& params, IModel*& out) noexcept {
                                  return create_ocean_mechanism(params, out);
                                },
                                [](void*, IModel* model) noexcept { delete model; }},
                               {},
                               kOceanSlots,
                               std::size(kOceanSlots)});
  }
}  // namespace curf::sea_clutter
