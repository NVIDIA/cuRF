// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Registers the receiver hardware effects with their schemas and factories.
 */
#include "src/registration.hpp"

#include <curf/simulator/runtime/factory.hpp>

#include "src/adc.hpp"
#include "src/filter.hpp"
#include "src/schema.hpp"
#include "src/stc.hpp"

namespace curf::receiver_hw {
  namespace {
    template <class Effect>
    Status add_effect(Registry& registry,
                      const ModelInfo& info,
                      const ParamSchema& schema) noexcept {
      return registry.add_model({info,
                                 &schema,
                                 {nullptr,
                                  [](void*, const Params& params, IModel*& out) noexcept {
                                    return create_model<Effect>(out, params);
                                  },
                                  delete_model},
                                 {}});
    }
  }  // namespace

  Status register_effects(Registry& registry) noexcept {
    Status status = add_effect<Stc>(registry,
                                    effect_info(kStcType, ReusePolicy::immutable_model),
                                    stc_schema());
    if (is_ok(status))
      status = add_effect<Filter>(registry,
                                  effect_info(kFilterType, ReusePolicy::gpu_complete),
                                  filter_schema());
    if (is_ok(status))
      status = add_effect<Adc>(registry,
                               effect_info(kAdcType, ReusePolicy::immutable_model),
                               adc_schema());
    return status;
  }
}  // namespace curf::receiver_hw
