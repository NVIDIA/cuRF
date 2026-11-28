// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief The vegetation stage: placement of the instance table, then stamping of the canopy
 * layers, each skipped where an import supplied the result.
 */
#include "generator/vegetation.hpp"

#include "generator/vegetation_internal.hpp"

namespace curf::terrain {
  Status generate_vegetation(const SurfaceParams& params,
                             LayerSet& layers,
                             const LandCoverScratch& scratch,
                             const GenerationContext& context) noexcept {
    if (!layers.instances_imported()) {
      const Status status = vegetation::place_instances(params, layers, scratch, context);
      if (!is_ok(status)) return status;
    }

    constexpr LayerId kCanopyLayers[] = {LayerId::canopy_top,
                                         LayerId::canopy_base,
                                         LayerId::canopy_density,
                                         LayerId::canopy_template,
                                         LayerId::canopy_gain};
    bool any_generated = false;
    for (const LayerId id : kCanopyLayers)
      any_generated = any_generated || !layers.layer_imported(id);
    if (!any_generated) return success();
    return vegetation::stamp_canopy(params, layers, context);
  }
}  // namespace curf::terrain
