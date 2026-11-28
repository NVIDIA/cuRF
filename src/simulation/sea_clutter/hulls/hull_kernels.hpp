// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief The device side of the clutter's hulls (hull_masks.hpp): each patch-row's segment to
 * the radar as a segment ray of the complex-scene mesh occlusion.
 */
#pragma once

#include <cuda_runtime_api.h>

#include <cstdint>
#include <curf/contracts/data.hpp>
#include <curf/core/status.hpp>
#include <curf/simulation/complex_scene/mesh_occlusion.hpp>

#include "mechanism/patch_kernels.hpp"

namespace curf::sea_clutter {
  // Everything a patch-row's segment needs; points in the tracer frame (scene minus anchor_m).
  struct SegmentInputs {
    PatchGrid grid;
    double anchor_m[3];
    const float* fields;         // [rows][patches][columns]
    const double* block_anchor;  // [3]
    const double* tx_position;   // [rows][3], relative to block_anchor
    std::int32_t columns;
  };

  // Patch-row i = row * patches + patch, i in [first, first + count): ray i - first from the
  // patch's displaced surface point (grid + displacement + elevation, the specular carrier's
  // point) to the row's TX position, in frame `row`.
  Status launch_segment_rays(const SegmentInputs& inputs,
                             std::int64_t first,
                             std::int64_t count,
                             complex_scene::SegmentRay* rays,
                             std::uint32_t* frames,
                             cudaStream_t stream) noexcept;
}  // namespace curf::sea_clutter
