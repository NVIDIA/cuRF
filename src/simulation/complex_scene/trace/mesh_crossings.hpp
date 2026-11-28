// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief The masked and shadowed split of mesh occlusion (mesh_occlusion.hpp): the
 * crossings along each segment, counted per connected closed part on the device.
 */
#pragma once

#include <cuda_runtime_api.h>

#include <cstdint>
#include <curf/core/status.hpp>
#include <curf/simulation/complex_scene/mesh_occlusion.hpp>

namespace curf::complex_scene {
  // The layout of Hit (trace/ray_queries.hpp; mesh_occlusion.cpp checks).
  struct SegmentHit {
    double distance_m;
    long long triangle;
    float barycentric_u;
    float barycentric_v;
  };

  // Nearest-hit rounds along each segment toggle the hit triangle's part in a small set of parts
  // crossed an odd number of times; the start is inside a part (masked) when the set is not empty
  // at the segment's end. A hit moves its ray kCrossingStep_m past it. A ray is undetermined when
  // a hit is on a face that touches another part's (the step would skip the other face), grazes
  // its triangle's plane, falls on a vertex, or on an edge whose neighbor faces the other way
  // (a silhouette) or that has no single neighbor; when more than kOddPartSlots parts are odd; or
  // when it is still crossing after kCrossingRounds rounds.
  inline constexpr double kCrossingStep_m = 1e-4;
  inline constexpr int kCrossingRounds = 16;
  inline constexpr int kOddPartSlots = 8;
  inline constexpr double kGrazingCosine = 1e-6;
  inline constexpr float kEdgeBarycentric = 1e-5f;

  enum CrossingState : std::uint8_t { kCrossingActive = 0, kCrossingDone = 1, kUndetermined = 2 };

  // The meshes' per-triangle tables (mesh_parts.hpp) on the device, and the frames' rotations
  // [frame][mesh][3][3] that turn mesh-frame normals into frame coordinates.
  struct PartTables {
    const std::uint32_t* part_of;
    const std::uint8_t* touching;
    const std::int32_t* neighbors;
    const double* normals;
    const std::uint32_t* mesh_of;
    const double* rotations;
    std::uint32_t meshes;
  };

  Status launch_reset_crossings(std::int64_t count,
                                std::uint8_t* states,
                                std::uint8_t* odd_counts,
                                cudaStream_t stream) noexcept;
  // frames: each ray's frame (SegmentSource::fill); odd_parts: [count][kOddPartSlots].
  Status launch_advance_crossings(std::int64_t count,
                                  const SegmentHit* hits,
                                  const std::uint32_t* frames,
                                  const PartTables& tables,
                                  SegmentRay* rays,
                                  std::uint8_t* states,
                                  std::uint8_t* odd_counts,
                                  std::uint32_t* odd_parts,
                                  cudaStream_t stream) noexcept;

  // Over the blocked segments: counts[0] += masked (done, a part odd), counts[1] += shadowed
  // (done, no part odd), counts[2] += undetermined (flagged or not done). So blocked = masked +
  // shadowed + undetermined.
  Status launch_tally_classes(std::int64_t count,
                              const std::uint8_t* blocked,
                              const std::uint8_t* states,
                              const std::uint8_t* odd_counts,
                              unsigned long long* counts,
                              cudaStream_t stream) noexcept;
}  // namespace curf::complex_scene
