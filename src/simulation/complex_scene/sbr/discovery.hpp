// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief SBR discovery: the launch frame of one radar position, and the candidate face
 *        sequences that the grid, facet-seed and receiver launches find at a list of
 *        anchors, kept sorted and unique on the device.
 */
#pragma once

#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>
#include <curf/core/status.hpp>
#include <curf_internal/device_buffer.hpp>
#include <vector>

#include "mesh/mesh.hpp"
#include "sbr/launch.hpp"
#include "sbr/sbr.hpp"

namespace curf::complex_scene::sbr_detail {

  // Which launches found a candidate, as bits of its source mask.
  inline constexpr std::uint8_t kGridSource = 1;      // transmitter grid
  inline constexpr std::uint8_t kSeedSource = 2;      // transmitter facet seeds
  inline constexpr std::uint8_t kReceiverSource = 4;  // receiver launches, reversed

  // Most rays the grid refinement of one anchor end may add.
  inline constexpr std::size_t kMaximumRefinementRays = std::size_t{1} << 26;

  // The launch plane normal to the line from the mesh's bounding-box center to the radar,
  // covering the mesh's central projection from the radar with one pitch to spare on
  // every side, at the finest pitch, not below minimum_spacing_m, whose grid has at most
  // max_launch_nodes nodes (kMinLaunchNodes..kMaxLaunchNodes). invalid_argument when the
  // radar is inside the bounding sphere. Host setup: it projects every vertex.
  Status make_launch_grid(const TriangleMesh& mesh,
                          const Vec3& radar_m,
                          double minimum_spacing_m,
                          std::size_t max_launch_nodes,
                          LaunchGrid& grid);

  // The candidate set on the device: sequences sorted by SequenceLess, unique, with
  // their source masks.
  struct DeviceCandidates {
    internal::DeviceBuffer sequences;  // sbr_math::FaceSequence[count]
    internal::DeviceBuffer sources;    // std::uint8_t[count]
    std::size_t count = 0;
  };

  // What one set of launches aims at: the grid spans the central projection of extent's
  // vertices (host), and the facet seeds aim at seed_triangle_count triangles given as
  // index triples into the session's vertices (device). Every ray travels at least
  // minimum_trace_distance_m per bounce (the grid's own distance when larger), so a target
  // within a larger scene still reaches the rest of it. Without grid, only the seeds launch
  // (the grid's plane still places them).
  struct LaunchTarget {
    const TriangleMesh* extent;
    const std::uint32_t* seed_indices;
    std::size_t seed_triangle_count;
    double minimum_trace_distance_m;
    bool grid;
  };

  // Every prefix of order 2..controls.max_bounces of the face sequences that the selected
  // launches find at each anchor, aimed at every target in turn, merged into one sorted
  // unique set (replacing candidates). A prefix of faces at or above owned_face_limit only
  // (a surface path) is dropped. The transmitter launches propose sequences in
  // launch order; the receiver launches propose them reversed. Fills report (one time per
  // anchor, over its targets). work_limit when one target's refinement at one anchor end
  // exceeds kMaximumRefinementRays, or as soon as the set exceeds max_candidates (0 =
  // unbounded). Synchronizes stream.
  Status discover_candidates(SbrTraceSession& session,
                             const std::vector<LaunchTarget>& targets,
                             std::int32_t owned_face_limit,
                             const std::vector<SbrGeometry>& anchors,
                             const SbrDiscoveryControls& controls,
                             std::size_t max_candidates,
                             cudaStream_t stream,
                             DeviceCandidates& candidates,
                             SbrDiscoveryReport& report);

  // discover_candidates with one target: the whole session mesh `mesh`.
  Status discover_candidates(const TriangleMesh& mesh,
                             SbrTraceSession& session,
                             const std::vector<SbrGeometry>& anchors,
                             const SbrDiscoveryControls& controls,
                             std::size_t max_candidates,
                             cudaStream_t stream,
                             DeviceCandidates& candidates,
                             SbrDiscoveryReport& report);

  // SbrSolver::discovery_bytes.
  std::size_t discovery_transient_bytes(const SbrDiscoveryControls& controls,
                                        std::size_t max_candidates) noexcept;

}  // namespace curf::complex_scene::sbr_detail
