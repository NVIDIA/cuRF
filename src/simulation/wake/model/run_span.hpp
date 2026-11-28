// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief The run span of the wake model, from the timeline alone, and the check that every
 * vessel's track gives a pose over the span plus the wake's history.
 */
#pragma once

#include <curf/simulation/interfaces.hpp>
#include <vector>

namespace curf::wake {

  // [first_s, last_s] in seconds after the timeline's collection epoch: the earliest receive
  // time minus the look-back to the latest receive time plus the receive span, as seakeeping
  // derives its table span.
  struct RunSpan {
    Epoch epoch{};
    double first_s = 0.0;
    double last_s = 0.0;
  };

  // invalid_argument for an open-ended or empty timeline, or a nonfinite span.
  Status run_span(const ITimeline& timeline, RunSpan& span) noexcept;

  // One vessel: its mesh, and the track the wake follows (its kinematics, or their base
  // track when they implement IBaseKinematics with a bound base).
  struct VesselTrack {
    const IRigidMesh* mesh = nullptr;
    const IKinematics* track = nullptr;
  };

  // The track the wake follows for a mesh's kinematics, one level only; null for null.
  const IKinematics* wake_track(const IKinematics* kinematics) noexcept;

  // Queries every track at both ends of [first_s, last_s] after span.epoch. The first vessel
  // without a finite pose there is named in an error-level log line ("mesh id <label>") and
  // the call fails with invalid_argument ("does not cover").
  Status check_tracks(const std::vector<VesselTrack>& vessels,
                      const RunSpan& span,
                      double first_s,
                      double last_s) noexcept;

}  // namespace curf::wake
