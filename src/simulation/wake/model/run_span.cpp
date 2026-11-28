// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief The wake's run span from the timeline's receive windows, and the pose check of every
 * vessel track over the span and its history (host calls at prepare and reservation).
 */
#include "model/run_span.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <curf/core/diagnostics.hpp>
#include <curf/simulation/timeline_span.hpp>
#include <limits>
#include <new>
#include <string>

namespace curf::wake {
  namespace {
    TensorView host_tensor(void* data, DType dtype, std::int64_t rows, std::int64_t width = 0) {
      TensorView
          view{data, dtype, Device::host, static_cast<std::uint8_t>(width ? 2 : 1), 0, -1, {rows}};
      if (width) view.shape[1] = width;
      return view;
    }

    // Logs the vessel whose track fails and returns the refusal.
    Status uncovered(const IRigidMesh& mesh, double first_s, double last_s) noexcept {
      try {
        char line[320];
        std::snprintf(line,
                      sizeof(line),
                      "curf.wake.vessels: the track of mesh id %lld does not cover "
                      "[%.17g, %.17g] s after the collection epoch (the run span and the "
                      "wake history)",
                      static_cast<long long>(mesh.mesh_label()),
                      first_s,
                      last_s);
        log(LogLevel::error, line);
      } catch (...) {  // NOLINT(bugprone-empty-catch): logging is best effort
      }
      return invalid(
          "curf.wake.vessels: a vessel track does not cover the wake's time span (the run "
          "and its history); see the log for the mesh id");
    }
  }  // namespace

  Status run_span(const ITimeline& timeline, RunSpan& span) noexcept {
    TimelineDescription description{};
    Status status = timeline.describe(description);
    if (!is_ok(status)) return status;
    const std::int64_t windows = timeline.total_windows();
    if (!description.bounded || windows < 0)
      return invalid(
          "curf.wake.vessels refuses an open-ended timeline: the span needs the "
          "last window");
    if (windows < 1 || windows > std::numeric_limits<std::int32_t>::max())
      return invalid("curf.wake.vessels needs a timeline with 1 to 2^31 - 1 receive windows");

    double earliest_s = 0.0, latest_s = 0.0;
    status = receive_time_range(timeline,
                                description,
                                static_cast<std::int32_t>(windows),
                                earliest_s,
                                latest_s);
    if (!is_ok(status)) return status;

    // Every transmission the windows hear (the look-back) and every receive time they cover.
    const double receive_span_s =
        description.domain == Domain::fd_stepped
            ? 0.0
            : std::max(0.0, description.axis0 + description.sample_count * description.axis_step);
    span.epoch = description.collection_epoch;
    span.first_s = earliest_s - std::max(0.0, description.lookback_s);
    span.last_s = latest_s + receive_span_s;
    if (!std::isfinite(span.first_s) || !std::isfinite(span.last_s))
      return invalid("curf.wake.vessels timeline span is not finite");
    return success();
  }

  const IKinematics* wake_track(const IKinematics* kinematics) noexcept {
    const auto* layered = dynamic_cast<const IBaseKinematics*>(kinematics);
    if (layered != nullptr && layered->base_kinematics() != nullptr)
      return layered->base_kinematics();
    return kinematics;
  }

  Status check_tracks(const std::vector<VesselTrack>& vessels,
                      const RunSpan& span,
                      double first_s,
                      double last_s) noexcept {
    for (const VesselTrack& vessel : vessels) {
      double times_s[2] = {first_s, last_s};
      double position_m[6] = {}, velocity_mps[6] = {}, attitude[8] = {};
      const Status status = vessel.track->pose(span.epoch,
                                               host_tensor(times_s, DType::f64, 2),
                                               host_tensor(position_m, DType::f64, 2, 3),
                                               host_tensor(velocity_mps, DType::f64, 2, 3),
                                               host_tensor(attitude, DType::f64, 2, 4),
                                               TensorView{});
      bool finite = is_ok(status);
      for (const double value : position_m) finite = finite && std::isfinite(value);
      if (!finite) return uncovered(*vessel.mesh, first_s, last_s);
    }
    return success();
  }
}  // namespace curf::wake
