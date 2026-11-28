// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Analytic horizontal tracks (curf.simulation.platform.track) and six-degree-of-freedom
 *        oscillation added to a bound base motion (curf.simulation.platform.oscillation).
 *
 * The laws are in src/simulation/radio/motion_laws.hpp; these models read their parameters and
 * answer IKinematics pose queries on the host.
 */
#include <algorithm>
#include <curf/core/constants.hpp>
#include <limits>

#include "radio/pose_rows.hpp"

namespace curf::scene::detail {
  // ---------------------------------------------------------------------------
  // Track
  // ---------------------------------------------------------------------------

  TrackMotion::TrackMotion(const Params& params) : id_(positive_entity(params)) {
    reference_ = {integer(params, "reference_epoch_gps_ns", 0)};
    const ParamString kind = text(get(params, "kind"));
    law_.position = vector3(get(params, "position_m"));
    if (const Params* heading = find(params, "heading_rad")) law_.heading = number(*heading);
    if (equal(kind, "stationary")) {
      law_.kind = TrackLaw::Kind::stationary;
      return;
    }
    law_.speed = number(get(params, "speed_m_s"));
    if (equal(kind, "constant_velocity")) {
      law_.kind = TrackLaw::Kind::constant_velocity;
    } else if (equal(kind, "constant_turn_rate")) {
      law_.kind = TrackLaw::Kind::constant_turn_rate;
      law_.turn_rate = number(get(params, "turn_rate_rad_s"));
    } else {
      require(equal(kind, "serpentine"), "unknown track kind");
      law_.kind = TrackLaw::Kind::serpentine;
      require(law_.speed > 0, "serpentine speed must be positive");
      law_.amplitude = number(get(params, "lateral_amplitude_m"));
      const double wavelength = number(get(params, "wavelength_m"));
      require(wavelength > 0, "serpentine wavelength must be positive");
      law_.wavenumber = 2 * kPi / wavelength;
      if (const Params* phase = find(params, "phase_rad")) law_.phase = number(*phase);
    }
  }

  ModelInfo TrackMotion::info() const noexcept {
    return model_info("curf.simulation.platform.track", "IKinematics");
  }

  Status TrackMotion::prepare(const RunContext& run) noexcept {
    return prepare_once(prepared_, run);
  }

  // Evaluate every row before writing any, so a failure leaves outputs unchanged.
  Status TrackMotion::pose(Epoch epoch,
                           const TensorView& time,
                           TensorView position,
                           TensorView velocity,
                           TensorView attitude,
                           TensorView angular_velocity) const noexcept {
    if (!prepared_) return invalid("track is not prepared");
    const Status status = pose_views(time, position, velocity, attitude, angular_velocity);
    if (!is_ok(status)) return status;
    const std::int64_t count = time.shape[0];
    const double* query_s = host_data<double>(time);
    for (int pass = 0; pass < 2; ++pass)
      for (std::int64_t i = 0; i < count; ++i) {
        if (!std::isfinite(query_s[i])) return invalid("kinematics time must be finite");
        const RigidPose row = law_.evaluate(seconds(epoch, reference_, query_s[i]));
        if (!finite(row)) return invalid("track pose overflows");
        if (pass) write(row, i, position, velocity, attitude, angular_velocity);
      }
    return success();
  }

  // ---------------------------------------------------------------------------
  // Oscillation
  // ---------------------------------------------------------------------------

  OscillationMotion::OscillationMotion(const Params& params) : id_(positive_entity(params)) {
    reference_ = {integer(params, "reference_epoch_gps_ns", 0)};
    const char* names[] = {"surge", "sway", "heave", "roll", "pitch", "yaw"};
    for (int component = 0; component < 6; ++component) {
      const Params* entries = find(params, names[component]);
      if (!entries) continue;
      const ParamList terms = list(*entries, 0, std::numeric_limits<std::int32_t>::max());
      const char* amplitude_name = component < 3 ? "amplitude_m" : "amplitude_rad";
      for (std::size_t i = 0; i < terms.size; ++i) {
        const Params& term = terms.data[i];
        const double period = number(get(term, "period_s"));
        require(period > 0, "oscillation period must be positive");
        OscillationLaw::Term value{number(get(term, amplitude_name)), 2 * kPi / period, 0};
        if (const Params* phase = find(term, "phase_rad")) value.phase = number(*phase);
        law_.terms[component].push_back(value);
      }
    }
  }

  ModelInfo OscillationMotion::info() const noexcept {
    return model_info("curf.simulation.platform.oscillation", "IKinematics");
  }

  Status OscillationMotion::bind(const ModelBindings& bindings) noexcept {
    const auto* base = dynamic_cast<const IKinematics*>(bindings.at(0));
    if (prepared_ || base_ || !base)
      return invalid("oscillation needs one base kinematics binding");
    base_ = base;
    return success();
  }

  Status OscillationMotion::prepare(const RunContext& run) noexcept {
    if (!base_) return invalid("oscillation has no base kinematics");
    return prepare_once(prepared_, run);
  }

  // The base pose fills the outputs, then each row gains the oscillation
  // (pose_on_base).
  Status OscillationMotion::pose(Epoch epoch,
                                 const TensorView& time,
                                 TensorView position,
                                 TensorView velocity,
                                 TensorView attitude,
                                 TensorView angular_velocity) const noexcept {
    if (!prepared_) return invalid("oscillation is not prepared");
    const Status status = pose_views(time, position, velocity, attitude, angular_velocity);
    if (!is_ok(status)) return status;
    const double* query_s = host_data<double>(time);
    for (std::int64_t i = 0; i < time.shape[0]; ++i)
      if (!std::isfinite(query_s[i])) return invalid("kinematics time must be finite");

    return pose_on_base(*base_,
                        epoch,
                        time,
                        position,
                        velocity,
                        attitude,
                        angular_velocity,
                        [&](std::int64_t row, const RigidPose& base, RigidPose& out) noexcept {
                          out = law_.apply(seconds(epoch, reference_, query_s[row]), base);
                          return finite(out) ? success() : invalid("oscillation pose overflows");
                        });
  }
}  // namespace curf::scene::detail
