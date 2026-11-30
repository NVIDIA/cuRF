// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief curf.simulation.platform.seakeeping: heave, roll and pitch of a hull driven by the
 * bound sea's linear waves, added to a bound base motion
 * (docs/explanation/simulation/physics/ship-motion-and-ship-sea.md).
 *
 * prepare evaluates the sea under the hull on the GPU over the run plus a spin-up, copies
 * the result to the host once, integrates the wave-follower modes in FP64 (or takes the RAO
 * response directly) and keeps a response table at step_s. pose() interpolates the table and
 * composes it onto the base pose like curf.simulation.platform.oscillation. The pose is that of
 * the center of gravity.
 */
#pragma once

#include <array>
#include <complex>
#include <string>
#include <vector>

#include "radio/radio_models.hpp"
#include "radio/seakeeping_waves.hpp"

namespace curf::scene::detail {

  // A hull in its body frame (x bow, y port, z up, z = 0 the design waterline).
  struct SeakeepingHull {
    double length_m = 0, beam_m = 0, draft_m = 0;
    std::array<double, 3> center_of_gravity_m{};
    std::array<double, 3> natural_period_s{};  // heave, roll, pitch
    std::array<double, 3> damping_ratio{};     // heave, roll, pitch, each in (0, 1)
    WaterplaneShape waterplane = WaterplaneShape::rectangle;
    std::array<std::int32_t, 2> waterplane_points{};  // along the length, across the beam
  };

  // An RAO table read from its JSON file, in the exp(-i omega t) convention: complex RAOs
  // [dof][speed][heading][frequency] for surge, sway, heave (m/m) and roll, pitch, yaw
  // (rad/m) about the rotation center; absent DOFs are zero. Without a speed axis, speed_mps
  // is {0} and every speed reads the one table.
  struct RaoTable {
    std::vector<double> frequency_rad_s, heading_deg, speed_mps;
    std::vector<std::complex<double>> values;
  };

  // Reads and checks an curf.rao version 1 file; throws ParamError with a static
  // message.
  RaoTable read_rao_table(const std::string& path);

  class SeakeepingMotion final : public IKinematics,
                                 public IModelBinder,
                                 public IRotationCenter,
                                 public IEnvironmentSource,
                                 public IBaseKinematics {
   public:
    static constexpr ModelSlotInfo kSlots[] = {{"base", "IKinematics", 1, 0, 0},
                                               {"sea", "IEnvironmentModel", 1, 0, 0},
                                               {"timeline", "ITimeline", 1, 0, 0}};
    enum class Method { wave_follower, rao };

    explicit SeakeepingMotion(const Params&);
    ModelInfo info() const noexcept override;
    // The sea must be a base sea, not a layer over one (IEnvironmentLayer, such as a wake),
    // and list its waves (IWaveComponents); the timeline must be bounded.
    Status bind(const ModelBindings&) noexcept override;
    // Builds the response table over the timeline's windows
    // (docs/explanation/simulation/physics/ship-motion-and-ship-sea.md).
    Status prepare(const RunContext&) noexcept override;
    std::uint64_t entity_id() const noexcept override { return id_; }
    // Host poses of the center of gravity; invalid_argument outside the prepared span.
    Status pose(Epoch epoch,
                const TensorView& time,
                TensorView position,
                TensorView velocity,
                TensorView attitude,
                TensorView angular_velocity) const noexcept override;
    // The center of gravity, the point the pose describes.
    std::array<double, 3> rotation_center_m() const noexcept override {
      return hull_.center_of_gravity_m;
    }
    // The sea the hull moves on.
    const IEnvironmentModel* environment() const noexcept override { return environment_; }
    // The bound base motion the response is added to.
    const IKinematics* base_kinematics() const noexcept override { return base_; }

   private:
    // The table's time span in seconds since table_epoch_: the windows, their look-back
    // and receive spans, and the spin-up before them.
    // Sets table_epoch_ to the timeline's collection epoch.
    Status table_span(double& first_s, double& last_s) noexcept;
    // Base poses, the sea under the hull and the integrated response at every table row;
    // may throw std::bad_alloc.
    Status build_table(double first_s, std::int64_t row_count);

    std::uint64_t id_ = 1;
    Method method_ = Method::wave_follower;
    SeakeepingHull hull_{};
    RaoTable rao_{};
    double step_s_ = 0.05;
    bool diagnostics_ = false;

    const IKinematics* base_ = nullptr;
    const IWaveComponents* sea_ = nullptr;
    const IEnvironmentModel* environment_ = nullptr;  // the same model as sea_
    const ITimeline* timeline_ = nullptr;
    bool prepared_ = false;

    // The response table: row i at table_start_s_ + i step_s_ seconds after table_epoch_,
    // the six DOFs (surge, sway, heave in the base axes, m; roll, pitch, yaw, rad) and their
    // rates.
    Epoch table_epoch_{};
    double table_start_s_ = 0;
    std::vector<std::array<double, 6>> values_, rates_;
  };

  Status register_seakeeping_model(Registry& registry) noexcept;
}  // namespace curf::scene::detail
