// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief The film, bubble and foam fields of curf.wake.vessels:
 * per-vessel rules and horizons, the history set up at reservation, and
 * the device-only evaluation that writes |E| (through the film's equation of state), beta and
 * f into the wake model's output columns. The wake model owns the parameters, the bindings, the
 * base sea and the column layout; this module owns the physics.
 */
#pragma once

#include <cuda_runtime_api.h>

#include <cstdint>
#include <curf/simulation/interfaces.hpp>
#include <limits>
#include <memory>
#include <optional>
#include <vector>

#include "film/film_device.hpp"
#include "film/film_physics.hpp"
#include "model/run_span.hpp"
#include "model/wake_values.hpp"

namespace curf::wake::film {

  // The wake parameters this module reads.
  struct FilmOptions {
    bool film = false;
    bool bubbles = false;
    bool foam = false;
    double fade_threshold_db = 0.2;  // 0: the film never fades (T_D infinite)
    std::optional<double> max_age_s;
    bool frozen = false;
    std::optional<std::int64_t> frozen_epoch_gps_ns;  // absent: the run center
  };

  struct FilmVessel {
    const IRigidMesh* mesh = nullptr;
    const IKinematics* track = nullptr;          // the base track the wake follows
    const VesselOverrides* overrides = nullptr;  // null without a vessels entry
  };

  // What the module needs from the base sea at reservation.
  struct FilmEnvironment {
    double current_mps[2] = {0.0, 0.0};  // u_c, the base sea's uniform current
    // U10, the magnitude of the base sea's uniform wind; NaN when the base has no wind field,
    // which makes T_D infinite.
    double wind_speed_mps = std::numeric_limits<double>::quiet_NaN();
  };

  // The values of one "film_vessel" diagnostics record.
  struct FilmVesselRecord {
    std::int64_t mesh_id = 0;
    double speed_mps = 0.0;  // U_D
    HullSection hull{};
    Width width{};
    Contents contents{};
    bool bubble_source_given = false;
    double foam_coverage = 0.0;
    double foam_width_m = 0.0;
    double foam_lifetime_s = 0.0;
    double peak_film_coverage = 0.0;
    double fade_age_s = 0.0;        // T_D, +inf when the film never fades
    double horizon_s = 0.0;         // H_D, the film's history
    double bubble_horizon_s = 0.0;  // the bubbles' history, 0 with bubbles off
    double foam_window_s = 0.0;     // the foam's search age, 0 with foam off
    double wind_speed_mps = 0.0;
    double current_mps[2] = {0.0, 0.0};
    double fallback_share = 0.0;       // emission times summed per point for curvature
    double grid_fallback_share = 0.0;  // emission times summed per point off their grid
  };

  class FilmField {
   public:
    FilmField();
    ~FilmField();
    FilmField(const FilmField&) = delete;
    FilmField& operator=(const FilmField&) = delete;

    // Reads each vessel's rest waterline section and checks its parameters, once tracks are
    // bound. invalid_argument when a mesh does not cross z = 0, or when a vessel configures
    // Y_s (film_yield_mol_m2) without M_b0 (bubble_source_m); an error-level log line names
    // the first such vessel's mesh id. A vessel without M_b0 emits no bubbles.
    Status prepare(const FilmOptions& options, const std::vector<FilmVessel>& vessels) noexcept;

    // Film, bubbles or foam is on and a vessel is bound.
    bool active() const noexcept;

    // Sets up the pending state, unless the committed state already serves the reach
    // (covers()); the rest depends on the run alone. Per vessel: U_D, T_D and the
    // histories (the film's H_D = min(max_age_s, T_D); the bubbles' min(max_age_s, tau_b ln 10^6);
    // the foam's search age), the track sampled over the longest of them before the run span (and
    // the frozen epoch), the section layout, and the device state on `device`; in frozen evaluation
    // also the fields at the frozen epoch. The fields answer in a window: the run span widened by
    // the consumers' time reach (reach_before_s, reach_after_s: EnvSampleCapacity's time_before_s
    // and time_after_s, rounded up to track table steps), each vessel's wake as far as its own
    // track covers (in frozen evaluation counting the times up to the frozen epoch, which the
    // history reaches anyway), and up to its first time without a pose; the histories serve
    // that window, and a vessel whose track cuts it is named in a warning-level log line.
    // invalid_argument when the film is on and T_D is infinite without max_age_s (the message names
    // max_age_s), or a track does not cover the run span and its history. A failed call leaves the
    // pending and committed states as they were. Host step: copies on `stream`, then synchronizes
    // it.
    Status reserve(const RunSpan& span,
                   double reach_before_s,
                   double reach_after_s,
                   const FilmEnvironment& environment,
                   std::int32_t device,
                   cudaStream_t stream) noexcept;
    // Makes the pending state the one evaluate() reads; nothing without a pending state.
    void commit() noexcept;
    // A state is committed.
    bool reserved() const noexcept { return reserved_; }
    // The committed state serves this time reach (always when the fields are inactive); false
    // without one. A pending state does not count: it may be left from a refused reservation.
    bool covers(double reach_before_s, double reach_after_s) const noexcept;
    // Drops the pending state, if any; the committed one stays.
    void discard_pending() noexcept;

    // The longest history over the vessels and fields of the pending state, else of the
    // committed one; 0 when inactive.
    double largest_horizon_s() const noexcept;

    // One info-level "film_vessel" diagnostics line per vessel of the committed state, in
    // bound order.
    void log_vessels() const noexcept;
    const std::vector<FilmVesselRecord>& records() const noexcept { return committed_.records; }

    // Writes the requested, enabled columns of every row of one sample() call on `stream`,
    // with the device current: the fields at the row's point and time, or NaN when the time
    // is outside the window of reserve(). Rows the environment contract makes all-NaN, and
    // columns set to -1, are left as they are. input.time_offset_s is the call epoch minus the
    // run span's epoch. Device-only after reserve: no allocation, host copy or synchronization.
    Status evaluate(const SampleInput& input,
                    const OutputColumns& columns,
                    float* out,
                    cudaStream_t stream) const noexcept;

    // grid() of the film, bubble or foam field at time_s (seconds after the run span's epoch) into
    // out [ny, nx]: the same values as sample() at the grid points; +0 for a component that is off.
    // Needs reserve.
    Status evaluate_grid(EnvField field,
                         const GridSpec& grid,
                         double time_s,
                         float* out,
                         cudaStream_t stream) const noexcept;

   private:
    struct DeviceState;

    // Everything evaluate() and the diagnostics read.
    struct State {
      std::unique_ptr<DeviceState> device;
      std::vector<FilmVesselRecord> records;
      double largest_horizon_s = 0.0;
      double reach_before_s = 0.0;  // the time reach the window was built for
      double reach_after_s = 0.0;
    };

    FilmOptions options_{};
    std::vector<FilmVessel> vessels_;
    std::vector<VesselRules> rules_;
    bool prepared_ = false;
    bool pending_ready_ = false;
    bool reserved_ = false;
    State pending_;
    State committed_;
  };

}  // namespace curf::wake::film
