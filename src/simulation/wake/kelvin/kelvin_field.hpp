// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief The Kelvin field of curf.wake.vessels: the linear unsteady thin-ship wave field of
 * every bound vessel, its sources moving with the water, superposed on the base sea at the
 * Eulerian query point. Prepare builds each hull's source and Kochin tables and logs the
 * kelvin_vessel record and the validity warnings; each reservation measures the history
 * horizon and accumulates the history on the device; sample() adds the field per pulse, or
 * moves each vessel's field at the frozen epoch rigidly with the vessel.
 *
 * Each vessel's thin-ship source is multiplied by its amplitude scale in host setup, before
 * upload: the global calibration kKelvinAmplitudeScale (alpha) or the
 * vessel's kelvin_amplitude_scale. The field scales by it and the wave resistance by its square.
 *
 * One model samples on one stream at a time: sample() reuses the committed grids' scratch
 * (the time spectrum and the fine synthesis grid), as the wake model's ReusePolicy states.
 */
#pragma once

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "kelvin/discretization.hpp"
#include "model/wake_producer.hpp"

namespace curf::wake::kelvin {

  struct Box;

  // A vessel's kelvin_amplitude_scale override.
  struct AmplitudeScale {
    std::int64_t mesh_id = 0;
    double scale = 1.0;
  };

  struct KelvinSettings {
    double k_cap_rad_m = 0.0;         // kelvin_k_max_rad_m
    std::optional<double> history_s;  // kelvin_history_s; absent: the measured horizon
    Refinement refinement{};          // kelvin_refinement
    bool frozen = false;
    std::optional<std::int64_t> frozen_epoch_gps_ns;  // absent: the run center
    // Per-vessel overrides of the amplitude scale; other vessels use kKelvinAmplitudeScale.
    std::vector<AmplitudeScale> amplitude_scales;
  };

  class KelvinField final : public WakeProducer {
   public:
    explicit KelvinField(KelvinSettings settings);
    ~KelvinField() override;
    KelvinField(const KelvinField&) = delete;
    KelvinField& operator=(const KelvinField&) = delete;

    std::uint32_t fields() const noexcept override;
    // Slices every hull, builds its source and tables at the rule's counts for the history
    // known now, and logs the kelvin_vessel record (with diagnostics) and the warnings.
    // invalid_argument for a frozen epoch after t_last + 0.5 s or before the known history.
    Status prepare(const ProducerSetup& setup) noexcept override;
    // T_K over every track time down to the cap (kelvin_history_s or max_age_s), then T_H by
    // doubling (or kelvin_history_s). invalid_argument ("region") for an unbounded region,
    // "does not cover" when a track ends within the cap while its oldest source can still
    // reach the region, and invalid_argument naming kelvin_history_s and max_age_s when no
    // cap is set and the reach never closes.
    Status horizon(const ProducerReservation& reservation, double& history_s) noexcept override;
    // Builds the grids of reservation.history_s as pending state. invalid_argument when they
    // would need more device memory than is free (the message names the region and
    // kelvin_k_max_rad_m).
    Status reserve(const ProducerReservation& reservation) noexcept override;
    void commit() noexcept override;
    Status sample(const ProducerSample& call) const noexcept override;
    std::string reservation_record() const override;

    struct Vessel;
    struct Grids;

   private:
    // The last horizon measurement, for the reservation record.
    struct Horizon {
      double reach_s = 0.0;
      double horizon_s = 0.0;
      std::optional<double> tail_fraction;
      std::optional<double> tail_rms_m;
      bool capped = false;
      WakeRegion region{};
    };

    // The frozen epoch after the time origin.
    double frozen_time_s() const noexcept;
    Status prepare_vessel(const VesselTrack& track, double known_history_s);
    // T_K over the region (water frame), scanned back to cap_s (kelvin_history_s or
    // max_age_s, when set) and clipped to it: "does not cover" for a track that ends within
    // it while a source is still in reach; without a cap, invalid_argument when a source is
    // still in reach at the scan limit.
    Status reach(const Box& region, double cap_s, double& reach_s);
    // T_H by doubling from start_s, at most the cap.
    Status measure_horizon(const WakeRegion& region, double cap_s, double start_s, Horizon& out);

    KelvinSettings settings_;
    ProducerSetup setup_{};
    double time_origin_s_ = 0.0;  // the run center after the collection epoch
    std::vector<std::unique_ptr<Vessel>> vessels_;
    cudaStream_t setup_stream_ = nullptr;

    // What sample() and the record read, and what reserve() built for commit().
    std::unique_ptr<Grids> grids_;
    Horizon horizon_{};
    std::unique_ptr<Grids> pending_grids_;
    Horizon pending_horizon_{};
    bool pending_ = false;
    // The latest measurement, reused while the region union does not change.
    Horizon measured_{};
  };

}  // namespace curf::wake::kelvin
