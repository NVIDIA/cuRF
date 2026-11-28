// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief The interface between curf.wake.vessels and its wake components (Kelvin waves,
 * the film, bubbles and foam). Each component is a producer: at prepare it reads the vessels;
 * at each reservation it states the history it needs, builds pending sampling state for its
 * own history, and makes that state current only when the whole reservation has succeeded;
 * in sample() it writes its share of a per-point value table on the device, which one kernel
 * composes with the base sea's columns.
 */
#pragma once

#include <cuda_runtime_api.h>

#include <cstdint>
#include <curf/simulation/interfaces.hpp>
#include <optional>
#include <string>
#include <vector>

#include "model/run_span.hpp"

namespace curf::wake {

  // The per-point values (FP32) that producers fill, row-major [N][kValueSlots]. Kelvin adds
  // its perturbations to the base sea's fields; the film, bubble and foam slots are the
  // wake's own columns, written combined over every ship.
  enum WakeValue : std::int32_t {
    kValueElevation,
    kValueSlopeX,
    kValueSlopeY,
    kValueVelocityU,
    kValueVelocityV,
    kValueVelocityW,
    kValueDisplacementX,
    kValueDisplacementY,
    kValueStrainXX,  // dD_x/dx of the wake's displacement
    kValueStrainXY,  // dD_x/dy = dD_y/dx
    kValueStrainYY,  // dD_y/dy
    kValueDivergence,
    kValueFilmElasticity,
    kValueBubbleFraction,
    kValueFoamCoverage,
  };
  inline constexpr std::int32_t kValueSlots = 15;

  // The queried regions' union in the scene frame, m.
  struct WakeRegion {
    bool known = false;  // an accepted reservation exists
    bool bounded = false;
    double min_m[2] = {0.0, 0.0};
    double max_m[2] = {0.0, 0.0};
    // The largest EnvSampleCapacity time reach of the accepted reservations, s: how far before
    // and after the run span a consumer samples.
    double time_before_s = 0.0;
    double time_after_s = 0.0;
  };

  // What a producer reads at prepare. The pointers stay valid until the model is destroyed.
  struct ProducerSetup {
    const std::vector<VesselTrack>* vessels = nullptr;
    const RunSpan* span = nullptr;
    const IEnvironmentModel* sea = nullptr;  // the bound sea (possibly a layer)
    double current_mps[2] = {0.0, 0.0};      // the root sea's ISeaCurrent, else 0
    std::optional<double> max_age_s;         // the configured history cap
    std::int32_t device = -1;
    bool diagnostics = false;
  };

  // One reservation: the region union it leaves, the grown capacity and the history cap.
  struct ProducerReservation {
    WakeRegion region{};
    EnvSampleCapacity capacity{};
    std::optional<double> max_age_s;  // the configured cap
    double history_s = 0.0;  // this producer's history: its horizon capped (set for reserve())
    const ExecCtx* context = nullptr;
  };

  // The device inputs of one sample() or grid() call.
  struct ProducerSample {
    std::uint32_t fields = 0;
    double epoch_offset_s = 0.0;  // the call epoch in seconds after the collection epoch
    const float* points_m = nullptr;
    const double* anchor_m = nullptr;
    const double* times_s = nullptr;
    const std::uint32_t* time_index = nullptr;
    std::int64_t point_count = 0;
    std::int32_t time_count = 0;
    double k_max_rad_m = 0.0;
    float* values = nullptr;  // [point_count][kValueSlots], zeroed before the producers run
    cudaStream_t stream = nullptr;
  };

  class WakeProducer {
   public:
    virtual ~WakeProducer() = default;
    // The EnvField bits the producer writes or adds to.
    virtual std::uint32_t fields() const noexcept = 0;
    virtual Status prepare(const ProducerSetup& setup) noexcept = 0;
    // The history the producer needs for the reservation's region, at most the cap when one
    // is set; +infinity when it cannot be bounded.
    virtual Status horizon(const ProducerReservation& reservation, double& history_s) noexcept = 0;
    // Builds, as pending state, everything sample() needs for reservation.history_s. It
    // never changes the state sample() reads; a failed call drops the pending state.
    virtual Status reserve(const ProducerReservation& reservation) noexcept = 0;
    // Makes the pending state of the last successful reserve() the one sample() reads. The
    // wake model calls it only after every producer's reserve(), its own allocations and the
    // base's reserve_samples() have succeeded, so a refused reservation leaves every
    // producer's committed state unchanged. Without pending state it does nothing.
    virtual void commit() noexcept = 0;
    // Device-only: adds or writes the producer's values. No allocation, host copy or
    // synchronization.
    virtual Status sample(const ProducerSample& call) const noexcept = 0;
    // The producer's members of the reserve_samples diagnostics record (",\"key\":value..."),
    // empty for none.
    virtual std::string reservation_record() const = 0;
  };

}  // namespace curf::wake
