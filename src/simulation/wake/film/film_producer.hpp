// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief The film, bubble and foam fields as a wake producer (model/wake_producer.hpp): the
 * wake model's view of film::FilmField. Its state is set up at the first reservation, which
 * also reads U10 from the bound sea; it writes the three wake columns' value slots.
 */
#pragma once

#include <optional>
#include <vector>

#include "film/film_field.hpp"
#include "model/wake_producer.hpp"
#include "model/wake_values.hpp"

namespace curf::wake::film {

  class FilmProducer final : public WakeProducer {
   public:
    // `options` and the per-vessel overrides come from the wake's parameters.
    FilmProducer(const FilmOptions& options, std::vector<VesselOverrides> overrides);

    std::uint32_t fields() const noexcept override;
    // Reads the vessels' hulls and checks their parameters (film_field.hpp prepare).
    Status prepare(const ProducerSetup& setup) noexcept override;
    // Drops a pending state left from a refused reservation; then, unless the committed state
    // serves the reservation's time reach, sets up the pending state for it, reading the bound
    // sea's wind at the regions' center the first time (the sea must have reserved kEnvWindVelocity
    // when it has it; later states reuse that wind); then returns the longest history of the film,
    // bubbles and foam.
    Status horizon(const ProducerReservation& reservation, double& history_s) noexcept override;
    // The state depends on the run and the time reach alone (both set up by horizon()), not
    // on the region or the capacity: nothing to add.
    Status reserve(const ProducerReservation& reservation) noexcept override;
    // Makes the pending state current.
    void commit() noexcept override;
    // Writes the film, bubble and foam slots of the fields the call requests and that are on.
    Status sample(const ProducerSample& call) const noexcept override;
    std::string reservation_record() const override { return {}; }

    // A state is committed, or pending from the current reservation.
    bool reserved() const noexcept { return field_.reserved() || pending_; }
    // The "film_vessel" diagnostics lines.
    void log_vessels() const noexcept { field_.log_vessels(); }
    // grid() of one wake field at time_s after the run span's epoch (film_field.hpp).
    Status grid(EnvField field,
                const GridSpec& grid,
                double time_s,
                float* out,
                cudaStream_t stream) const noexcept;

   private:
    FilmOptions options_{};
    std::vector<VesselOverrides> overrides_;
    ProducerSetup setup_{};
    FilmField field_;
    std::optional<FilmEnvironment> environment_;  // the wind and current of the first state
    bool pending_ = false;
  };

}  // namespace curf::wake::film
