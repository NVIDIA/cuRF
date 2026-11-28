// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief The film, bubble and foam producer (film_producer.hpp).
 */
#include "film/film_producer.hpp"

#include <new>
#include <utility>

#include "film/base_wind.hpp"

namespace curf::wake::film {

  FilmProducer::FilmProducer(const FilmOptions& options, std::vector<VesselOverrides> overrides)
      : options_(options), overrides_(std::move(overrides)) {}

  std::uint32_t FilmProducer::fields() const noexcept {
    return kEnvFilmElasticity | kEnvBubbleFraction | kEnvFoamCoverage;
  }

  Status FilmProducer::prepare(const ProducerSetup& setup) noexcept {
    if (setup.vessels == nullptr || setup.span == nullptr || setup.sea == nullptr)
      return failure(StatusCode::invalid_argument,
                     "curf.wake.vessels film producer needs the vessels, span and sea");
    try {
      std::vector<FilmVessel> vessels;
      for (const VesselTrack& vessel : *setup.vessels) {
        const VesselOverrides* overrides = nullptr;
        for (const VesselOverrides& entry : overrides_)
          if (entry.mesh_id == vessel.mesh->mesh_label()) overrides = &entry;
        vessels.push_back({vessel.mesh, vessel.track, overrides});
      }
      const Status status = field_.prepare(options_, vessels);
      if (is_ok(status)) setup_ = setup;
      return status;
    } catch (const std::bad_alloc&) {
      return failure(StatusCode::out_of_memory, "curf.wake.vessels film prepare allocation failed");
    }
  }

  Status FilmProducer::horizon(const ProducerReservation& reservation, double& history_s) noexcept {
    history_s = 0.0;
    // A pending state is left from a reservation that failed after this call; it may serve
    // another reach than this one, so it goes, and the committed one is checked alone.
    field_.discard_pending();
    pending_ = false;
    const double before_s = reservation.region.time_before_s;
    const double after_s = reservation.region.time_after_s;
    if (!field_.covers(before_s, after_s)) {
      if (reservation.context == nullptr)
        return failure(StatusCode::invalid_argument,
                       "curf.wake.vessels film reservation needs the call context");
      const ExecCtx& context = *reservation.context;
      const RunSpan& span = *setup_.span;
      FilmEnvironment environment;
      environment.current_mps[0] = setup_.current_mps[0];
      environment.current_mps[1] = setup_.current_mps[1];
      if (environment_) {
        environment = *environment_;
      } else if (field_.active()) {
        // The wind is uniform; it is read at the queried regions' center when they are known.
        double point[2] = {0.0, 0.0};
        if (reservation.region.bounded)
          for (int axis = 0; axis < 2; ++axis)
            point[axis] = 0.5 * (reservation.region.min_m[axis] + reservation.region.max_m[axis]);
        const Status status = base_wind_speed(*setup_.sea,
                                              span.epoch,
                                              0.5 * (span.first_s + span.last_s),
                                              point,
                                              context,
                                              environment.wind_speed_mps);
        if (!is_ok(status)) return status;
      }
      environment_ = environment;
      const Status status =
          field_.reserve(span, before_s, after_s, environment, setup_.device, context.stream);
      if (!is_ok(status)) return status;
      pending_ = true;
    }
    history_s = field_.largest_horizon_s();
    return success();
  }

  Status FilmProducer::reserve(const ProducerReservation& /*reservation*/) noexcept {
    return success();
  }

  void FilmProducer::commit() noexcept {
    field_.commit();
    pending_ = false;
  }

  Status FilmProducer::sample(const ProducerSample& call) const noexcept {
    OutputColumns columns;
    columns.film =
        options_.film && (call.fields & kEnvFilmElasticity) != 0 ? kValueFilmElasticity : -1;
    columns.bubbles =
        options_.bubbles && (call.fields & kEnvBubbleFraction) != 0 ? kValueBubbleFraction : -1;
    columns.foam = options_.foam && (call.fields & kEnvFoamCoverage) != 0 ? kValueFoamCoverage : -1;
    columns.stride = kValueSlots;
    SampleInput input;
    input.points_m = call.points_m;
    input.anchor_m = call.anchor_m;
    input.times_s = call.times_s;
    input.time_index = call.time_index;
    input.point_count = call.point_count;
    input.time_count = call.time_count;
    input.time_offset_s = call.epoch_offset_s;
    return field_.evaluate(input, columns, call.values, call.stream);
  }

  Status FilmProducer::grid(EnvField field,
                            const GridSpec& grid,
                            double time_s,
                            float* out,
                            cudaStream_t stream) const noexcept {
    return field_.evaluate_grid(field, grid, time_s, out, stream);
  }

}  // namespace curf::wake::film
