// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief curf.wake.vessels: an environment layered over a bound base sea that adds the
 * wakes of the bound vessels. Each component that is on is a producer (wake_producer.hpp)
 * whose per-point values one kernel composes with the base sea's columns. With every
 * component off it is the base sea, byte for byte, plus the film, bubble and foam fields at
 * zero. Its ambient slope is always the base sea's, without the wake's waves.
 */
#pragma once

#include <cstddef>
#include <cstdint>
#include <curf/simulation/interfaces.hpp>
#include <curf/simulator/runtime/registry.hpp>
#include <curf/simulator/stage.hpp>
#include <memory>
#include <vector>

#include "model/run_span.hpp"
#include "model/wake_parameters.hpp"
#include "model/wake_producer.hpp"
#include "sampling/pass_through.hpp"

namespace curf::wake {

  namespace film {
    class FilmProducer;
  }

  // The fields the wake adds to its base sea.
  inline constexpr std::uint32_t kWakeFields =
      kEnvFilmElasticity | kEnvBubbleFraction | kEnvFoamCoverage;
  // The registered capabilities: a full base sea's fields, its ambient slope and the wake's
  // fields (fields() is the bound base's and the wake's).
  inline constexpr std::uint32_t kWakeCapabilities =
      kEnvElevation | kEnvSlope | kEnvOrbitalVelocity | kEnvWindVelocity | kEnvDisplacement |
      kEnvJacobian | kEnvVelocityDivergence | kEnvAmbientSlope | kWakeFields;

  class WakeModel final : public IEnvironmentModel, public IModelBinder, public IEnvironmentLayer {
   public:
    static constexpr ModelSlotInfo kSlots[] = {
        {"sea", "IEnvironmentModel", 1, 0, 0},
        {"vessels", "IComplexSceneMesh", 1, 0, 0, true, true},
        {"timeline", "ITimeline", 1, 0, 0}};

    // Throws ParamError for parameters out of range (wake_parameters.hpp).
    explicit WakeModel(const Params& params);
    ~WakeModel() override;
    WakeModel(const WakeModel&) = delete;
    WakeModel& operator=(const WakeModel&) = delete;

    ModelInfo info() const noexcept override;
    // Once: the sea (an IEnvironmentModel, possibly another layer), the vessels (IRigidMesh,
    // each matching at most one override) and a bounded timeline.
    Status bind(const ModelBindings& bindings) noexcept override;
    // invalid_argument ("bind one sea to both") when a vessel's kinematics are driven by a
    // sea whose root differs from the wake's; invalid_argument when a vessel has no
    // kinematics or its track does not cover the run and the history (max_age_s, when set).
    // Then each producer prepares; the film refuses a vessel without bubble_source_m while
    // bubbles are on or with film_yield_mol_m2.
    Status prepare(const RunContext& run) noexcept override;
    // The base's: the wake runs the base's calls on the context it is given.
    WorkspaceRequirements workspace_requirements(
        std::int32_t pulses_per_block) const noexcept override;

    // The base's fields and the wake's, with kEnvAmbientSlope whenever the base has a slope;
    // 0 before bind.
    std::uint32_t fields() const noexcept override;
    // Unions the capacity's region with earlier ones. The base first reserves the capacity's
    // base fields (its slope for an ambient slope it lacks and, before the film's first state,
    // its wind for one point). Without max_age_s an unbounded union is refused (with Kelvin
    // on, always). Each producer states its own history, capped by max_age_s; the vessel
    // tracks are checked again over the longest, which the diagnostics report, and each
    // producer prepares pending state for its own. Only when everything has succeeded do the
    // grown buffers and every producer's pending state become current, so a refused call
    // changes nothing that sample() reads.
    Status reserve_samples(const EnvSampleCapacity& capacity,
                           const ExecCtx& context) noexcept override;
    // Base columns are the base's sample() of its fields with the same arguments, plus the
    // producers' values (the Jacobian multiplied); wake columns are the producers' values,
    // +0 without one, or NaN on the rows the contract makes all-NaN. The ambient slope is a
    // bit-for-bit copy of the base's ambient slope, or of its slope when the base has none,
    // to which no producer adds. Device-only.
    Status sample(std::uint32_t fields,
                  Epoch epoch,
                  const TensorView& points,
                  const TensorView& anchor,
                  const TensorView& times,
                  const TensorView& time_index,
                  const EnvSampleOptions& options,
                  TensorView out,
                  const ExecCtx& context) const noexcept override;
    // A base field is the base's grid() with the producers' values composed at the nodes,
    // which allocates node buffers, so it is not graph-capturable. The ambient slope is the
    // base's ambient slope grid, or its slope grid when the base has none. A wake field is the
    // film's (sample() at the nodes; it needs reserve_samples while a film component is on
    // with vessels), or all +0 without film components.
    Status grid(EnvField field,
                const GridSpec& grid_spec,
                Epoch epoch,
                double t_s,
                TensorView out,
                const ExecCtx& context) const noexcept override;
    // The base's: the wake does not change the expected spectrum.
    Status spectral_moments(const SpectralBand& band,
                            TensorView out,
                            const ExecCtx& context) const noexcept override;

    const IEnvironmentModel* base_environment() const noexcept override { return base_; }

   private:
    // The one-sea rule on the wake's own vessels.
    Status check_vessel_seas() const noexcept;
    // The EnvField bits the producers write or add to.
    std::uint32_t producer_fields() const noexcept;
    // Each producer's own history for a region union, capped by max_age_s, and the longest of
    // them; without a producer, 0 for a bounded union and unbounded otherwise, capped.
    Status history_s(const ProducerReservation& reservation,
                     double& history,
                     std::vector<double>& producer_histories) noexcept;
    void log_reservation() const noexcept;
    void log_prepared() const noexcept;
    // grid() of a base field a producer changes: the base's grid with the values composed.
    Status grid_with_producers(EnvField field,
                               const GridSpec& grid_spec,
                               Epoch epoch,
                               double t_s,
                               TensorView out,
                               const ExecCtx& context) const noexcept;
    // Every producer's values at the call's points into `values` [N, kValueSlots], then
    // the columns of `fields` composed from base_rows (the base's rows of base_fields) into
    // out. out may be base_rows when the two have the same columns.
    Status compose(std::uint32_t fields,
                   std::uint32_t base_fields,
                   Epoch epoch,
                   const SampleRows& rows,
                   double k_max_rad_m,
                   const float* base_rows,
                   float* values,
                   float* out,
                   cudaStream_t stream) const noexcept;
    Status check_view_metadata(std::uint32_t fields,
                               const TensorView& points,
                               const TensorView& anchor,
                               const TensorView& times,
                               const TensorView& time_index,
                               const EnvSampleOptions& options,
                               const TensorView& out,
                               int columns) const noexcept;

    WakeParameters parameters_;

    IEnvironmentModel* base_ = nullptr;
    const ITimeline* timeline_ = nullptr;
    std::vector<VesselTrack> vessels_;
    bool bound_ = false;
    bool prepared_ = false;
    std::int32_t device_ = -1;
    RunSpan span_{};

    // The components that are on, each a producer of per-point values.
    std::vector<std::unique_ptr<WakeProducer>> producers_;
    // The film, bubble and foam producer among them, or null.
    film::FilmProducer* film_ = nullptr;

    WakeRegion region_{};
    double history_in_use_s_ = 0.0;
    bool reserved_ = false;
    EnvSampleCapacity reserved_capacity_{};
    // The base's rows of one sample() call, [max_points, base columns], before spreading.
    float* base_rows_ = nullptr;
    std::size_t base_rows_capacity_ = 0;  // floats
    // The producers' values of one sample() call, [max_points, kValueSlots].
    float* values_ = nullptr;
    std::size_t values_capacity_ = 0;  // floats
  };

  Status register_wake_model(Registry& registry) noexcept;

}  // namespace curf::wake
