// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief curf.ocean_surface.components: a sea given as an explicit list of linear deep-water
 * waves (amplitude, direction, angular frequency, phase) plus a mean level.
 *
 * The fields are those of curf.ocean_surface.sea at choppiness 0, evaluated exactly
 * (components/wave_sum.hpp). An empty list is an exactly flat sea. The model also lists its
 * waves (IWaveComponents) for seakeeping.
 */
#pragma once

#include <cstdint>
#include <curf/simulation/interfaces.hpp>
#include <curf/simulator/runtime/registry.hpp>
#include <vector>

#include "components/wave_sum.hpp"
#include "model/query_support.hpp"

namespace curf::ocean_surface {

  class ComponentsModel final : public IEnvironmentModel,
                                public IWaveComponents,
                                public ISeaCurrent {
   public:
    // Throws SetupError (sea_model.hpp) on an invalid list.
    explicit ComponentsModel(const Params& params);

    ModelInfo info() const noexcept override;
    // Uploads the list to run.device. Called once.
    Status prepare(const RunContext& run) noexcept override;

    // Elevation, slope, orbital velocity, displacement (0), Jacobian (1) and velocity
    // divergence; no wind.
    std::uint32_t fields() const noexcept override;
    // Allocates the FP64 times and positions of sample() (cudaMalloc); a later call grows
    // the capacity. invalid_argument before prepare, for a context on another device, a
    // negative count, or fields that are 0 or not provided.
    Status reserve_samples(const EnvSampleCapacity& capacity,
                           const ExecCtx& context) noexcept override;
    // The sample() contract of curf.ocean_surface.sea (query_support.hpp check_sample_views):
    // only metadata is checked on the host; one kernel forms the FP64 times and positions
    // (sampling/sample_inputs.hpp) and one evaluates the sum. No allocation, host copy or
    // synchronization, so the call can be captured in a CUDA graph.
    Status sample(std::uint32_t fields,
                  Epoch epoch,
                  const TensorView& points,
                  const TensorView& anchor,
                  const TensorView& times,
                  const TensorView& time_index,
                  const EnvSampleOptions& options,
                  TensorView out,
                  const ExecCtx& context) const noexcept override;
    // out f32 [ny, nx, k] on context.device; one kernel, no allocation.
    Status grid(EnvField field,
                const GridSpec& grid_spec,
                Epoch epoch,
                double t_s,
                TensorView out,
                const ExecCtx& context) const noexcept override;
    // The discrete sums of a^2 / 2 times the moment integrands over k_lo <= k < k_hi, with
    // the angle measured from the direction of the largest wave (the first on ties). Needs
    // prepare when the list is not empty.
    Status spectral_moments(const SpectralBand& band,
                            TensorView out,
                            const ExecCtx& context) const noexcept override;

    // IWaveComponents: the list in its authored order, c = a exp(i phi). Valid from
    // construction.
    Epoch wave_epoch() const noexcept override { return {epoch_gps_ns_}; }
    Status wave_components(const SpectralBand& band,
                           WaveComponent* out,
                           std::int64_t capacity,
                           std::int64_t& count) const noexcept override;

    // ISeaCurrent: the listed waves carry no current, so (0, 0).
    void surface_current_mps(double* out_mps) const noexcept override {
      out_mps[0] = 0.0;
      out_mps[1] = 0.0;
    }

   private:
    // invalid_argument unless prepared and context names the prepared device.
    Status check_context(const ExecCtx& context) const noexcept;
    WaveList device_list() const noexcept;

    std::int64_t epoch_gps_ns_ = 0;
    double mean_level_m_ = 0.0;
    std::vector<WaveRow> waves_;
    double reference_direction_[2] = {1.0, 0.0};  // the largest wave's direction
    std::int32_t device_ = -1;                    // the run's device, set by prepare
    bool prepared_ = false;
    DeviceBuffer device_waves_;
    // sample(): the FP64 times and positions, sized by reserve_samples; every call rewrites
    // them, and calls never overlap (ReusePolicy::gpu_complete orders them).
    mutable DeviceBuffer times_s_;
    mutable DeviceBuffer positions_xy_m_;
    EnvSampleCapacity capacity_{};
    bool reserved_ = false;
  };

  Status register_components_model(Registry& registry) noexcept;
}  // namespace curf::ocean_surface
