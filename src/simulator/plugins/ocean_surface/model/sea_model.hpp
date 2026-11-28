// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief The curf.ocean_surface.sea environment model and its registration.
 *
 * Construction resolves the parameters and checks the cascade plan on the host. prepare
 * creates the SeaSurface on the run's device and reserve_samples sizes sample(); grid() and
 * sample() check every tensor's metadata, map the call time to the sea's epoch and lay out
 * the fields.
 */
#pragma once

#include <cstddef>
#include <cstdint>
#include <curf/simulation/interfaces.hpp>
#include <curf/simulator/config/params.hpp>
#include <curf/simulator/runtime/registry.hpp>
#include <memory>
#include <mutex>
#include <new>
#include <vector>

#include "cascade/cascade_plan.hpp"
#include "model/sea_registration.hpp"
#include "spectrum/sea_inputs.hpp"
#include "spectrum/spectral_moments.hpp"

namespace curf::ocean_surface {
  // The SeaSurface and the query buffers, defined with the queries in model/sea_queries.cpp.
  struct SurfaceState;
  struct SurfaceStateDeleter {
    void operator()(SurfaceState* state) const noexcept;
  };

  class SeaModel final : public IEnvironmentModel, public IWaveComponents, public ISeaCurrent {
   public:
    // Throws SetupError on an invalid configuration or cascade plan, with the message of
    // resolve_sea_parameters or plan_cascade.
    explicit SeaModel(const Params& params);

    ModelInfo info() const noexcept override;
    // Creates the surface on run.device. Called once; a second call fails and changes nothing.
    // work_limit when the surface holds more than max_device_bytes. With second order it logs
    // one line to stderr: the expansion's rank, node count and eigenvalue range.
    Status prepare(const RunContext& run) noexcept override;

    // Elevation, slope, orbital velocity, wind (U10 toward the waves' direction, constant),
    // displacement, Jacobian and velocity divergence.
    std::uint32_t fields() const noexcept override;
    // Allocates everything sample() needs for up to capacity.max_points points,
    // capacity.max_times times and the fields of capacity.fields (cudaMalloc, which
    // synchronizes the device); a later call grows the capacity. invalid_argument before
    // prepare, for a context on another device, a negative count, or fields that are 0 or
    // not provided; work_limit, before anything is allocated, when the model would hold more
    // than max_device_bytes.
    Status reserve_samples(const EnvSampleCapacity& capacity,
                           const ExecCtx& context) noexcept override;
    // Points f32 [N, 3] relative to anchor f64 [3] (z ignored), times f64 [M], time_index
    // u32 [N] and out f32 [N, K], all CUDA tensors on context.device; with N = 0 the
    // per-point views and the anchor may be null, M may be 0, and nothing happens. Columns
    // hold the requested fields in ascending bit order. Only the host-visible metadata is
    // checked: invalid_argument for a bad mask, tensor or band limit, before
    // reserve_samples, or for a field outside the reserved ones; work_limit for N or M above
    // the reserved capacity. A rejected call writes nothing. Device values the host never
    // reads (a nonfinite time, a time index >= M, a nonfinite anchor or point) give NaN in
    // every column of the affected rows. Asynchronous on context.stream with no allocation,
    // copy to or from the host or synchronization, so it can be captured in a CUDA graph.
    Status sample(std::uint32_t fields,
                  Epoch epoch,
                  const TensorView& points,
                  const TensorView& anchor,
                  const TensorView& times,
                  const TensorView& time_index,
                  const EnvSampleOptions& options,
                  TensorView out,
                  const ExecCtx& context) const noexcept override;
    // out f32 [ny, nx, k] on context.device, interleaved; asynchronous on context.stream.
    // A buffer that grows is reallocated with cudaMalloc, so grid() is not graph-capturable;
    // it returns work_limit instead of growing the device memory past max_device_bytes.
    Status grid(EnvField field,
                const GridSpec& grid_spec,
                Epoch epoch,
                double t_s,
                TensorView out,
                const ExecCtx& context) const noexcept override;
    // The six moments of the expected spectrum over k_lo <= |k| < k_hi into out, f64 [6] on
    // context.device (spectrum/spectral_moments.hpp): slope variance along and across the
    // waves' direction, horizontal orbital velocity variance along and across it, vertical
    // orbital velocity variance, elevation variance. Deep water and no current. Needs no
    // prepare. invalid_argument for a nonfinite edge, k_lo < 0 or k_hi < k_lo, and for an out
    // that is not CUDA f64 [6] on context.device or has null data; an empty band gives zeros.
    // One kernel on context.stream with no allocation, copy or synchronization.
    Status spectral_moments(const SpectralBand& band,
                            TensorView out,
                            const ExecCtx& context) const noexcept override;

    // IWaveComponents: every nonzero first-order bin of every cascade tile with
    // k_lo <= |k| < k_hi, tile by tile (coarsest first) and in FFT order within a tile. Bin k
    // has c = 2 h0(k) and omega = sqrt(g |k|) + k.U, from the unfiltered FP64 h0 of
    // initial_spectrum, so the free waves' elevation is Re sum c exp(i(k.x - omega t)). The
    // mean level, the choppy displacement and the second-order waves are not components.
    // Valid from construction. A count query (null out) draws the band's h0 on the host and
    // keeps the list for the fill call with the same band, which releases it.
    Epoch wave_epoch() const noexcept override { return {parameters_.epoch_gps_ns}; }
    Status wave_components(const SpectralBand& band,
                           WaveComponent* out,
                           std::int64_t capacity,
                           std::int64_t& count) const noexcept override;

    // ISeaCurrent: current_mps exactly as configured. Valid from construction.
    void surface_current_mps(double* out_mps) const noexcept override {
      out_mps[0] = parameters_.current_mps[0];
      out_mps[1] = parameters_.current_mps[1];
    }

    const SeaParameters& parameters() const noexcept { return parameters_; }

   private:
    // Every nonzero first-order bin with k_lo <= |k| < k_hi, as wave_components lists them.
    Status draw_components(const SpectralBand& band, std::vector<WaveComponent>& found) const;
    // Seconds since epoch_gps_ns of a call at (epoch, offset_s).
    Status elapsed_seconds(Epoch epoch, double offset_s, double& elapsed_s) const noexcept;
    // invalid_argument unless prepared and context names the prepared device.
    Status check_context(const ExecCtx& context) const noexcept;

    SeaParameters parameters_{};
    CascadePlan plan_{};                // the tiles of wave_components()
    MomentSpectrum moment_spectrum_{};  // the spectrum constants of spectral_moments()
    float wind_mps_[2] = {0.0f, 0.0f};  // U10 (cos, sin) of the waves' direction
    std::size_t max_device_bytes_ = 0;  // cap on everything the model holds on the device
    std::int32_t device_ = -1;          // the run's device, set by prepare
    // The surface's tile fields and the query buffers change on every call, but never a
    // result; calls never overlap (ReusePolicy::gpu_complete orders them).
    mutable std::unique_ptr<SurfaceState, SurfaceStateDeleter> state_;
    // The list of the last count query of wave_components() and its band.
    mutable std::mutex components_mutex_;
    mutable std::vector<WaveComponent> cached_components_;
    mutable SpectralBand cached_band_{};
    mutable bool components_cached_ = false;
  };

  // Setup-only exception; the registered factory translates it to Status.
  struct SetupError {
    const char* message;
  };

  // The registered factory of the plugin's models: Model(params) into out, with SetupError
  // and ParamError mapped to invalid_argument and their messages.
  template <class Model>
  Status create_ocean_model(const Params& params, IModel*& out) noexcept {
    out = nullptr;
    try {
      out = new Model(params);
      return success();
    } catch (const SetupError& error) {
      return failure(StatusCode::invalid_argument, error.message);
    } catch (const ParamError& error) {
      return failure(StatusCode::invalid_argument, error.message);
    } catch (const std::bad_alloc&) {
      return failure(StatusCode::out_of_memory, "ocean surface model allocation failed");
    } catch (...) {
      return failure(StatusCode::invalid_argument, "ocean surface model configuration failed");
    }
  }
}  // namespace curf::ocean_surface
