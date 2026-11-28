// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief The curf.terrain.surface environment model and its registration.
 * Construction resolves the parameters on the host; prepare builds the
 * layer set on the run's device (import, generation, export); sample() and grid() read it on
 * the device.
 */
#pragma once

#include <cstdint>
#include <curf/simulation/interfaces.hpp>
#include <curf/simulator/runtime/registry.hpp>
#include <memory>

#include "layers/layer_set.hpp"
#include "layers/terrain_layers.hpp"
#include "model/surface_params.hpp"
#include "model/surface_registration.hpp"

namespace curf::terrain {
  // The surface also provides its radar materials (ISurfaceReflectivity, found by consumers
  // such as scene_sbr through dynamic_cast; the registration stays IEnvironmentModel).
  class TerrainSurfaceModel final : public IEnvironmentModel,
                                    public ITerrainLayers,
                                    public ISurfaceReflectivity {
   public:
    // Throws ParamError with the message of resolve_surface_params, or when layers_import
    // names a directory without a layers.json.
    explicit TerrainSurfaceModel(const Params& params);

    ModelInfo info() const noexcept override;

    /**
     * Allocates the layers on run.device, imports layers_import, generates the rest
     * (generator/generator.hpp) and writes layers_export, on a private stream it waits for on
     * every path, a failed one included, before the stream and the layers are released.
     * Called once; a second call fails and changes nothing. A failed prepare leaves the model
     * unprepared. Import refusals are invalid_argument and file errors io_error, with the
     * detail in the log; the road and hedgerow cell counts are logged at debug level.
     */
    Status prepare(const RunContext& run) noexcept override;

    // Elevation, slope, wetness (soil moisture), land cover, canopy, soil roughness and row
    // direction.
    std::uint32_t fields() const noexcept override;

    /**
     * Records the largest sample() call; sample() needs no device memory of its own, so this
     * allocates nothing. A later call grows the capacity (the larger counts, the union of the
     * fields). invalid_argument before prepare, for a context on another device, a negative
     * count, or fields that are 0 or not provided.
     */
    Status reserve_samples(const EnvSampleCapacity& capacity,
                           const ExecCtx& context) noexcept override;

    /**
     * Points f32 [N, 3] relative to anchor f64 [3] (z ignored), times f64 [M], time_index u32 [N]
     * and out f32 [N, K], CUDA tensors on context.device; with N = 0 nothing happens. Columns
     * hold the requested fields in ascending bit order. Only host-visible metadata is checked:
     * invalid_argument for a bad mask, tensor or band limit, before reserve_samples, or for a
     * field outside the reserved ones; work_limit for N or M above the reserved capacity. A
     * rejected call writes nothing. Device values the host never reads (a nonfinite time, a time
     * index >= M, a nonfinite anchor or point) and points outside the layer rectangle give NaN
     * in every column of their rows. The epoch and the times never change a value. One kernel
     * on context.stream with no allocation, copy or synchronization: graph-capturable.
     */
    Status sample(std::uint32_t fields,
                  Epoch epoch,
                  const TensorView& points,
                  const TensorView& anchor,
                  const TensorView& times,
                  const TensorView& time_index,
                  const EnvSampleOptions& options,
                  TensorView out,
                  const ExecCtx& context) const noexcept override;

    // out f32 [ny, nx, k] on context.device for one provided field, NaN outside the layer
    // rectangle; one kernel on context.stream. invalid_argument for a nonfinite t_s.
    Status grid(EnvField field,
                const GridSpec& grid_spec,
                Epoch epoch,
                double t_s,
                TensorView out,
                const ExecCtx& context) const noexcept override;

    // The terrain has no wave spectrum: not_supported, out untouched.
    Status spectral_moments(const SpectralBand& band,
                            TensorView out,
                            const ExecCtx& context) const noexcept override;

    const LayerGrid& layer_grid() const noexcept override { return params_.grid; }

    Status layer_views(LayerViews& out) const noexcept override;

    // Records the largest reflectivity() call (allocates nothing). invalid_argument before
    // prepare, for a context on another device or a negative count.
    Status reserve_reflectivity(std::int64_t max_points, const ExecCtx& context) noexcept override;

    /**
     * The material at N points (ISurfaceReflectivity), out f64 [N, 3] = (Re eps, Im eps,
     * sigma_h_m), every layer read from the nearest cell of the absolute position (the
     * anchor, then the offset; z ignored): Dobson soil at frequency_hz on bare soil,
     * grass, crop, shrub and forest cells (soil under a crown), the ITU-R P.2040 dry asphalt
     * 5.0 - j 0.0534 / (2 pi f eps0) on roads, both with the cell's soil rms height, and Debye
     * fresh water at 20 C (Dobson's free-water term) with sigma_h 1 mm on water. An all-NaN
     * row outside the closed layer rectangle or for a nonfinite point or anchor part.
     * invalid_argument for a nonfinite or nonpositive frequency, a bad tensor or a call
     * before reserve_reflectivity; work_limit above the reserved count; not_supported outside
     * [1.4, 18] GHz (Dobson's fitted range). A rejected call writes nothing. Logs one info line
     * per call; one kernel on context.stream, no allocation, copy or synchronization.
     */
    Status reflectivity(double frequency_hz,
                        const TensorView& points,
                        const TensorView& anchor,
                        TensorView out,
                        const ExecCtx& context) const noexcept override;

    // The layer cell: scene_sbr's patch spacing unless its own is set.
    double preferred_spacing_m() const noexcept override { return params_.grid.spacing_m; }

   private:
    Status build_layers(cudaStream_t stream, const RunContext& run) noexcept;
    // invalid_argument unless prepared and context names the prepared device.
    Status check_context(const ExecCtx& context) const noexcept;

    SurfaceParams params_;
    std::unique_ptr<LayerSet> layers_;  // set by a successful prepare
    std::int32_t device_ = -1;          // the run's device, set by prepare
    EnvSampleCapacity capacity_{};
    bool reserved_ = false;
    std::int64_t reflectivity_capacity_ = 0;
    bool reflectivity_reserved_ = false;
  };
}  // namespace curf::terrain
