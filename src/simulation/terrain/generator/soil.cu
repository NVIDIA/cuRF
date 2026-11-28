// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Soil moisture (wetter in valleys and near water) and roughness (per class and parcel)
 * inside the soil prior.
 */
#include <algorithm>
#include <cmath>

#include "generator/raster_ops.cuh"
#include "generator/soil.hpp"
#include "generator/spectral_field.hpp"
#include "physics/sigma0_tables.hpp"

namespace curf::terrain {
  namespace {
    constexpr std::uint64_t kSoilStage = 0xe7f02c40d4380870ULL;
    constexpr std::uint64_t kRoughnessStage = 0x26b9bb439b0fc7cdULL;

    constexpr double kMoistureScale_m = 40.0;  // smooth moisture field
    constexpr double kMoistureNoise = 0.02;    // its standard deviation, m^3/m^3
    constexpr double kValleyMoisture = 0.05;   // per unit of standardized depth
    constexpr double kWaterMoisture = 0.06;    // at the water's edge
    constexpr double kWaterMoistureLength_m = 20.0;
    constexpr double kIqrToSd = 1.349;        // interquartile range of a unit normal
    constexpr double kParcelVariation = 0.5;  // per-parcel offset of t in [-0.25, 0.25]
    constexpr double kForestVariation = 0.1;  // per unit of the smooth field

    // Position t in [0, 1] inside each roughness range, in LandClass order (bare soil to conifer
    // forest): tilled bare soil rough, grass and forest floor smoother.
    constexpr int kSoilClassCount = id_of(LandClass::conifer_forest) + 1;
    __constant__ double kRmsPosition[kSoilClassCount] = {0.70, 0.35, 0.55, 0.45, 0.40, 0.40};
    __constant__ double kCorrelationPosition[kSoilClassCount] =
        {0.45, 0.60, 0.50, 0.55, 0.60, 0.60};

    struct Range {
      double low;
      double high;
      float low_f;  // the float bounds inside [low, high]
      float high_f;
    };

    Range inner_range(double low, double high, double prior_low, double prior_high) {
      const double inner_low = std::max(low, prior_low);
      const double inner_high = std::max(inner_low, std::min(high, prior_high));
      return {inner_low,
              inner_high,
              raster::float_at_least(inner_low),
              raster::float_at_most(inner_high)};
    }

    struct SoilArguments {
      const std::uint8_t* land_cover;
      const float* elevation;
      const std::int32_t* parcel_id;
      const float* water_distance_m;
      const float* noise;  // padded rows of `stride` floats
      std::int64_t stride;
      std::int32_t nx;
      std::size_t cells;
      RngKey roughness_key;
      double moisture_mean;
      double valley_wetness;
      double median_elevation;
      double inverse_elevation_scale;
      double water_term_at_cap;
      Range moisture;
      Range rms;
      Range correlation;
      float* soil_moisture;            // null when imported
      float* soil_rms_height;          // null when imported
      float* soil_correlation_length;  // null when imported
    };

    using raster::clamp_to;

    __device__ inline float clamp_float(double value, float low, float high) {
      const float f = static_cast<float>(value);
      return f < low ? low : (f > high ? high : f);
    }

    __device__ inline float in_range(const Range& range, double t) {
      const double value = range.high > range.low
                               ? range.low * ::pow(range.high / range.low, clamp_to(t, 0.0, 1.0))
                               : range.low;
      return clamp_float(value, range.low_f, range.high_f);
    }

    __global__ void soil_kernel(SoilArguments s) {
      for (std::size_t cell = raster::first_index(); cell < s.cells;
           cell += raster::index_stride()) {
        const std::uint8_t class_id = s.land_cover[cell];
        const auto land_class = static_cast<LandClass>(class_id);
        float moisture = s.moisture.high_f;
        float rms = s.rms.low_f;
        float correlation = s.correlation.low_f;
        if (land_class == LandClass::road) {
          moisture = static_cast<float>(kRoadStateMoisture);
          rms = static_cast<float>(kRoadStateRms_m);
          correlation = static_cast<float>(kRoadCorrelationLength_m);
        } else if (land_class <= LandClass::conifer_forest) {
          const std::size_t j = cell / static_cast<std::size_t>(s.nx);
          const std::size_t i = cell - j * static_cast<std::size_t>(s.nx);
          const double noise =
              clamp_to(s.noise[j * static_cast<std::size_t>(s.stride) + i], -3.0, 3.0);
          // The valley term is >= 0 below the median elevation and <= 0 above it.
          const double depth =
              clamp_to(-(static_cast<double>(s.elevation[cell]) - s.median_elevation) *
                           s.inverse_elevation_scale,
                       -2.0,
                       2.0);
          // exp(-d / l), shifted to reach 0 at the distance cap (no water in reach: no term).
          const double near_water =
              ::exp(-static_cast<double>(s.water_distance_m[cell]) / kWaterMoistureLength_m) -
              s.water_term_at_cap;
          moisture = clamp_float(
              s.moisture_mean + kMoistureNoise * noise +
                  s.valley_wetness * (kValleyMoisture * depth + kWaterMoisture * near_water),
              s.moisture.low_f,
              s.moisture.high_f);
          double rms_offset = kForestVariation * clamp_to(noise, -2.0, 2.0);
          double correlation_offset = -rms_offset;
          if (s.parcel_id[cell] >= 0) {
            const auto parcel = static_cast<std::uint64_t>(s.parcel_id[cell]);
            rms_offset =
                kParcelVariation * (raster::uniform_draw(s.roughness_key, parcel, 0) - 0.5);
            correlation_offset =
                kParcelVariation * (raster::uniform_draw(s.roughness_key, parcel, 1) - 0.5);
          }
          rms = in_range(s.rms, kRmsPosition[class_id] + rms_offset);
          correlation =
              in_range(s.correlation, kCorrelationPosition[class_id] + correlation_offset);
        }
        if (s.soil_moisture != nullptr) s.soil_moisture[cell] = moisture;
        if (s.soil_rms_height != nullptr) s.soil_rms_height[cell] = rms;
        if (s.soil_correlation_length != nullptr) s.soil_correlation_length[cell] = correlation;
      }
    }

    struct IsSoil {
      const std::uint8_t* land_cover;
      __device__ bool operator()(std::size_t cell) const {
        return land_cover[cell] <= id_of(LandClass::conifer_forest);
      }
    };

    struct SoilElevationKey {
      const std::uint8_t* land_cover;
      const float* elevation;
      __device__ bool operator()(std::size_t cell, std::uint64_t& key) const {
        if (land_cover[cell] > id_of(LandClass::conifer_forest)) return false;
        key = raster::cell_key(elevation[cell], cell);
        return true;
      }
    };
  }  // namespace

  Status generate_soil(const SurfaceParams& params,
                       LayerSet& layers,
                       const LandCoverScratch& scratch,
                       const GenerationContext& context) noexcept {
    const bool moisture = !layers.layer_imported(LayerId::soil_moisture);
    const bool rms = !layers.layer_imported(LayerId::soil_rms_height);
    const bool correlation = !layers.layer_imported(LayerId::soil_correlation_length);
    if (!moisture && !rms && !correlation) return success();
    const LayerGrid& grid = layers.grid();
    const std::size_t cells = grid.cell_count();
    const std::uint8_t* land_cover = layers.u8(LayerId::land_cover);
    const float* elevation = layers.f32(LayerId::elevation);

    // Median and interquartile scale of the soil cells' elevation.
    raster::Workspace workspace(context);
    Status status = workspace.allocate();
    std::uint64_t soil_cells = 0;
    if (is_ok(status))
      status = raster::count_cells(workspace, IsSoil{land_cover}, cells, soil_cells);
    double quartiles[3] = {0.0, 0.0, 0.0};
    const SoilElevationKey soil_key{land_cover, elevation};
    for (int q = 0; is_ok(status) && soil_cells > 0 && q < 3; ++q) {
      const auto rank = static_cast<std::uint64_t>(
          std::floor(0.25 * (q + 1) * static_cast<double>(soil_cells - 1)));
      std::uint64_t key = 0;
      status = raster::select_key(workspace, soil_key, cells, rank, key);
      quartiles[q] = raster::from_ordered_bits(static_cast<std::uint32_t>(key >> 32));
    }
    if (!is_ok(status)) return status;
    const double scale = std::max((quartiles[2] - quartiles[0]) / kIqrToSd, 1e-3);

    SpectralField field(context);
    status = field.create(grid);
    if (is_ok(status))
      status = field.synthesize_smooth(raster::stage_key(params.seed, kSoilStage),
                                       std::max(kMoistureScale_m, 4.0 * grid.spacing_m),
                                       std::max(0.2 * kMoistureScale_m, 2.0 * grid.spacing_m),
                                       0.3);
    if (!is_ok(status)) return status;

    const SoilParams& soil = params.soil;
    const SoilArguments arguments{
        land_cover,
        elevation,
        scratch.parcel_id,
        scratch.water_distance_m,
        field.data(),
        field.stride(),
        grid.nx,
        cells,
        raster::stage_key(params.seed, kRoughnessStage),
        soil.moisture_mean,
        soil.valley_wetness,
        quartiles[1],
        1.0 / scale,
        std::exp(-kWaterDistanceCap_m / kWaterMoistureLength_m),
        inner_range(kSoilMoistureMin, kSoilMoistureMax, kSoilMoistureMin, kSoilMoistureMax),
        inner_range(soil.rms_height_m[0],
                    soil.rms_height_m[1],
                    kSoilRmsHeightMin_m,
                    kSoilRmsHeightMax_m),
        inner_range(soil.correlation_length_m[0],
                    soil.correlation_length_m[1],
                    kSoilCorrelationLengthMin_m,
                    kSoilCorrelationLengthMax_m),
        moisture ? layers.f32(LayerId::soil_moisture) : nullptr,
        rms ? layers.f32(LayerId::soil_rms_height) : nullptr,
        correlation ? layers.f32(LayerId::soil_correlation_length) : nullptr};
    soil_kernel<<<raster::blocks_for(cells), raster::kThreads, 0, context.stream>>>(arguments);
    return launch_status();
  }
}  // namespace curf::terrain
