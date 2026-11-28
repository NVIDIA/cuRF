// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Construction and registration of curf.ocean_surface.sea.
 *
 * Configurations arrive validated against the schema; the constructor decodes
 * them into SeaInputs, copies every value (no YAML storage is borrowed) and
 * checks the cascade plan. The GPU side is in model/sea_queries.cpp.
 */
#include "model/sea_model.hpp"

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <curf/core/diagnostics.hpp>
#include <limits>
#include <mutex>
#include <new>
#include <string>
#include <string_view>
#include <vector>

#include "cascade/initial_spectrum.hpp"
#include "evolution/bin_wavenumber.hpp"
#include "model/query_support.hpp"
#include "model/sea_schema.hpp"

namespace curf::ocean_surface {
  namespace {
    void require(bool condition, const char* message) {
      if (!condition) throw SetupError{message};
    }

    // Borrow an optional field of a configuration object; null when absent or null.
    const Params* find(const Params& object, std::string_view key, const char* object_message) {
      require(object.kind == ParamKind::object, object_message);
      for (std::size_t i = 0; i < object.value.object.size; ++i) {
        const ParamEntry& entry = object.value.object.data[i];
        if (equal(entry.name, key))
          return entry.value.kind == ParamKind::null ? nullptr : &entry.value;
      }
      return nullptr;
    }

    // A real or integer as double; the range checks come later and reject nonfinite values.
    double number(const Params& value, const char* message) {
      require(value.kind == ParamKind::real || value.kind == ParamKind::integer, message);
      return value.kind == ParamKind::real ? value.value.real
                                           : static_cast<double>(value.value.integer);
    }

    std::int64_t integer(const Params& value, const char* message) {
      require(value.kind == ParamKind::integer, message);
      return value.value.integer;
    }

    // An int within [minimum, maximum]; wider values would wrap in the conversion.
    int bounded_int(const Params& value,
                    std::int64_t minimum,
                    std::int64_t maximum,
                    const char* message) {
      const std::int64_t wide = integer(value, message);
      require(wide >= minimum && wide <= maximum, message);
      return static_cast<int>(wide);
    }

    void pair(const Params& value, double (&out)[2], const char* message) {
      require(value.kind == ParamKind::list && value.value.list.size == 2, message);
      out[0] = number(value.value.list.data[0], message);
      out[1] = number(value.value.list.data[1], message);
    }

    constexpr const char* kParametersMessage = "ocean surface parameters must be an object";

    void read_overrides(const Params& object, SeaOverrides& overrides) {
      constexpr const char* object_message = "ocean surface overrides must be an object";
      if (const Params* value = find(object, "hs_m", object_message))
        overrides.hs_m = number(*value, "ocean surface overrides.hs_m must be a number");
      if (const Params* value = find(object, "tp_s", object_message))
        overrides.tp_s = number(*value, "ocean surface overrides.tp_s must be a number");
      if (const Params* value = find(object, "gamma", object_message))
        overrides.gamma = number(*value, "ocean surface overrides.gamma must be a number");
      if (const Params* value = find(object, "spreading_s_max", object_message))
        overrides.spreading_s_max =
            number(*value, "ocean surface overrides.spreading_s_max must be a number");
      if (const Params* value = find(object, "wind_speed_mps", object_message))
        overrides.wind_speed_mps =
            number(*value, "ocean surface overrides.wind_speed_mps must be a number");
    }

    void read_region(const Params& object, SeaRegion& region) {
      constexpr const char* object_message = "ocean surface region must be an object";
      if (const Params* value = find(object, "center_m", object_message))
        pair(*value, region.center_m, "ocean surface region.center_m must be [x, y]");
      if (const Params* value = find(object, "extent_m", object_message))
        pair(*value, region.extent_m, "ocean surface region.extent_m must be [x, y]");
      if (const Params* value = find(object, "spacing_m", object_message))
        region.spacing_m = number(*value, "ocean surface region.spacing_m must be a number");
    }

    void read_cascade(const Params& list, std::vector<CascadeTileSpec>& cascade) {
      constexpr const char* list_message = "ocean surface cascade must be a list of {size_m, n}";
      require(list.kind == ParamKind::list, list_message);
      cascade.reserve(list.value.list.size);
      for (std::size_t i = 0; i < list.value.list.size; ++i) {
        const Params& tile = list.value.list.data[i];
        const Params* size = find(tile, "size_m", list_message);
        const Params* samples = find(tile, "n", list_message);
        require(size != nullptr && samples != nullptr, list_message);
        // A sample count outside int is reported with the range message of the checks.
        cascade.push_back({number(*size, "ocean surface cascade size_m must be a number"),
                           bounded_int(*samples,
                                       std::numeric_limits<int>::min(),
                                       std::numeric_limits<int>::max(),
                                       "ocean surface cascade n must be even and in 16..4096")});
      }
    }

    void read_second_order(const Params& object, SecondOrderInputs& second_order) {
      constexpr const char* object_message = "ocean surface second_order must be an object";
      if (const Params* value = find(object, "enabled", object_message)) {
        require(value->kind == ParamKind::boolean,
                "ocean surface second_order.enabled must be true or false");
        second_order.enabled = value->value.boolean;
      }
      // A rank outside int is reported with the range message of the checks.
      if (const Params* value = find(object, "rank", object_message))
        second_order.rank = bounded_int(*value,
                                        std::numeric_limits<int>::min(),
                                        std::numeric_limits<int>::max(),
                                        "ocean surface second_order.rank must be in 1..64");
    }

    SeaInputs read_inputs(const Params& params) {
      SeaInputs inputs;
      if (const Params* value = find(params, "epoch_gps_ns", kParametersMessage))
        inputs.epoch_gps_ns = integer(*value, "ocean surface epoch_gps_ns must be an integer");
      if (const Params* value = find(params, "seed", kParametersMessage)) {
        const std::int64_t seed = integer(*value, "ocean surface seed must be an integer >= 0");
        require(seed >= 0, "ocean surface seed must be an integer >= 0");
        inputs.seed = static_cast<std::uint64_t>(seed);
      }
      if (const Params* value = find(params, "sea_state", kParametersMessage))
        inputs.sea_state =
            bounded_int(*value, 0, 9, "ocean surface sea_state must be an integer in 0..9");
      if (const Params* value = find(params, "direction_deg", kParametersMessage))
        inputs.direction_deg = number(*value, "ocean surface direction_deg must be a number");
      if (const Params* value = find(params, "current_mps", kParametersMessage))
        pair(*value, inputs.current_mps, "ocean surface current_mps must be [x, y]");
      if (const Params* value = find(params, "choppiness", kParametersMessage))
        inputs.choppiness = number(*value, "ocean surface choppiness must be a number");
      if (const Params* value = find(params, "mean_level_m", kParametersMessage))
        inputs.mean_level_m = number(*value, "ocean surface mean_level_m must be a number");
      if (const Params* value = find(params, "overrides", kParametersMessage))
        read_overrides(*value, inputs.overrides);
      if (const Params* value = find(params, "region", kParametersMessage))
        read_region(*value, inputs.region);
      if (const Params* value = find(params, "cascade", kParametersMessage))
        read_cascade(*value, inputs.cascade);
      if (const Params* value = find(params, "second_order", kParametersMessage))
        read_second_order(*value, inputs.second_order);
      return inputs;
    }

    // The cap on the model's device memory, in bytes.
    std::size_t read_max_device_bytes(const Params& params) {
      constexpr const char* message =
          "ocean surface max_device_bytes must be an integer >= 67108864 (64 MiB)";
      const Params* value = find(params, "max_device_bytes", kParametersMessage);
      if (value == nullptr) return static_cast<std::size_t>(kDefaultMaxDeviceBytes);
      const std::int64_t bytes = integer(*value, message);
      require(bytes >= kMinimumMaxDeviceBytes, message);
      return static_cast<std::size_t>(bytes);
    }

    // The model is reused only after earlier calls complete: every call overwrites the
    // surface's tile fields and query buffers on the call stream.
    constexpr ModelInfo kSeaInfo{"curf.ocean_surface.sea",
                                 "IEnvironmentModel",
                                 1,
                                 0,
                                 kEnvElevation | kEnvSlope | kEnvOrbitalVelocity |
                                     kEnvWindVelocity | kEnvDisplacement | kEnvJacobian |
                                     kEnvVelocityDivergence,
                                 ReusePolicy::gpu_complete};

    // The wind speed is kept for radar models and never shapes the sea.
    void log_wind_speed(const SeaOverrides& overrides) {
      if (!overrides.wind_speed_mps.has_value()) return;
      char value[32];
      std::snprintf(value, sizeof(value), "%.17g", *overrides.wind_speed_mps);
      log(LogLevel::warning,
          std::string("curf.ocean_surface.sea: overrides.wind_speed_mps ") + value +
              " m/s sets only the wind field; it does not change the surface");
    }
  }  // namespace

  SeaModel::SeaModel(const Params& params) {
    const SeaInputs inputs = read_inputs(params);
    max_device_bytes_ = read_max_device_bytes(params);
    Status status = resolve_sea_parameters(inputs, parameters_);
    require(is_ok(status), status.message);

    status = plan_cascade(parameters_, plan_);
    require(is_ok(status), status.message);
    moment_spectrum_ = moment_spectrum(parameters_);
    // U10 blows toward the waves' travel direction.
    wind_mps_[0] =
        static_cast<float>(parameters_.wind_speed_mps * std::cos(parameters_.direction_rad));
    wind_mps_[1] =
        static_cast<float>(parameters_.wind_speed_mps * std::sin(parameters_.direction_rad));
    log_wind_speed(inputs.overrides);
  }

  ModelInfo SeaModel::info() const noexcept { return kSeaInfo; }

  std::uint32_t SeaModel::fields() const noexcept { return kSeaInfo.capabilities; }

  Status SeaModel::elapsed_seconds(Epoch epoch, double offset_s, double& elapsed_s) const noexcept {
    double value_s = 0.0;
    const Status status = epoch_offset_seconds(parameters_.epoch_gps_ns, epoch, value_s);
    if (!is_ok(status)) return status;
    if (!std::isfinite(offset_s))
      return failure(StatusCode::invalid_argument, "ocean surface time offset is nonfinite");
    value_s += offset_s;
    elapsed_s = value_s;
    return success();
  }

  Status SeaModel::draw_components(const SpectralBand& band,
                                   std::vector<WaveComponent>& found) const {
    // Bin k carries h0(k) e^(i(k.x - Omega(k) t)), and bin -k carries its complex conjugate,
    // so together they are the real wave Re(2 h0(k) e^(i(k.x - Omega(k) t)))
    // (evolution/tile_fields.hpp).
    found.clear();
    std::vector<std::complex<double>> h0;
    for (std::size_t tile_index = 0; tile_index < plan_.tiles.size(); ++tile_index) {
      const TileBand& tile = plan_.tiles[tile_index];
      if (tile.k_hi_rad_m <= band.k_lo_rad_m || tile.k_lo_rad_m >= band.k_hi_rad_m) continue;
      // Only the bins the loop below keeps are drawn (the same |k| and test).
      const Status status = initial_spectrum(parameters_,
                                             tile,
                                             static_cast<int>(tile_index),
                                             band.k_lo_rad_m,
                                             band.k_hi_rad_m,
                                             h0);
      if (!is_ok(status)) return status;
      const double step_rad_m = 2.0 * kPi / tile.size_m;
      for (int jy = 0; jy < tile.n; ++jy)
        for (int ix = 0; ix < tile.n; ++ix) {
          const std::complex<double> amplitude = h0[static_cast<std::size_t>(jy) * tile.n + ix];
          if (amplitude == std::complex<double>(0.0, 0.0)) continue;
          const BinWavenumber bin = bin_wavenumber(ix, jy, tile.n, step_rad_m);
          if (!(bin.k_rad_m >= band.k_lo_rad_m && bin.k_rad_m < band.k_hi_rad_m)) continue;
          const double doppler_rad_s =
              bin.kx_rad_m * parameters_.current_mps[0] + bin.ky_rad_m * parameters_.current_mps[1];
          found.push_back({{bin.kx_rad_m, bin.ky_rad_m},
                           bin.omega_rad_s + doppler_rad_s,
                           c128(2.0 * amplitude.real(), 2.0 * amplitude.imag())});
        }
    }
    return success();
  }

  Status SeaModel::wave_components(const SpectralBand& band,
                                   WaveComponent* out,
                                   std::int64_t capacity,
                                   std::int64_t& count) const noexcept {
    Status status = check_component_band(band);
    if (!is_ok(status)) return status;
    if (capacity < 0 || (out == nullptr && capacity != 0))
      return invalid("ocean surface wave_components needs out with capacity >= 0, or null and 0");
    try {
      // The count query draws the band and keeps it; the fill that follows takes it and
      // releases it, so the tiles' h0 is drawn once per query pair.
      const std::lock_guard<std::mutex> lock(components_mutex_);
      if (!components_cached_ || cached_band_.k_lo_rad_m != band.k_lo_rad_m ||
          cached_band_.k_hi_rad_m != band.k_hi_rad_m) {
        components_cached_ = false;
        status = draw_components(band, cached_components_);
        if (!is_ok(status)) {
          cached_components_ = {};
          return status;
        }
        cached_band_ = band;
        components_cached_ = true;
      }
      count = static_cast<std::int64_t>(cached_components_.size());
      if (out == nullptr) return success();
      if (capacity < count)
        return failure(StatusCode::work_limit,
                       "ocean surface wave_components has more components than the capacity");
      std::copy(cached_components_.begin(), cached_components_.end(), out);
      cached_components_ = {};
      components_cached_ = false;
      return success();
    } catch (const std::bad_alloc&) {
      return failure(StatusCode::out_of_memory, "ocean surface wave_components allocation failed");
    } catch (...) {
      return failure(StatusCode::internal, "ocean surface wave_components failed");
    }
  }

  Status register_models(Registry& registry) noexcept {
    return registry.add_model({kSeaInfo,
                               &sea_schema(),
                               {nullptr,
                                [](void*, const Params& params, IModel*& out) noexcept {
                                  return create_ocean_model<SeaModel>(params, out);
                                },
                                [](void*, IModel* model) noexcept { delete model; }},
                               {}});
  }
}  // namespace curf::ocean_surface
