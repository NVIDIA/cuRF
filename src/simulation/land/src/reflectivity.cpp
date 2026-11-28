// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Build reflectivity tables at prepare.
 */
#include <curf/simulation/land/reflectivity.hpp>

namespace curf::land_clutter {

  namespace {
    ReflectivityTable empty_table() noexcept {
      ReflectivityTable table{};
      return table;
    }

    void push_anchor(ReflectivityTable& table, double grazing_deg, double db) noexcept {
      table.grazing_rad[table.anchor_count] = radians_from_degrees(grazing_deg);
      table.sigma0_db[table.anchor_count] = db;
      ++table.anchor_count;
    }

    // Billingsley class midpoints, held to 2 deg, then max(Billingsley sigma0 at 2 deg,
    // the blend curve), where the blend curve is the straight line in dB to the
    // constant-gamma value at 5 deg, then gamma sin(psi). When the 5 deg value is at least
    // the 2 deg value the blend curve is unchanged. Otherwise the curve holds the 2 deg value
    // until gamma sin(psi) reaches it, at psi* = asin(sigma0(2 deg) / gamma), and follows
    // gamma sin(psi) above; when gamma < sigma0(2 deg) it holds to 90 deg. The result is
    // continuous and never decreases above 2 deg.
    Status build_preset(TerrainPreset preset, double carrier_hz, ReflectivityTable& out) noexcept {
      const PresetTable* table_source = nullptr;
      Status status = preset_table(preset, table_source);
      if (!is_ok(status)) return status;
      Band band{};
      status = select_band(carrier_hz, band);
      if (!is_ok(status)) return status;
      double gamma_db = 0.0;
      status = preset_gamma_db(preset, band, gamma_db);
      if (!is_ok(status)) return status;
      const PresetTable& source = *table_source;
      ReflectivityTable table = empty_table();
      for (int index = 0; index < source.class_count; ++index)
        push_anchor(table,
                    source.classes[index].anchor_deg,
                    source.classes[index].sigma0f4_db[static_cast<int>(band)]);
      const double top_db = table.sigma0_db[table.anchor_count - 1];
      if (source.classes[source.class_count - 1].anchor_deg < kBillingsleyTopDeg)
        push_anchor(table, kBillingsleyTopDeg, top_db);
      const double start_db =
          gamma_db + 10.0 * std::log10(std::sin(radians_from_degrees(kConstantGammaStartDeg)));
      table.gamma_linear = std::pow(10.0, 0.1 * gamma_db);
      table.gamma_above = 1;
      if (start_db >= top_db) {
        push_anchor(table, kConstantGammaStartDeg, start_db);
      } else {
        const double ratio = std::pow(10.0, 0.1 * (top_db - gamma_db));
        if (ratio < 1.0) {
          push_anchor(table, std::asin(ratio) * (180.0 / kPi), top_db);
        } else {
          push_anchor(table, 90.0, top_db);
          table.gamma_above = 0;
        }
      }
      out = table;
      return success();
    }

    Status build_user_table(const ReflectivitySpec& spec, ReflectivityTable& out) noexcept {
      const std::size_t count = spec.grazing_deg.size();
      if (count != spec.sigma0_db.size())
        return failure(StatusCode::invalid_argument,
                       "sigma0_table grazing_deg and sigma0_db differ in length");
      if (count < 2)
        return failure(StatusCode::invalid_argument, "sigma0_table needs at least two points");
      if (count > static_cast<std::size_t>(kMaxReflectivityAnchors))
        return failure(StatusCode::invalid_argument, "sigma0_table has more than 64 points");
      ReflectivityTable table = empty_table();
      for (std::size_t index = 0; index < count; ++index) {
        const double grazing = spec.grazing_deg[index];
        const double db = spec.sigma0_db[index];
        if (!std::isfinite(grazing) || grazing < 0.0 || grazing > 90.0)
          return failure(StatusCode::invalid_argument,
                         "sigma0_table grazing_deg must be finite and within [0, 90]");
        if (!std::isfinite(db))
          return failure(StatusCode::invalid_argument, "sigma0_table sigma0_db must be finite");
        if (index > 0 && !(grazing > spec.grazing_deg[index - 1]))
          return failure(StatusCode::invalid_argument,
                         "sigma0_table grazing_deg must be strictly increasing");
        push_anchor(table, grazing, db);
      }
      table.bounded = 1;
      out = table;
      return success();
    }
  }  // namespace

  Status build_reflectivity_table(const ReflectivitySpec& spec,
                                  double carrier_hz,
                                  ReflectivityTable& table) noexcept {
    switch (spec.kind) {
      case ReflectivitySpec::Kind::preset:
        return build_preset(spec.preset, carrier_hz, table);
      case ReflectivitySpec::Kind::gamma: {
        if (!std::isfinite(spec.gamma_db))
          return failure(StatusCode::invalid_argument, "gamma_db must be finite");
        ReflectivityTable gamma = empty_table();
        gamma.gamma_linear = std::pow(10.0, 0.1 * spec.gamma_db);
        table = gamma;
        return success();
      }
      case ReflectivitySpec::Kind::table:
        return build_user_table(spec, table);
    }
    return failure(StatusCode::invalid_argument, "unknown reflectivity kind");
  }

  Status check_grazing_span(const ReflectivityTable& table,
                            double min_rad,
                            double max_rad) noexcept {
    if (!std::isfinite(min_rad) || !std::isfinite(max_rad) || min_rad > max_rad || min_rad < 0.0 ||
        max_rad > kHalfPi)
      return failure(StatusCode::invalid_argument,
                     "grazing span must be finite, ordered and within [0, 90] degrees");
    if (!table.bounded) return success();
    if (min_rad < table.grazing_rad[0] || max_rad > table.grazing_rad[table.anchor_count - 1])
      return failure(StatusCode::invalid_argument,
                     "grazing angle is outside the reflectivity table's range");
    return success();
  }

}  // namespace curf::land_clutter
