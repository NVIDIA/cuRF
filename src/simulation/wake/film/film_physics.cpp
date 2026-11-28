// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief The dark-wake rules of one vessel (film_physics.hpp): contents, the film calibration,
 * the foam lifetime, overrides and the rest waterline section.
 */
#include "film/film_physics.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <curf/simulation/environment/sea_surface/film_equation_of_state.hpp>
#include <limits>
#include <numbers>
#include <vector>

namespace curf::wake::film {
  namespace {
    constexpr int kAgeNodes = 6000;
    constexpr int kGoldenIterations = 300;

    // The maximum of fn over a >= 0 (peak_centerline's scan and golden section).
    template <typename Function>
    AgeMaximum maximize_over_age(const Function& fn, double top_age_s) {
      std::vector<double> ages{0.0};
      ages.reserve(kAgeNodes + 2);
      const double decades = std::log10(top_age_s) + 3.0;
      for (int i = 0; i <= kAgeNodes; ++i)
        ages.push_back(std::pow(10.0, -3.0 + decades * i / kAgeNodes));
      std::vector<double> values(ages.size());
      for (std::size_t i = 0; i < ages.size(); ++i) values[i] = fn(ages[i]);
      std::size_t best = 0;
      for (std::size_t i = 1; i < ages.size(); ++i)
        if (values[i] > values[best]) best = i;
      AgeMaximum result{ages[best], values[best]};
      if (best == 0 || best + 1 == ages.size()) return result;

      const double ratio = 0.5 * (std::sqrt(5.0) - 1.0);
      double low = ages[best - 1];
      double high = ages[best + 1];
      double inner_low = high - ratio * (high - low);
      double inner_high = low + ratio * (high - low);
      double value_low = fn(inner_low);
      double value_high = fn(inner_high);
      for (int i = 0; i < kGoldenIterations && (high - low) > 1e-13 * high; ++i) {
        if (value_low > value_high) {
          high = inner_high;
          inner_high = inner_low;
          value_high = value_low;
          inner_low = high - ratio * (high - low);
          value_low = fn(inner_low);
        } else {
          low = inner_low;
          inner_low = inner_high;
          value_low = value_high;
          inner_high = low + ratio * (high - low);
          value_high = fn(inner_high);
        }
      }
      const double age = 0.5 * (low + high);
      const double value = fn(age);
      if (value > result.value) result = {age, value};
      return result;
    }

    double value_or(const std::optional<double>& value, double fallback) {
      return value ? *value : fallback;
    }
  }  // namespace

  double Contents::film(double age_s) const {
    return film_source_mol_m * std::exp(-age_s / film_lifetime_s) +
           film_exchange_mol_m * exchange_shape(age_s, film_lifetime_s, bubble_lifetime_s);
  }

  double Contents::bubbles(double age_s) const {
    return bubble_source_m * std::exp(-age_s / bubble_lifetime_s);
  }

  AgeMaximum peak_centerline(const Width& width, const Contents& contents) {
    return maximize_over_age(
        [&](double age_s) { return contents.film(age_s) / (kSqrtTwoPi * width(age_s)); },
        50.0 * std::max(contents.film_lifetime_s, contents.bubble_lifetime_s));
  }

  double calibrated_deposit_mol_m(const Width& width,
                                  double film_lifetime_s,
                                  double bubble_lifetime_s) {
    const Contents unit{1.0 - kBubbleFilmShare,
                        kBubbleFilmShare,
                        film_lifetime_s,
                        0.0,
                        bubble_lifetime_s};
    const AgeMaximum peak = peak_centerline(width, unit);
    return kPeakFilmCoverage * sea_surface::kFilmSaturationExcess_mol_m2 / peak.value;
  }

  double rule_foam_lifetime_s(double beam_m, double speed_mps) {
    if (!(speed_mps > 0.0)) return kFoamLifetimeCap_s;
    return std::min(2.0 * beam_m / (speed_mps * std::numbers::ln10), kFoamLifetimeCap_s);
  }

  Status waterline_section(const IRigidMesh& mesh, HullSection& section) noexcept {
    const double* vertices = mesh.mesh_vertices_m();
    const std::uint32_t* triangles = mesh.mesh_triangles();
    const std::int64_t triangle_count = mesh.mesh_triangle_count();
    const std::int64_t vertex_count = mesh.mesh_vertex_count();
    double low[2] = {std::numeric_limits<double>::infinity(),
                     std::numeric_limits<double>::infinity()};
    double high[2] = {-low[0], -low[1]};
    const auto include = [&](double x, double y) {
      low[0] = std::min(low[0], x);
      low[1] = std::min(low[1], y);
      high[0] = std::max(high[0], x);
      high[1] = std::max(high[1], y);
    };

    for (std::int64_t triangle = 0; triangle < triangle_count; ++triangle) {
      for (int edge = 0; edge < 3; ++edge) {
        const std::uint32_t first = triangles[3 * triangle + edge];
        const std::uint32_t second = triangles[3 * triangle + (edge + 1) % 3];
        if (first >= vertex_count || second >= vertex_count) continue;
        const double* from = vertices + 3 * static_cast<std::int64_t>(first);
        const double* to = vertices + 3 * static_cast<std::int64_t>(second);
        if (from[2] == 0.0) include(from[0], from[1]);
        if ((from[2] < 0.0 && to[2] > 0.0) || (from[2] > 0.0 && to[2] < 0.0)) {
          const double share = from[2] / (from[2] - to[2]);
          include(from[0] + share * (to[0] - from[0]), from[1] + share * (to[1] - from[1]));
        }
      }
    }
    if (!(high[0] > low[0]) || !(high[1] > low[1]))
      return failure(StatusCode::invalid_argument,
                     "curf.wake.vessels: a vessel mesh does not cross its rest waterline "
                     "z = 0, so its wake has no length or beam");
    section.length_m = high[0] - low[0];
    section.beam_m = high[1] - low[1];
    section.stern_x_m = low[0];
    return success();
  }

  VesselRules::VesselRules(const HullSection& hull, const VesselOverrides* overrides)
      : hull_(hull) {
    if (overrides == nullptr) return;
    const VesselOverrides& values = *overrides;
    initial_width_m_ = values[VesselParameter::initial_width_m];
    diffusivity_m2_s_ = values[VesselParameter::diffusivity_m2_s];
    entrainment_m_s_ = values[VesselParameter::entrainment_m_s];
    film_source_mol_m_ = values[VesselParameter::film_source_mol_m];
    film_yield_mol_m2_ = values[VesselParameter::film_yield_mol_m2];
    film_lifetime_s_ = values[VesselParameter::film_lifetime_s];
    bubble_source_m_ = values[VesselParameter::bubble_source_m];
    bubble_lifetime_s_ = values[VesselParameter::bubble_lifetime_s];
    foam_coverage_ = values[VesselParameter::foam_coverage];
    foam_width_m_ = values[VesselParameter::foam_width_m];
    foam_lifetime_s_ = values[VesselParameter::foam_lifetime_s];
  }

  Width VesselRules::width(double speed_mps) const {
    const double length = hull_.length_m;
    const double beam = hull_.beam_m;
    return {value_or(initial_width_m_, kWidthPerBeam * beam),
            value_or(diffusivity_m2_s_, kDiffusivityScale * speed_mps * beam * beam / length),
            value_or(entrainment_m_s_, kEntrainmentScale * speed_mps * beam / length)};
  }

  bool VesselRules::width_follows_speed() const {
    return !diffusivity_m2_s_.has_value() || !entrainment_m_s_.has_value();
  }

  double VesselRules::film_lifetime_s() const {
    return value_or(film_lifetime_s_, kFilmLifetime_s);
  }

  double VesselRules::bubble_lifetime_s() const {
    return value_or(bubble_lifetime_s_, kBubbleLifetime_s);
  }

  Contents VesselRules::contents(double deposit_mol_m) const {
    Contents result;
    result.film_lifetime_s = film_lifetime_s();
    result.bubble_lifetime_s = bubble_lifetime_s();
    result.bubble_source_m = value_or(bubble_source_m_, 0.0);
    result.film_source_mol_m =
        value_or(film_source_mol_m_, (1.0 - kBubbleFilmShare) * deposit_mol_m);
    result.film_exchange_mol_m = film_yield_mol_m2_ ? *film_yield_mol_m2_ * result.bubble_source_m
                                                    : kBubbleFilmShare * deposit_mol_m;
    return result;
  }

  Contents VesselRules::contents_at(double speed_mps) const {
    return contents(
        calibrated_deposit_mol_m(width(speed_mps), film_lifetime_s(), bubble_lifetime_s()));
  }

  double VesselRules::foam_coverage() const { return value_or(foam_coverage_, kFoamCoverage); }

  double VesselRules::foam_width_m() const {
    return value_or(foam_width_m_, hull_.beam_m / kFoamWidthDivisor);
  }

  double VesselRules::foam_lifetime_s(double speed_mps) const {
    return foam_lifetime_s_ ? *foam_lifetime_s_ : rule_foam_lifetime_s(hull_.beam_m, speed_mps);
  }

}  // namespace curf::wake::film
