// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief The wake on scene_sbr's sea faces: a surface film damps the sub-grid roughness
 * (sigma_h(E) through the KHCC spectrum's Marangoni damping), bubbles lower the water's
 * permittivity (Maxwell Garnett) and foam-covered fractions reflect with the foam's permittivity.
 */
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <curf/core/constants.hpp>
#include <curf/core/host_device.hpp>
#include <curf/core/status.hpp>
#include <curf/core/types.hpp>
#include <curf/simulation/environment/sea_surface/effective_permittivity.hpp>
#include <curf/simulation/environment/sea_surface/film_equation_of_state.hpp>
#include <curf/simulation/environment/sea_surface/short_wave_spectrum.hpp>
#include <vector>

#include "po/triangle_po_math.hpp"

namespace curf::complex_scene {

  // sigma_h(E) sums the bands of [k_max, 1000 k_max), 32 per decade; r(k; E) averages B over
  // 64 midpoint directions; the table starts from E = 0 and 128 log nodes in [1e-5 N/m, E_cap].
  inline constexpr int kSeaFilmBandsPerDecade = 32;
  inline constexpr int kSeaFilmAngleNodes = 64;
  inline constexpr int kSeaFilmElasticityNodes = 128;
  inline constexpr double kSeaFilmElasticityLow_n_m = 1e-5;
  // The table holds sigma_h(E) / sigma_h(0) within kSeaFilmTableBound of max(exact,
  // kSeaFilmTableFloor) at every interval's midpoint and quarter points, by bisection up to
  // kSeaFilmTableNodeCap nodes (E = 0 included).
  inline constexpr double kSeaFilmTableBound = 5e-3;
  inline constexpr double kSeaFilmTableFloor = 1e-2;
  inline constexpr int kSeaFilmTableNodeCap = 768;

  // The wake's fields on one sea face: film modulus |E| (N/m), bubble void fraction beta and
  // foam coverage f.
  struct SeaFaceFilm {
    double elasticity_n_m = 0.0;
    double bubble_fraction = 0.0;
    double foam_coverage = 0.0;
  };

  // What a sea face needs to apply its film: the bubble-free sea water and the foam
  // permittivities, the clean sigma_h, and sigma_h at elasticity_count ascending moduli
  // (node 0 is E = 0; both arrays in the caller's memory space).
  struct SeaFilmView {
    c128 water_permittivity;
    c128 foam_permittivity;
    double sigma_h_m;
    std::int32_t elasticity_count;
    const double* elasticity_nodes_n_m;
    const double* sigma_h_nodes_m;
  };

  // r(k; E) = sum_phi B_E(k, phi) / sum_phi B_0(k, phi) over kSeaFilmAngleNodes midpoint
  // directions in [-pi, pi): the damped share of the clean saturation spectrum at k. Exactly 1
  // at E = 0 and where the clean sum is 0. Both spectra take the clean wind's breaking source J
  // (build_khcc_breaking_source_table): a film acts only on the viscous term.
  CURF_HOST_DEVICE inline double roughness_ratio(
      const sea_surface::KhccWind& wind,
      sea_surface::KhccTransitionTable transition,
      sea_surface::KhccBreakingSourceTable breaking_source,
      double k_rad_m,
      double elasticity_n_m) {
    if (elasticity_n_m == 0.0) return 1.0;
    // The direction-free parts of B_K once per spectrum; saturation(wave(k), phi) is
    // saturation(k, phi) exactly.
    const sea_surface::KhccWaveState clean =
        sea_surface::KhccSpectrum{wind, transition, 0.0, breaking_source}.wave(k_rad_m);
    const sea_surface::KhccWaveState damped =
        sea_surface::KhccSpectrum{wind, transition, elasticity_n_m, breaking_source}.wave(k_rad_m);
    double clean_sum = 0.0;
    double damped_sum = 0.0;
    for (int i = 0; i < kSeaFilmAngleNodes; ++i) {
      const double phi_rad = -curf::kPi + (i + 0.5) * (2.0 * curf::kPi) / kSeaFilmAngleNodes;
      clean_sum += sea_surface::KhccSpectrum::saturation(clean, phi_rad);
      damped_sum += sea_surface::KhccSpectrum::saturation(damped, phi_rad);
    }
    return clean_sum > 0.0 ? damped_sum / clean_sum : 1.0;
  }

  // One band of the sub-grid range: its geometric center and the base sea's elevation moment.
  struct SeaFilmBand {
    double center_rad_m;
    double elevation_moment_m2;
  };

  // sigma_h(E) / sigma_h(0) = sqrt(sum_j m0_j r(k_j; E) / sum_j m0_j) over the bands; exactly 1
  // at E = 0 and when sum_j m0_j = 0.
  CURF_HOST_DEVICE inline double film_sigma_h_ratio(
      const sea_surface::KhccWind& wind,
      sea_surface::KhccTransitionTable transition,
      sea_surface::KhccBreakingSourceTable breaking_source,
      const SeaFilmBand* bands,
      int band_count,
      double elasticity_n_m) {
    if (elasticity_n_m == 0.0) return 1.0;
    double weighted_sum = 0.0;
    double weight_sum = 0.0;
    for (int j = 0; j < band_count; ++j) {
      weight_sum += bands[j].elevation_moment_m2;
      weighted_sum +=
          bands[j].elevation_moment_m2 *
          roughness_ratio(wind, transition, breaking_source, bands[j].center_rad_m, elasticity_n_m);
    }
    return weight_sum > 0.0 ? ::sqrt(weighted_sum / weight_sum) : 1.0;
  }

  // sigma_h at film modulus E from the view's table: the clean sigma_h_m at E <= 0, linear in E
  // on the first interval, (1 - w) A + w B with w linear in ln E on the others (so a node returns
  // its value exactly), and the last node's value above it. NaN for a NaN E.
  CURF_HOST_DEVICE inline double film_sigma_h_m(const SeaFilmView& view, double elasticity_n_m) {
    if (elasticity_n_m != elasticity_n_m) return elasticity_n_m;
    if (elasticity_n_m <= 0.0) return view.sigma_h_m;
    const double* nodes = view.elasticity_nodes_n_m;
    const double* values = view.sigma_h_nodes_m;
    const std::int32_t last = view.elasticity_count - 1;
    if (elasticity_n_m >= nodes[last]) return values[last];

    // nodes[low] <= E < nodes[high], high = low + 1.
    std::int32_t low = 0;
    std::int32_t high = last;
    while (high - low > 1) {
      const std::int32_t middle = (low + high) / 2;
      if (nodes[middle] <= elasticity_n_m)
        low = middle;
      else
        high = middle;
    }
    const double weight = low == 0 ? elasticity_n_m / nodes[high]
                                   : (::log(elasticity_n_m) - ::log(nodes[low])) /
                                         (::log(nodes[high]) - ::log(nodes[low]));
    return (1.0 - weight) * values[low] + weight * values[high];
  }

  // The wake's film inputs clamped to E >= 0, beta in [0, kBubbleVoidFractionMax], f in [0, 1].
  CURF_HOST_DEVICE inline SeaFaceFilm clamped_film(const SeaFaceFilm& film) {
    return {fmax(film.elasticity_n_m, 0.0),
            fmin(fmax(film.bubble_fraction, 0.0), sea_surface::kBubbleVoidFractionMax),
            fmin(fmax(film.foam_coverage, 0.0), 1.0)};
  }

  // The PoSurface of a sea face with the wake's film (inputs clamped): `clean` bitwise when E and
  // beta are 0; otherwise the bubbly water's permittivity and sigma_h(E), every other member as
  // in `clean`.
  CURF_HOST_DEVICE inline PoSurface sea_face_surface(const PoSurface& clean,
                                                     const SeaFilmView& view,
                                                     const SeaFaceFilm& film) {
    const SeaFaceFilm clamped = clamped_film(film);
    if (clamped.elasticity_n_m == 0.0 && clamped.bubble_fraction == 0.0) return clean;

    PoSurface surface = clean;
    surface.relative_permittivity =
        sea_surface::bubbly_water_permittivity(view.water_permittivity, clamped.bubble_fraction);
    surface.roughness_sigma_h_m = film_sigma_h_m(view, clamped.elasticity_n_m);
    return surface;
  }

  // The foam of a sea face (f clamped to [0, 1]) with the view's foam permittivity; no foam
  // (FaceFoam{}) at f = 0.
  CURF_HOST_DEVICE inline FaceFoam sea_face_foam(const SeaFilmView& view, const SeaFaceFilm& film) {
    const double coverage = clamped_film(film).foam_coverage;
    return coverage == 0.0 ? FaceFoam{} : FaceFoam{coverage, view.foam_permittivity};
  }

  /**
   * Host driver of the sigma_h(E) / sigma_h(0) table. evaluate(const std::vector<double>&
   * moduli, std::vector<double>& ratios) -> Status gives film_sigma_h_ratio at each modulus.
   * The table starts from E = 0 and kSeaFilmElasticityNodes log nodes over
   * [kSeaFilmElasticityLow_n_m, E_cap] (both exact). Each pass probes every new interval's
   * midpoint and quarter points (in E on the first interval, in ln E after it) and, in
   * ascending order, bisects each interval whose film_sigma_h_m interpolation misses a probe by
   * more than kSeaFilmTableBound of max(exact, kSeaFilmTableFloor). At kSeaFilmTableNodeCap
   * nodes it stops with converged false. A non-finite ratio is an error (invalid_argument).
   */
  template <typename Evaluate>
  Status build_sea_film_table(Evaluate&& evaluate,
                              std::vector<double>& nodes_n_m,
                              std::vector<double>& ratios,
                              bool& converged) {
    constexpr double kProbeFractions[3] = {0.25, 0.5, 0.75};
    constexpr int kMidpointProbe = 1;
    const double low = std::log(kSeaFilmElasticityLow_n_m);
    const double high = std::log(sea_surface::film_modulus_cap_n_m());
    nodes_n_m.assign(1, 0.0);
    nodes_n_m.push_back(kSeaFilmElasticityLow_n_m);
    for (int i = 2; i < kSeaFilmElasticityNodes; ++i)
      nodes_n_m.push_back(std::exp(low + (high - low) * (i - 1) / (kSeaFilmElasticityNodes - 1)));
    nodes_n_m.push_back(sea_surface::film_modulus_cap_n_m());
    const auto finite = [](const std::vector<double>& values) {
      return std::all_of(values.begin(), values.end(), [](double value) {
        return std::isfinite(value);
      });
    };
    constexpr Status kNotFinite{StatusCode::invalid_argument,
                                "complex scene scene_sbr: the sea film's sigma_h ratio is not "
                                "finite"};
    Status status = evaluate(nodes_n_m, ratios);
    if (!is_ok(status)) return status;
    if (!finite(ratios)) return kNotFinite;
    ratios[0] = 1.0;

    // The intervals to probe: every one at first, then the halves of those just split.
    std::vector<std::size_t> pending(nodes_n_m.size() - 1);
    for (std::size_t i = 0; i < pending.size(); ++i) pending[i] = i;
    converged = true;
    while (!pending.empty()) {
      std::vector<double> probes;
      for (const std::size_t i : pending) {
        const double first = nodes_n_m[i];
        const double last = nodes_n_m[i + 1];
        for (const double fraction : kProbeFractions)
          probes.push_back(first == 0.0 ? fraction * last
                                        : std::exp(std::log(first) +
                                                   fraction * (std::log(last) - std::log(first))));
      }
      std::vector<double> exact;
      status = evaluate(probes, exact);
      if (!is_ok(status)) return status;
      if (!finite(exact)) return kNotFinite;

      // Each pending interval, ascending, against the interpolation on the current nodes; a
      // split takes its midpoint probe as the new node.
      const SeaFilmView view{c128{},
                             c128{},
                             1.0,
                             static_cast<std::int32_t>(nodes_n_m.size()),
                             nodes_n_m.data(),
                             ratios.data()};
      std::vector<std::size_t> split;
      for (std::size_t p = 0; p < pending.size(); ++p) {
        bool missed = false;
        for (int k = 0; k < 3; ++k) {
          const double reference = std::max(exact[3 * p + k], kSeaFilmTableFloor);
          missed = missed || std::abs(film_sigma_h_m(view, probes[3 * p + k]) - exact[3 * p + k]) >
                                 kSeaFilmTableBound * reference;
        }
        if (!missed) continue;
        if (nodes_n_m.size() + split.size() >= std::size_t(kSeaFilmTableNodeCap)) {
          converged = false;
          break;
        }
        split.push_back(p);
      }

      std::vector<double> next_nodes, next_ratios;
      std::vector<std::size_t> next_pending;
      std::size_t next_split = 0;
      for (std::size_t i = 0; i < nodes_n_m.size(); ++i) {
        next_nodes.push_back(nodes_n_m[i]);
        next_ratios.push_back(ratios[i]);
        if (next_split < split.size() && pending[split[next_split]] == i) {
          const std::size_t p = split[next_split++];
          next_pending.push_back(next_nodes.size() - 1);
          next_nodes.push_back(probes[3 * p + kMidpointProbe]);
          next_ratios.push_back(exact[3 * p + kMidpointProbe]);
          next_pending.push_back(next_nodes.size() - 1);
        }
      }
      nodes_n_m.swap(next_nodes);
      ratios.swap(next_ratios);
      pending.swap(next_pending);
      if (!converged) break;
    }
    return success();
  }

}  // namespace curf::complex_scene
