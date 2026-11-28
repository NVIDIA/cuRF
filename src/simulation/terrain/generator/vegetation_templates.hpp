// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief The vegetation template library: crown shapes, heights, crown ratios, the
 * J17 crown-diameter and stem-diameter allometry and the per-instance variation ranges.
 */
#pragma once

#include <math.h>

#include <cstdint>

#include "physics/terrain_ids.hpp"

namespace curf::terrain::vegetation {
  enum class CrownShape : std::uint8_t {
    ellipsoid,              // broadleaf: from the crown base to the top
    cone_on_cylinder,       // conifer: a cylinder of kConiferCylinderFraction of the crown length
    half_ellipsoid,         // shrub: on the ground
    extruded_half_ellipse,  // hedgerow segment: along the semi-major axis
  };

  struct TemplateConstants {
    CrownShape shape;
    double height_nominal_m;
    double height_min_m;
    double height_max_m;
    double height_sigma_ln;  // spread of ln(height) around the nominal (design)
    double crown_ratio;      // crown length / height (design)
    // ln CD[m] = crown_ln_a + crown_ln_b ln H[m], fitted per J17 subset; residual SD
    // crown_sigma_ln sets the 90 % prediction interval of the crown-diameter variation.
    double crown_ln_a;
    double crown_ln_b;
    double crown_sigma_ln;
    // Stem diameter D[cm] = stem_alpha (H[m] CD[m])^stem_beta (J17 Appendix S4 Table S4);
    // stem_alpha 0 for templates without a trunk carrier.
    double stem_alpha;
    double stem_beta;
  };

  /**
   * The constants of a template (an id beyond the templates gives the hedgerow's). J17
   * subsets: Palearctic temperate mixed forests, angiosperm (broadleaf, and the shrub's crown,
   * a flagged extrapolation below 8.4 m) and Palearctic temperate coniferous forests,
   * gymnosperm (conifer). Heights, crown ratios and the hedgerow size are design values;
   * the height spreads are design values of the placement.
   */
  CURF_TERRAIN_HOST_DEVICE constexpr TemplateConstants template_constants(
      VegetationTemplate crown) {
    switch (crown) {
      case VegetationTemplate::broadleaf:
        return {CrownShape::ellipsoid,
                20.0,
                8.0,
                30.0,
                0.2,
                0.6,
                -0.5625,
                0.7583,
                0.4108,
                0.694,
                0.730};
      case VegetationTemplate::conifer:
        return {CrownShape::cone_on_cylinder,
                20.0,
                8.0,
                35.0,
                0.2,
                0.7,
                0.0436,
                0.4718,
                0.3696,
                0.974,
                0.748};
      case VegetationTemplate::shrub:
        return {CrownShape::half_ellipsoid,
                2.0,
                1.0,
                4.0,
                0.25,
                1.0,
                -0.5625,
                0.7583,
                0.4108,
                0.0,
                0.0};
      default:
        return {CrownShape::extruded_half_ellipse,
                2.5,
                1.5,
                4.0,
                0.15,
                1.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0};
    }
  }

  inline constexpr double kConiferCylinderFraction = 0.2;
  inline constexpr double kHedgerowSegmentLength_m = 5.0;
  inline constexpr double kHedgerowWidthNominal_m = 2.0;
  // Width factor, uniform with mean 1 (zero-mean area): 1.5 to 2.5 m.
  inline constexpr double kHedgerowWidthFactorSpread = 0.25;

  // Per-instance variation ranges. The crown-diameter factor is
  // exp(sigma z - c) with z a standard normal truncated to the 90 % prediction interval and c
  // chosen so E[factor^2] = 1 (cd_factor_normalization).
  inline constexpr double kPredictionZ90 = 1.6448536269514722;
  inline constexpr double kAsymmetryRatioMax = 1.3;  // CD_x / CD_y log-uniform in [1/1.3, 1.3]
  inline constexpr double kLeanMax_rad = 0.087266462599716478;  // 5 degrees
  inline constexpr double kEdgeIrregularityMax = 0.15;
  inline constexpr int kEdgeModeFirst = 3;  // modes 3..7 with equal weights 1/sqrt(5)
  inline constexpr int kEdgeModeCount = 5;

  // A template with a trunk carrier: broadleaf and conifer. Takes the instance table's id.
  CURF_TERRAIN_HOST_DEVICE inline bool has_trunk(std::uint8_t template_id) {
    return template_id == id_of(VegetationTemplate::broadleaf) ||
           template_id == id_of(VegetationTemplate::conifer);
  }

  // Nominal crown diameter at a height, m.
  CURF_TERRAIN_HOST_DEVICE inline double nominal_crown_diameter_m(
      const TemplateConstants& constants,
      double height_m) {
    return ::exp(constants.crown_ln_a + constants.crown_ln_b * ::log(height_m));
  }

  // J17 stem diameter, m.
  CURF_TERRAIN_HOST_DEVICE inline double stem_diameter_m(const TemplateConstants& constants,
                                                         double height_m,
                                                         double crown_diameter_m) {
    return 0.01 * constants.stem_alpha * ::pow(height_m * crown_diameter_m, constants.stem_beta);
  }

  /**
   * c of the crown-diameter factor exp(sigma z - c), z ~ N(0, 1) truncated to |z| <= z90:
   * E[exp(2 sigma z)] = exp(2 sigma^2) (Phi(z90 - 2 sigma) - Phi(-z90 - 2 sigma)) / 0.9, so
   * c = ln(E) / 2 makes the mean crown area (and volume) nominal.
   */
  inline double cd_factor_normalization(double sigma_ln) {
    const auto normal_cdf = [](double x) { return 0.5 * ::erfc(-x / 1.4142135623730951); };
    const double coverage = normal_cdf(kPredictionZ90) - normal_cdf(-kPredictionZ90);
    const double second_moment = ::exp(2.0 * sigma_ln * sigma_ln) *
                                 (normal_cdf(kPredictionZ90 - 2.0 * sigma_ln) -
                                  normal_cdf(-kPredictionZ90 - 2.0 * sigma_ln)) /
                                 coverage;
    return 0.5 * ::log(second_moment);
  }
}  // namespace curf::terrain::vegetation
