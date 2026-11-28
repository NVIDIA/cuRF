// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief The dark-wake rules of one vessel:
 * the width law, the film and bubble contents with their exchange, the film calibration, the
 * stern-foam lifetime, per-vessel overrides, and the hull's rest waterline section. Host code
 * for per-vessel setup; the GPU evaluates the fields from what it produces.
 */
#pragma once

#include <cmath>
#include <curf/simulation/interfaces.hpp>
#include <optional>

#include "film/film_math.hpp"
#include "model/wake_values.hpp"

namespace curf::wake::film {

  // The width law sigma0 = s0 B, K = kappa_K U B^2 / L, w_e = kappa_e U B / L, fitted to
  // RM02's 2.5 B (x / L)^(1/5) over [L, 50 L] (the wake study; kappa_e ends on its bound 0).
  inline constexpr double kWidthPerBeam = 1.1558542839717736;
  inline constexpr double kDiffusivityScale = 0.05523630039805482;
  inline constexpr double kEntrainmentScale = 0.0;
  // tau_f, calibrated to -1 dB of dark-wake contrast at 1 h (the wake study, with the resonant
  // damping ratio).
  inline constexpr double kFilmLifetime_s = 1671.0441043253882;
  inline constexpr double kBubbleLifetime_s = 150.0;
  // The straight-track film peaks at x0 Gamma_inf; phi_s of the deposited film comes from the
  // rising bubbles.
  inline constexpr double kPeakFilmCoverage = 0.5;
  inline constexpr double kBubbleFilmShare = 0.5;
  // Random close packing: denser bubble mixtures are foam.
  inline constexpr double kBubbleFractionCap = 0.64;
  // Stern foam: f0, sigma_foam = B / 2.355 (FWHM = B), tau_foam = min(2 B / (U ln 10), 10.4 s).
  inline constexpr double kFoamCoverage = 1.0;
  inline constexpr double kFoamWidthDivisor = 2.355;
  inline constexpr double kFoamLifetimeCap_s = 10.4;
  // Foam below this coverage may be left out.
  inline constexpr double kFoamFloor = 1e-6;

  // sigma(a) = sqrt(sigma0^2 + 2 K a) + w_e a.
  struct Width {
    double sigma0_m = 0.0;
    double diffusivity_m2_s = 0.0;
    double entrainment_m_s = 0.0;

    double operator()(double age_s) const {
      return element_width_m(sigma0_m, diffusivity_m2_s, entrainment_m_s, age_s);
    }
  };

  // Per unit water-relative track length: the film M_f(a) (mol/m), the solution of
  // dM_f/da = -M_f/tau_f + Y_s M_b/tau_b, and the bubbles M_b(a) (m).
  struct Contents {
    double film_source_mol_m = 0.0;    // M_f0
    double film_exchange_mol_m = 0.0;  // Y_s M_b0
    double film_lifetime_s = kFilmLifetime_s;
    double bubble_source_m = 0.0;  // M_b0
    double bubble_lifetime_s = kBubbleLifetime_s;

    double film(double age_s) const;
    double bubbles(double age_s) const;
  };

  struct AgeMaximum {
    double age_s = 0.0;
    double value = 0.0;
  };

  // The maximum over a >= 0 of the straight-track centerline film M_f(a) / (sqrt(2 pi)
  // sigma(a)) (the slender form), mol/m^2: a = 0 and 6001 log-spaced ages in [1e-3 s,
  // 50 max(tau_f, tau_b)], refined by a golden section between the best node's neighbors.
  AgeMaximum peak_centerline(const Width& width, const Contents& contents);

  // The film calibration: the scale S for which M_f0 = (1 - phi_s) S and Y_s M_b0 = phi_s S
  // put the maximum over age of the straight-track centerline film at x0 Gamma_inf.
  double calibrated_deposit_mol_m(const Width& width,
                                  double film_lifetime_s,
                                  double bubble_lifetime_s);

  // tau_foam at the water-relative emission speed U; the cap at U <= 0.
  double rule_foam_lifetime_s(double beam_m, double speed_mps);

  // The hull's rest waterline section (z = 0 in the mesh frame): L its length along body x,
  // B its largest width along body y, and the stern x_stern = min x on the centerline.
  struct HullSection {
    double length_m = 0.0;
    double beam_m = 0.0;
    double stern_x_m = 0.0;
  };

  // invalid_argument when the mesh does not cross z = 0.
  Status waterline_section(const IRigidMesh& mesh, HullSection& section) noexcept;

  // One vessel's rules with its overrides: the speed-dependent
  // values at a water-relative speed U, and the constants.
  class VesselRules {
   public:
    VesselRules() = default;
    VesselRules(const HullSection& hull, const VesselOverrides* overrides);

    const HullSection& hull() const { return hull_; }
    Width width(double speed_mps) const;
    // True when sigma(a) depends on the speed (K or w_e follows the rule).
    bool width_follows_speed() const;
    double film_lifetime_s() const;
    double bubble_lifetime_s() const;
    // M_b0, absent unless configured.
    const std::optional<double>& bubble_source_m() const { return bubble_source_m_; }
    // Y_s M_b0 replaces the calibrated exchange when Y_s is configured (M_b0 is then required).
    bool exchange_configured() const { return film_yield_mol_m2_.has_value(); }
    // The contents at speed U from the calibration scale S(U) (calibrated_deposit_mol_m of
    // width(U)); overrides replace their parts.
    Contents contents(double deposit_mol_m) const;
    // The exact contents at speed U (one calibration).
    Contents contents_at(double speed_mps) const;
    double foam_coverage() const;
    double foam_width_m() const;
    double foam_lifetime_s(double speed_mps) const;
    // True when tau_foam follows the speed.
    bool foam_lifetime_follows_speed() const { return !foam_lifetime_s_.has_value(); }

   private:
    HullSection hull_{};
    std::optional<double> initial_width_m_, diffusivity_m2_s_, entrainment_m_s_, film_source_mol_m_,
        film_yield_mol_m2_, film_lifetime_s_, bubble_source_m_, bubble_lifetime_s_, foam_coverage_,
        foam_width_m_, foam_lifetime_s_;
  };

}  // namespace curf::wake::film
