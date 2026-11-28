// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Ensemble statistics of the surface with the low-rank correction.
 *
 * - skewness: the ensemble skewness against the exact third cumulant.
 * - mean_level: the mean level and the mean offset.
 */

#include "low_rank_checks.hpp"

namespace low_rank_checks {

  namespace {

    constexpr double kMeanTarget_m = 1e-5;  // mean-offset rule
    constexpr double kMeanFp32 = 1e-6;      // period mean of FP32 values, of sigma + scale
    constexpr double kPowerFraction = 0.1;
    constexpr double kLinearHigherTerms = 1.0;  // x sigma_s^2: higher-order skewness at c = 0
    constexpr double kRankSkewness = 0.01;      // skewness / exact at R = 8 is 1.00 +- 0.01
    constexpr double kSkewnessPower = 0.2;

    // ======================================================================================
    // skewness: the ensemble skewness against the exact third cumulant
    // ======================================================================================

    struct SurfaceConfiguration {
      bool second_order;
      double choppiness;
    };

    constexpr int kEnsembleSeeds = 16;
    constexpr std::uint64_t kSkewnessFirstSeed = 101;
    constexpr double kSkewnessTime_s = 3600.125;

    struct SkewnessEnsemble {
      std::vector<std::vector<Moments>> moments;  // [configuration][seed]
      std::uint64_t folded = 0;
      std::vector<double> third_cumulant;  // per seed: 6 sum W v v - 1.5 sum k v^2 (realized)
      double expected_variance = 0.0;
      double expected_slope_variance = 0.0;
      double expected_third_cumulant = 0.0;  // 6 sum W v v over the expected spectrum
      double gaussian_third_variance = 0.0;  // 6 mean_r C(r)^3
      double peak_rad_m = 0.0;
      double largest_transfer_loss = 0.0;
      std::size_t mode_count = 0;
    };

    bool run_skewness_ensemble(CheckLog& log,
                               const std::vector<SurfaceConfiguration>& configurations,
                               SkewnessEnsemble& ensemble) {
      CudaStream stream;
      if (!stream.create(log)) {
        return false;
      }
      ensemble.moments.assign(configurations.size(), std::vector<Moments>(kEnsembleSeeds));
      std::vector<FreeMode> band;
      std::vector<std::vector<double>> seed_variances(kEnsembleSeeds);
      SingleTileSea reference;
      for (int seed_index = 0; seed_index < kEnsembleSeeds; ++seed_index) {
        Spectrum h0;
        for (std::size_t index = 0; index < configurations.size(); ++index) {
          SingleTileCase sea_case;
          sea_case.sea_state = 5;
          sea_case.seed = kSkewnessFirstSeed + static_cast<std::uint64_t>(seed_index);
          sea_case.n = 512;
          sea_case.k_max_over_peak = 3.0;
          sea_case.rank = kDefaultRank;
          sea_case.choppiness = configurations[index].choppiness;
          sea_case.second_order = configurations[index].second_order;
          SingleTileSea sea;
          if (!bound::single_tile_sea(log, sea_case, sea)) {
            return false;
          }
          if (index == 0) {
            if (!bound::realize_tile(log, sea, h0)) {
              return false;
            }
            if (seed_index == 0) {
              reference = sea;
            }
          }
          os::SeaSurface surface;
          SurfaceHost host;
          os::SurfaceStatistics statistics{};
          if (!create_surface(log, surface, sea.parameters, stream.get()) ||
              !evaluate_surface_grid(log,
                                     surface,
                                     period_grid(sea.tile, sea.tile.n),
                                     kSkewnessTime_s,
                                     surface_bit(os::SurfaceField::elevation),
                                     stream.get(),
                                     host,
                                     &statistics)) {
            return false;
          }
          ensemble.folded += statistics.folded_count;
          ensemble.moments[index][static_cast<std::size_t>(seed_index)] =
              bound::moments_of(host[index_of(os::SurfaceField::elevation)]);
        }
        const os::TileBand& tile = reference.tile;
        const std::vector<FreeMode> modes = bound::free_modes(h0, tile.n, tile.size_m);
        if (seed_index == 0) {
          band = modes;
        } else if (modes.size() != band.size()) {
          log.is_true("every seed realizes the same band bins", false);
          return false;
        }
        for (const FreeMode& mode : modes) {
          seed_variances[static_cast<std::size_t>(seed_index)].push_back(
              bound::mode_variance(mode));
        }
      }

      // Columns: 0 the expected spectrum, then each seed.
      const os::TileBand& tile = reference.tile;
      const double bin_rad_m = kTwoPi / tile.size_m;
      const int columns = 1 + kEnsembleSeeds;
      std::vector<double> variances(band.size() * static_cast<std::size_t>(columns));
      std::vector<double> expected(band.size());
      for (std::size_t m = 0; m < band.size(); ++m) {
        expected[m] =
            os::wavenumber_density(reference.parameters, band[m].kx_rad_m, band[m].ky_rad_m) *
            bin_rad_m * bin_rad_m;
        double* row = variances.data() + m * static_cast<std::size_t>(columns);
        row[0] = expected[m];
        for (int seed_index = 0; seed_index < kEnsembleSeeds; ++seed_index) {
          row[1 + seed_index] = seed_variances[static_cast<std::size_t>(seed_index)][m];
        }
      }
      const bound::PairSums sums = bound::pair_sums(band, variances, columns);
      for (int seed_index = 0; seed_index < kEnsembleSeeds; ++seed_index) {
        // Fixed magnitudes halve the m = n terms: W(m, m) = k/2 gives -1.5 sum k v^2.
        double diagonal = 0.0;
        for (std::size_t m = 0; m < band.size(); ++m) {
          const double v = seed_variances[static_cast<std::size_t>(seed_index)][m];
          diagonal += v * v * std::hypot(band[m].kx_rad_m, band[m].ky_rad_m);
        }
        ensemble.third_cumulant.push_back(6.0 * sums.kernel_sum[1 + seed_index] - 1.5 * diagonal);
      }
      ensemble.expected_third_cumulant = 6.0 * sums.kernel_sum[0];
      ensemble.mode_count = band.size();
      ensemble.peak_rad_m = reference.peak_rad_m;

      const bound::SplineErrorTable spline(tile.n);
      std::vector<bound::SpectralEntry> covariance_entries;
      for (std::size_t m = 0; m < band.size(); ++m) {
        const double k = std::hypot(band[m].kx_rad_m, band[m].ky_rad_m);
        ensemble.expected_variance += expected[m];
        ensemble.expected_slope_variance += expected[m] * k * k;
        ensemble.largest_transfer_loss =
            std::max(ensemble.largest_transfer_loss,
                     std::abs(spline.transfer_loss(band[m].i, band[m].j)));
        covariance_entries.push_back({band[m].i, band[m].j, Complex{expected[m], 0.0}});
      }
      const std::vector<double> covariance = bound::real_sum_on_nodes(covariance_entries, tile.n);
      support::CompensatedSum cube;
      for (const double value : covariance) {
        cube.add(value * value * value);
      }
      ensemble.gaussian_third_variance =
          6.0 * cube.value() / static_cast<double>(covariance.size());
      log.note("ensemble: sea state 5, one tile L " + format(tile.size_m) + " m N " +
               std::to_string(tile.n) + ", k_max 3 k_p, " + std::to_string(band.size()) +
               " modes, rank 8, " + std::to_string(kEnsembleSeeds) + " seeds, t " +
               format(kSkewnessTime_s) + " s");
      log.equal("folded points", static_cast<std::int64_t>(ensemble.folded), 0);
      return ensemble.folded == 0;
    }

    double skewness_of(const Moments& moments) {
      return moments.third / std::pow(moments.variance, 1.5);
    }

  }  // namespace

  int skewness() {
    CheckLog log("low_rank.skewness");
    const std::vector<SurfaceConfiguration> configurations{{false, 0.0}, {true, 0.0}, {true, 1.0}};
    SkewnessEnsemble ensemble;
    if (!run_skewness_ensemble(log, configurations, ensemble)) {
      return log.finish();
    }
    const double sigma = std::sqrt(ensemble.expected_variance);
    const double slope_variance = ensemble.expected_slope_variance;
    const double expected_skewness =
        ensemble.expected_third_cumulant / std::pow(ensemble.expected_variance, 1.5);
    log.note("expected sigma " + format(sigma) + " m, slope variance " + format(slope_variance) +
             ", skewness " + format(expected_skewness) + ", narrow-band reference 3 k_p sigma " +
             format(3.0 * ensemble.peak_rad_m * sigma));
    log.at_least("expected skewness kappa3 / sigma^3 is positive", expected_skewness, 0.0);
    const double gaussian_standard_error =
        std::sqrt(ensemble.gaussian_third_variance / std::pow(ensemble.expected_variance, 3) /
                  kEnsembleSeeds);

    for (std::size_t index = 1; index <= 2; ++index) {
      const double c = configurations[index].choppiness;
      const double allowance =
          (c == 0.0 ? kLinearHigherTerms : kHigherTerms) * slope_variance *
              std::abs(expected_skewness) +
          3.0 * c * ensemble.largest_transfer_loss * std::abs(expected_skewness) +
          kRankSkewness * std::abs(expected_skewness);
      std::vector<double> measured;
      std::vector<double> predicted;
      std::vector<double> increment_residual;
      for (int seed_index = 0; seed_index < kEnsembleSeeds; ++seed_index) {
        const std::size_t seed = static_cast<std::size_t>(seed_index);
        const Moments& on = ensemble.moments[index][seed];
        const Moments& off = ensemble.moments[0][seed];
        const double normalization = std::pow(on.variance, 1.5);
        measured.push_back(skewness_of(on));
        predicted.push_back(ensemble.third_cumulant[seed] / normalization);
        increment_residual.push_back((on.third - off.third) / normalization -
                                     ensemble.third_cumulant[seed] / normalization);
      }
      const SampleSummary measured_summary = bound::summarize(measured);
      const SampleSummary predicted_summary = bound::summarize(predicted);
      const double a_priori =
          std::sqrt(gaussian_standard_error * gaussian_standard_error +
                    predicted_summary.standard_error * predicted_summary.standard_error);
      const double standard_error = std::max(a_priori, measured_summary.standard_error);
      const std::string label = "c " + format(c) + ": ";
      log.note(label + "a-priori standard error " + format(a_priori) + " (Gaussian " +
               format(gaussian_standard_error) + "), observed " +
               format(measured_summary.standard_error) + ", allowance " + format(allowance));
      log.near_abs(label + "ensemble skewness vs kappa3 / sigma^3 (exact second order)",
                   measured_summary.mean,
                   expected_skewness,
                   kStandardErrors * standard_error + allowance);
      log.at_least(label + "ensemble skewness / (4 standard errors) (positive)",
                   measured_summary.mean / (kStandardErrors * standard_error),
                   1.0);
      const SampleSummary increment = bound::summarize(increment_residual);
      const double increment_tolerance = kStandardErrors * increment.standard_error + allowance;
      log.near_abs(label + "skewness increment over first order vs the seed's 3 E[eta1^2 eta2]",
                   increment.mean,
                   0.0,
                   increment_tolerance);
      log.at_most(label + "power: increment tolerance / expected skewness",
                  increment_tolerance / expected_skewness,
                  kSkewnessPower);
    }
    return log.finish();
  }

  // ======================================================================================
  // mean_level: the mean offset and the period mean of the surface
  // ======================================================================================

  int mean_level() {
    CheckLog log("low_rank.mean_level");
    CudaStream stream;
    if (!stream.create(log)) {
      return log.finish();
    }
    constexpr std::uint64_t kFirstSeed = 201;
    constexpr double kTime_s = 1800.25;
    const std::array<double, 3> choppiness_values{0.0, 0.5, 1.0};
    auto mean_case = [](std::uint64_t seed) {
      SingleTileCase sea_case;
      sea_case.sea_state = 5;
      sea_case.direction_deg = 30.0;
      sea_case.seed = seed;
      sea_case.n = 128;
      sea_case.k_max_over_edge = 0.95;
      sea_case.rank = kDefaultRank;
      sea_case.current_mps[0] = 0.4;
      sea_case.current_mps[1] = -0.2;
      sea_case.mean_level_m = 0.5;
      return sea_case;
    };
    std::vector<RealizedSea> seas(kEnsembleSeeds);
    for (int seed_index = 0; seed_index < kEnsembleSeeds; ++seed_index) {
      if (!realize(log,
                   mean_case(kFirstSeed + static_cast<std::uint64_t>(seed_index)),
                   seas[static_cast<std::size_t>(seed_index)])) {
        return log.finish();
      }
    }
    const std::vector<FreeMode>& band = seas[0].modes;
    bool same_band = true;
    for (const RealizedSea& sea : seas) {
      same_band = same_band && sea.modes.size() == band.size();
      for (std::size_t m = 0; same_band && m < band.size(); ++m) {
        same_band = sea.modes[m].i == band[m].i && sea.modes[m].j == band[m].j;
      }
    }
    if (!log.is_true("every seed realizes the same band bins", same_band)) {
      return log.finish();
    }
    const os::TileBand& tile = seas[0].sea.tile;
    const os::SeaParameters& base_parameters = seas[0].sea.parameters;
    const double bin_rad_m = kTwoPi / tile.size_m;
    const lr::SplineTable spline(tile.n, tile.size_m);
    const curf::GridSpec grid = period_grid(tile, 2 * tile.n + 1);

    // The opposite bin of each mode, and the expansion's points: the modes, then -k_m.
    std::map<std::pair<int, int>, std::size_t> index_of_bin;
    for (std::size_t m = 0; m < band.size(); ++m) {
      index_of_bin[{band[m].i, band[m].j}] = m;
    }
    const std::size_t none = band.size();
    std::vector<std::size_t> opposite(band.size(), none);
    for (std::size_t m = 0; m < band.size(); ++m) {
      const auto found = index_of_bin.find({-band[m].i, -band[m].j});
      if (found != index_of_bin.end()) {
        opposite[m] = found->second;
      }
    }
    std::vector<std::array<double, 2>> wavevectors = lr::wavevectors_of(band);
    for (const FreeMode& mode : band) {
      wavevectors.push_back({-mode.kx_rad_m, -mode.ky_rad_m});
    }

    // Expected sigma and mu1 (expected spectrum), the largest 1 - H, and the fourth-order mean
    // coefficient E[eta2 det dD] per seed (realized magnitudes).
    double expected_variance = 0.0;
    double expected_mu1 = 0.0;
    double largest_transfer_loss = 0.0;
    std::vector<double> variances(band.size() * static_cast<std::size_t>(kEnsembleSeeds));
    for (std::size_t m = 0; m < band.size(); ++m) {
      const double v = os::wavenumber_density(base_parameters, band[m].kx_rad_m, band[m].ky_rad_m) *
                       bin_rad_m * bin_rad_m;
      expected_variance += v;
      expected_mu1 += v * std::hypot(band[m].kx_rad_m, band[m].ky_rad_m);
      largest_transfer_loss =
          std::max(largest_transfer_loss, std::abs(spline.transfer_loss(band[m].i, band[m].j)));
      for (int seed_index = 0; seed_index < kEnsembleSeeds; ++seed_index) {
        variances[m * kEnsembleSeeds + static_cast<std::size_t>(seed_index)] =
            bound::mode_variance(seas[static_cast<std::size_t>(seed_index)].modes[m]);
      }
    }
    const bound::PairSums sums = bound::pair_sums(band, variances, kEnsembleSeeds);
    const double sigma = std::sqrt(expected_variance);
    log.note("sea state 5, one tile L " + format(tile.size_m) + " m N " + std::to_string(tile.n) +
             ", band to 0.95 of 0.6 Nyquist, " + std::to_string(band.size()) + " modes, " +
             std::to_string(kEnsembleSeeds) + " seeds, t " + format(kTime_s) + " s, grid " +
             std::to_string(grid.nx) + "^2 over one period; sigma " + format(sigma) + " m, mu1 " +
             format(expected_mu1) + " m, max(1 - H) " + format(largest_transfer_loss));

    std::uint64_t folded = 0;
    for (const double c : choppiness_values) {
      const std::string label = "c " + format(c) + ": ";
      os::SeaParameters first_parameters = base_parameters;
      first_parameters.choppiness = c;
      os::LowRankCorrection correction;
      lr::Expansion expansion;
      lr::Expansion nystrom;
      if (!create_correction(log,
                             first_parameters,
                             seas[0].plan,
                             {seas[0].h0},
                             stream.get(),
                             correction) ||
          !lr::read_expansion(log, correction, wavevectors, true, stream.get(), expansion) ||
          !lr::read_expansion(log,
                              correction,
                              lr::wavevectors_of(band),
                              false,
                              stream.get(),
                              nystrom)) {
        return log.finish();
      }

      double worst_offset = 0.0;
      double worst_second_order = 0.0;
      double worst_zero = 0.0;
      double largest_mean = 0.0;
      std::vector<double> interference;
      std::vector<double> residuals;
      std::vector<double> fourth_order;
      double fp32_allowance = 0.0;
      for (int seed_index = 0; seed_index < kEnsembleSeeds; ++seed_index) {
        const RealizedSea& sea = seas[static_cast<std::size_t>(seed_index)];
        os::SeaParameters parameters = sea.sea.parameters;
        parameters.choppiness = c;
        os::SeaSurface surface;
        SurfaceHost host;
        os::SurfaceStatistics statistics{};
        if (!create_surface(log, surface, parameters, stream.get()) ||
            !evaluate_surface_grid(log,
                                   surface,
                                   grid,
                                   kTime_s,
                                   surface_bit(os::SurfaceField::elevation),
                                   stream.get(),
                                   host,
                                   &statistics)) {
          return log.finish();
        }
        folded += statistics.folded_count;
        support::CompensatedSum sum;
        for (const float value : host[index_of(os::SurfaceField::elevation)]) {
          sum.add(static_cast<double>(value) - parameters.mean_level_m);
        }
        const double measured_mean =
            sum.value() / static_cast<double>(host[index_of(os::SurfaceField::elevation)].size());
        largest_mean = support::worst_of(largest_mean, std::abs(measured_mean));

        // The mean offset against its formula (table and Nystrom psi bracket the reading).
        const double offset_m = surface.second_order_report().mean_offset_m;
        const OffsetPrediction offset_table = predicted_offset(sea.modes, expansion, spline, c);
        const OffsetPrediction offset_nystrom = predicted_offset(sea.modes, nystrom, spline, c);
        worst_offset =
            support::worst_of(worst_offset,
                              std::abs(offset_m - offset_table.offset_m) /
                                  (std::abs(offset_table.offset_m - offset_nystrom.offset_m) +
                                   kOffsetAgreement * offset_table.scale_m));

        // The second-order period mean:
        //   S2_det = sum |A|^2 rho Delta-_R(m, m) + o - c sum |A|^2 w / 2,
        //   S2_int = Re sum_m A_m A_-m [Delta+_R(m, -m) rho_m - c w_m / 2].
        const std::vector<Complex> amplitudes =
            lr::amplitudes_at(sea.modes, parameters.current_mps, kTime_s);
        double deterministic = offset_m;
        double standing = 0.0;
        for (std::size_t m = 0; m < band.size(); ++m) {
          const double power = std::norm(sea.modes[m].amplitude_m);
          const double rho = spline.rho(band[m].i, band[m].j);
          const double w = spline.phase_gradient(band[m].i, band[m].j);
          deterministic += power * (rho * expansion.kernel(1, m, m) - 0.5 * c * w);
          if (opposite[m] != none) {
            standing += (amplitudes[m] * amplitudes[opposite[m]]).real() *
                        (expansion.kernel(0, m, band.size() + m) * rho - 0.5 * c * w);
          }
        }
        interference.push_back(standing);
        worst_second_order = support::worst_of(worst_second_order, std::abs(deterministic));
        fp32_allowance = std::max(fp32_allowance, kMeanFp32 * (sigma + offset_table.scale_m));
        const double fourth = c * c * sums.setup_sum[static_cast<std::size_t>(seed_index)];
        fourth_order.push_back(fourth);
        if (c == 0.0) {
          worst_zero = support::worst_of(worst_zero,
                                         std::abs(measured_mean - deterministic - standing) /
                                             (kMeanFp32 * (sigma + offset_table.scale_m)));
        } else {
          residuals.push_back(measured_mean - deterministic - standing - fourth);
        }
      }
      log.at_most(label + "mean_offset_m vs the predicted offset, every seed (error / bound)",
                  worst_offset,
                  1.0);
      log.at_most(label + "second-order period mean S2_det, every seed (m)",
                  worst_second_order,
                  kMeanTarget_m);
      log.note(label + "largest |period mean of z - mean_level_m| " + format(largest_mean) +
               " m; RMS over seeds of the standing-wave term S2_int " +
               format(rms_of(interference)) + " m");
      if (c == 0.0) {
        log.at_most(label + "period mean vs S2_det + S2_int, every seed (error / FP32 bound)",
                    worst_zero,
                    1.0);
        continue;
      }
      const SampleSummary summary = bound::summarize(residuals);
      const double fourth_mean = std::abs(support::mean_of(fourth_order));
      const double tolerance = kStandardErrors * summary.standard_error +
                               (kRankSkewness + 4.0 * largest_transfer_loss) * fourth_mean +
                               fp32_allowance;
      log.note(label + "fourth-order mean c^2 E[eta2 det dD] " + format(fourth_mean) + " m");
      log.near_abs(label + "ensemble mean of (period mean - S2 - c^2 E[eta2 det dD]) (m)",
                   summary.mean,
                   0.0,
                   tolerance);
      log.at_most(label + "power: tolerance / (c mu1)",
                  tolerance / (c * expected_mu1),
                  kPowerFraction);
    }
    log.equal("folded points (the period mean needs none)", static_cast<std::int64_t>(folded), 0);
    return log.finish();
  }

}  // namespace low_rank_checks
