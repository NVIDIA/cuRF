// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief The band limit of the sampled sea.
 *
 * - band_limit_bitwise: bitwise against a sea realized without the cut bins.
 * - band_limit_cascade: against the FP64 sum over the kept bins across a cascade.
 * - band_limit_skewness: the second-order skewness of the band-limited sea against the exact
 *   third cumulant over the kept bins.
 * - band_limit_mean_level: the mean level of the band-limited sea.
 */

#include "sampling_checks.hpp"

namespace sampling_checks {

  namespace {

    constexpr double kEdgeMarginRelative = 1e-9;  // k_max away from every bin radius

    // The skewness ensemble (as in low_rank_ensemble_test.cpp).
    constexpr int kEnsembleSeeds = 16;
    constexpr std::uint64_t kFirstEnsembleSeed = 101;
    constexpr double kEnsembleTime_s = 3600.125;
    constexpr double kStandardErrors = 4.0;
    constexpr double kLinearHigherTerms = 1.0;  // x sigma_s^2 at c = 0
    constexpr double kHigherTerms = 10.0;       // x sigma_s^2 at c > 0
    constexpr double kRankSkewness = 0.01;      // floor of the rank-8 allowance, of |gamma|
    constexpr double kSkewnessPower = 0.2;
    // The band-limited mean level: its seeds, time and the mean-offset target.
    constexpr std::uint64_t kFirstMeanSeed = 201;
    constexpr double kMeanTime_s = 1800.25;
    constexpr double kMeanTarget_m = 1e-5;

    // Column `column` of a host [N, K] array.
    std::vector<float> column_of(const std::vector<float>& values, int columns, int column) {
      std::vector<float> result;
      for (std::size_t row = 0; row * columns < values.size(); ++row) {
        result.push_back(values[row * columns + column]);
      }
      return result;
    }

    // ======================================================================================
    // band_limit_bitwise: a one-tile sea cut at k_B equals the sea realized with the band
    // [k_min, k_B), bit for bit (second order off)
    // ======================================================================================

    bound::SingleTileCase bitwise_case() {
      bound::SingleTileCase sea_case;
      sea_case.sea_state = 5;
      sea_case.direction_deg = 30.0;
      sea_case.seed = 7;
      sea_case.choppiness = 1.0;
      sea_case.second_order = false;
      sea_case.n = 256;
      sea_case.current_mps[0] = 0.3;
      sea_case.current_mps[1] = 0.1;
      sea_case.mean_level_m = 0.5;
      return sea_case;
    }

    // Points uniform over one tile period, offsets from the origin.
    support::PointQuery tile_points(int count, double size_m, std::uint64_t seed) {
      support::PointQuery query;
      query.anchor = {0.0, 0.0, 0.0};
      support::SplitMix64 numbers(seed);
      for (int point = 0; point < count; ++point) {
        query.points.push_back({static_cast<float>(0.5 * size_m * (1.0 + numbers.symmetric())),
                                static_cast<float>(0.5 * size_m * (1.0 + numbers.symmetric())),
                                0.0F});
      }
      return query;
    }

  }  // namespace

  int band_limit_bitwise() {
    CheckLog log("ocean_surface.sampling.band_limit_bitwise");
    ModelSetup setup;
    if (!start(log, setup)) {
      return log.finish();
    }
    const bound::SingleTileCase sea_case = bitwise_case();
    bound::SingleTileSea probe;
    if (!bound::single_tile_sea(log, sea_case, probe)) {
      return log.finish();
    }
    // Sea A: band to 0.95 of the tile's 0.6-Nyquist ceiling. Sea B: band to k_B, about half of
    // that, between two bin radii.
    const double ceiling_rad_m = 0.6 * kPi * sea_case.n / probe.tile.size_m;
    const double k_a_rad_m = 0.95 * ceiling_rad_m;
    os::SeaInputs inputs_a;
    bound::SingleTileSea sea_a;
    if (!sampling::single_tile_inputs(log, sea_case, k_a_rad_m, inputs_a, sea_a)) {
      return log.finish();
    }
    const sampling::BandEdge edge = sampling::band_edge_near(sea_a.tile, 0.5 * k_a_rad_m);
    log.at_least("k_B margin to the nearest bin radius / k_B",
                 edge.margin_rad_m / edge.k_max_rad_m,
                 kEdgeMarginRelative);
    os::SeaInputs inputs_b;
    bound::SingleTileSea sea_b;
    if (!sampling::single_tile_inputs(log, sea_case, edge.k_max_rad_m, inputs_b, sea_b)) {
      return log.finish();
    }
    log.is_true("seas A and B share the tile size and N",
                sea_a.tile.size_m == sea_b.tile.size_m && sea_a.tile.n == sea_b.tile.n);
    log.note("tile L " + format(sea_a.tile.size_m) + " m N " + std::to_string(sea_a.tile.n) +
             ", band A [" + format(sea_a.tile.k_lo_rad_m) + ", " + format(sea_a.tile.k_hi_rad_m) +
             "), k_B " + format(edge.k_max_rad_m, 12) + " rad/m");

    const std::int64_t point_count = 1500;
    const curf::EnvSampleCapacity capacity{point_count, 4, support::kSeaModelFields};
    support::CreatedModel model_a;
    support::CreatedModel model_b;
    if (!create_prepared(log, setup, support::sea_yaml(inputs_a), model_a, capacity) ||
        !create_prepared(log, setup, support::sea_yaml(inputs_b), model_b, capacity)) {
      return log.finish();
    }
    support::PointQuery query = tile_points(static_cast<int>(point_count), sea_a.tile.size_m, 53);
    alternate_times(query, 600.5, 1200.25);
    const curf::Epoch epoch{inputs_a.epoch_gps_ns};
    curf::EnvSampleOptions cut{};
    cut.k_max_rad_m = edge.k_max_rad_m;
    std::vector<float> a_cut;
    std::vector<float> a_full;
    std::vector<float> b_full;
    std::vector<float> a_above;
    const std::uint32_t mask = support::kSeaModelFields;
    curf::EnvSampleOptions above{};
    above.k_max_rad_m = 1.5 * sea_a.tile.k_hi_rad_m;
    if (!support::model_sample_mask(log,
                                    *model_a.environment(),
                                    setup.runtime,
                                    mask,
                                    query,
                                    epoch,
                                    cut,
                                    a_cut) ||
        !support::model_sample_mask(log,
                                    *model_a.environment(),
                                    setup.runtime,
                                    mask,
                                    query,
                                    epoch,
                                    {},
                                    a_full) ||
        !support::model_sample_mask(log,
                                    *model_b.environment(),
                                    setup.runtime,
                                    mask,
                                    query,
                                    epoch,
                                    {},
                                    b_full) ||
        !support::model_sample_mask(log,
                                    *model_a.environment(),
                                    setup.runtime,
                                    mask,
                                    query,
                                    epoch,
                                    above,
                                    a_above)) {
      return log.finish();
    }
    support::same_floats(log,
                         "sea A cut at k_B vs sea B (band [k_min, k_B)), every field",
                         a_cut,
                         b_full);
    support::same_floats(log,
                         "sea A cut at 1.5 k_hi vs sea A unlimited, every field",
                         a_above,
                         a_full);
    const int columns = support::env_columns(mask);
    const std::vector<float> elevation_cut = column_of(a_cut, columns, 0);
    const std::vector<float> elevation_full = column_of(a_full, columns, 0);
    log.at_least("fraction of elevations the cut changes",
                 static_cast<double>(count_differing(elevation_cut, elevation_full)) /
                     static_cast<double>(elevation_full.size()),
                 kDifferingFraction);

    // Below the lowest bin: no wave at all. The calm values are exact: the mean level, slope 0,
    // the current (to its FP32 rounding), w 0, displacement 0, J 1, divergence 0, and the wind
    // of an unlimited call.
    curf::EnvSampleOptions calm{};
    calm.k_max_rad_m = 0.5 * sea_a.tile.k_lo_rad_m;
    std::vector<float> a_calm;
    if (!support::model_sample_mask(log,
                                    *model_a.environment(),
                                    setup.runtime,
                                    mask,
                                    query,
                                    epoch,
                                    calm,
                                    a_calm)) {
      return log.finish();
    }
    const auto column = [&](std::uint32_t bit, int component) {
      return support::env_column_of(mask, bit) + component;
    };
    std::int64_t wrong_exact = 0;
    double worst_current = 0.0;
    for (std::size_t point = 0; point < query.points.size(); ++point) {
      const float* row = a_calm.data() + point * columns;
      const float* unlimited_row = a_full.data() + point * columns;
      wrong_exact +=
          row[column(curf::kEnvElevation, 0)] == static_cast<float>(sea_case.mean_level_m) ? 0 : 1;
      wrong_exact += row[column(curf::kEnvSlope, 0)] == 0.0F ? 0 : 1;
      wrong_exact += row[column(curf::kEnvSlope, 1)] == 0.0F ? 0 : 1;
      wrong_exact += row[column(curf::kEnvOrbitalVelocity, 2)] == 0.0F ? 0 : 1;
      wrong_exact += row[column(curf::kEnvDisplacement, 0)] == 0.0F ? 0 : 1;
      wrong_exact += row[column(curf::kEnvDisplacement, 1)] == 0.0F ? 0 : 1;
      wrong_exact += row[column(curf::kEnvJacobian, 0)] == 1.0F ? 0 : 1;
      wrong_exact += row[column(curf::kEnvVelocityDivergence, 0)] == 0.0F ? 0 : 1;
      for (int component = 0; component < 2; ++component) {
        wrong_exact += std::memcmp(&row[column(curf::kEnvWindVelocity, component)],
                                   &unlimited_row[column(curf::kEnvWindVelocity, component)],
                                   sizeof(float)) == 0
                           ? 0
                           : 1;
        worst_current =
            support::worst_of(worst_current,
                              std::abs(row[column(curf::kEnvOrbitalVelocity, component)] -
                                       sea_case.current_mps[component]));
      }
    }
    log.equal("k_max below the lowest bin: values that differ from calm water", wrong_exact, 0);
    log.at_most("k_max below the lowest bin: largest |u, v - current| (m/s, FP32 rounding)",
                worst_current,
                0x1p-24 * 0.5);
    return log.finish();
  }

  // ======================================================================================
  // band_limit_cascade: a two-tile sea cut inside each tile against the FP64 sum over the kept
  // bins (the per-tile skip and the straddling tile's bin mask)
  // ======================================================================================

  int band_limit_cascade() {
    CheckLog log("ocean_surface.sampling.band_limit_cascade");
    const os::SeaInputs inputs = two_tile_inputs(1.0, false);
    ModelSetup setup;
    support::CreatedModel model;
    Realized realized;
    if (!start(log, setup) ||
        !create_prepared(log,
                         setup,
                         support::sea_yaml(inputs),
                         model,
                         support::default_capacity()) ||
        !realize(log, inputs, realized)) {
      return log.finish();
    }
    log.equal("two tiles", static_cast<std::int64_t>(realized.plan.tiles.size()), 2);
    // Inside the fine tile (the coarse tile whole, the fine one masked), and inside the coarse
    // tile (the fine tile skipped).
    const std::array<double, 2> targets{
        0.5 * (realized.plan.tiles[1].k_lo_rad_m + realized.plan.tiles[1].k_hi_rad_m),
        0.5 * (realized.plan.tiles[0].k_lo_rad_m + realized.plan.tiles[0].k_hi_rad_m)};
    const std::array<const char*, 2> names{"cut inside the fine tile",
                                           "cut inside the coarse tile"};
    for (std::size_t target = 0; target < targets.size(); ++target) {
      const sampling::BandEdge edge = sampling::band_edge_near(realized.plan, targets[target]);
      log.at_least(std::string(names[target]) + ": k_max margin to every bin radius / k_max",
                   edge.margin_rad_m / edge.k_max_rad_m,
                   kEdgeMarginRelative);
      support::PointQuery query = period_points(400, 900 + target);
      alternate_times(query, kFirstTime_s, kSecondTime_s);
      curf::EnvSampleOptions options{};
      options.k_max_rad_m = edge.k_max_rad_m;
      std::vector<float> sampled;
      if (!support::model_sample_mask(log,
                                      *model.environment(),
                                      setup.runtime,
                                      kSurfaceMask,
                                      query,
                                      {kModelEpoch_ns},
                                      options,
                                      sampled)) {
        return log.finish();
      }
      double gain = 1.0;
      const std::vector<sampling::Solved> reference =
          solve_query(realized,
                      query,
                      edge.k_max_rad_m,
                      true,
                      os::SeaSurface::kInversionIterations,
                      gain);
      compare_fields(log,
                     std::string(names[target]) + " (k_max " + format(edge.k_max_rad_m, 10) + ")",
                     sampled,
                     reference,
                     realized.parameters,
                     inputs.choppiness,
                     spline_tolerance(gain));
    }
    return log.finish();
  }

  namespace {

    // ======================================================================================
    // band_limit_skewness: the second order of the band-limited sea against the exact third
    // cumulant over the kept bins (the skewness check of low_rank_ensemble_test.cpp, on the
    // band-limited ensemble)
    // ======================================================================================

    struct Configuration {
      bool second_order;
      double choppiness;
    };

    // The rank-R third cumulant over the kept modes with expected variances v:
    // 6 sum_r [lambda+_r (sum_m psi+_r(m) v_m)^2 + lambda-_r (sum_m psi-_r(m) v_m)^2], the
    // separable form of 6 sum_{m,n} (Delta_R+ + Delta_R-)(m, n) v_m v_n.
    double rank_third_cumulant(const lr::Expansion& expansion,
                               const std::vector<double>& variances) {
      double total = 0.0;
      for (int kind = 0; kind < 2; ++kind) {
        for (int r = 0; r < expansion.rank; ++r) {
          support::CompensatedSum projection;
          for (std::size_t m = 0; m < variances.size(); ++m) {
            projection.add(expansion.psi(kind, r, m) * variances[m]);
          }
          total += expansion.eigenvalues[kind][static_cast<std::size_t>(r)] * projection.value() *
                   projection.value();
        }
      }
      return 6.0 * total;
    }

  }  // namespace

  int band_limit_skewness() {
    CheckLog log("ocean_surface.sampling.band_limit_skewness");
    ModelSetup setup;
    if (!start(log, setup)) {
      return log.finish();
    }
    const cudaStream_t stream = setup.runtime.stream();
    const std::vector<Configuration> configurations{{false, 0.0}, {true, 0.0}, {true, 1.0}};

    std::vector<std::vector<bound::Moments>> moments(configurations.size(),
                                                     std::vector<bound::Moments>(kEnsembleSeeds));
    std::vector<bound::FreeMode> kept;
    std::vector<std::vector<double>> seed_variances(kEnsembleSeeds);
    bound::SingleTileSea reference;
    double k_cut_rad_m = 0.0;
    double peak_rad_m = 0.0;
    std::uint64_t folded_jacobians = 0;
    std::vector<support::Spectrum> first_h0;

    for (int seed_index = 0; seed_index < kEnsembleSeeds; ++seed_index) {
      support::Spectrum h0;
      for (std::size_t index = 0; index < configurations.size(); ++index) {
        bound::SingleTileCase sea_case;
        sea_case.sea_state = 5;
        sea_case.seed = kFirstEnsembleSeed + static_cast<std::uint64_t>(seed_index);
        sea_case.n = 512;
        sea_case.rank = 8;
        sea_case.choppiness = configurations[index].choppiness;
        sea_case.second_order = configurations[index].second_order;
        bound::SingleTileSea probe;
        if (!bound::single_tile_sea(log, sea_case, probe)) {
          return log.finish();
        }
        peak_rad_m = probe.peak_rad_m;
        // Sea A: the skewness ensemble sea with its band extended to 4 k_p; cut at about 3 k_p.
        os::SeaInputs inputs;
        bound::SingleTileSea sea;
        if (!sampling::single_tile_inputs(log, sea_case, 4.0 * peak_rad_m, inputs, sea)) {
          return log.finish();
        }
        if (seed_index == 0 && index == 0) {
          const sampling::BandEdge edge = sampling::band_edge_near(sea.tile, 3.0 * peak_rad_m);
          k_cut_rad_m = edge.k_max_rad_m;
          log.at_least("k_cut margin to the nearest bin radius / k_cut",
                       edge.margin_rad_m / edge.k_max_rad_m,
                       kEdgeMarginRelative);
          reference = sea;
        }
        if (index == 0 && !bound::realize_tile(log, sea, h0)) {
          return log.finish();
        }
        const std::int64_t count = static_cast<std::int64_t>(sea.tile.n) * sea.tile.n;
        support::CreatedModel model;
        if (!create_prepared(log,
                             setup,
                             support::sea_yaml(inputs),
                             model,
                             {count, 1, curf::kEnvElevation | curf::kEnvJacobian})) {
          return log.finish();
        }
        // The full-period node grid, offsets from the origin.
        support::PointQuery query;
        query.anchor = {0.0, 0.0, 0.0};
        const double step_m = sea.tile.size_m / sea.tile.n;
        for (int iy = 0; iy < sea.tile.n; ++iy) {
          for (int ix = 0; ix < sea.tile.n; ++ix) {
            query.points.push_back(
                {static_cast<float>(ix * step_m), static_cast<float>(iy * step_m), 0.0F});
          }
        }
        query.times_s.assign(query.points.size(), kEnsembleTime_s);
        curf::EnvSampleOptions options{};
        options.k_max_rad_m = k_cut_rad_m;
        std::vector<float> sampled;
        if (!support::model_sample_mask(log,
                                        *model.environment(),
                                        setup.runtime,
                                        curf::kEnvElevation | curf::kEnvJacobian,
                                        query,
                                        {inputs.epoch_gps_ns},
                                        options,
                                        sampled)) {
          return log.finish();
        }
        const std::vector<float> elevation = column_of(sampled, 2, 0);
        for (const float jacobian : column_of(sampled, 2, 1)) {
          folded_jacobians += jacobian <= 0.0F ? 1 : 0;
        }
        moments[index][static_cast<std::size_t>(seed_index)] = bound::moments_of(elevation);
      }
      const os::TileBand& tile = reference.tile;
      std::vector<bound::FreeMode> modes;
      for (const bound::FreeMode& mode : bound::free_modes(h0, tile.n, tile.size_m)) {
        if (std::hypot(mode.kx_rad_m, mode.ky_rad_m) < k_cut_rad_m) {
          modes.push_back(mode);
        }
      }
      if (seed_index == 0) {
        kept = modes;
        first_h0 = {h0};
      } else if (modes.size() != kept.size()) {
        log.is_true("every seed realizes the same kept bins", false);
        return log.finish();
      }
      for (const bound::FreeMode& mode : modes) {
        seed_variances[static_cast<std::size_t>(seed_index)].push_back(bound::mode_variance(mode));
      }
    }
    log.equal("folded points", static_cast<std::int64_t>(folded_jacobians), 0);

    // Expected: the cumulant sums over the kept modes only (column 0 the expected spectrum).
    const os::TileBand& tile = reference.tile;
    const double bin_rad_m = support::kTwoPi / tile.size_m;
    const int columns = 1 + kEnsembleSeeds;
    std::vector<double> variances(kept.size() * static_cast<std::size_t>(columns));
    std::vector<double> expected(kept.size());
    for (std::size_t m = 0; m < kept.size(); ++m) {
      expected[m] =
          os::wavenumber_density(reference.parameters, kept[m].kx_rad_m, kept[m].ky_rad_m) *
          bin_rad_m * bin_rad_m;
      double* row = variances.data() + m * static_cast<std::size_t>(columns);
      row[0] = expected[m];
      for (int seed_index = 0; seed_index < kEnsembleSeeds; ++seed_index) {
        row[1 + seed_index] = seed_variances[static_cast<std::size_t>(seed_index)][m];
      }
    }
    const bound::PairSums sums = bound::pair_sums(kept, variances, columns);
    std::vector<double> seed_third_cumulant;
    for (int seed_index = 0; seed_index < kEnsembleSeeds; ++seed_index) {
      double diagonal = 0.0;
      for (std::size_t m = 0; m < kept.size(); ++m) {
        const double v = seed_variances[static_cast<std::size_t>(seed_index)][m];
        diagonal += v * v * std::hypot(kept[m].kx_rad_m, kept[m].ky_rad_m);
      }
      seed_third_cumulant.push_back(6.0 * sums.kernel_sum[1 + seed_index] - 1.5 * diagonal);
    }
    double variance = 0.0;
    double slope_variance = 0.0;
    double largest_transfer_loss = 0.0;
    const bound::SplineErrorTable spline(tile.n);
    std::vector<bound::SpectralEntry> covariance_entries;
    for (std::size_t m = 0; m < kept.size(); ++m) {
      const double k = std::hypot(kept[m].kx_rad_m, kept[m].ky_rad_m);
      variance += expected[m];
      slope_variance += expected[m] * k * k;
      largest_transfer_loss =
          std::max(largest_transfer_loss, std::abs(spline.transfer_loss(kept[m].i, kept[m].j)));
      covariance_entries.push_back({kept[m].i, kept[m].j, bound::Complex{expected[m], 0.0}});
    }
    const std::vector<double> covariance = bound::real_sum_on_nodes(covariance_entries, tile.n);
    support::CompensatedSum cube;
    for (const double value : covariance) {
      cube.add(value * value * value);
    }
    const double gaussian_third_variance =
        6.0 * cube.value() / static_cast<double>(covariance.size());
    const double sigma = std::sqrt(variance);
    const double expected_third = 6.0 * sums.kernel_sum[0];
    const double expected_skewness = expected_third / (variance * sigma);
    log.note("band-limited ensemble: sea state 5, one tile L " + format(tile.size_m) + " m N " +
             std::to_string(tile.n) + ", band [k_min, 4 k_p) cut at " + format(k_cut_rad_m) +
             " rad/m (about 3 k_p, k_p " + format(peak_rad_m) + "), " +
             std::to_string(kept.size()) + " kept modes, rank 8, " +
             std::to_string(kEnsembleSeeds) + " seeds");
    log.note("expected sigma " + format(sigma) + " m, slope variance " + format(slope_variance) +
             ", skewness " + format(expected_skewness));
    log.at_least("expected skewness over the kept bins is positive", expected_skewness, 0.0);
    const double gaussian_standard_error =
        std::sqrt(gaussian_third_variance / std::pow(variance, 3) / kEnsembleSeeds);

    for (std::size_t index = 1; index < configurations.size(); ++index) {
      const double c = configurations[index].choppiness;
      const std::string label = "c " + format(c) + ": ";
      // The rank-8 expansion restricted to the kept modes: its own third cumulant against the
      // exact one bounds what the truncation can move (expected spectrum, c-dependent Delta).
      double rank_allowance = kRankSkewness * std::abs(expected_skewness);
      {
        bound::SingleTileCase sea_case;
        sea_case.sea_state = 5;
        sea_case.seed = kFirstEnsembleSeed;
        sea_case.n = 512;
        sea_case.rank = 8;
        sea_case.choppiness = c;
        sea_case.second_order = true;
        os::SeaInputs inputs;
        bound::SingleTileSea sea;
        os::CascadePlan plan;
        os::LowRankCorrection correction;
        lr::Expansion expansion;
        if (!sampling::single_tile_inputs(log, sea_case, 4.0 * peak_rad_m, inputs, sea) ||
            !support::quiet_status_ok(log,
                                      "plan_cascade",
                                      os::plan_cascade(sea.parameters, plan)) ||
            !support::quiet_status_ok(log,
                                      "LowRankCorrection::create",
                                      correction.create(sea.parameters, plan, first_h0, stream)) ||
            !lr::read_expansion(log,
                                correction,
                                lr::wavevectors_of(kept),
                                true,
                                stream,
                                expansion)) {
          return log.finish();
        }
        const double rank_third = rank_third_cumulant(expansion, expected);
        const double rank_difference = std::abs(rank_third - expected_third) / (variance * sigma);
        log.note(label + "rank-8 third cumulant over the kept modes / exact = " +
                 format(rank_third / expected_third));
        rank_allowance = std::max(rank_allowance, rank_difference);
      }
      const double allowance = (c == 0.0 ? kLinearHigherTerms : kHigherTerms) * slope_variance *
                                   std::abs(expected_skewness) +
                               3.0 * c * largest_transfer_loss * std::abs(expected_skewness) +
                               rank_allowance;
      std::vector<double> measured;
      std::vector<double> predicted;
      std::vector<double> increment_residual;
      for (int seed_index = 0; seed_index < kEnsembleSeeds; ++seed_index) {
        const std::size_t seed = static_cast<std::size_t>(seed_index);
        const bound::Moments& on = moments[index][seed];
        const bound::Moments& off = moments[0][seed];
        const double normalization = std::pow(on.variance, 1.5);
        measured.push_back(on.third / normalization);
        predicted.push_back(seed_third_cumulant[seed] / normalization);
        increment_residual.push_back((on.third - off.third) / normalization -
                                     seed_third_cumulant[seed] / normalization);
      }
      const bound::SampleSummary measured_summary = bound::summarize(measured);
      const bound::SampleSummary predicted_summary = bound::summarize(predicted);
      const double a_priori =
          std::sqrt(gaussian_standard_error * gaussian_standard_error +
                    predicted_summary.standard_error * predicted_summary.standard_error);
      const double standard_error = std::max(a_priori, measured_summary.standard_error);
      log.note(label + "a-priori standard error " + format(a_priori) + ", observed " +
               format(measured_summary.standard_error) + ", allowance " + format(allowance));
      log.near_abs(label + "band-limited ensemble skewness vs kappa3 / sigma^3 over the kept bins",
                   measured_summary.mean,
                   expected_skewness,
                   kStandardErrors * standard_error + allowance);
      log.at_least(label + "band-limited ensemble skewness / (4 standard errors) (positive)",
                   measured_summary.mean / (kStandardErrors * standard_error),
                   1.0);
      const bound::SampleSummary increment = bound::summarize(increment_residual);
      const double increment_tolerance = kStandardErrors * increment.standard_error + allowance;
      log.near_abs(label + "skewness increment over first order vs the seed's kept-bin kappa3",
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
  // band_limit_mean_level: the period mean of the band-limited second-order sea (c 0), with the
  // offset o over the kept modes
  // ======================================================================================

  int band_limit_mean_level() {
    CheckLog log("ocean_surface.sampling.band_limit_mean_level");
    ModelSetup setup;
    if (!start(log, setup)) {
      return log.finish();
    }
    std::vector<double> means;
    for (int seed_index = 0; seed_index < kEnsembleSeeds; ++seed_index) {
      // The mean-level sea of low_rank_ensemble_test.cpp at c 0 (sea state 5, one tile N 128, band
      // to 0.95 of the 0.6-Nyquist edge, U (0.4, -0.2), mean level 0.5 m, rank 8), cut at about
      // half its band top.
      bound::SingleTileCase sea_case;
      sea_case.sea_state = 5;
      sea_case.direction_deg = 30.0;
      sea_case.seed = kFirstMeanSeed + static_cast<std::uint64_t>(seed_index);
      sea_case.n = 128;
      sea_case.rank = 8;
      sea_case.choppiness = 0.0;
      sea_case.second_order = true;
      sea_case.current_mps[0] = 0.4;
      sea_case.current_mps[1] = -0.2;
      sea_case.mean_level_m = 0.5;
      // The band top at 0.95 of the tile's 0.6-Nyquist edge, which an N 128 tile satisfies (the
      // default 3 k_p does not).
      sea_case.k_max_over_edge = 0.95;
      bound::SingleTileSea probe;
      if (!bound::single_tile_sea(log, sea_case, probe)) {
        return log.finish();
      }
      const double top_rad_m = 0.95 * 0.6 * kPi * sea_case.n / probe.tile.size_m;
      os::SeaInputs inputs;
      bound::SingleTileSea sea;
      if (!sampling::single_tile_inputs(log, sea_case, top_rad_m, inputs, sea)) {
        return log.finish();
      }
      const sampling::BandEdge edge = sampling::band_edge_near(sea.tile, 0.5 * top_rad_m);
      if (seed_index == 0) {
        log.at_least("k_cut margin to the nearest bin radius / k_cut",
                     edge.margin_rad_m / edge.k_max_rad_m,
                     kEdgeMarginRelative);
        log.note("mean sea: L " + format(sea.tile.size_m) + " m N " + std::to_string(sea.tile.n) +
                 ", band top " + format(top_rad_m) + " rad/m, cut at " + format(edge.k_max_rad_m) +
                 " rad/m");
      }
      // A (2N+1)^2 grid over one period: an odd count cannot alias the spline's replicas onto
      // the mean.
      const int count = 2 * sea.tile.n + 1;
      const double step_m = sea.tile.size_m / count;
      support::PointQuery query;
      query.anchor = {0.0, 0.0, 0.0};
      for (int iy = 0; iy < count; ++iy) {
        for (int ix = 0; ix < count; ++ix) {
          query.points.push_back(
              {static_cast<float>(ix * step_m), static_cast<float>(iy * step_m), 0.0F});
        }
      }
      query.times_s.assign(query.points.size(), kMeanTime_s);
      support::CreatedModel model;
      if (!create_prepared(
              log,
              setup,
              support::sea_yaml(inputs),
              model,
              {static_cast<std::int64_t>(query.points.size()), 1, curf::kEnvElevation})) {
        return log.finish();
      }
      curf::EnvSampleOptions options{};
      options.k_max_rad_m = edge.k_max_rad_m;
      std::vector<float> elevation;
      if (!support::model_sample(log,
                                 *model.environment(),
                                 setup.runtime,
                                 support::kEnvironmentFields[0],
                                 query,
                                 {inputs.epoch_gps_ns},
                                 elevation,
                                 options)) {
        return log.finish();
      }
      support::CompensatedSum sum;
      for (const float value : elevation) {
        sum.add(static_cast<double>(value) - sea_case.mean_level_m);
      }
      means.push_back(sum.value() / static_cast<double>(elevation.size()));
    }
    const bound::SampleSummary summary = bound::summarize(means);
    log.note("per-seed period means: standard error " + format(summary.standard_error) + " m");
    log.near_abs("band-limited c 0: ensemble period mean of z - mean level (m)",
                 summary.mean,
                 0.0,
                 kMeanTarget_m + kStandardErrors * summary.standard_error);
    log.at_most("power: the standard error stays below the 1e-5 m target",
                summary.standard_error,
                kMeanTarget_m);
    return log.finish();
  }

}  // namespace sampling_checks
