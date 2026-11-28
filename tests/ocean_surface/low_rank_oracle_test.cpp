// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief The low-rank correction against an exact FP64 composition.
 *
 * - oracle: the composed surface at rank 64 against an FP64 oracle with the exact kernels
 *   Delta = B - c C over every ordered pair.
 * - truncation: the error at ranks 4 and 8 against the truncation of the expansion on the
 *   realized bins.
 */

#include "low_rank_checks.hpp"

namespace low_rank_checks {

  namespace {

    constexpr double kFp32Field = 3e-5;  // FP32 read of a field, of its RMS
    // RMS FP32 error of a field read, of its RMS (the tile transform tolerance), for the
    // truncation visibility estimate.
    constexpr double kFp32FieldRms = 1e-5;
    constexpr double kSumRounding = 4e-6;           // FP32 sum of up to 64 terms: 64 * 2^-24
    constexpr double kFp32Elevation = 1.2e-4;       // of sigma
    constexpr double kFp32Position_m = 5e-5;        // query position in FP32 tile coordinates
    constexpr double kSlopeSafety = 1.5;            // linearized slope error propagation
    constexpr double kResidualLimit_m = 1e-3;       // GPU inversion residual
    constexpr double kOracleResidual_m = 1e-9;      // FP64 Newton
    constexpr double kIdentityAgreement = 1e-10;    // Delta form vs eta2 + c D.grad eta1, of L1
    constexpr double kOraclePower = 0.25;           // largest elevation bound / RMS of what it sees
    constexpr double kOracleTruncationPower = 0.1;  // rank-64 truncation RMS / RMS eta_c
    constexpr double kTruncationAgreement = 0.1;    // RMS(GPU - exact) vs the prediction
    constexpr double kTruncationVisibility = 0.1;   // other errors / predicted truncation (RMS)

    double variance_of(const std::vector<FreeMode>& modes) {
      double total = 0.0;
      for (const FreeMode& mode : modes) {
        total += bound::mode_variance(mode);
      }
      return total;
    }

    // ======================================================================================
    // oracle: SeaSurface at rank 64 against the exact FP64 composition
    // ======================================================================================

    struct OracleConfiguration {
      double choppiness;
      double current_mps[2];
    };

  }  // namespace

  int oracle() {
    CheckLog log("low_rank.oracle");
    CudaStream stream;
    if (!stream.create(log)) {
      return log.finish();
    }
    const std::array<OracleConfiguration, 3> configurations{OracleConfiguration{0.0, {0.0, 0.0}},
                                                            OracleConfiguration{1.0, {0.0, 0.0}},
                                                            OracleConfiguration{1.0, {0.5, -0.25}}};
    const std::array<double, 3> times{0.0, 1234.5678, 1.0e5 + 0.375};
    constexpr int kPointCount = 198;  // 66 per time
    constexpr int kBlock = 66;
    constexpr int kFarPerBlock = 16;

    for (std::size_t configuration_index = 0; configuration_index < configurations.size();
         ++configuration_index) {
      const OracleConfiguration& configuration = configurations[configuration_index];
      const double c = configuration.choppiness;
      RealizedSea sea;
      if (!realize(log, oracle_case(c, configuration.current_mps, kMaxRank), sea)) {
        return log.finish();
      }
      const os::TileBand& tile = sea.sea.tile;
      const os::SeaParameters& parameters = sea.sea.parameters;
      const std::vector<FreeMode>& modes = sea.modes;
      const double size_m = tile.size_m;
      const double bin_rad_m = kTwoPi / size_m;
      const double sigma = std::sqrt(variance_of(modes));
      const double slope_sigma = std::sqrt(slope_variance_of(modes));
      const std::string label = "c " + format(c) + ", U (" + format(configuration.current_mps[0]) +
                                ", " + format(configuration.current_mps[1]) + "): ";

      // Points within three periods and some 1e4 m away, cycling through the three times.
      support::SplitMix64 random(4100ULL + configuration_index);
      std::vector<double> points_xy;
      std::vector<double> times_s;
      for (int point = 0; point < kPointCount; ++point) {
        const double offset = point % kBlock < kBlock - kFarPerBlock ? 0.0 : 1.0e4;
        points_xy.push_back(offset + 1.5 * size_m * random.symmetric() + 0.5 * size_m);
        points_xy.push_back(-offset + 1.5 * size_m * random.symmetric() + 0.5 * size_m);
        times_s.push_back(times[static_cast<std::size_t>(point % 3)]);
      }

      os::SeaSurface surface;
      SurfaceHost host;
      os::SurfaceStatistics statistics{};
      if (!create_surface(log, surface, parameters, stream.get()) ||
          !evaluate_surface_points(log,
                                   surface,
                                   points_xy,
                                   times_s,
                                   kElevationAndSlopes,
                                   stream.get(),
                                   host,
                                   &statistics)) {
        return log.finish();
      }

      // The expansion, read through the test hook from a separately created object.
      os::LowRankCorrection correction;
      lr::Expansion expansion;
      lr::Expansion nystrom;
      const std::vector<std::array<double, 2>> wavevectors = lr::wavevectors_of(modes);
      if (!create_correction(log, parameters, sea.plan, {sea.h0}, stream.get(), correction) ||
          !lr::read_expansion(log, correction, wavevectors, true, stream.get(), expansion) ||
          !lr::read_expansion(log, correction, wavevectors, false, stream.get(), nystrom)) {
        return log.finish();
      }
      const os::LowRankDiagnostics& diagnostics = correction.diagnostics();
      const os::LowRankDiagnostics* surface_diagnostics = surface.low_rank_diagnostics();
      if (!log.is_true(label + "low_rank_diagnostics() is set with second order on",
                       surface_diagnostics != nullptr)) {
        return log.finish();
      }
      log.note(label + "L " + format(size_m) + " m N " + std::to_string(tile.n) + ", " +
               std::to_string(modes.size()) + " modes, " + std::to_string(diagnostics.node_count) +
               " nodes, sigma " + format(sigma) + " m, slope sigma " + format(slope_sigma));
      log.equal(label + "rank", diagnostics.rank, kMaxRank);
      log.at_least(label + "node_count (rank 64 needs 64 nodes)", diagnostics.node_count, kMaxRank);
      log.is_true(label + "the surface's expansion equals a separate create (eigenvalues bitwise)",
                  same_doubles(surface_diagnostics->sum_eigenvalues, diagnostics.sum_eigenvalues) &&
                      same_doubles(surface_diagnostics->difference_eigenvalues,
                                   diagnostics.difference_eigenvalues));

      // The mean offset against its formula, with the table and the Nystrom psi as the two
      // readings.
      const lr::SplineTable spline(tile.n, size_m);
      const OffsetPrediction offset_table = predicted_offset(modes, expansion, spline, c);
      const OffsetPrediction offset_nystrom = predicted_offset(modes, nystrom, spline, c);
      const double offset_tolerance = std::abs(offset_table.offset_m - offset_nystrom.offset_m) +
                                      kOffsetAgreement * offset_table.scale_m;
      const os::SecondOrderReport report = surface.second_order_report();
      log.near_abs(label + "mean_offset_m vs the predicted offset (m)",
                   report.mean_offset_m,
                   offset_table.offset_m,
                   offset_tolerance);
      log.same(label + "SecondOrderReport mean_offset_m equals the diagnostics'",
               report.mean_offset_m,
               surface_diagnostics->mean_offset_m);
      log.at_most(label + "GPU inversion residual (m)",
                  statistics.max_inversion_residual_m,
                  kResidualLimit_m);

      // Spline and FP32 bounds of the first-order fields and of the terms.
      double error_eta = 0.0;
      double error_gradient = 0.0;
      for (const FreeMode& mode : modes) {
        const double weight = std::abs(mode.amplitude_m) * spline.value_factor(mode.i, mode.j);
        error_eta += weight;
        error_gradient += weight * std::hypot(mode.kx_rad_m, mode.ky_rad_m);
      }
      const double error_displacement = error_eta + kFp32Field * sigma;
      const lr::TermBounds bounds[2] = {lr::term_bounds(expansion, 0, modes, spline, kFp32Field),
                                        lr::term_bounds(expansion, 1, modes, spline, kFp32Field)};

      double worst_elevation = 0.0;
      double worst_slope = 0.0;
      double worst_oracle_residual = 0.0;
      double worst_identity = 0.0;
      double largest_elevation_tolerance = 0.0;
      std::vector<double> correction_at_points;
      std::vector<double> choppy_at_points;
      std::vector<double> truncation_at_points;
      for (std::size_t time_index = 0; time_index < times.size(); ++time_index) {
        const double t_s = times[time_index];
        const std::vector<Complex> amplitudes =
            lr::amplitudes_at(modes, parameters.current_mps, t_s);
        LinearSea linear;
        linear.set(modes, parameters.current_mps, t_s);
        lr::QuadraticField exact_field;
        exact_field.build(modes, amplitudes, bin_rad_m, [&](std::size_t m, std::size_t n) {
          return lr::correction_kernels(c, modes[m], modes[n]);
        });
        lr::QuadraticField rank_field;
        rank_field.build(modes, amplitudes, bin_rad_m, [&](std::size_t m, std::size_t n) {
          return lr::KernelPair{expansion.kernel(0, m, n), expansion.kernel(1, m, n)};
        });
        lr::QuadraticField choppy_field;  // c D.grad eta1 as an ordered-pair form (-c C)
        choppy_field.build(modes, amplitudes, bin_rad_m, [&](std::size_t m, std::size_t n) {
          const double kernel = c * lr::choppy_sum_kernel(modes[m].kx_rad_m,
                                                          modes[m].ky_rad_m,
                                                          modes[n].kx_rad_m,
                                                          modes[n].ky_rad_m);
          return lr::KernelPair{-kernel, kernel};
        });
        // The same composition in the form eta2 + c D.grad eta1 (every mode compensated)
        // plus, for c < 1, the scale-separated part -(1 - c) w C as its own ordered-pair field.
        bound::BoundSpectrum bound_spectrum;
        bound_spectrum.build(modes, parameters.current_mps, t_s, bin_rad_m, 1.0e9);
        lr::QuadraticField separation_field;
        separation_field.build(modes, amplitudes, bin_rad_m, [&](std::size_t m, std::size_t n) {
          const double kernel = (1.0 - c) *
                                lr::scale_separation(modes[m].kx_rad_m,
                                                     modes[m].ky_rad_m,
                                                     modes[n].kx_rad_m,
                                                     modes[n].ky_rad_m) *
                                lr::choppy_sum_kernel(modes[m].kx_rad_m,
                                                      modes[m].ky_rad_m,
                                                      modes[n].kx_rad_m,
                                                      modes[n].ky_rad_m);
          return lr::KernelPair{-kernel, kernel};
        });
        const double identity_scale = bound_spectrum.pair_l1() +
                                      c * linear.amplitude_l1(0) * linear.amplitude_l1(1) +
                                      separation_field.l1(0);
        const double l1_k2 = linear.amplitude_l1(2);
        const double hessian_l1 = std::max(exact_field.l1(2), rank_field.l1(2));

        for (std::size_t point = time_index; point < times_s.size(); point += times.size()) {
          const double x_m = points_xy[2 * point];
          const double y_m = points_xy[2 * point + 1];
          const lr::ComposedValues exact =
              lr::composed_exact(linear, exact_field, 0.0, c, parameters.mean_level_m, x_m, y_m);
          worst_oracle_residual = support::worst_of(worst_oracle_residual, exact.residual_m);
          const bound::EulerianValues unseparated_form =
              bound::eulerian_exact(linear,
                                    &linear,
                                    &bound_spectrum,
                                    c,
                                    parameters.mean_level_m,
                                    0.0,
                                    x_m,
                                    y_m);
          worst_identity = support::worst_of(
              worst_identity,
              std::abs(unseparated_form.z + separation_field.value(exact.label_x, exact.label_y) -
                       exact.z) /
                  identity_scale);

          // The rank-64 composition at the same label: its difference T is the truncation.
          double rank_value = 0.0;
          std::array<double, 2> rank_gradient{};
          rank_field.evaluate(exact.label_x, exact.label_y, rank_value, rank_gradient);
          const double truncation = rank_value + offset_table.offset_m - exact.correction;
          const double truncation_gradient =
              std::hypot(rank_gradient[0] - exact.correction_gradient[0],
                         rank_gradient[1] - exact.correction_gradient[1]);
          lr::TermValues terms[2];
          lr::term_values(expansion, 0, modes, amplitudes, exact.label_x, exact.label_y, terms[0]);
          lr::term_values(expansion, 1, modes, amplitudes, exact.label_x, exact.label_y, terms[1]);
          const lr::CorrectionError reading =
              lr::correction_error(expansion, terms, bounds, kSumRounding);

          const double inverse_bound = 1.0 / (1.0 - exact.displacement_gradient_norm);
          const double label_shift = c * error_displacement * inverse_bound;
          const double label_gradient = std::hypot(exact.label_gradient_x, exact.label_gradient_y);
          const double eulerian_gradient = std::hypot(exact.slope_x, exact.slope_y);
          const double elevation_tolerance = error_eta + reading.value + std::abs(truncation) +
                                             offset_tolerance + label_gradient * label_shift +
                                             kFp32Elevation * sigma +
                                             kFp32Position_m * eulerian_gradient;
          // grad_a z = grad eta1 + grad eta_c moves by (Hess eta1 + Hess eta_c) da.
          const double shift_gain = l1_k2 + hessian_l1;
          const double label_gradient_error =
              error_gradient + reading.gradient + truncation_gradient;
          const double slope_tolerance =
              kSlopeSafety * inverse_bound *
                  (label_gradient_error + shift_gain * label_shift +
                   c * (error_gradient + l1_k2 * label_shift) * eulerian_gradient) +
              kFp32Elevation * slope_sigma + kFp32Position_m * (l1_k2 + hessian_l1);
          largest_elevation_tolerance = std::max(largest_elevation_tolerance, elevation_tolerance);

          const double elevation_error = std::abs(
              static_cast<double>(host[index_of(os::SurfaceField::elevation)][point]) - exact.z);
          const double slope_error = std::max(
              std::abs(static_cast<double>(host[index_of(os::SurfaceField::slope_x)][point]) -
                       exact.slope_x),
              std::abs(static_cast<double>(host[index_of(os::SurfaceField::slope_y)][point]) -
                       exact.slope_y));
          worst_elevation =
              support::worst_of(worst_elevation, elevation_error / elevation_tolerance);
          worst_slope = support::worst_of(worst_slope, slope_error / slope_tolerance);
          correction_at_points.push_back(exact.correction - exact_field.mean());
          choppy_at_points.push_back(choppy_field.value(exact.label_x, exact.label_y) -
                                     choppy_field.mean());
          truncation_at_points.push_back(truncation);
        }
      }
      log.at_most(label + "oracle inversion residual (m)",
                  worst_oracle_residual,
                  kOracleResidual_m);
      log.at_most(label + "oracle: Delta form vs eta2 + c D.grad eta1 - (1 - c) w C (of their L1)",
                  worst_identity,
                  kIdentityAgreement);
      log.at_most(label + "elevation |GPU - oracle| / bound, 198 points, 3 times",
                  worst_elevation,
                  1.0);
      log.at_most(label + "slopes |GPU - oracle| / bound, 198 points, 3 times", worst_slope, 1.0);
      const double correction_rms = rms_of(correction_at_points);
      log.at_most(
          label + "power: rank-64 truncation RMS / RMS eta_c (" + format(correction_rms) + " m)",
          rms_of(truncation_at_points) / correction_rms,
          kOracleTruncationPower);
      log.at_most(label + "power: largest elevation bound / RMS eta_c",
                  largest_elevation_tolerance / correction_rms,
                  kOraclePower);
      if (c > 0.0) {
        const double choppy_rms = rms_of(choppy_at_points);
        log.at_most(label + "power: largest elevation bound / RMS c D.grad eta1 (" +
                        format(choppy_rms) + " m)",
                    largest_elevation_tolerance / choppy_rms,
                    kOraclePower);
      }
    }
    return log.finish();
  }

  // ======================================================================================
  // truncation: the error at ranks 4 and 8 is the expansion's truncation on the realized bins
  // ======================================================================================

  int truncation() {
    CheckLog log("low_rank.truncation");
    CudaStream stream;
    if (!stream.create(log)) {
      return log.finish();
    }
    constexpr double kChoppiness = 1.0;
    constexpr double kTime_s = 600.25;
    constexpr int kGridCount = 64;
    const double zero_current[2] = {0.0, 0.0};
    RealizedSea sea;
    if (!realize(log, oracle_case(kChoppiness, zero_current, kDefaultRank), sea)) {
      return log.finish();
    }
    const os::TileBand& tile = sea.sea.tile;
    const std::vector<FreeMode>& modes = sea.modes;
    const double bin_rad_m = kTwoPi / tile.size_m;
    const double sigma = std::sqrt(variance_of(modes));
    const double mean_level_m = sea.sea.parameters.mean_level_m;
    const std::vector<Complex> amplitudes =
        lr::amplitudes_at(modes, sea.sea.parameters.current_mps, kTime_s);
    LinearSea linear;
    linear.set(modes, sea.sea.parameters.current_mps, kTime_s);
    lr::QuadraticField exact_field;
    exact_field.build(modes, amplitudes, bin_rad_m, [&](std::size_t m, std::size_t n) {
      return lr::correction_kernels(kChoppiness, modes[m], modes[n]);
    });

    // The exact composition at the grid's query points, [iy][ix].
    const curf::GridSpec grid = period_grid(tile, kGridCount);
    std::vector<lr::ComposedValues> exact;
    for (int iy = 0; iy < grid.ny; ++iy) {
      for (int ix = 0; ix < grid.nx; ++ix) {
        exact.push_back(lr::composed_exact(linear,
                                           exact_field,
                                           0.0,
                                           kChoppiness,
                                           mean_level_m,
                                           grid.origin[0] + ix * grid.spacing[0],
                                           grid.origin[1] + iy * grid.spacing[1]));
      }
    }
    const lr::SplineTable spline(tile.n, tile.size_m);
    double error_eta = 0.0;
    for (const FreeMode& mode : modes) {
      error_eta += std::abs(mode.amplitude_m) * spline.value_factor(mode.i, mode.j);
    }
    const double error_displacement = error_eta + kFp32Field * sigma;
    // RMS estimates at a uniformly random cell position,
    // sqrt(sum v_m eps_m^2) for eta1 and D (|i k^| = 1), plus the RMS FP32 read.
    double eta_mean_square = 0.0;
    for (const FreeMode& mode : modes) {
      eta_mean_square +=
          bound::mode_variance(mode) * spline.value_error_mean_square(mode.i, mode.j);
    }
    const double error_eta_rms = std::sqrt(eta_mean_square);
    const double error_displacement_rms = error_eta_rms + kFp32FieldRms * sigma;
    log.note("sea state 5, L " + format(tile.size_m) + " m N " + std::to_string(tile.n) + ", " +
             std::to_string(modes.size()) + " modes, c 1, t " + format(kTime_s) + " s, " +
             std::to_string(exact.size()) + " grid points over one period");

    for (const int rank : {4, 8}) {
      const std::string label = "rank " + std::to_string(rank) + ": ";
      os::SeaParameters parameters = sea.sea.parameters;
      parameters.second_order.rank = rank;
      os::SeaSurface surface;
      SurfaceHost host;
      os::SurfaceStatistics statistics{};
      os::LowRankCorrection correction;
      lr::Expansion expansion;
      if (!create_surface(log, surface, parameters, stream.get()) ||
          !evaluate_surface_grid(log,
                                 surface,
                                 grid,
                                 kTime_s,
                                 surface_bit(os::SurfaceField::elevation),
                                 stream.get(),
                                 host,
                                 &statistics) ||
          !create_correction(log, parameters, sea.plan, {sea.h0}, stream.get(), correction) ||
          !lr::read_expansion(log,
                              correction,
                              lr::wavevectors_of(modes),
                              true,
                              stream.get(),
                              expansion)) {
        return log.finish();
      }
      log.equal(label + "diagnostics rank", correction.diagnostics().rank, rank);

      // Prediction: the expectation over phases of (rank-R - exact)^2 with fixed magnitudes,
      //   sum_{m != n} (d+^2 + d-^2) |A_m|^2 |A_n|^2 + (1/2) sum_m d+(m, m)^2 |A_m|^4 + d0^2,
      // d = Delta_R - Delta; d0 the difference of the constant parts.
      double off_diagonal = 0.0;
      double diagonal = 0.0;
      for (std::size_t m = 0; m < modes.size(); ++m) {
        const double power_m = std::norm(modes[m].amplitude_m);
        for (std::size_t n = m; n < modes.size(); ++n) {
          const lr::KernelPair kernel = lr::correction_kernels(kChoppiness, modes[m], modes[n]);
          const double sum_error = expansion.kernel(0, m, n) - kernel.sum;
          if (m == n) {
            diagonal += 0.5 * sum_error * sum_error * power_m * power_m;
            continue;
          }
          const double difference_error = expansion.kernel(1, m, n) - kernel.difference;
          off_diagonal += 2.0 * (sum_error * sum_error + difference_error * difference_error) *
                          power_m * std::norm(modes[n].amplitude_m);
        }
      }
      const OffsetPrediction offset = predicted_offset(modes, expansion, spline, kChoppiness);
      double constant_difference = surface.second_order_report().mean_offset_m - offset.offset_m;
      for (const FreeMode& mode : modes) {
        constant_difference += std::norm(mode.amplitude_m) * (spline.rho(mode.i, mode.j) - 1.0) *
                               0.5 * kChoppiness * std::hypot(mode.kx_rad_m, mode.ky_rad_m);
      }
      const double predicted =
          std::sqrt(off_diagonal + diagonal + constant_difference * constant_difference);

      // Measured: GPU - exact at the grid points; realized: rank-R - exact in FP64 at the same
      // labels; and the RMS of the other error bounds (spline, label shift, FP32).
      lr::QuadraticField rank_field;
      rank_field.build(modes, amplitudes, bin_rad_m, [&](std::size_t m, std::size_t n) {
        return lr::KernelPair{expansion.kernel(0, m, n), expansion.kernel(1, m, n)};
      });
      const lr::TermBounds bounds[2] = {lr::term_bounds(expansion, 0, modes, spline, kFp32Field),
                                        lr::term_bounds(expansion, 1, modes, spline, kFp32Field)};
      std::vector<double> measured;
      std::vector<double> realized;
      std::vector<double> other_errors;
      // Diagnostics only (printed, not checked): the components of the other-error bound.
      const lr::TermBounds spline_bounds[2] = {lr::term_bounds(expansion, 0, modes, spline, 0.0),
                                               lr::term_bounds(expansion, 1, modes, spline, 0.0)};
      std::vector<double> component_reading_spline;
      std::vector<double> component_reading_fp32;
      std::vector<double> component_reading_rounding;
      std::vector<double> component_label_shift;
      std::vector<double> actual_other;  // (GPU - exact) - (rank-R FP64 - exact)
      // The visibility check uses RMS estimates of the other errors.
      const lr::TermBounds rms_errors[2] = {
          lr::term_rms_errors(expansion, 0, modes, spline, kFp32FieldRms),
          lr::term_rms_errors(expansion, 1, modes, spline, kFp32FieldRms)};
      std::vector<double> visibility_errors;
      std::vector<double> rms_reading;
      std::vector<double> rms_label_shift;
      for (std::size_t point = 0; point < exact.size(); ++point) {
        const lr::ComposedValues& value = exact[point];
        measured.push_back(static_cast<double>(host[index_of(os::SurfaceField::elevation)][point]) -
                           value.z);
        realized.push_back(rank_field.value(value.label_x, value.label_y) + offset.offset_m -
                           value.correction);
        lr::TermValues terms[2];
        lr::term_values(expansion, 0, modes, amplitudes, value.label_x, value.label_y, terms[0]);
        lr::term_values(expansion, 1, modes, amplitudes, value.label_x, value.label_y, terms[1]);
        const lr::CorrectionError reading =
            lr::correction_error(expansion, terms, bounds, kSumRounding);
        const double label_shift =
            kChoppiness * error_displacement / (1.0 - value.displacement_gradient_norm);
        other_errors.push_back(error_eta + reading.value +
                               std::hypot(value.label_gradient_x, value.label_gradient_y) *
                                   label_shift +
                               kFp32Field * sigma);
        const double spline_reading =
            lr::correction_error(expansion, terms, spline_bounds, 0.0).value;
        const double unrounded_reading = lr::correction_error(expansion, terms, bounds, 0.0).value;
        component_reading_spline.push_back(spline_reading);
        component_reading_fp32.push_back(unrounded_reading - spline_reading);
        component_reading_rounding.push_back(reading.value - unrounded_reading);
        component_label_shift.push_back(std::hypot(value.label_gradient_x, value.label_gradient_y) *
                                        label_shift);
        actual_other.push_back(measured.back() - realized.back());
        const double reading_rms =
            lr::correction_error(expansion, terms, rms_errors, kSumRounding).value;
        const double label_shift_rms = std::hypot(value.label_gradient_x, value.label_gradient_y) *
                                       kChoppiness * error_displacement_rms /
                                       (1.0 - value.displacement_gradient_norm);
        rms_reading.push_back(reading_rms);
        rms_label_shift.push_back(label_shift_rms);
        visibility_errors.push_back(error_eta_rms + reading_rms + label_shift_rms +
                                    kFp32FieldRms * sigma);
      }
      log.note(label + "diagnostic: RMS estimates used for visibility (RMS over points, m): " +
               "eta1 sqrt(sum v eps^2) " + format(error_eta_rms) +
               "; correction reading (spline RMS + 1e-5 rms(Z_r) + term-sum rounding) " +
               format(rms_of(rms_reading)) + "; label shift |grad_a z| c E_D,rms/(1-q) " +
               format(rms_of(rms_label_shift)) + " (E_D,rms " + format(error_displacement_rms) +
               " m); FP32 elevation 1e-5 sigma " + format(kFp32FieldRms * sigma) + "; total " +
               format(rms_of(visibility_errors)));
      log.note(label + "diagnostic: worst-case (L1) bound components, not checked (RMS over " +
               "points, m): " + "eta1 spline value sum |A| g " + format(error_eta) +
               "; correction reading, spline part " + format(rms_of(component_reading_spline)) +
               "; correction reading, FP32 field part (3e-5 rms(Z_r)) " +
               format(rms_of(component_reading_fp32)) + "; correction FP32 term-sum rounding " +
               format(rms_of(component_reading_rounding)) +
               "; label shift |grad_a z| c E_D/(1-q) " + format(rms_of(component_label_shift)) +
               " (E_D " + format(error_displacement) + " m); FP32 elevation 3e-5 sigma " +
               format(kFp32Field * sigma) + "; total " + format(rms_of(other_errors)) +
               "; predicted truncation " + format(predicted));
      log.note(label + "diagnostic: actual RMS of (GPU - exact) - (rank-R FP64 - exact) " +
               format(rms_of(actual_other)) + " m, largest " + format(max_abs(actual_other)) +
               " m");
      const double measured_rms = rms_of(measured);
      log.note(label + "realized FP64 RMS(rank-R - exact) at the same labels " +
               format(rms_of(realized)) + " m; GPU inversion residual " +
               format(statistics.max_inversion_residual_m) + " m");
      log.near_rel(label + "RMS(GPU - exact) vs sqrt(sum |A_m|^2 |A_n|^2 (Delta - Delta_R)^2) (m)",
                   measured_rms,
                   predicted,
                   kTruncationAgreement);
      log.at_most(label + "visibility: RMS estimate of the other errors / predicted truncation",
                  rms_of(visibility_errors) / predicted,
                  kTruncationVisibility);
    }
    return log.finish();
  }

}  // namespace low_rank_checks
