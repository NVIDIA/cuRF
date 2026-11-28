// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief The slope variance with second order on and off, and the scale-separated kernel.
 *
 * - slope_variance, slope_variance_c05, slope_variance_c0: the slope variance with second order
 *   on and off at choppiness 1, 0.5 and 0.
 * - slope_variance_broad_c0: the scale-separated kernel at c = 0 on a broad band.
 * - kernel_reproduction: the expansion's reproduction of the corrected kernel at c = 0.
 */

#include "low_rank_checks.hpp"

namespace low_rank_checks {

  namespace {

    constexpr double kSlopeVariancePower = 0.5;  // a doubling of the slope variance must fail

    // ======================================================================================
    // slope_variance: second order on vs off
    // ======================================================================================

    // The slope variance on vs off on the slope sea at choppiness c (the expected increment uses
    // Delta = B - [c + (1 - c) w] C).
    int slope_variance_at(double choppiness, const std::string& name) {
      CheckLog log(name);
      CudaStream stream;
      if (!stream.create(log)) {
        return log.finish();
      }
      constexpr double kTime_s = 600.5;
      SingleTileCase sea_case;
      sea_case.sea_state = 5;
      sea_case.direction_deg = 30.0;
      sea_case.seed = 9;
      sea_case.n = 256;
      sea_case.k_max_over_edge = 0.75;
      sea_case.choppiness = choppiness;
      sea_case.rank = kDefaultRank;
      RealizedSea sea;
      if (!realize(log, sea_case, sea)) {
        return log.finish();
      }
      const os::TileBand& tile = sea.sea.tile;
      const std::vector<FreeMode>& modes = sea.modes;
      os::SeaParameters off_parameters = sea.sea.parameters;
      off_parameters.second_order.enabled = false;
      const curf::GridSpec grid = period_grid(tile, 2 * tile.n + 1);
      const std::uint32_t mask = surface_bit(os::SurfaceField::slope_x) |
                                 surface_bit(os::SurfaceField::slope_y) |
                                 surface_bit(os::SurfaceField::jacobian);
      os::SeaSurface on;
      os::SeaSurface off;
      SurfaceHost on_fields;
      SurfaceHost off_fields;
      os::SurfaceStatistics statistics{};
      os::LowRankCorrection correction;
      lr::Expansion expansion;
      if (!create_surface(log, on, sea.sea.parameters, stream.get()) ||
          !create_surface(log, off, off_parameters, stream.get()) ||
          !evaluate_surface_grid(log,
                                 on,
                                 grid,
                                 kTime_s,
                                 mask,
                                 stream.get(),
                                 on_fields,
                                 &statistics) ||
          !evaluate_surface_grid(log,
                                 off,
                                 grid,
                                 kTime_s,
                                 mask,
                                 stream.get(),
                                 off_fields,
                                 nullptr) ||
          !create_correction(log,
                             sea.sea.parameters,
                             sea.plan,
                             {sea.h0},
                             stream.get(),
                             correction) ||
          !lr::read_expansion(log,
                              correction,
                              lr::wavevectors_of(modes),
                              true,
                              stream.get(),
                              expansion)) {
        return log.finish();
      }
      const int jacobian = index_of(os::SurfaceField::jacobian);
      log.is_true("on vs off: jacobian bitwise (the same labels)",
                  bound::same_bits(on_fields[jacobian], off_fields[jacobian]));
      log.equal("folded points", static_cast<std::int64_t>(statistics.folded_count), 0);

      // Measured over the period grid: the slope variances (both components) and mean |s_on -
      // s_off|^2.
      auto variance_of_slopes = [](const SurfaceHost& fields) {
        support::CompensatedSum sums[4];
        const std::vector<float>& x = fields[index_of(os::SurfaceField::slope_x)];
        const std::vector<float>& y = fields[index_of(os::SurfaceField::slope_y)];
        for (std::size_t index = 0; index < x.size(); ++index) {
          sums[0].add(x[index]);
          sums[1].add(y[index]);
          sums[2].add(static_cast<double>(x[index]) * x[index]);
          sums[3].add(static_cast<double>(y[index]) * y[index]);
        }
        const double n = static_cast<double>(x.size());
        const double mean_x = sums[0].value() / n;
        const double mean_y = sums[1].value() / n;
        return sums[2].value() / n - mean_x * mean_x + sums[3].value() / n - mean_y * mean_y;
      };
      const double off_variance = variance_of_slopes(off_fields);
      const double on_variance = variance_of_slopes(on_fields);
      support::CompensatedSum difference_power;
      const std::size_t count = on_fields[index_of(os::SurfaceField::slope_x)].size();
      for (std::size_t index = 0; index < count; ++index) {
        const double dx =
            static_cast<double>(on_fields[index_of(os::SurfaceField::slope_x)][index]) -
            off_fields[index_of(os::SurfaceField::slope_x)][index];
        const double dy =
            static_cast<double>(on_fields[index_of(os::SurfaceField::slope_y)][index]) -
            off_fields[index_of(os::SurfaceField::slope_y)][index];
        difference_power.add(dx * dx + dy * dy);
      }
      const double measured_difference = difference_power.value() / static_cast<double>(count);

      // Predicted: the period mean of |grad eta_c|^2 (Parseval over the realized targets), with
      // the exact kernels and with the rank-8 kernels.
      const double bin_rad_m = kTwoPi / tile.size_m;
      const std::vector<Complex> amplitudes =
          lr::amplitudes_at(modes, sea.sea.parameters.current_mps, kTime_s);
      lr::QuadraticField exact_field;
      exact_field.build(modes, amplitudes, bin_rad_m, [&](std::size_t m, std::size_t n) {
        return lr::correction_kernels(choppiness, modes[m], modes[n]);
      });
      lr::QuadraticField rank_field;
      rank_field.build(modes, amplitudes, bin_rad_m, [&](std::size_t m, std::size_t n) {
        return lr::KernelPair{expansion.kernel(0, m, n), expansion.kernel(1, m, n)};
      });
      const double exact_power = exact_field.gradient_power();
      const double rank_power = rank_field.gradient_power();

      // Allowance a = 10 c^2 sigma_s^2 (the Jacobian weighting at sixth order) + 2 e + e^2, e the
      // largest relative RMS reading error of Z_r and grad Z_r (spline value and derivative).
      const lr::SplineTable spline(tile.n, tile.size_m);
      double reading_error = 0.0;
      for (int kind = 0; kind < 2; ++kind) {
        for (int r = 0; r < expansion.rank; ++r) {
          double power = 0.0;
          double value_error = 0.0;
          double gradient_power = 0.0;
          double gradient_error = 0.0;
          for (std::size_t m = 0; m < modes.size(); ++m) {
            const double weight = expansion.psi(kind, r, m) * expansion.psi(kind, r, m) *
                                  std::norm(modes[m].amplitude_m);
            const double value_factor = spline.value_factor(modes[m].i, modes[m].j);
            const double gradient_factor = spline.gradient_factor(modes[m].i, modes[m].j);
            power += weight;
            value_error += weight * value_factor * value_factor;
            gradient_power += weight * (modes[m].kx_rad_m * modes[m].kx_rad_m +
                                        modes[m].ky_rad_m * modes[m].ky_rad_m);
            gradient_error += weight * gradient_factor * gradient_factor;
          }
          if (power > 0.0 && gradient_power > 0.0) {
            reading_error = std::max(
                reading_error,
                std::sqrt(value_error / power) + std::sqrt(gradient_error / gradient_power));
          }
        }
      }
      const double slope_sigma_squared = slope_variance_of(modes);
      const double allowance = kHigherTerms * choppiness * choppiness * slope_sigma_squared +
                               2.0 * reading_error + reading_error * reading_error;
      log.note("sea state 5, one tile L " + format(tile.size_m) + " m N " + std::to_string(tile.n) +
               ", " + std::to_string(modes.size()) + " modes, c " + format(choppiness) +
               ", rank 8; slope variance off " + format(off_variance) + ", on " +
               format(on_variance) + "; |grad eta_c|^2 exact " + format(exact_power) + ", rank 8 " +
               format(rank_power) + ", measured " + format(measured_difference) +
               "; reading error " + format(reading_error));
      log.near_rel("mean |s_on - s_off|^2 vs the rank-8 period mean of |grad eta_c|^2",
                   measured_difference,
                   rank_power,
                   allowance);
      log.at_most("power: the relative allowance (a doubling of |grad eta_c|^2 must fail)",
                  allowance,
                  0.5);

      // The increment against the exact second-order slope-variance sum, with Cauchy-Schwarz for
      // the cross term 2 Cov(s_off, s_on - s_off).
      const double largest_power = rank_power * (1.0 + allowance);
      const double tolerance = std::max(largest_power - exact_power, exact_power) +
                               2.0 * std::sqrt(off_variance * largest_power);
      log.near_abs("slope variance on - off vs the exact |grad eta_c|^2",
                   on_variance - off_variance,
                   exact_power,
                   tolerance);
      log.at_most("power: tolerance / off slope variance (a doubling must fail)",
                  tolerance / off_variance,
                  kSlopeVariancePower);
      return log.finish();
    }

    // ---- The scale-separated kernel: c = 0 on a broad band, and the kernel ----

    // A midpoint polar quadrature of the expected spectrum over [k_lo, k_hi]: log-spaced k by
    // theta over (-pi, pi], weights v = Phi k^2 d(ln k) d(theta).
    struct PolarQuadrature {
      std::vector<std::array<double, 2>> wavevectors;
      std::vector<double> weights;
    };

    PolarQuadrature polar_quadrature(const os::SeaParameters& parameters,
                                     double k_low,
                                     double k_high,
                                     int k_count,
                                     int theta_count) {
      PolarQuadrature quadrature;
      const double step_x = std::log(k_high / k_low) / k_count;
      const double step_theta = kTwoPi / theta_count;
      for (int i = 0; i < k_count; ++i) {
        const double k = k_low * std::exp((i + 0.5) * step_x);
        for (int j = 0; j < theta_count; ++j) {
          const double theta = -kPi + (j + 0.5) * step_theta;
          const double kx = k * std::cos(theta);
          const double ky = k * std::sin(theta);
          quadrature.wavevectors.push_back({kx, ky});
          quadrature.weights.push_back(os::wavenumber_density(parameters, kx, ky) * k * k * step_x *
                                       step_theta);
        }
      }
      return quadrature;
    }

    // E|grad Q|^2 = 4 sum_m sum_n v_m v_n (|k_m + k_n|^2 K+^2 + |k_m - k_n|^2 K-^2) for an
    // ordered-pair field with symmetric kernels and Gaussian modes.
    template <typename Kernels>
    double expected_gradient_power(const PolarQuadrature& quadrature, Kernels kernels) {
      double total = 0.0;
      const std::size_t count = quadrature.weights.size();
      for (std::size_t m = 0; m < count; ++m) {
        const double v_m = quadrature.weights[m];
        if (v_m == 0.0) {
          continue;
        }
        const std::array<double, 2>& a = quadrature.wavevectors[m];
        double row = 0.0;
        for (std::size_t n = m; n < count; ++n) {
          const double v_n = quadrature.weights[n];
          if (v_n == 0.0) {
            continue;
          }
          const std::array<double, 2>& b = quadrature.wavevectors[n];
          const lr::KernelPair kernel = kernels(m, n);
          const double sum_squared = (a[0] + b[0]) * (a[0] + b[0]) + (a[1] + b[1]) * (a[1] + b[1]);
          const double difference_squared =
              (a[0] - b[0]) * (a[0] - b[0]) + (a[1] - b[1]) * (a[1] - b[1]);
          row += (m == n ? 1.0 : 2.0) * v_n *
                 (sum_squared * kernel.sum * kernel.sum +
                  difference_squared * kernel.difference * kernel.difference);
        }
        total += v_m * row;
      }
      return 4.0 * total;
    }

    struct GradientPowers {
      double corrected = 0.0;    // Delta = B - w C at c = 0
      double unseparated = 0.0;  // Delta = B (B - c C at c = 0, without the scale separation)
      double rank = 0.0;         // Delta_R from expansion_at (table) at the nodes
    };

    bool gradient_powers(CheckLog& log,
                         const os::SeaParameters& parameters,
                         const os::LowRankCorrection& correction,
                         double k_low,
                         double k_high,
                         int k_count,
                         int theta_count,
                         cudaStream_t stream,
                         GradientPowers& powers) {
      const PolarQuadrature quadrature =
          polar_quadrature(parameters, k_low, k_high, k_count, theta_count);
      lr::Expansion expansion;
      if (!lr::read_expansion(log, correction, quadrature.wavevectors, true, stream, expansion)) {
        return false;
      }
      const auto& k = quadrature.wavevectors;
      powers.corrected = expected_gradient_power(quadrature, [&](std::size_t m, std::size_t n) {
        return lr::correction_kernels_at(0.0, k[m][0], k[m][1], k[n][0], k[n][1]);
      });
      powers.unseparated = expected_gradient_power(quadrature, [&](std::size_t m, std::size_t n) {
        return lr::correction_kernels_at(0.0, k[m][0], k[m][1], k[n][0], k[n][1], true);
      });
      powers.rank = expected_gradient_power(quadrature, [&](std::size_t m, std::size_t n) {
        return lr::KernelPair{expansion.kernel(0, m, n), expansion.kernel(1, m, n)};
      });
      return true;
    }

    // The independent-field term T0 of the cross term's variance at c = 0: with
    // X/2 = sum_q |q|^2 eta1^(q) eta_c^(-q) on the tile lattice (step dk),
    //   T0 = sum_q |q|^4 E|eta1^(q)|^2 E|eta_c^(q)|^2
    //      = 4 dk^2 sum_m sum_n w_m w_n [K+^2 |q+|^4 Phi_bar(q+) + K-^2 |q-|^4 Phi_bar(q-)],
    // q+- = k_m +- k_n, Phi_bar(q) = (Phi(q) + Phi(-q)) / 2 inside the band [k_low, k_high) (the
    // first-order modes) and 0 outside, w the polar quadrature weights, K the corrected kernel
    // at c = 0.
    double cross_term_independent_variance(const os::SeaParameters& parameters,
                                           double k_low,
                                           double k_high,
                                           int k_count,
                                           int theta_count,
                                           double lattice_step) {
      const PolarQuadrature quadrature =
          polar_quadrature(parameters, k_low, k_high, k_count, theta_count);
      auto band_density = [&](double qx, double qy) {
        const double q = std::hypot(qx, qy);
        if (q < k_low || q >= k_high) {
          return 0.0;
        }
        return 0.5 * (os::wavenumber_density(parameters, qx, qy) +
                      os::wavenumber_density(parameters, -qx, -qy));
      };
      const auto& k = quadrature.wavevectors;
      double total = 0.0;
      const std::size_t count = quadrature.weights.size();
      for (std::size_t m = 0; m < count; ++m) {
        const double w_m = quadrature.weights[m];
        if (w_m == 0.0) {
          continue;
        }
        double row = 0.0;
        for (std::size_t n = m; n < count; ++n) {
          const double w_n = quadrature.weights[n];
          if (w_n == 0.0) {
            continue;
          }
          const double sum_x = k[m][0] + k[n][0];
          const double sum_y = k[m][1] + k[n][1];
          const double difference_x = k[m][0] - k[n][0];
          const double difference_y = k[m][1] - k[n][1];
          const double sum_density = band_density(sum_x, sum_y);
          const double difference_density = band_density(difference_x, difference_y);
          if (sum_density == 0.0 && difference_density == 0.0) {
            continue;
          }
          const lr::KernelPair kernel =
              lr::correction_kernels_at(0.0, k[m][0], k[m][1], k[n][0], k[n][1]);
          const double sum_squared = sum_x * sum_x + sum_y * sum_y;
          const double difference_squared =
              difference_x * difference_x + difference_y * difference_y;
          // The difference term's target is symmetric in (m, n) up to sign; Phi_bar is even.
          row += (m == n ? 1.0 : 2.0) * w_n *
                 (kernel.sum * kernel.sum * sum_squared * sum_squared * sum_density +
                  kernel.difference * kernel.difference * difference_squared * difference_squared *
                      difference_density);
        }
        total += w_m * row;
      }
      return 4.0 * lattice_step * lattice_step * total;
    }

  }  // namespace

  // c = 0 on a broad single tile (band to 0.75 of the 0.6-Nyquist edge of N 2048, about 28 k_p,
  // where k_short a_long exceeds 1): the period-mean slope variance with second order on stays
  // within a derived allowance of the off value plus the corrected kernel's expected increment,
  // and the expected increment of the kernel without the scale separation would fail that
  // allowance by a factor 2.
  int slope_variance_broad_c0() {
    CheckLog log("low_rank.slope_variance_broad_c0");
    CudaStream stream;
    if (!stream.create(log)) {
      return log.finish();
    }
    constexpr double kTime_s = 600.5;
    constexpr double kUnseparatedMargin = 2.0;  // its increment must exceed 2 tolerances
    SingleTileCase sea_case;
    sea_case.sea_state = 5;
    sea_case.direction_deg = 30.0;
    sea_case.seed = 13;
    sea_case.n = 2048;
    sea_case.k_max_over_edge = 0.75;
    sea_case.choppiness = 0.0;
    sea_case.rank = kDefaultRank;
    RealizedSea sea;
    if (!realize(log, sea_case, sea)) {
      return log.finish();
    }
    const os::TileBand& tile = sea.sea.tile;
    const std::vector<FreeMode>& modes = sea.modes;
    os::SeaParameters off_parameters = sea.sea.parameters;
    off_parameters.second_order.enabled = false;
    // At c = 0 the labels are the nodes: the node mean of |s|^2 is the exact period mean,
    // since |grad eta_c|^2 reaches 4 k_max = 0.9 N dk < N dk.
    const curf::GridSpec grid = period_grid(tile, tile.n);
    const std::uint32_t mask =
        surface_bit(os::SurfaceField::slope_x) | surface_bit(os::SurfaceField::slope_y);
    os::LowRankCorrection correction;
    SurfaceHost on_fields;
    SurfaceHost off_fields;
    {
      os::SeaSurface on;
      if (!create_surface(log, on, sea.sea.parameters, stream.get()) ||
          !evaluate_surface_grid(log, on, grid, kTime_s, mask, stream.get(), on_fields, nullptr)) {
        return log.finish();
      }
    }
    {
      os::SeaSurface off;
      if (!create_surface(log, off, off_parameters, stream.get()) ||
          !evaluate_surface_grid(log,
                                 off,
                                 grid,
                                 kTime_s,
                                 mask,
                                 stream.get(),
                                 off_fields,
                                 nullptr)) {
        return log.finish();
      }
    }
    if (!create_correction(log, sea.sea.parameters, sea.plan, {sea.h0}, stream.get(), correction)) {
      return log.finish();
    }

    // Measured: the slope variances and mean |s_on - s_off|^2 over the period nodes.
    const std::vector<float>& on_x = on_fields[index_of(os::SurfaceField::slope_x)];
    const std::vector<float>& on_y = on_fields[index_of(os::SurfaceField::slope_y)];
    const std::vector<float>& off_x = off_fields[index_of(os::SurfaceField::slope_x)];
    const std::vector<float>& off_y = off_fields[index_of(os::SurfaceField::slope_y)];
    support::CompensatedSum sums[7];
    for (std::size_t index = 0; index < on_x.size(); ++index) {
      const double ax = on_x[index];
      const double ay = on_y[index];
      const double bx = off_x[index];
      const double by = off_y[index];
      sums[0].add(ax);
      sums[1].add(ay);
      sums[2].add(ax * ax + ay * ay);
      sums[3].add(bx);
      sums[4].add(by);
      sums[5].add(bx * bx + by * by);
      sums[6].add((ax - bx) * (ax - bx) + (ay - by) * (ay - by));
    }
    const double count = static_cast<double>(on_x.size());
    const double on_variance = sums[2].value() / count - std::pow(sums[0].value() / count, 2) -
                               std::pow(sums[1].value() / count, 2);
    const double off_variance = sums[5].value() / count - std::pow(sums[3].value() / count, 2) -
                                std::pow(sums[4].value() / count, 2);
    const double measured_difference = sums[6].value() / count;

    // Expected gradient powers of eta_c (corrected, unseparated and rank-8 kernels) by the polar
    // quadrature at 128 x 64 and at 64 x 32 nodes; their difference bounds the quadrature error.
    GradientPowers fine;
    GradientPowers coarse;
    if (!gradient_powers(log,
                         sea.sea.parameters,
                         correction,
                         tile.k_lo_rad_m,
                         tile.k_hi_rad_m,
                         kQuadratureLogK,
                         kQuadratureTheta,
                         stream.get(),
                         fine) ||
        !gradient_powers(log,
                         sea.sea.parameters,
                         correction,
                         tile.k_lo_rad_m,
                         tile.k_hi_rad_m,
                         kQuadratureLogK / 2,
                         kQuadratureTheta / 2,
                         stream.get(),
                         coarse)) {
      return log.finish();
    }
    auto relative_change = [](double first, double second) {
      return std::abs(first - second) / std::max(std::abs(first), 1e-300);
    };
    const double quadrature_error =
        2.0 * std::max({relative_change(fine.corrected, coarse.corrected),
                        relative_change(fine.unseparated, coarse.unseparated),
                        relative_change(fine.rank, coarse.rank)});

    // The spline reading error of Z_r and grad Z_r on the realized modes (as slope_variance).
    lr::Expansion expansion;
    if (!lr::read_expansion(log,
                            correction,
                            lr::wavevectors_of(modes),
                            true,
                            stream.get(),
                            expansion)) {
      return log.finish();
    }
    const lr::SplineTable spline(tile.n, tile.size_m);
    double reading_error = 0.0;
    for (int kind = 0; kind < 2; ++kind) {
      for (int r = 0; r < expansion.rank; ++r) {
        double power = 0.0;
        double value_error = 0.0;
        double gradient_power = 0.0;
        double gradient_error = 0.0;
        for (std::size_t m = 0; m < modes.size(); ++m) {
          const double weight = expansion.psi(kind, r, m) * expansion.psi(kind, r, m) *
                                std::norm(modes[m].amplitude_m);
          const double value_factor = spline.value_factor(modes[m].i, modes[m].j);
          const double gradient_factor = spline.gradient_factor(modes[m].i, modes[m].j);
          power += weight;
          value_error += weight * value_factor * value_factor;
          gradient_power += weight * (modes[m].kx_rad_m * modes[m].kx_rad_m +
                                      modes[m].ky_rad_m * modes[m].ky_rad_m);
          gradient_error += weight * gradient_factor * gradient_factor;
        }
        if (power > 0.0 && gradient_power > 0.0) {
          reading_error =
              std::max(reading_error,
                       std::sqrt(value_error / power) + std::sqrt(gradient_error / gradient_power));
        }
      }
    }

    // Allowance a: spline reading 2 e + e^2, quadrature, and the realization of a period mean
    // (4 sqrt(2 / M)); no Jacobian term at c = 0.
    const double realization = 4.0 * std::sqrt(2.0 / static_cast<double>(modes.size()));
    const double allowance =
        2.0 * reading_error + reading_error * reading_error + quadrature_error + realization;
    // The cross term X = 2 mean[grad eta1 . grad eta_c] has odd degree, so zero mean at c = 0.
    // Its variance comes from the spectrum and the corrected kernel,
    // Var(X) = 4 Var(X/2) <= 4 * 3 T0, with
    // T0 = 4 dk^2 sum_m sum_n w_m w_n [K+^2 |q+|^4 Phi_bar(q+) + K-^2 |q-|^4 Phi_bar(q-)],
    // inflated by the rank-8 power ratio, the allowance and the quadrature error.
    const double lattice_step = kTwoPi / tile.size_m;
    const double independent_term = cross_term_independent_variance(sea.sea.parameters,
                                                                    tile.k_lo_rad_m,
                                                                    tile.k_hi_rad_m,
                                                                    kQuadratureLogK,
                                                                    kQuadratureTheta,
                                                                    lattice_step);
    const double coarse_independent_term = cross_term_independent_variance(sea.sea.parameters,
                                                                           tile.k_lo_rad_m,
                                                                           tile.k_hi_rad_m,
                                                                           kQuadratureLogK / 2,
                                                                           kQuadratureTheta / 2,
                                                                           lattice_step);
    const double independent_bound =
        independent_term * std::max(1.0, fine.rank / fine.corrected) * (1.0 + allowance) *
        (1.0 + 2.0 * relative_change(independent_term, coarse_independent_term));
    const double cross_standard_error = 2.0 * std::sqrt(3.0 * independent_bound);
    const double tolerance = std::abs(fine.rank - fine.corrected) + allowance * fine.rank +
                             kStandardErrors * cross_standard_error;
    log.note("sea state 5, one tile L " + format(tile.size_m) + " m N " + std::to_string(tile.n) +
             ", band to " + format(tile.k_hi_rad_m) + " rad/m, " + std::to_string(modes.size()) +
             " modes, c 0, rank 8; slope variance off " + format(off_variance) + ", on " +
             format(on_variance) + " (on/off " + format(on_variance / off_variance) +
             "); expected |grad eta_c|^2: corrected " + format(fine.corrected) + ", rank 8 " +
             format(fine.rank) + ", unseparated kernel " + format(fine.unseparated) + " (" +
             format(fine.unseparated / off_variance) + " of the off variance); measured " +
             format(measured_difference) + "; reading error " + format(reading_error) +
             ", quadrature " + format(quadrature_error) + ", cross-term independent variance T0 " +
             format(independent_term) + " (64 x 32: " + format(coarse_independent_term) +
             "), cross-term SE " + format(cross_standard_error));
    log.near_rel("mean |s_on - s_off|^2 vs the rank-8 expected |grad eta_c|^2",
                 measured_difference,
                 fine.rank,
                 allowance);
    log.near_abs("slope variance on - off vs the corrected kernel's expected |grad eta_c|^2",
                 on_variance - off_variance,
                 fine.corrected,
                 tolerance);
    log.at_most("power: tolerance / off slope variance",
                tolerance / off_variance,
                kSlopeVariancePower);
    log.at_least(
        "power: (unseparated kernel's expected increment - corrected) / tolerance (the "
        "kernel without the scale separation must fail)",
        (fine.unseparated - fine.corrected) / tolerance,
        kUnseparatedMargin);
    return log.finish();
  }

  // The expansion reproduces the corrected kernel at c = 0, rank 64 (oracle sea): Delta_R from
  // expansion_at (Nystrom) against Delta = B - w C at random pairs in three ratio classes, and
  // the weighted error on the quadrature nodes against the Eckart-Young value
  // (||M||_F^2 - sum lambda^2) / ||M||_F^2. Diagnostics only: no pointwise bound is derived;
  // the check fails only on a nonfinite value or a status.
  int kernel_reproduction() {
    CheckLog log("low_rank.kernel_reproduction");
    CudaStream stream;
    if (!stream.create(log)) {
      return log.finish();
    }
    const double zero_current[2] = {0.0, 0.0};
    RealizedSea sea;
    os::LowRankCorrection correction;
    if (!realize(log, oracle_case(0.0, zero_current, kMaxRank), sea) ||
        !create_correction(log, sea.sea.parameters, sea.plan, {sea.h0}, stream.get(), correction)) {
      return log.finish();
    }
    const double k_low = sea.sea.tile.k_lo_rad_m;
    const double k_high = sea.sea.tile.k_hi_rad_m;
    support::SplitMix64 random(6060ULL);
    auto uniform = [&random]() { return 0.5 * (random.symmetric() + 1.0); };
    const std::array<std::pair<double, double>, 3> classes{std::pair<double, double>{1.0, 2.0},
                                                           std::pair<double, double>{2.0, 4.0},
                                                           std::pair<double, double>{4.0, 1.0e9}};
    constexpr int kPairsPerClass = 300;
    std::vector<std::array<double, 2>> points;
    for (const auto& [low_ratio, high_ratio] : classes) {
      const double top = std::min(high_ratio, 0.999 * k_high / k_low);
      for (int pair = 0; pair < kPairsPerClass; ++pair) {
        const double ratio = low_ratio * std::pow(top / low_ratio, uniform());
        const double small = k_low * std::pow(k_high / (k_low * ratio), uniform());
        const double first_theta = kPi * random.symmetric();
        const double second_theta = kPi * random.symmetric();
        points.push_back({small * std::cos(first_theta), small * std::sin(first_theta)});
        points.push_back(
            {small * ratio * std::cos(second_theta), small * ratio * std::sin(second_theta)});
      }
    }
    lr::Expansion direct;
    if (!lr::read_expansion(log, correction, points, false, stream.get(), direct)) {
      return log.finish();
    }
    bool finite = true;
    for (std::size_t c = 0; c < classes.size(); ++c) {
      double error_squares[2] = {0.0, 0.0};
      double value_squares[2] = {0.0, 0.0};
      double worst[2] = {0.0, 0.0};
      for (int pair = 0; pair < kPairsPerClass; ++pair) {
        const std::size_t first = 2 * (c * kPairsPerClass + static_cast<std::size_t>(pair));
        const lr::KernelPair exact = lr::correction_kernels_at(0.0,
                                                               points[first][0],
                                                               points[first][1],
                                                               points[first + 1][0],
                                                               points[first + 1][1]);
        const double values[2] = {exact.sum, exact.difference};
        for (int kind = 0; kind < 2; ++kind) {
          const double error = direct.kernel(kind, first, first + 1) - values[kind];
          finite = finite && std::isfinite(error);
          error_squares[kind] += error * error;
          value_squares[kind] += values[kind] * values[kind];
          worst[kind] = std::max(worst[kind], std::abs(error) / (std::abs(values[kind]) + 1e-300));
        }
      }
      log.note("diagnostic: ratio class [" + format(classes[c].first) + ", " +
               format(std::min(classes[c].second, k_high / k_low)) + "], " +
               std::to_string(kPairsPerClass) + " random pairs: RMS |Delta_R - Delta| / RMS " +
               "Delta: sum " + format(std::sqrt(error_squares[0] / value_squares[0])) +
               ", difference " + format(std::sqrt(error_squares[1] / value_squares[1])) +
               "; largest relative error: sum " + format(worst[0]) + ", difference " +
               format(worst[1]));
    }

    // The quadrature nodes: weighted error vs the Eckart-Young value.
    const PolarQuadrature quadrature =
        polar_quadrature(sea.sea.parameters, k_low, k_high, kQuadratureLogK, kQuadratureTheta);
    lr::Expansion nodes;
    if (!lr::read_expansion(log, correction, quadrature.wavevectors, false, stream.get(), nodes)) {
      return log.finish();
    }
    double norm_squared[2] = {0.0, 0.0};
    double error_squared[2] = {0.0, 0.0};
    const std::size_t node_count = quadrature.weights.size();
    for (std::size_t m = 0; m < node_count; ++m) {
      for (std::size_t n = m; n < node_count; ++n) {
        const double weight = (m == n ? 1.0 : 2.0) * quadrature.weights[m] * quadrature.weights[n];
        if (weight == 0.0) {
          continue;
        }
        const lr::KernelPair exact = lr::correction_kernels_at(0.0,
                                                               quadrature.wavevectors[m][0],
                                                               quadrature.wavevectors[m][1],
                                                               quadrature.wavevectors[n][0],
                                                               quadrature.wavevectors[n][1]);
        const double values[2] = {exact.sum, exact.difference};
        for (int kind = 0; kind < 2; ++kind) {
          const double error = nodes.kernel(kind, m, n) - values[kind];
          norm_squared[kind] += weight * values[kind] * values[kind];
          error_squared[kind] += weight * error * error;
        }
      }
    }
    for (int kind = 0; kind < 2; ++kind) {
      double kept = 0.0;
      for (const double lambda : nodes.eigenvalues[kind]) {
        kept += lambda * lambda;
      }
      finite = finite && std::isfinite(error_squared[kind]) && std::isfinite(norm_squared[kind]);
      log.note(std::string("diagnostic: ") + (kind == 0 ? "sum" : "difference") +
               " kernel on the quadrature nodes: weighted relative error sqrt(sum v v (Delta_R - " +
               "Delta)^2 / sum v v Delta^2) " +
               format(std::sqrt(error_squared[kind] / norm_squared[kind])) +
               "; Eckart-Young sqrt((||M||_F^2 - sum lambda^2) / ||M||_F^2) " +
               format(std::sqrt(std::max(0.0, norm_squared[kind] - kept) / norm_squared[kind])) +
               " (equal when the plugin's nodes are these)");
    }
    log.is_true("every kernel value and error is finite", finite);
    return log.finish();
  }

  int slope_variance() { return slope_variance_at(1.0, "low_rank.slope_variance"); }
  int slope_variance_c05() { return slope_variance_at(0.5, "low_rank.slope_variance_c05"); }
  int slope_variance_c0() { return slope_variance_at(0.0, "low_rank.slope_variance_c0"); }

}  // namespace low_rank_checks
