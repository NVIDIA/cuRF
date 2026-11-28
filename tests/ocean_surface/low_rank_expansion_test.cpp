// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief The low-rank expansion table.
 *
 * - expansion: the FP32 table against the direct Nystrom expansion, and the eigen-solver
 *   diagnostics.
 */

#include "low_rank_checks.hpp"

namespace low_rank_checks {

  namespace {

    constexpr double kEigenTolerance = 1e-10;  // max_residual_ratio, max_orthogonality_error

    // Max |psi''| within the point's own table cell, from second differences at h/8 inside the
    // cell; 1.5 covers psi'' structure on scales down to two table cells.
    constexpr double kTableCurvatureSafety = 1.5;
    constexpr int kCellSamples = 9;            // per line inside one table cell: steps of h/8
    constexpr double kTableFp32 = 1.2e-7;      // two FP32 ulps of the table values
    constexpr double kTablePosition = 3.1e-5;  // FP32 table coordinate: 512 * 2^-24 cells
    constexpr double kTablePower = 0.5;        // median bound / half-cell displacement error

    // ======================================================================================
    // expansion: FP32 table vs direct Nystrom, and the eigen-solver diagnostics
    // ======================================================================================

    struct ExpansionCase {
      std::string name;
      os::SeaParameters parameters{};
      os::CascadePlan plan;
      std::vector<Spectrum> h0_per_tile;
    };

    bool automatic_expansion_case(CheckLog& log, ExpansionCase& expansion_case) {
      os::SeaInputs inputs;
      inputs.sea_state = 5;
      inputs.seed = 7;
      inputs.direction_deg = 30.0;
      inputs.choppiness = 1.0;
      inputs.region.extent_m[0] = 2000.0;
      inputs.region.extent_m[1] = 2000.0;
      inputs.region.spacing_m = 0.5;
      inputs.second_order.rank = kDefaultRank;
      expansion_case.name = "automatic sea state 5, 2 km at 0.5 m, rank 8";
      if (!support::quiet_status_ok(
              log,
              "resolve_sea_parameters",
              os::resolve_sea_parameters(inputs, expansion_case.parameters)) ||
          !support::quiet_status_ok(
              log,
              "plan_cascade",
              os::plan_cascade(expansion_case.parameters, expansion_case.plan))) {
        return false;
      }
      for (std::size_t tile = 0; tile < expansion_case.plan.tiles.size(); ++tile) {
        Spectrum h0;
        if (!support::quiet_status_ok(log,
                                      "initial_spectrum",
                                      os::initial_spectrum(expansion_case.parameters,
                                                           expansion_case.plan.tiles[tile],
                                                           static_cast<int>(tile),
                                                           h0))) {
          return false;
        }
        expansion_case.h0_per_tile.push_back(std::move(h0));
      }
      return true;
    }

  }  // namespace

  int expansion() {
    CheckLog log("low_rank.expansion");
    CudaStream stream;
    if (!stream.create(log)) {
      return log.finish();
    }
    std::vector<ExpansionCase> cases(2);
    {
      const double zero_current[2] = {0.0, 0.0};
      RealizedSea sea;
      if (!realize(log, oracle_case(1.0, zero_current, kMaxRank), sea)) {
        return log.finish();
      }
      cases[0].name = "oracle sea, rank 64";
      cases[0].parameters = sea.sea.parameters;
      cases[0].plan = sea.plan;
      cases[0].h0_per_tile = {sea.h0};
    }
    if (!automatic_expansion_case(log, cases[1])) {
      return log.finish();
    }

    for (const ExpansionCase& expansion_case : cases) {
      const std::string label = expansion_case.name + ": ";
      os::LowRankCorrection correction;
      if (!create_correction(log,
                             expansion_case.parameters,
                             expansion_case.plan,
                             expansion_case.h0_per_tile,
                             stream.get(),
                             correction)) {
        return log.finish();
      }
      const os::LowRankDiagnostics& diagnostics = correction.diagnostics();
      const int rank = expansion_case.parameters.second_order.rank;
      log.equal(label + "rank", diagnostics.rank, rank);
      log.within(label + "node_count (128 x 64 nodes less the dropped ones)",
                 diagnostics.node_count,
                 rank,
                 128 * 64);
      const bool sized =
          diagnostics.sum_eigenvalues.size() == static_cast<std::size_t>(rank) &&
          diagnostics.difference_eigenvalues.size() == static_cast<std::size_t>(rank);
      log.is_true(label + "rank eigenvalues per kernel", sized);
      if (!sized) {
        return log.finish();
      }
      bool ordered = true;
      for (const std::vector<double>* values :
           {&diagnostics.sum_eigenvalues, &diagnostics.difference_eigenvalues}) {
        for (std::size_t r = 0; r < values->size(); ++r) {
          ordered = ordered && std::isfinite((*values)[r]) &&
                    (r == 0 || std::abs((*values)[r]) <= std::abs((*values)[r - 1]));
        }
      }
      log.is_true(label + "eigenvalues finite and by decreasing |lambda|", ordered);
      log.at_most(label + "max_residual_ratio", diagnostics.max_residual_ratio, kEigenTolerance);
      log.at_most(label + "max_orthogonality_error",
                  diagnostics.max_orthogonality_error,
                  kEigenTolerance);
      log.same(label + "mean_offset_m() equals diagnostics().mean_offset_m",
               correction.mean_offset_m(),
               diagnostics.mean_offset_m);
      const double matrix_bytes = 8.0 * static_cast<double>(diagnostics.node_count) *
                                  static_cast<double>(diagnostics.node_count);
      log.at_least(label + "create_peak_device_bytes covers the n^2 FP64 matrix",
                   static_cast<double>(diagnostics.create_peak_device_bytes),
                   matrix_bytes);
      log.at_least(label + "device_bytes() after create",
                   static_cast<double>(correction.device_bytes()),
                   1.0);

      // Random in-band wavevectors: uniform in log k and theta, plus points near theta = +-pi
      // and near both band ends.
      const double log_low = std::log(expansion_case.plan.tiles.front().k_lo_rad_m);
      const double log_high = std::log(expansion_case.plan.tiles.back().k_hi_rad_m);
      const double step_x = (log_high - log_low) / 511.0;  // 512 log-k table points
      const double step_y = kTwoPi / 256.0;                // 256 theta table points
      support::SplitMix64 random(5150ULL + static_cast<std::uint64_t>(rank));
      auto uniform = [&random]() { return 0.5 * (random.symmetric() + 1.0); };
      std::vector<std::array<double, 2>> polar;  // (log k, theta)
      for (int point = 0; point < 1500; ++point) {
        polar.push_back({log_low + (log_high - log_low) * (1e-9 + (1.0 - 2e-9) * uniform()),
                         kPi * random.symmetric()});
      }
      for (int point = 0; point < 100; ++point) {
        const double theta =
            point % 2 == 0 ? kPi - 2.0 * step_y * uniform() : -kPi + 2.0 * step_y * uniform();
        polar.push_back({log_low + (log_high - log_low) * uniform(), theta});
      }
      for (int point = 0; point < 100; ++point) {
        const double depth = (1e-9 + 2.0 * uniform()) * step_x;
        polar.push_back(
            {point % 2 == 0 ? log_low + depth : log_high - depth, kPi * random.symmetric()});
      }
      // Stencil centers inside the band: (x_c, y) +- one table step.
      const std::size_t count = polar.size();
      std::vector<std::array<double, 2>> table_points;
      std::vector<std::array<double, 2>> direct_points;
      auto wavevector = [](double log_k, double theta) {
        const double k = std::exp(log_k);
        return std::array<double, 2>{k * std::cos(theta), k * std::sin(theta)};
      };
      for (const std::array<double, 2>& point : polar) {
        table_points.push_back(wavevector(point[0], point[1]));
      }
      direct_points = table_points;
      for (const std::array<double, 2>& point : polar) {
        const double center = std::clamp(point[0], log_low + step_x, log_high - step_x);
        direct_points.push_back(wavevector(center, point[1]));
        direct_points.push_back(wavevector(center - step_x, point[1]));
        direct_points.push_back(wavevector(center + step_x, point[1]));
        direct_points.push_back(wavevector(center, point[1] - step_y));
        direct_points.push_back(wavevector(center, point[1] + step_y));
      }
      // The point's own table cell (nodes at ln k_lo + i h_x and multiples of h_y): three lines
      // along ln k (at the cell's two theta edges and its middle) and three along theta (at the
      // two ln k edges and the middle), kCellSamples points each at steps of h/8. Index
      // 6 kCellSamples point + kCellSamples line + sample; lines 0-2 along ln k, 3-5 along theta.
      std::vector<std::array<double, 2>> cell_points;
      for (const std::array<double, 2>& point : polar) {
        const int cell_x =
            std::clamp(static_cast<int>(std::floor((point[0] - log_low) / step_x)), 0, 510);
        const double cell_low_x = log_low + cell_x * step_x;
        const double cell_low_y = std::floor(point[1] / step_y) * step_y;
        for (int line = 0; line < 3; ++line) {
          for (int sample = 0; sample < kCellSamples; ++sample) {
            cell_points.push_back(
                wavevector(cell_low_x + sample * step_x / 8.0, cell_low_y + line * step_y / 2.0));
          }
        }
        for (int line = 0; line < 3; ++line) {
          for (int sample = 0; sample < kCellSamples; ++sample) {
            cell_points.push_back(
                wavevector(cell_low_x + line * step_x / 2.0, cell_low_y + sample * step_y / 8.0));
          }
        }
      }
      lr::Expansion table;
      lr::Expansion direct;
      if (!lr::read_expansion(log, correction, table_points, true, stream.get(), table) ||
          !lr::read_expansion(log, correction, direct_points, false, stream.get(), direct)) {
        return log.finish();
      }
      lr::Expansion cell;
      if (!lr::read_expansion(log, correction, cell_points, false, stream.get(), cell)) {
        return log.finish();
      }
      double worst = 0.0;
      std::vector<double> power_ratios;
      // Diagnostics only (printed, not checked): the error / bound distribution per kind and
      // the worst point with its bound components.
      struct WorstPoint {
        double ratio = -1.0;
        int kind = 0;
        int r = 0;
        std::size_t point = 0;
        double error = 0.0;
        double tolerance = 0.0;
        double curvature_term = 0.0;
        double fp32_term = 0.0;
        double position_term = 0.0;
        double floor_term = 0.0;
        double second_difference_x = 0.0;  // h^2 f'' at the stencil center
        double second_difference_y = 0.0;
      };
      WorstPoint worst_point;
      std::array<std::vector<double>, 2> ratios_by_kind;
      for (int kind = 0; kind < 2; ++kind) {
        for (int r = 0; r < rank; ++r) {
          double scale = 0.0;
          for (std::size_t point = 0; point < count; ++point) {
            scale = std::max(scale, std::abs(direct.psi(kind, r, point)));
          }
          for (std::size_t point = 0; point < count; ++point) {
            const std::size_t stencil = count + 5 * point;
            const double center = direct.psi(kind, r, stencil);
            const double low_x = direct.psi(kind, r, stencil + 1);
            const double high_x = direct.psi(kind, r, stencil + 2);
            const double low_y = direct.psi(kind, r, stencil + 3);
            const double high_y = direct.psi(kind, r, stencil + 4);
            const double slope_x = 0.5 * std::abs(high_x - low_x);  // h |f'|
            const double slope_y = 0.5 * std::abs(high_y - low_y);
            const double largest = std::max({std::abs(direct.psi(kind, r, point)),
                                             std::abs(center),
                                             std::abs(low_x),
                                             std::abs(high_x),
                                             std::abs(low_y),
                                             std::abs(high_y)});
            // Bilinear error <= (h_x^2/8) max|psi_xx| + (h_y^2/8) max|psi_yy| over the cell.
            // On each line the second differences at step h/8 give psi'' at the 7 interior
            // samples; linear extrapolation gives the two ends. (h^2/8) |psi''| = 8 |second
            // difference at step h/8|.
            double cell_curvature[2] = {0.0, 0.0};  // (h^2/8) max |psi''| along ln k, theta
            for (int line = 0; line < 6; ++line) {
              const std::size_t first = static_cast<std::size_t>(6 * kCellSamples) * point +
                                        static_cast<std::size_t>(kCellSamples * line);
              double differences[kCellSamples] = {};
              for (int sample = 1; sample + 1 < kCellSamples; ++sample) {
                const std::size_t at = first + static_cast<std::size_t>(sample);
                differences[sample] = cell.psi(kind, r, at - 1) - 2.0 * cell.psi(kind, r, at) +
                                      cell.psi(kind, r, at + 1);
              }
              differences[0] = 2.0 * differences[1] - differences[2];
              differences[kCellSamples - 1] =
                  2.0 * differences[kCellSamples - 2] - differences[kCellSamples - 3];
              for (const double difference : differences) {
                cell_curvature[line / 3] =
                    std::max(cell_curvature[line / 3], 8.0 * std::abs(difference));
              }
            }
            const double curvature_term =
                kTableCurvatureSafety * (cell_curvature[0] + cell_curvature[1]);
            const double tolerance = curvature_term + kTableFp32 * largest +
                                     kTablePosition * (slope_x + slope_y) + 1e-9 * scale;
            const double error = std::abs(table.psi(kind, r, point) - direct.psi(kind, r, point));
            worst = support::worst_of(worst, error / tolerance);
            ratios_by_kind[static_cast<std::size_t>(kind)].push_back(error / tolerance);
            if (error / tolerance > worst_point.ratio) {
              worst_point = {error / tolerance,
                             kind,
                             r,
                             point,
                             error,
                             tolerance,
                             curvature_term,
                             kTableFp32 * largest,
                             kTablePosition * (slope_x + slope_y),
                             1e-9 * scale,
                             high_x - 2.0 * center + low_x,
                             high_y - 2.0 * center + low_y};
            }
            if (slope_x + slope_y > 0.0) {
              power_ratios.push_back(tolerance / (0.5 * (slope_x + slope_y)));
            }
          }
        }
      }
      for (std::size_t kind = 0; kind < 2; ++kind) {
        std::vector<double>& ratios = ratios_by_kind[kind];
        std::sort(ratios.begin(), ratios.end());
        auto percentile = [&ratios](double fraction) {
          if (ratios.empty()) {
            return std::numeric_limits<double>::quiet_NaN();
          }
          const std::size_t index = std::min(
              ratios.size() - 1,
              static_cast<std::size_t>(fraction * static_cast<double>(ratios.size() - 1) + 0.5));
          return ratios[index];
        };
        log.note(label + "diagnostic: " + (kind == 0 ? "sum" : "difference") +
                 " kind, error / bound over points and terms: median " + format(percentile(0.5)) +
                 ", 90th " + format(percentile(0.9)) + ", 99th " + format(percentile(0.99)) +
                 ", max " + format(percentile(1.0)) + " (" + std::to_string(ratios.size()) +
                 " values)");
      }
      if (worst_point.ratio >= 0.0) {
        const double x = polar[worst_point.point][0];  // ln k
        const double theta = polar[worst_point.point][1];
        const double table_position = (x - log_low) / step_x;  // nodes at integers (assumed)
        const double quadrature_position = (x - log_low) / ((log_high - log_low) / 128.0);
        const int cell_x = std::clamp(static_cast<int>(std::floor(table_position)), 0, 510);
        const double node_x = log_low + cell_x * step_x;
        const double node_theta = std::floor(theta / step_y) * step_y;
        const double center = std::clamp(x, log_low + step_x, log_high - step_x);
        const double quarter_x = 0.25 * step_x;
        const double quarter_y = 0.25 * step_y;
        const double quarter_center = std::clamp(x, log_low + quarter_x, log_high - quarter_x);
        // Probes (Nystrom): 0..4 the +-h stencil, 5..9 the +-h/4 stencil, 10..18 across the
        // table cell in ln k at theta, 19..27 across the cell in theta at ln k, 28..31 the
        // cell's corners (00, 10, 01, 11).
        std::vector<std::array<double, 2>> probes{wavevector(center, theta),
                                                  wavevector(center - step_x, theta),
                                                  wavevector(center + step_x, theta),
                                                  wavevector(center, theta - step_y),
                                                  wavevector(center, theta + step_y),
                                                  wavevector(quarter_center, theta),
                                                  wavevector(quarter_center - quarter_x, theta),
                                                  wavevector(quarter_center + quarter_x, theta),
                                                  wavevector(quarter_center, theta - quarter_y),
                                                  wavevector(quarter_center, theta + quarter_y)};
        for (int sample = 0; sample <= 8; ++sample) {
          probes.push_back(wavevector(node_x + sample * step_x / 8.0, theta));
        }
        for (int sample = 0; sample <= 8; ++sample) {
          probes.push_back(wavevector(x, node_theta + sample * step_y / 8.0));
        }
        probes.push_back(wavevector(node_x, node_theta));
        probes.push_back(wavevector(node_x + step_x, node_theta));
        probes.push_back(wavevector(node_x, node_theta + step_y));
        probes.push_back(wavevector(node_x + step_x, node_theta + step_y));
        lr::Expansion probe;
        if (lr::read_expansion(log, correction, probes, false, stream.get(), probe)) {
          auto at = [&](std::size_t index) {
            return probe.psi(worst_point.kind, worst_point.r, index);
          };
          auto line_deviation = [&](std::size_t first, double& where) {
            double largest = 0.0;
            for (std::size_t sample = 0; sample <= 8; ++sample) {
              const double linear =
                  at(first) + (at(first + 8) - at(first)) * static_cast<double>(sample) / 8.0;
              const double deviation = std::abs(at(first + sample) - linear);
              if (deviation > largest) {
                largest = deviation;
                where = static_cast<double>(sample) / 8.0;
              }
            }
            return largest;
          };
          double where_x = 0.0;
          double where_y = 0.0;
          const double deviation_x = line_deviation(10, where_x);
          const double deviation_y = line_deviation(19, where_y);
          const double tx = (x - node_x) / step_x;
          const double ty = (theta - node_theta) / step_y;
          const double bilinear = (1.0 - tx) * (1.0 - ty) * at(28) + tx * (1.0 - ty) * at(29) +
                                  (1.0 - tx) * ty * at(30) + tx * ty * at(31);
          const double table_value = table.psi(worst_point.kind, worst_point.r, worst_point.point);
          const double direct_value =
              direct.psi(worst_point.kind, worst_point.r, worst_point.point);
          log.note(
              label + "diagnostic: worst point: " + (worst_point.kind == 0 ? "sum" : "difference") +
              " kind, term r " + std::to_string(worst_point.r) + ", k " + format(std::exp(x), 10) +
              " rad/m, theta " + format(theta, 10) + " rad; table position in ln k " +
              format(table_position, 8) + " (step ln(k_hi/k_lo)/511), in theta " +
              format(theta / step_y, 8) + " (step 2 pi/256); position on the 128 log-k " +
              "quadrature cells " + format(quadrature_position, 8) + ", on 64 theta cells " +
              format(theta / (kTwoPi / 64.0), 8));
          log.note(
              label + "diagnostic: worst point: |error| " + format(worst_point.error) + ", bound " +
              format(worst_point.tolerance) + " = curvature " + format(worst_point.curvature_term) +
              " + FP32 values " + format(worst_point.fp32_term) + " + FP32 position " +
              format(worst_point.position_term) + " + floor " + format(worst_point.floor_term) +
              "; table " + format(table_value, 10) + ", Nystrom " + format(direct_value, 10) +
              ", bilinear of the Nystrom cell corners " + format(bilinear, 10) +
              " (table - corner bilinear " + format(table_value - bilinear) +
              ", Nystrom - corner bilinear " + format(direct_value - bilinear) + ")");
          log.note(label + "diagnostic: worst point: second differences in h^2 units: ln k at " +
                   "+-h " + format(at(2) - 2.0 * at(0) + at(1)) + ", at +-h/4 (x16) " +
                   format(16.0 * (at(7) - 2.0 * at(5) + at(6))) + "; theta at +-h " +
                   format(at(4) - 2.0 * at(0) + at(3)) + ", at +-h/4 (x16) " +
                   format(16.0 * (at(9) - 2.0 * at(5) + at(8))) +
                   "; largest deviation from the chord across the table cell: ln k " +
                   format(deviation_x) + " at cell fraction " + format(where_x) + ", theta " +
                   format(deviation_y) + " at cell fraction " + format(where_y));

          // Diagnostics only (printed, not checked): the Nystrom psi at
          // 65 points across two table cells around the worst point, in theta (at its ln k) and
          // in ln k (at its theta), for its term, a neighboring term and theta shifted by one
          // quadrature cell; printed as the deviation from each cell's chord. Then psi at the
          // point from two separate expansion_at calls.
          constexpr int kSamples = 65;  // 32 per table cell
          const double theta_start = node_theta + (ty < 0.5 ? -step_y : 0.0);
          const double x_start =
              std::clamp(node_x + (tx < 0.5 ? -step_x : 0.0), log_low, log_high - 2.0 * step_x);
          const double quadrature_theta = kTwoPi / kQuadratureTheta;
          const double quadrature_x = (log_high - log_low) / kQuadratureLogK;
          std::vector<std::array<double, 2>> lines;  // theta, ln k, shifted theta
          for (int sample = 0; sample < kSamples; ++sample) {
            lines.push_back(wavevector(x, theta_start + sample * step_y / 32.0));
          }
          for (int sample = 0; sample < kSamples; ++sample) {
            lines.push_back(wavevector(x_start + sample * step_x / 32.0, theta));
          }
          for (int sample = 0; sample < kSamples; ++sample) {
            lines.push_back(wavevector(x, theta_start + quadrature_theta + sample * step_y / 32.0));
          }
          const std::vector<std::array<double, 2>> point_only{table_points[worst_point.point]};
          lr::Expansion line_values;
          lr::Expansion first_call;
          lr::Expansion second_call;
          if (lr::read_expansion(log, correction, lines, false, stream.get(), line_values) &&
              lr::read_expansion(log, correction, point_only, false, stream.get(), first_call) &&
              lr::read_expansion(log, correction, point_only, false, stream.get(), second_call)) {
            const int neighbor = worst_point.r > 0 ? worst_point.r - 1 : worst_point.r + 1;
            auto print_line = [&](const std::string& what, int r, std::size_t first) {
              auto value = [&](int sample) {
                return line_values.psi(worst_point.kind,
                                       r,
                                       first + static_cast<std::size_t>(sample));
              };
              std::string text;
              double largest = 0.0;
              for (int sample = 0; sample < kSamples; ++sample) {
                const int cell_start = sample < 32 ? 0 : 32;
                const double fraction = (sample - cell_start) / 32.0;
                const double chord =
                    value(cell_start) + (value(cell_start + 32) - value(cell_start)) * fraction;
                const double deviation = value(sample) - chord;
                largest = std::max(largest, std::abs(deviation));
                text += (sample == 0 ? "" : " ") + format(deviation, 3);
              }
              log.note(label + "diagnostic: " + what + ", term r " + std::to_string(r) +
                       ": psi at the ends " + format(value(0), 10) + ", " + format(value(32), 10) +
                       ", " + format(value(64), 10) + "; largest deviation from the cell chords " +
                       format(largest) + "; deviations at 65 points (32 per table cell): " + text);
            };
            print_line("theta line from table position " + format(theta_start / step_y, 8),
                       worst_point.r,
                       0);
            print_line("ln k line from table position " + format((x_start - log_low) / step_x, 8),
                       worst_point.r,
                       kSamples);
            print_line("theta line (neighboring term)", neighbor, 0);
            print_line("ln k line (neighboring term)", neighbor, kSamples);
            print_line("theta line shifted by one quadrature cell (2 pi/64), from table position " +
                           format((theta_start + quadrature_theta) / step_y, 8),
                       worst_point.r,
                       2 * kSamples);
            // Quadrature nodes (midpoints of 128 log-k and 64 theta cells
            // over the band and (-pi, pi]) that fall within one table step of the lines.
            std::string theta_nodes;
            for (int j = 0; j < kQuadratureTheta; ++j) {
              const double node = -kPi + (j + 0.5) * quadrature_theta;
              for (const double start : {theta_start, theta_start + quadrature_theta}) {
                for (const double wrap : {-kTwoPi, 0.0, kTwoPi}) {
                  const double position = (node + wrap - start) / step_y;
                  if (position >= -1.0 && position <= 3.0) {
                    theta_nodes += " " + format((node + wrap) / step_y, 8);
                  }
                }
              }
            }
            std::string x_nodes;
            for (int i = 0; i < kQuadratureLogK; ++i) {
              const double node = log_low + (i + 0.5) * quadrature_x;
              const double position = (node - x_start) / step_x;
              if (position >= -1.0 && position <= 3.0) {
                x_nodes += " " + format((node - log_low) / step_x, 8);
              }
            }
            log.note(label + "diagnostic: quadrature node positions in table steps near the " +
                     "lines: theta" + (theta_nodes.empty() ? std::string(" none") : theta_nodes) +
                     "; ln k" + (x_nodes.empty() ? std::string(" none") : x_nodes) +
                     "; the theta line spans table positions " + format(theta_start / step_y, 8) +
                     " to " + format(theta_start / step_y + 2.0, 8) + ", the ln k line " +
                     format((x_start - log_low) / step_x, 8) + " to " +
                     format((x_start - log_low) / step_x + 2.0, 8));
            const double first_value = first_call.psi(worst_point.kind, worst_point.r, 0);
            const double second_value = second_call.psi(worst_point.kind, worst_point.r, 0);
            log.note(label + "diagnostic: psi at the worst point, Nystrom call 1 " +
                     format(first_value, 17) + ", call 2 " + format(second_value, 17) +
                     (first_value == second_value ? " (bitwise equal)" : " (DIFFER)") +
                     ", in the batched call " +
                     format(direct.psi(worst_point.kind, worst_point.r, worst_point.point), 17) +
                     ", table " +
                     format(table.psi(worst_point.kind, worst_point.r, worst_point.point), 17));
          }
        }
      }
      log.at_most(label + "table vs Nystrom psi, " + std::to_string(count) +
                      " in-band points, every term (error / bound)",
                  worst,
                  1.0);
      std::nth_element(power_ratios.begin(),
                       power_ratios.begin() + static_cast<std::ptrdiff_t>(power_ratios.size() / 2),
                       power_ratios.end());
      log.at_most(label + "power: median bound / error of a half-cell table displacement",
                  power_ratios.empty() ? std::numeric_limits<double>::infinity()
                                       : power_ratios[power_ratios.size() / 2],
                  kTablePower);
    }
    return log.finish();
  }

}  // namespace low_rank_checks
