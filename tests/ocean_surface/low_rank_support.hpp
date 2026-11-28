// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Helpers for the low-rank second-order checks: the choppy kernels C and the exact
// correction kernels Delta = B - c C, the 1D reading of one mode through the prefiltered cubic
// B-spline (its error factors, its cell-mean power rho(u) and its cell-mean phase gradient
// kappa(u)), the expansion read through LowRankCorrection::expansion_at, an FP64 ordered-pair
// quadratic field gathered on the target lattice, and the FP64 composed surface. No expected
// value comes from the plugin: expansion_at supplies only the rank-R kernel whose truncation the
// tolerances bound.

#pragma once

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "bound_waves_support.hpp"
#include "cascade/cascade_plan.hpp"
#include "second_order/low_rank.hpp"
#include "test_support.hpp"
#include "tile_support.hpp"

namespace ocean_surface_test::low_rank {

  using bound::Complex;
  using bound::FreeMode;

  // ---- Kernels ----

  // C+ = (k_m.k_n)(1/|k_m| + 1/|k_n|)/4: the Eulerian second-order sum kernel of the choppy
  // geometry per unit choppiness (the ordered-pair form of -D.grad eta1); C- = -C+.
  inline double choppy_sum_kernel(double kmx, double kmy, double knx, double kny) {
    const double km = std::hypot(kmx, kmy);
    const double kn = std::hypot(knx, kny);
    if (km == 0.0 || kn == 0.0) {
      return 0.0;
    }
    return 0.25 * (kmx * knx + kmy * kny) * (1.0 / km + 1.0 / kn);
  }

  struct KernelPair {
    double sum = 0.0;
    double difference = 0.0;
  };

  // The scale separation: with r = max(|k_m|, |k_n|) /
  // min(|k_m|, |k_n|), w = 0 for r <= 2, 1 for r >= 4, and s^2 (3 - 2 s) with s = ln(r/2)/ln 2
  // between. Symmetric in (m, n); 0 when either wavevector is zero (C is 0 there anyway).
  inline double scale_separation(double kmx, double kmy, double knx, double kny) {
    const double km = std::hypot(kmx, kmy);
    const double kn = std::hypot(knx, kny);
    if (km == 0.0 || kn == 0.0) {
      return 0.0;
    }
    const double ratio = std::max(km, kn) / std::min(km, kn);
    if (ratio <= 2.0) {
      return 0.0;
    }
    if (ratio >= 4.0) {
      return 1.0;
    }
    const double s = std::log(0.5 * ratio) / std::log(2.0);
    return s * s * (3.0 - 2.0 * s);
  }

  // Delta+- = B+- - [c + (1 - c) w] C+-, exact in FP64, with the
  // derived kernels of bound_waves_support.hpp. unseparated = true gives B+- - c C+-, without
  // the scale separation (used only to show that this kernel fails). w(k, k) = 0, so
  // Delta+(k, k) = (1 - c) k / 2 and Delta-(k, k) = c k / 2 either way.
  inline KernelPair correction_kernels_at(double choppiness,
                                          double kmx,
                                          double kmy,
                                          double knx,
                                          double kny,
                                          bool unseparated = false) {
    const double factor =
        unseparated ? choppiness
                    : choppiness + (1.0 - choppiness) * scale_separation(kmx, kmy, knx, kny);
    const double choppy = choppy_sum_kernel(kmx, kmy, knx, kny);
    return {bound::derived_sum_kernel(kmx, kmy, knx, kny) - factor * choppy,
            bound::derived_difference_kernel(kmx, kmy, knx, kny) + factor * choppy};
  }

  inline KernelPair correction_kernels(double choppiness,
                                       const FreeMode& m,
                                       const FreeMode& n,
                                       bool unseparated = false) {
    return correction_kernels_at(choppiness,
                                 m.kx_rad_m,
                                 m.ky_rad_m,
                                 n.kx_rad_m,
                                 n.ky_rad_m,
                                 unseparated);
  }

  // ---- The 1D reading of one mode through the prefiltered cubic B-spline ----
  //
  // The coefficients of e^(i u x / h) are e^(i u m) / beta(u). Read at x = (m0 + t) h they give
  // e^(i u m0) F(u, t), F(u, t) = sum_{d=-1}^{2} B(t - d) e^(i u d) / beta(u), and d/dx gives
  // e^(i u m0) F'(u, t) / h with F' = sum B'(t - d) e^(i u d) / beta(u).

  inline double cubic_bspline_derivative(double offset) {
    const double distance = std::abs(offset);
    double slope = 0.0;
    if (distance <= 1.0) {
      slope = -2.0 * distance + 1.5 * distance * distance;
    } else if (distance < 2.0) {
      slope = -0.5 * (2.0 - distance) * (2.0 - distance);
    }
    return offset < 0.0 ? -slope : slope;
  }

  inline Complex spline_reading(double phase_rad, double fraction) {
    Complex total{};
    for (int tap = -1; tap <= 2; ++tap) {
      total += bound::cubic_bspline(fraction - tap) * std::polar(1.0, phase_rad * tap);
    }
    return total / bound::spline_node_response(phase_rad);
  }

  inline Complex spline_reading_derivative(double phase_rad, double fraction) {
    Complex total{};
    for (int tap = -1; tap <= 2; ++tap) {
      total += cubic_bspline_derivative(fraction - tap) * std::polar(1.0, phase_rad * tap);
    }
    return total / bound::spline_node_response(phase_rad);
  }

  struct AxisReading {
    double error = 0.0;             // g(u) = 1.01 max_t |F - e^(i u t)|
    double derivative_error = 0.0;  // d(u) = 1.01 max_t |F' - i u e^(i u t)| (per cell)
    double rho = 1.0;               // int_0^1 |F|^2 dt: the cell-mean power, 1 at u = 0
    double kappa = 0.0;             // Im int_0^1 conj(F) F' dt: the cell-mean phase gradient
    // Cell means for the RMS reading error, with d = F - e^(i u t):
    double error_power = 0.0;  // p = int_0^1 |d|^2 dt
    Complex error_carrier{};   // b = int_0^1 d conj(e^(i u t)) dt
    Complex reading_error{};   // c = int_0^1 F conj(d) dt
  };

  // F is a cubic polynomial in t on [0, 1], so |F|^2 (degree 6) and conj(F) F' (degree 5) are
  // integrated exactly by 4-point Gauss-Legendre. The maxima are sampled at 1025 points and
  // raised by 1%, as bound::spline_error_factor does.
  inline AxisReading axis_reading(double phase_rad) {
    AxisReading reading;
    reading.error = bound::spline_error_factor(phase_rad);
    double worst = 0.0;
    for (int sample = 0; sample <= 1024; ++sample) {
      const double fraction = sample / 1024.0;
      worst = std::max(worst,
                       std::abs(spline_reading_derivative(phase_rad, fraction) -
                                Complex{0.0, phase_rad} * std::polar(1.0, phase_rad * fraction)));
    }
    reading.derivative_error = 1.01 * worst;
    constexpr double kNodes[4] = {-0.8611363115940526,
                                  -0.3399810435848563,
                                  0.3399810435848563,
                                  0.8611363115940526};
    constexpr double kWeights[4] = {0.3478548451374538,
                                    0.6521451548625461,
                                    0.6521451548625461,
                                    0.3478548451374538};
    reading.rho = 0.0;
    for (int node = 0; node < 4; ++node) {
      const double fraction = 0.5 * (1.0 + kNodes[node]);
      const Complex value = spline_reading(phase_rad, fraction);
      const Complex slope = spline_reading_derivative(phase_rad, fraction);
      reading.rho += 0.5 * kWeights[node] * std::norm(value);
      reading.kappa += 0.5 * kWeights[node] * (std::conj(value) * slope).imag();
    }
    // d contains e^(i u t), not a polynomial: 4-point Gauss-Legendre on 32 subintervals (the
    // integrands are smooth; the rule's error is far below the small means it resolves).
    constexpr int kPieces = 32;
    for (int piece = 0; piece < kPieces; ++piece) {
      for (int node = 0; node < 4; ++node) {
        const double fraction = (piece + 0.5 * (1.0 + kNodes[node])) / kPieces;
        const double weight = 0.5 * kWeights[node] / kPieces;
        const Complex value = spline_reading(phase_rad, fraction);
        const Complex carrier = std::polar(1.0, phase_rad * fraction);
        const Complex deviation = value - carrier;
        reading.error_power += weight * std::norm(deviation);
        reading.error_carrier += weight * deviation * std::conj(carrier);
        reading.reading_error += weight * value * std::conj(deviation);
      }
    }
    return reading;
  }

  // Per-bin spline quantities on one tile of N points and size L (u = 2 pi index / N, h = L/N).
  class SplineTable {
   public:
    SplineTable(int n, double size_m)
        : n_(n), step_m_(size_m / n), axes_(static_cast<std::size_t>(n / 2 + 1)) {
      for (int index = 0; index <= n / 2; ++index) {
        axes_[static_cast<std::size_t>(index)] = axis_reading(kTwoPi * index / n);
      }
    }

    const AxisReading& axis(int index) const {
      return axes_[static_cast<std::size_t>(std::abs(index))];
    }

    // |G_x G_y - E_x E_y| <= g_x (1 + g_y) + g_y per unit amplitude.
    double value_factor(int i, int j) const {
      return axis(i).error * (1.0 + axis(j).error) + axis(j).error;
    }

    // eps^2 = mean over the cell of |G_x G_y - E_x E_y|^2 per unit amplitude.
    // With G - E = d_x G_y + E_x d_y and independent uniform cell fractions,
    // eps^2 = p_x rho_y + p_y + 2 Re(b_x c_y); a negative index conjugates b and c.
    double value_error_mean_square(int i, int j) const {
      const AxisReading& x = axis(i);
      const AxisReading& y = axis(j);
      const Complex b = i < 0 ? std::conj(x.error_carrier) : x.error_carrier;
      const Complex c = j < 0 ? std::conj(y.reading_error) : y.reading_error;
      return std::max(0.0, x.error_power * y.rho + y.error_power + 2.0 * (b * c).real());
    }

    // |grad(G_x G_y) - i k E_x E_y| per unit amplitude (rad/m), each component bounded by
    // d(u_x)/h (1 + g_y) + |k_x| g_y.
    double gradient_factor(int i, int j) const {
      const double dk = kTwoPi / (n_ * step_m_);
      const double ex = axis(i).derivative_error / step_m_ * (1.0 + axis(j).error) +
                        std::abs(i) * dk * axis(j).error;
      const double ey = axis(j).derivative_error / step_m_ * (1.0 + axis(i).error) +
                        std::abs(j) * dk * axis(i).error;
      return std::hypot(ex, ey);
    }

    // rho_m = rho(u_x) rho(u_y): the cell mean of |reading|^2.
    double rho(int i, int j) const { return axis(i).rho * axis(j).rho; }

    // w_m = (k^_x kappa(u_x) rho(u_y) + k^_y kappa(u_y) rho(u_x)) / h (rad/m): the period mean
    // of -Im(conj(R) k^.grad R) for the reading R of e^(i k.a). It is |k| without splines.
    double phase_gradient(int i, int j) const {
      const double norm = std::hypot(static_cast<double>(i), static_cast<double>(j));
      if (norm == 0.0) {
        return 0.0;
      }
      return (std::abs(i) * axis(i).kappa * axis(j).rho +
              std::abs(j) * axis(j).kappa * axis(i).rho) /
             (norm * step_m_);
    }

    // 1 - H(u_x) H(u_y), H = sinc^4(u / 2 pi) / beta(u).
    double transfer_loss(int i, int j) const {
      return 1.0 -
             bound::spline_transfer(kTwoPi * i / n_) * bound::spline_transfer(kTwoPi * j / n_);
    }

   private:
    int n_;
    double step_m_;
    std::vector<AxisReading> axes_;
  };

  // ---- The expansion through LowRankCorrection::expansion_at ----

  struct Expansion {
    int rank = 0;
    std::size_t points = 0;
    std::vector<double> eigenvalues[2];  // [kind][r]: 0 sum (lambda+), 1 difference (lambda-)
    std::vector<double> values;          // [kind][r][point]

    double psi(int kind, int r, std::size_t point) const {
      return values[(static_cast<std::size_t>(kind) * static_cast<std::size_t>(rank) +
                     static_cast<std::size_t>(r)) *
                        points +
                    point];
    }

    // Delta_R(kind)(p, q) = sum_r lambda_r psi_r(p) psi_r(q).
    double kernel(int kind, std::size_t p, std::size_t q) const {
      double total = 0.0;
      for (int r = 0; r < rank; ++r) {
        total += eigenvalues[kind][static_cast<std::size_t>(r)] * psi(kind, r, p) * psi(kind, r, q);
      }
      return total;
    }
  };

  inline bool read_expansion(CheckLog& log,
                             const curf::ocean_surface::LowRankCorrection& correction,
                             const std::vector<std::array<double, 2>>& wavevectors,
                             bool table,
                             cudaStream_t stream,
                             Expansion& expansion) {
    const curf::ocean_surface::LowRankDiagnostics& diagnostics = correction.diagnostics();
    expansion.rank = diagnostics.rank;
    expansion.points = wavevectors.size();
    expansion.eigenvalues[0] = diagnostics.sum_eigenvalues;
    expansion.eigenvalues[1] = diagnostics.difference_eigenvalues;
    if (!quiet_status_ok(log,
                         table ? "expansion_at (table)" : "expansion_at (Nystrom)",
                         correction.expansion_at(wavevectors, table, expansion.values, stream))) {
      return false;
    }
    const std::size_t expected = 2u * static_cast<std::size_t>(expansion.rank) * wavevectors.size();
    if (expansion.values.size() != expected ||
        expansion.eigenvalues[0].size() != static_cast<std::size_t>(expansion.rank) ||
        expansion.eigenvalues[1].size() != static_cast<std::size_t>(expansion.rank)) {
      log.is_true(
          "expansion_at output is [2][rank][points] and rank eigenvalues per kind",
          false,
          std::to_string(expansion.values.size()) + " values for " + std::to_string(expected));
      return false;
    }
    return true;
  }

  inline std::vector<std::array<double, 2>> wavevectors_of(const std::vector<FreeMode>& modes) {
    std::vector<std::array<double, 2>> wavevectors;
    wavevectors.reserve(modes.size());
    for (const FreeMode& mode : modes) {
      wavevectors.push_back({mode.kx_rad_m, mode.ky_rad_m});
    }
    return wavevectors;
  }

  // ---- An ordered-pair quadratic field on the target lattice (FP64) ----
  //
  // f(x) = Re sum_m sum_n [K+(m, n) A_m A_n e^(i (k_m + k_n).x) + K-(m, n) A_m conj(A_n)
  // e^(i (k_m - k_n).x)] over every ordered pair of the modes, m = n included, gathered as
  // f = Re sum_q S(q) e^(i q.x) with q = (i, j) dk on one tile's lattice. The kernels are
  // symmetric in (m, n).
  class QuadraticField {
   public:
    // kernels(m, n) returns the KernelPair of modes m and n (indices into modes).
    template <typename Kernels>
    void build(const std::vector<FreeMode>& modes,
               const std::vector<Complex>& amplitudes,
               double bin_rad_m,
               Kernels kernels) {
      bin_rad_m_ = bin_rad_m;
      int largest = 0;
      for (const FreeMode& mode : modes) {
        largest = std::max({largest, std::abs(mode.i), std::abs(mode.j)});
      }
      half_width_ = 2 * largest;
      const std::size_t side = static_cast<std::size_t>(2 * half_width_ + 1);
      spectrum_.assign(side * side, Complex{});
      for (std::size_t m = 0; m < modes.size(); ++m) {
        const FreeMode& first = modes[m];
        for (std::size_t n = m; n < modes.size(); ++n) {
          const FreeMode& second = modes[n];
          const KernelPair kernel = kernels(m, n);
          if (m == n) {
            spectrum_[offset(2 * first.i, 2 * first.j)] +=
                kernel.sum * amplitudes[m] * amplitudes[m];
            spectrum_[offset(0, 0)] += kernel.difference * std::norm(amplitudes[m]);
            continue;
          }
          spectrum_[offset(first.i + second.i, first.j + second.j)] +=
              2.0 * kernel.sum * amplitudes[m] * amplitudes[n];
          spectrum_[offset(first.i - second.i, first.j - second.j)] +=
              kernel.difference * amplitudes[m] * std::conj(amplitudes[n]);
          spectrum_[offset(second.i - first.i, second.j - first.j)] +=
              kernel.difference * amplitudes[n] * std::conj(amplitudes[m]);
        }
      }
      targets_.clear();
      for (int j = -half_width_; j <= half_width_; ++j) {
        for (int i = -half_width_; i <= half_width_; ++i) {
          const Complex value = spectrum_[offset(i, j)];
          if (value != Complex{}) {
            targets_.push_back({i, j, value});
          }
        }
      }
    }

    // f and grad f at a scene position (direct sum over the targets, separable phases).
    void evaluate(double x_m, double y_m, double& value, std::array<double, 2>& gradient) const {
      const std::size_t side = static_cast<std::size_t>(2 * half_width_ + 1);
      phase_x_.resize(side);
      phase_y_.resize(side);
      for (int index = -half_width_; index <= half_width_; ++index) {
        phase_x_[static_cast<std::size_t>(index + half_width_)] =
            std::polar(1.0, bin_rad_m_ * index * x_m);
        phase_y_[static_cast<std::size_t>(index + half_width_)] =
            std::polar(1.0, bin_rad_m_ * index * y_m);
      }
      double total = 0.0;
      double total_x = 0.0;
      double total_y = 0.0;
      for (const bound::SpectralEntry& target : targets_) {
        const Complex term = target.coefficient *
                             phase_x_[static_cast<std::size_t>(target.i + half_width_)] *
                             phase_y_[static_cast<std::size_t>(target.j + half_width_)];
        total += term.real();
        total_x -= target.i * term.imag();
        total_y -= target.j * term.imag();
      }
      value = total;
      gradient = {bin_rad_m_ * total_x, bin_rad_m_ * total_y};
    }

    double value(double x_m, double y_m) const {
      double total = 0.0;
      std::array<double, 2> unused{};
      evaluate(x_m, y_m, total, unused);
      return total;
    }

    // The period mean Re S(0).
    double mean() const { return spectrum_[offset(0, 0)].real(); }

    // Period mean of (f - mean)^2 and of |grad f|^2 (Parseval, c_q = (S(q) + conj S(-q)) / 2).
    double variance() const {
      return weighted_power([](double) { return 1.0; }, true);
    }
    double gradient_power() const {
      return weighted_power([](double q_squared) { return q_squared; }, false);
    }

    // sum |S(q)| |q|^p over the targets: L1 bounds of f (p = 0) and its derivatives.
    double l1(int power) const {
      double total = 0.0;
      for (const bound::SpectralEntry& target : targets_) {
        const double q =
            bin_rad_m_ * std::hypot(static_cast<double>(target.i), static_cast<double>(target.j));
        total += std::abs(target.coefficient) * std::pow(q, power);
      }
      return total;
    }

    const std::vector<bound::SpectralEntry>& targets() const { return targets_; }

    // The period mean of f g for another field on the same lattice:
    // (1/2) Re sum_q [S_f(q) conj(S_g(q)) + S_f(q) S_g(-q)].
    double product_mean(const QuadraticField& other) const {
      double total = 0.0;
      const int width = std::min(half_width_, other.half_width_);
      for (int j = -width; j <= width; ++j) {
        for (int i = -width; i <= width; ++i) {
          const Complex first = spectrum_[offset(i, j)];
          total += 0.5 * (first * std::conj(other.spectrum_[other.offset(i, j)]) +
                          first * other.spectrum_[other.offset(-i, -j)])
                             .real();
        }
      }
      return total;
    }

   private:
    std::size_t offset(int i, int j) const {
      const std::size_t side = static_cast<std::size_t>(2 * half_width_ + 1);
      return static_cast<std::size_t>(j + half_width_) * side +
             static_cast<std::size_t>(i + half_width_);
    }

    template <typename Weight>
    double weighted_power(Weight weight, bool skip_zero) const {
      double total = 0.0;
      for (int j = -half_width_; j <= half_width_; ++j) {
        for (int i = -half_width_; i <= half_width_; ++i) {
          if (skip_zero && i == 0 && j == 0) {
            continue;
          }
          const Complex coefficient =
              0.5 * (spectrum_[offset(i, j)] + std::conj(spectrum_[offset(-i, -j)]));
          const double q_squared = (i * i + j * j) * bin_rad_m_ * bin_rad_m_;
          total += weight(q_squared) * std::norm(coefficient);
        }
      }
      return total;
    }

    double bin_rad_m_ = 0.0;
    int half_width_ = 0;
    std::vector<Complex> spectrum_;
    std::vector<bound::SpectralEntry> targets_;
    mutable std::vector<Complex> phase_x_;
    mutable std::vector<Complex> phase_y_;
  };

  // A_m(t) for every mode (bound::amplitude_at: Omega t in FP64, reduced mod 2 pi).
  inline std::vector<Complex> amplitudes_at(const std::vector<FreeMode>& modes,
                                            const double current_mps[2],
                                            double t_s) {
    std::vector<Complex> amplitudes;
    amplitudes.reserve(modes.size());
    for (const FreeMode& mode : modes) {
      amplitudes.push_back(bound::amplitude_at(mode, current_mps, t_s));
    }
    return amplitudes;
  }

  // ---- The composed surface in FP64 ----

  struct ComposedValues {
    double z = 0.0;  // mean + eta1 + f + offset at the label
    double slope_x = 0.0;
    double slope_y = 0.0;
    double label_x = 0.0;
    double label_y = 0.0;
    double residual_m = 0.0;
    double jacobian = 1.0;
    double displacement_gradient_norm = 0.0;  // Frobenius norm of c dD/da
    double label_gradient_x = 0.0;            // grad_a z
    double label_gradient_y = 0.0;
    bound::LinearValues linear;
    double correction = 0.0;  // f at the label
    std::array<double, 2> correction_gradient{0.0, 0.0};
  };

  // The label from Newton to 1e-12 m on a + c D(a) = x over the exact modal sums
  // (bound::eulerian_exact with no second order), then z = mean + eta1 + f + offset and
  // slope = (I + c dD)^-1 (grad eta1 + grad f).
  inline ComposedValues composed_exact(const bound::LinearSea& sea,
                                       const QuadraticField& correction,
                                       double offset_m,
                                       double choppiness,
                                       double mean_level_m,
                                       double x_m,
                                       double y_m) {
    const bound::EulerianValues first =
        bound::eulerian_exact(sea, nullptr, nullptr, choppiness, 0.0, 0.0, x_m, y_m);
    ComposedValues values;
    values.label_x = first.label_x;
    values.label_y = first.label_y;
    values.residual_m = first.residual_m;
    values.jacobian = first.jacobian;
    values.displacement_gradient_norm = first.displacement_gradient_norm;
    values.linear = first.linear;
    correction.evaluate(first.label_x,
                        first.label_y,
                        values.correction,
                        values.correction_gradient);
    values.z = mean_level_m + first.linear.eta + values.correction + offset_m;
    values.label_gradient_x = first.linear.eta_x + values.correction_gradient[0];
    values.label_gradient_y = first.linear.eta_y + values.correction_gradient[1];
    const double a11 = 1.0 + choppiness * first.linear.d_xx;
    const double a22 = 1.0 + choppiness * first.linear.d_yy;
    const double a12 = choppiness * first.linear.d_xy;
    values.slope_x =
        (a22 * values.label_gradient_x - a12 * values.label_gradient_y) / values.jacobian;
    values.slope_y =
        (a11 * values.label_gradient_y - a12 * values.label_gradient_x) / values.jacobian;
    return values;
  }

  // ---- The terms Z_r (kind 0) or Y_r (kind 1) at a label ----

  // Z_r(a) = sum_m psi_r(k_m) A_m e^(i k_m.a) and its gradient, every r (exact, FP64). The
  // expansion's points 0..M-1 are the modes in order.
  struct TermValues {
    std::vector<Complex> value;
    std::vector<std::array<Complex, 2>> gradient;
  };

  inline void term_values(const Expansion& expansion,
                          int kind,
                          const std::vector<FreeMode>& modes,
                          const std::vector<Complex>& amplitudes,
                          double ax_m,
                          double ay_m,
                          TermValues& terms) {
    const std::size_t rank = static_cast<std::size_t>(expansion.rank);
    terms.value.assign(rank, Complex{});
    terms.gradient.assign(rank, {Complex{}, Complex{}});
    for (std::size_t m = 0; m < modes.size(); ++m) {
      const Complex term =
          amplitudes[m] * std::polar(1.0, modes[m].kx_rad_m * ax_m + modes[m].ky_rad_m * ay_m);
      const Complex term_x = Complex{0.0, modes[m].kx_rad_m} * term;
      const Complex term_y = Complex{0.0, modes[m].ky_rad_m} * term;
      for (std::size_t r = 0; r < rank; ++r) {
        const double psi = expansion.psi(kind, static_cast<int>(r), m);
        terms.value[r] += psi * term;
        terms.gradient[r][0] += psi * term_x;
        terms.gradient[r][1] += psi * term_y;
      }
    }
  }

  // Per-term bounds of reading Z_r through splines in FP32:
  //   value:    sum_m |psi_r||A_m| g_m + fp32 * rms(Z_r),
  //   gradient: sum_m |psi_r||A_m| e_m + fp32 * rms(grad Z_r),
  // with g_m and e_m the value and gradient factors of SplineTable.
  struct TermBounds {
    std::vector<double> value;
    std::vector<double> gradient;
  };

  inline TermBounds term_bounds(const Expansion& expansion,
                                int kind,
                                const std::vector<FreeMode>& modes,
                                const SplineTable& spline,
                                double fp32_relative) {
    const std::size_t rank = static_cast<std::size_t>(expansion.rank);
    TermBounds bounds;
    bounds.value.assign(rank, 0.0);
    bounds.gradient.assign(rank, 0.0);
    std::vector<double> power(rank, 0.0);
    std::vector<double> gradient_power(rank, 0.0);
    for (std::size_t m = 0; m < modes.size(); ++m) {
      const double amplitude = std::abs(modes[m].amplitude_m);
      const double k_squared =
          modes[m].kx_rad_m * modes[m].kx_rad_m + modes[m].ky_rad_m * modes[m].ky_rad_m;
      const double value_factor = spline.value_factor(modes[m].i, modes[m].j);
      const double gradient_factor = spline.gradient_factor(modes[m].i, modes[m].j);
      for (std::size_t r = 0; r < rank; ++r) {
        const double weight = std::abs(expansion.psi(kind, static_cast<int>(r), m)) * amplitude;
        bounds.value[r] += weight * value_factor;
        bounds.gradient[r] += weight * gradient_factor;
        power[r] += weight * weight;
        gradient_power[r] += weight * weight * k_squared;
      }
    }
    for (std::size_t r = 0; r < rank; ++r) {
      bounds.value[r] += fp32_relative * std::sqrt(power[r]);
      bounds.gradient[r] += fp32_relative * std::sqrt(gradient_power[r]);
    }
    return bounds;
  }

  // RMS reading errors of each term at a uniformly random cell position:
  //   value: sqrt(sum_m psi_r^2 |A_m|^2 eps_m^2) + fp32 * rms(Z_r),
  // distinct modes being uncorrelated over random cells. The gradient entries are zero (not
  // used).
  inline TermBounds term_rms_errors(const Expansion& expansion,
                                    int kind,
                                    const std::vector<FreeMode>& modes,
                                    const SplineTable& spline,
                                    double fp32_relative) {
    const std::size_t rank = static_cast<std::size_t>(expansion.rank);
    TermBounds errors;
    errors.value.assign(rank, 0.0);
    errors.gradient.assign(rank, 0.0);
    std::vector<double> power(rank, 0.0);
    for (std::size_t m = 0; m < modes.size(); ++m) {
      const double mode_power = std::norm(modes[m].amplitude_m);
      const double mean_square = spline.value_error_mean_square(modes[m].i, modes[m].j);
      for (std::size_t r = 0; r < rank; ++r) {
        const double psi = expansion.psi(kind, static_cast<int>(r), m);
        errors.value[r] += psi * psi * mode_power * mean_square;
        power[r] += psi * psi * mode_power;
      }
    }
    for (std::size_t r = 0; r < rank; ++r) {
      errors.value[r] = std::sqrt(errors.value[r]) + fp32_relative * std::sqrt(power[r]);
    }
    return errors;
  }

  // Error bounds of the correction at a label from the term bounds: for each term
  // |lambda| (2 |Z| e + e^2) for the value and 2 |lambda| ((|Z| + e) e' + e |grad Z|) for the
  // gradient, plus FP32 rounding of the term sums (sum_rounding times sum |lambda| |Z|^2).
  struct CorrectionError {
    double value = 0.0;
    double gradient = 0.0;
  };

  inline CorrectionError correction_error(const Expansion& expansion,
                                          const TermValues terms[2],
                                          const TermBounds bounds[2],
                                          double sum_rounding) {
    CorrectionError error;
    for (int kind = 0; kind < 2; ++kind) {
      for (int r = 0; r < expansion.rank; ++r) {
        const std::size_t index = static_cast<std::size_t>(r);
        const double lambda = std::abs(expansion.eigenvalues[kind][index]);
        const double value = std::abs(terms[kind].value[index]);
        const double gradient = std::hypot(std::abs(terms[kind].gradient[index][0]),
                                           std::abs(terms[kind].gradient[index][1]));
        const double e = bounds[kind].value[index];
        const double e_gradient = bounds[kind].gradient[index];
        error.value += lambda * (2.0 * value * e + e * e + sum_rounding * value * value);
        error.gradient +=
            2.0 * lambda *
            ((value + e) * e_gradient + e * gradient + sum_rounding * value * gradient);
      }
    }
    return error;
  }

}  // namespace ocean_surface_test::low_rank
