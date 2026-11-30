// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Host FP64 references of the Kelvin checks. Independent numerics written for the tests, from
// the formulas of docs/explanation/simulation/physics/wake.md; never from wake code:
// - the closed-form Kochin function of the parabolic Wigley hull, whole or truncated at a
//   transom, with the transom step as an exact sheet and its cos^2 closure in closed form;
// - Michell's wave resistance (lambda form) and the band-limit diagnostic f_drop;
// - the steady far field (residue part) and its gradient;
// - the straight-track memory integral of the six sea fields for a finite history, as a
//   periodized Fourier sum with the time integral in closed form (no time step);
// - FFT wrappers for the free-wave energy (the shared FP64 host FFT) and small least-squares fits;
// - the wake study's stored values the checks compare with, with their provenance.
// Validated by wake.kelvin.reference (kelvin_reference_test.cpp) before any GPU check uses them.

#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstdint>
#include <curf_internal/fft.hpp>
#include <functional>
#include <limits>
#include <numbers>
#include <thread>
#include <utility>
#include <vector>

namespace wake_kelvin {

  using cplx = std::complex<double>;
  inline constexpr double kPi = std::numbers::pi;
  inline constexpr double kG = 9.80665;                   // curf::kStandardGravity
  inline constexpr double kRho = 1025.0;                  // kg m^-3
  inline constexpr double kBreakingK = 2.0 * kPi / 0.15;  // K_u, the f_drop upper cut
  inline constexpr double kCuspDeg = 19.471220634490692;  // arctan(1 / (2 sqrt 2))
  inline constexpr cplx kI{0.0, 1.0};

  inline double k0_of(double U) { return kG / (U * U); }
  inline double closure_length(double U) { return U > 0.0 ? 0.5 * kPi * U * U / kG : 0.0; }

  // ---- The parabolic Wigley hull, whole or truncated at a transom ----

  // Y(x, z) = (B/2)(1 - (x/a)^2)(1 - (z/T)^2) with a = L/2, for x in [x_aft, x_fore], z in
  // [-T, 0]. A truncated hull (x_aft > -a) has a transom at x_aft.
  struct Wigley {
    double L = 100.0;  // parent length, m
    double B = 10.0;
    double T = 6.25;
    double x_aft = -50.0;
    double x_fore = 50.0;

    static Wigley parabolic(double length) {
      return {length, 0.1 * length, 0.0625 * length, -0.5 * length, 0.5 * length};
    }
    static Wigley truncated(double length, double x_transom) {
      Wigley hull = parabolic(length);
      hull.x_aft = x_transom;
      return hull;
    }
    double a() const { return 0.5 * L; }
    bool has_transom() const { return x_aft > -a() + 1e-12; }
    double waterline_length() const { return x_fore - x_aft; }
    double half_breadth(double x, double z) const {
      if (x < x_aft || x > x_fore || z < -T || z > 0.0) return 0.0;
      const double X = x / a(), Z = z / T;
      return std::max(0.0, 0.5 * B * (1.0 - X * X) * (1.0 - Z * Z));
    }
    // The transom's waterline half-breadth factor: Y(x_aft+, z) = transom_y0() (1 - (z/T)^2).
    double transom_y0() const {
      if (!has_transom()) return 0.0;
      const double X = x_aft / a();
      return 0.5 * B * (1.0 - X * X);
    }
  };

  // Z(kappa) = int_{-T}^{0} (1 - (z/T)^2) exp(kappa z) dz.
  inline double depth_factor(double kappa, double T) {
    const double u = kappa * T;
    if (u < 0.5) {  // series: T sum (-u)^n / n! * 2 / ((n + 1)(n + 3))
      double term = 1.0, sum = 0.0;
      for (int n = 0; n < 40; ++n) {
        sum += term * 2.0 / ((n + 1.0) * (n + 3.0));
        term *= -u / (n + 1.0);
      }
      return T * sum;
    }
    const double e = std::exp(-u);
    return T * (1.0 / u - 2.0 / (u * u * u) + e * (2.0 / (u * u) + 2.0 / (u * u * u)));
  }

  // int_{x0}^{x1} x exp(-i q x) dx.
  inline cplx moment_transform(double q, double x0, double x1) {
    const double scale = std::max(std::abs(x0), std::abs(x1));
    if (std::abs(q) * scale < 1e-4) {  // series to q^2
      const auto power = [&](int n) { return (std::pow(x1, n) - std::pow(x0, n)) / n; };
      return power(2) - kI * q * power(3) - 0.5 * q * q * power(4);
    }
    const auto antiderivative = [&](double x) {
      return std::exp(-kI * q * x) * (kI * x / q + 1.0 / (q * q));
    };
    return antiderivative(x1) - antiderivative(x0);
  }

  // The x-transform of an aft-facing step of unit strength at x_m: exp(-i q x_m) for an
  // instant closure (ell = 0), else the cos^2 closure of length ell behind it:
  // exp(-i q x_m) (pi^2 / 2)(1 + exp(i q ell)) / (pi^2 - (q ell)^2).
  inline cplx step_transform(double q, double x_m, double ell) {
    const cplx shift = std::exp(-kI * q * x_m);
    if (ell <= 0.0) return shift;
    const double s = q * ell;
    const double gap = kPi * kPi - s * s;
    if (std::abs(gap) < 1e-6) return shift * (s > 0.0 ? kI : -kI) * (0.25 * kPi);  // the limit
    return shift * (0.5 * kPi * kPi) * (1.0 + std::exp(kI * s)) / gap;
  }

  // H(kappa, q) = sum_p m_p exp(kappa z_p) exp(-i q x_p), m = (U / 2 pi) dY/dx,
  // continuous: the smooth part, plus the transom step with closure length ell.
  inline cplx kochin(const Wigley& hull, double kappa, double q, double U, double ell) {
    const double a = hull.a();
    cplx x_part = (-hull.B / (a * a)) * moment_transform(q, hull.x_aft, hull.x_fore);
    if (hull.has_transom()) x_part += hull.transom_y0() * step_transform(q, hull.x_aft, ell);
    return (U / (2.0 * kPi)) * depth_factor(kappa, hull.T) * x_part;
  }

  // ---- Michell's resistance and f_drop (lambda = sec(theta) = cosh(v)) ----

  struct BandIntegral {
    double value = 0.0;
  };

  // int_0^{v_max} cosh(v)^p |H(lambda^2 k0, lambda k0)|^2 dv by the trapezoid rule.
  inline double lambda_integral(const Wigley& hull,
                                double U,
                                double ell,
                                double v_lo,
                                double v_hi,
                                int power,
                                int nodes) {
    if (!(v_hi > v_lo)) return 0.0;
    const double k0 = k0_of(U);
    const double h = (v_hi - v_lo) / (nodes - 1);
    double sum = 0.0;
    for (int n = 0; n < nodes; ++n) {
      const double v = v_lo + h * n;
      const double lambda = std::cosh(v);
      const double value = std::pow(lambda, power) *
                           std::norm(kochin(hull, lambda * lambda * k0, lambda * k0, U, ell));
      sum += (n == 0 || n == nodes - 1) ? 0.5 * value : value;
    }
    return sum * h;
  }

  inline double v_of_band(double k_band, double k0) {
    if (!std::isfinite(k_band)) return std::acosh(4000.0);  // tail below 1e-7
    const double lambda = std::sqrt(k_band / k0);
    return lambda > 1.0 ? std::acosh(lambda) : 0.0;
  }

  // R = 16 pi rho k0^2 int_1^{lambda_b} lambda^2 |H|^2 / sqrt(lambda^2 - 1) d lambda over the
  // components with K = lambda^2 k0 < k_band (Michell's integral).
  inline double michell_resistance(const Wigley& hull,
                                   double U,
                                   double k_band,
                                   bool closure,
                                   int nodes = 0) {
    const double k0 = k0_of(U);
    const double v_hi = v_of_band(k_band, k0);
    if (nodes <= 0) nodes = std::isfinite(k_band) ? 40001 : 200001;
    const double ell = closure ? closure_length(U) : 0.0;
    return 16.0 * kPi * kRho * k0 * k0 * lambda_integral(hull, U, ell, 0.0, v_hi, 2, nodes);
  }

  // f_drop(k) = int_{K >= k, K < K_u} S d theta / int_{K < K_u} S d theta, S = |A|^2 cos^3 K^2,
  // i.e. the weight lambda^6 |H|^2 dv (the band limit).
  inline double f_drop(const Wigley& hull,
                       double U,
                       double k,
                       bool closure = true,
                       int nodes = 40001) {
    const double k0 = k0_of(U);
    const double ell = closure ? closure_length(U) : 0.0;
    const double v_u = v_of_band(kBreakingK, k0);
    const double v_k = std::min(v_of_band(k, k0), v_u);
    const double total = lambda_integral(hull, U, ell, 0.0, v_u, 6, nodes);
    if (!(total > 0.0)) return 0.0;
    return lambda_integral(hull, U, ell, v_k, v_u, 6, nodes) / total;
  }

  // ---- The steady far field (residue part) ----

  // eta_far(X, y) = -(4 k0 / U) Re int sec^3(theta) H(K, K cos theta) exp(i K (X cos + y sin)) d
  // theta over |theta| < theta_b (K < k_band), X along the heading from the body origin, y to port.
  class FarField {
   public:
    FarField(const Wigley& hull, double U, double k_band, double r_max, bool closure = true) {
      const double k0 = k0_of(U);
      const double theta_b = std::isfinite(k_band) && k_band > k0
                                 ? std::acos(std::sqrt(k0 / k_band))
                                 : 0.5 * kPi - 1e-3;
      // Gauss-Legendre panels of equal phase variation (<= pi/2 each) at radius r_max.
      const int fine = 20001;
      std::vector<double> cumulative(fine, 0.0), grid(fine);
      for (int n = 0; n < fine; ++n) grid[n] = theta_b * n / (fine - 1);
      const auto rate = [&](double theta) {
        const double c = std::cos(theta);
        return k0 / (c * c) * r_max * (1.0 + 2.0 * std::tan(theta)) + 1.0;
      };
      for (int n = 1; n < fine; ++n)
        cumulative[n] =
            cumulative[n - 1] + 0.5 * (rate(grid[n]) + rate(grid[n - 1])) * (grid[n] - grid[n - 1]);
      const int panels = std::max(32, static_cast<int>(std::ceil(cumulative.back() / (0.5 * kPi))));
      std::vector<double> edges(panels + 1);
      for (int p = 0; p <= panels; ++p) {
        const double target = cumulative.back() * p / panels;
        const auto it = std::lower_bound(cumulative.begin(), cumulative.end(), target);
        const std::size_t j =
            std::min<std::size_t>(fine - 1, static_cast<std::size_t>(it - cumulative.begin()));
        if (j == 0) {
          edges[p] = 0.0;
        } else {
          const double f =
              (target - cumulative[j - 1]) / std::max(1e-300, cumulative[j] - cumulative[j - 1]);
          edges[p] = grid[j - 1] + f * (grid[j] - grid[j - 1]);
        }
      }
      edges.back() = theta_b;
      static const double x16[8] = {0.0950125098376374,
                                    0.2816035507792589,
                                    0.4580167776572274,
                                    0.6178762444026438,
                                    0.7554044083550030,
                                    0.8656312023878318,
                                    0.9445750230732326,
                                    0.9894009349916499};
      static const double w16[8] = {0.1894506104550685,
                                    0.1826034150449236,
                                    0.1691565193950025,
                                    0.1495959888165767,
                                    0.1246289712555339,
                                    0.0951585116824928,
                                    0.0622535239386479,
                                    0.0271524594117541};
      const double ell = closure ? closure_length(U) : 0.0;
      for (int p = 0; p < panels; ++p) {
        const double mid = 0.5 * (edges[p] + edges[p + 1]), half = 0.5 * (edges[p + 1] - edges[p]);
        for (int g = 0; g < 8; ++g)
          for (int sign : {-1, 1}) {
            const double t = mid + sign * half * x16[g];
            for (int side : {-1, 1}) {  // theta and -theta
              const double theta = side * t;
              const double c = std::cos(theta), K = k0 / (c * c);
              const cplx A = -(4.0 * k0 / U) / (c * c * c) * kochin(hull, K, K * c, U, ell);
              nodes_.push_back({K * c, K * std::sin(theta), A * (half * w16[g])});
            }
          }
      }
    }

    // eta, d eta / dX, d eta / dy at (X, y).
    std::array<double, 3> at(double X, double y) const {
      cplx e = 0.0, ex = 0.0, ey = 0.0;
      for (const Node& node : nodes_) {
        const cplx term = node.weighted * std::exp(kI * (node.kx * X + node.ky * y));
        e += term;
        ex += kI * node.kx * term;
        ey += kI * node.ky * term;
      }
      return {e.real(), ex.real(), ey.real()};
    }

   private:
    struct Node {
      double kx, ky;
      cplx weighted;
    };
    std::vector<Node> nodes_;
  };

  // ---- The straight-track memory integral for a finite history ----

  // One ship on a straight track at constant speed through water U and heading psi since
  // the emission start t - T; body origin at (x, y) at the evaluation time t (water frame at t).
  struct StraightShip {
    Wigley hull;
    double U = 0.0;
    double heading_rad = 0.0;
    double x_m = 0.0;
    double y_m = 0.0;
    bool closure = true;
  };

  // The Kelvin fields at a point (water-relative velocities; label space = Eulerian here).
  struct KelvinFields {
    double eta = 0, sx = 0, sy = 0;             // elevation, slope
    double u = 0, v = 0, w = 0;                 // orbital velocity
    double dx = 0, dy = 0;                      // horizontal displacement
    double dxx = 0, dxy = 0, dyx = 0, dyy = 0;  // d D_i / d x_j
    double div = 0;                             // horizontal velocity divergence
    double jacobian() const { return (1.0 + dxx) * (1.0 + dyy) - dxy * dyx; }
  };

  // Every field is (1/pi) int d^2k exp(i k.x) G(k) [kernel], G = sum_ships exp(-i k.p) H(|k|, k.e),
  // with C = int_0^T cos(w s) e^{i b s} ds, S the sin form, E0 = int_0^T e^{i b s} ds, b = U k.e:
  //   eta -C;  phi (w/|k|) S;  w = -1 + w S (Rankine term at t plus memory);  D (i k/|k|)(E0 - C);
  //   div -|k| w S; slopes, u, v and dD/dx by i k. Riemann sum on a periodic k-grid of period P:
  //   exact for the periodized field (Poisson summation), so P must exceed the field's extent.
  class FourierReference {
   public:
    FourierReference(std::vector<StraightShip> ships,
                     double k_max,
                     double history_s,
                     double period_m)
        : dk_(2.0 * kPi / period_m) {
      const int m = static_cast<int>(std::floor(k_max / dk_));
      half_ = m;
      const double T = history_s;
      const auto E = [T](double a) -> cplx {
        const double x = a * T;
        if (std::abs(x) < 1e-6) return T * (1.0 + 0.5 * kI * x);
        return (std::exp(kI * x) - 1.0) / (kI * a);
      };
      for (int iy = -m; iy <= m; ++iy) {
        for (int ix = -m; ix <= m; ++ix) {
          const double kx = ix * dk_, ky = iy * dk_;
          const double kappa = std::hypot(kx, ky);
          if (kappa <= 0.0 || kappa >= k_max) continue;
          const double omega = std::sqrt(kG * kappa);
          Coefficient c{ix, iy, 0, 0, 0, 0, 0, 0};
          for (const StraightShip& ship : ships) {
            const double ce = std::cos(ship.heading_rad), se = std::sin(ship.heading_rad);
            const double q = kx * ce + ky * se;
            const double beta = ship.U * q;
            const cplx G =
                std::exp(-kI * (kx * ship.x_m + ky * ship.y_m)) *
                kochin(ship.hull, kappa, q, ship.U, ship.closure ? closure_length(ship.U) : 0.0);
            const cplx Ep = E(beta + omega), Em = E(beta - omega);
            const cplx C = 0.5 * (Ep + Em), S = (Ep - Em) / (2.0 * kI), E0 = E(beta);
            c.eta += -G * C;
            c.phi += G * (omega / kappa) * S;
            c.w += -G + G * omega * S;
            c.dx += G * (kI * kx / kappa) * (E0 - C);
            c.dy += G * (kI * ky / kappa) * (E0 - C);
            c.div += -G * kappa * omega * S;
          }
          coefficients_.push_back(c);
        }
      }
    }

    std::size_t modes() const { return coefficients_.size(); }

    std::vector<KelvinFields> evaluate(const std::vector<std::array<double, 2>>& points,
                                       int threads = 8) const {
      std::vector<KelvinFields> out(points.size());
      const auto work = [&](std::size_t begin, std::size_t end) {
        const int n = 2 * half_ + 1;
        std::vector<cplx> ex(n), ey(n);
        for (std::size_t p = begin; p < end; ++p) {
          for (int i = 0; i < n; ++i) {
            ex[i] = std::exp(kI * ((i - half_) * dk_ * points[p][0]));
            ey[i] = std::exp(kI * ((i - half_) * dk_ * points[p][1]));
          }
          cplx s[13] = {};
          for (const Coefficient& c : coefficients_) {
            const cplx ph = ex[c.ix + half_] * ey[c.iy + half_];
            const double kx = c.ix * dk_, ky = c.iy * dk_;
            const cplx e = c.eta * ph, f = c.phi * ph, dX = c.dx * ph, dY = c.dy * ph;
            s[0] += e;
            s[1] += kI * kx * e;
            s[2] += kI * ky * e;
            s[3] += kI * kx * f;
            s[4] += kI * ky * f;
            s[5] += c.w * ph;
            s[6] += dX;
            s[7] += dY;
            s[8] += kI * kx * dX;
            s[9] += kI * ky * dX;
            s[10] += kI * kx * dY;
            s[11] += kI * ky * dY;
            s[12] += c.div * ph;
          }
          const double scale = dk_ * dk_ / kPi;
          KelvinFields& f = out[p];
          double* const target[13] = {&f.eta,
                                      &f.sx,
                                      &f.sy,
                                      &f.u,
                                      &f.v,
                                      &f.w,
                                      &f.dx,
                                      &f.dy,
                                      &f.dxx,
                                      &f.dxy,
                                      &f.dyx,
                                      &f.dyy,
                                      &f.div};
          for (int k = 0; k < 13; ++k) *target[k] = scale * s[k].real();
        }
      };
      const std::size_t count = points.size();
      const int used = std::max(1, std::min<int>(threads, static_cast<int>(count)));
      std::vector<std::thread> pool;
      for (int t = 0; t < used; ++t)
        pool.emplace_back(work, count * t / used, count * (t + 1) / used);
      for (std::thread& thread : pool) thread.join();
      return out;
    }

   private:
    struct Coefficient {
      int ix, iy;
      cplx eta, phi, w, dx, dy, div;
    };
    double dk_;
    int half_ = 0;
    std::vector<Coefficient> coefficients_;
  };

  // ---- FFT (the shared FP64 host FFT, unscaled) and small fits ----

  inline void fft(std::vector<cplx>& data, bool inverse = false) {
    using curf::internal::FftDirection;
    curf::internal::fft(data, inverse ? FftDirection::inverse : FftDirection::forward);
  }

  // Row-major n x n forward 2D FFT in place.
  inline void fft2(std::vector<cplx>& data, std::size_t n) {
    curf::internal::fft_2d(data, n, n, curf::internal::FftDirection::forward);
  }

  // Least squares for a small dense system (normal equations, Gaussian elimination).
  inline std::vector<double> least_squares(const std::vector<std::vector<double>>& rows,
                                           const std::vector<double>& rhs) {
    const std::size_t m = rows.empty() ? 0 : rows[0].size();
    std::vector<std::vector<double>> a(m, std::vector<double>(m + 1, 0.0));
    for (std::size_t r = 0; r < rows.size(); ++r)
      for (std::size_t i = 0; i < m; ++i) {
        for (std::size_t j = 0; j < m; ++j) a[i][j] += rows[r][i] * rows[r][j];
        a[i][m] += rows[r][i] * rhs[r];
      }
    for (std::size_t i = 0; i < m; ++i) {
      std::size_t pivot = i;
      for (std::size_t r = i + 1; r < m; ++r)
        if (std::abs(a[r][i]) > std::abs(a[pivot][i])) pivot = r;
      std::swap(a[i], a[pivot]);
      if (a[i][i] == 0.0) return std::vector<double>(m, std::numeric_limits<double>::quiet_NaN());
      for (std::size_t r = 0; r < m; ++r) {
        if (r == i) continue;
        const double f = a[r][i] / a[i][i];
        for (std::size_t j = i; j <= m; ++j) a[r][j] -= f * a[i][j];
      }
    }
    std::vector<double> x(m);
    for (std::size_t i = 0; i < m; ++i) x[i] = a[i][m] / a[i][i];
    return x;
  }

  // Residual sum of squares of a least-squares fit.
  inline double fit_residual(const std::vector<std::vector<double>>& rows,
                             const std::vector<double>& rhs,
                             const std::vector<double>& x) {
    double sum = 0.0;
    for (std::size_t r = 0; r < rows.size(); ++r) {
      double model = 0.0;
      for (std::size_t i = 0; i < x.size(); ++i) model += rows[r][i] * x[i];
      sum += (rhs[r] - model) * (rhs[r] - model);
    }
    return sum;
  }

  // The location of a sampled maximum, refined by a parabola through it and its neighbours.
  inline double refined_peak(const std::vector<double>& x, const std::vector<double>& f) {
    const std::size_t i =
        static_cast<std::size_t>(std::max_element(f.begin(), f.end()) - f.begin());
    if (i == 0 || i + 1 >= f.size()) return x[i];
    const double d = f[i - 1] - 2.0 * f[i] + f[i + 1];
    if (d >= 0.0) return x[i];
    return x[i] + 0.5 * (f[i - 1] - f[i + 1]) / d * (x[i + 1] - x[i]);
  }

  inline double relative_l2(const std::vector<double>& measured,
                            const std::vector<double>& expected) {
    double num = 0.0, den = 0.0;
    for (std::size_t i = 0; i < expected.size(); ++i) {
      num += (measured[i] - expected[i]) * (measured[i] - expected[i]);
      den += expected[i] * expected[i];
    }
    return den > 0.0 ? std::sqrt(num / den)
                     : (num > 0.0 ? std::numeric_limits<double>::infinity() : 0.0);
  }

  // ---- The discretization rule (the wake study's a8x/rule.json) ----

  struct RuleCounts {
    int nx = 0, nz = 0;
    double dt_s = 0.0;
  };

  // log2 N = ceil(c0 + a log2(L k0) + b log2(T k0) + c log2(k_max / k0)) (N_z's c0 + 1),
  // N_x <= 1024, N_z <= 256, each >= 1; dt = the largest 2 pi / (8 omega_ref) / 2^n with
  // dt <= 0.9 * 2 pi / (k_max U + sqrt(g k_max)), omega_ref = sqrt(g min(k_max, 4 k0)).
  inline RuleCounts rule_counts(double L, double T, double U, double k_max) {
    static const double nx_coef[4] = {0.735051599039903,
                                      1.3577548563786623,
                                      -0.3509416274192164,
                                      0.2612430736216086};
    // The N_z intercept is one octave above rule.json's (-2.222... + 1).
    static const double nz_coef[4] = {-2.222022741519888 + 1.0,
                                      0.9396229904998274,
                                      -0.0480913034225536,
                                      0.8934860016700276};
    const double k0 = k0_of(U);
    const auto count = [&](const double* c, int cap) {
      const double e = std::ceil(c[0] + c[1] * std::log2(L * k0) + c[2] * std::log2(T * k0) +
                                 c[3] * std::log2(k_max / k0));
      const double n = std::exp2(std::max(0.0, e));
      return static_cast<int>(std::min<double>(n, cap));
    };
    RuleCounts rule;
    rule.nx = count(nx_coef, 1024);
    rule.nz = count(nz_coef, 256);  // the N_z cap is 256
    const double omega_ref = std::sqrt(kG * std::min(k_max, 4.0 * k0));
    const double alias = 0.9 * 2.0 * kPi / (k_max * U + std::sqrt(kG * k_max));
    double dt = 2.0 * kPi / (8.0 * omega_ref);
    while (dt > alias) dt *= 0.5;
    rule.dt_s = dt;
    return rule;
  }

  // ---- The wake study's stored values ----

  // Michell C_w of the continuous parabolic Wigley, L = 100 m, unbanded,
  // S = 1487.9063104958386 m^2, computed by the wake study
  // (examples/simulation/scenarios/maritime/wake-sar/study/kelvin_steady.py).
  inline constexpr double kWigleyWettedArea = 1487.9063104958386;
  inline constexpr std::array<std::pair<double, double>, 6> kWigleyCw{{
      {0.20, 0.0008875624685869428},
      {0.25, 0.0010639196590807992},
      {0.30, 0.002141666830569849},
      {0.35, 0.0012479219744787058},
      {0.40, 0.00273392801435166},
      {0.50, 0.004517248834108064},
  }};

  // examples/simulation/scenarios/maritime/wake-sar/study/reference/wigley_cw_kang1982.csv: Kang,
  // Lee and Hyun (1982) first-order thin-ship C_w (x 1e-3), 1 sigma 0.002 in Fn and 0.03e-3 in C_w
  // (report only).
  inline constexpr std::array<std::pair<double, double>, 9> kKang1982{{{0.200, 0.87e-3},
                                                                       {0.221, 0.65e-3},
                                                                       {0.241, 1.36e-3},
                                                                       {0.260, 0.84e-3},
                                                                       {0.280, 1.59e-3},
                                                                       {0.300, 2.10e-3},
                                                                       {0.331, 1.41e-3},
                                                                       {0.370, 1.60e-3},
                                                                       {0.400, 2.69e-3}}};

  // examples/simulation/scenarios/maritime/wake-sar/study/reference/transom_wigley_michell.json
  // (tracked; closed form): the Wigley L = 100 m truncated at x_T = -25 m; L_wl = 75 m; unbanded R
  // in N.
  struct TransomCase {
    double Fn_wl, U, R_closure, R_step;
  };
  inline constexpr std::array<TransomCase, 6> kTransomWigley{{
      {0.20, 5.424016039799293, 233540.6801407494, 374049.6407388245},
      {0.25, 6.780020049749115, 319334.872846144, 517445.9166374568},
      {0.30, 8.136024059698938, 293414.36347617785, 602557.0833927746},
      {0.35, 9.492028069648761, 315691.86943705304, 573912.4652324404},
      {0.40, 10.848032079598585, 220406.8558829499, 615161.5519232624},
      {0.50, 13.56004009949823, 537199.7036263497, 1172459.162165849},
  }};

  // The validity statistics of the tug (examples/simulation/assets/boat) on the stage
  // geometry: the kelvin_vessel record of wake.kelvin.real_hulls, frozen as a regression
  // reference. The waterline length is the one in the asset's README.
  struct HullValidity {
    const char* name;
    double length_m, rms_slope, bluff_share;
  };
  inline constexpr HullValidity kTugValidity{"tug",
                                             24.36,
                                             0.30538577751388923,
                                             0.77725306900751812};

}  // namespace wake_kelvin
