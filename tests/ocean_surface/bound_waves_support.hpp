// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Helpers for the second-order tests: two independent transcriptions of the deep-water kernels,
// the free modes of a tile, an FP64 bound spectrum on the target grid, the FP64 Eulerian surface
// of the composed model (Newton inversion of the exact modal sums), the spline error factors,
// and the pair double sums of the cumulant formulas. Nothing here reads a plugin result; the
// plugin is only called to realize h0 and to plan a cascade.

#pragma once

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <curf/core/constants.hpp>
#include <numeric>
#include <string>
#include <vector>

#include "cascade/cascade_plan.hpp"
#include "cascade/initial_spectrum.hpp"
#include "evolution_support.hpp"
#include "spectrum/sea_inputs.hpp"
#include "spectrum/spectrum.hpp"
#include "test_support.hpp"
#include "tile_support.hpp"

namespace ocean_surface_test::bound {

  using curf::ocean_surface::CascadePlan;
  using curf::ocean_surface::SeaParameters;
  using curf::ocean_surface::TileBand;
  using Complex = std::complex<double>;

  // ---- Deep-water second-order kernels ----
  //
  // Convention: eta2 = Re sum_m sum_n [A_m A_n B+ e^(i(k_m + k_n).x)
  // + A_m conj(A_n) B- e^(i(k_m - k_n).x)] over ordered pairs, eta1 = Re sum_m A_m e^(i k_m.x).
  // One wave: B+(k, k) = k / 2, B-(k, k) = 0, so eta2 = 0.5 k a^2 cos(2 psi).

  struct PairGeometry {
    double km;               // |k_m|
    double kn;               // |k_n|
    double dot;              // k_m . k_n
    double cross;            // k_m x k_n (z component)
    double sum_norm;         // |k_m + k_n|
    double difference_norm;  // |k_m - k_n|
  };

  inline PairGeometry pair_geometry(double kmx, double kmy, double knx, double kny) {
    return {std::hypot(kmx, kmy),
            std::hypot(knx, kny),
            kmx * knx + kmy * kny,
            kmx * kny - kmy * knx,
            std::hypot(kmx + knx, kmy + kny),
            std::hypot(kmx - knx, kmy - kny)};
  }

  // Sharma and Dean (1981) in the deep-water limit, as transcribed by Forristall (2000):
  //   K+ = [ (D+ - (k_m k_n cos - R_m R_n)) / sqrt(R_m R_n) + R_m + R_n ] / 4
  //   K- = [ (D- - (k_m k_n cos + R_m R_n)) / sqrt(R_m R_n) + R_m + R_n ] / 4
  //   D+ = 2 (sqrt R_m + sqrt R_n)^2 (k_m k_n cos - R_m R_n) / ((sqrt R_m + sqrt R_n)^2 - |k_m +
  //   k_n|) D- = 2 (sqrt R_m - sqrt R_n)^2 (k_m k_n cos + R_m R_n) / ((sqrt R_m - sqrt R_n)^2 -
  //   |k_m - k_n|)
  // with R = omega^2 / g = k (deep water, tanh -> 1, so the k^2 - R^2 terms vanish). Forristall's
  // double sum is over ordered pairs of real amplitudes, so K+- are B+- in this convention.
  inline double sharma_dean_sum_kernel(double kmx, double kmy, double knx, double kny) {
    const PairGeometry pair = pair_geometry(kmx, kmy, knx, kny);
    if (pair.km == 0.0 || pair.kn == 0.0) {
      return 0.0;
    }
    const double root_sum = std::sqrt(pair.km) + std::sqrt(pair.kn);
    const double product = pair.km * pair.kn;
    const double d_plus =
        2.0 * root_sum * root_sum * (pair.dot - product) / (root_sum * root_sum - pair.sum_norm);
    return 0.25 * ((d_plus - (pair.dot - product)) / std::sqrt(product) + pair.km + pair.kn);
  }

  inline double sharma_dean_difference_kernel(double kmx, double kmy, double knx, double kny) {
    const PairGeometry pair = pair_geometry(kmx, kmy, knx, kny);
    if (pair.km == 0.0 || pair.kn == 0.0) {
      return 0.0;
    }
    const double root_difference = std::sqrt(pair.km) - std::sqrt(pair.kn);
    const double product = pair.km * pair.kn;
    const double denominator = root_difference * root_difference - pair.difference_norm;
    // Identical wavevectors: D- is 0/0 and tends to 0 from every direction.
    const double d_minus = denominator == 0.0 ? 0.0
                                              : 2.0 * root_difference * root_difference *
                                                    (pair.dot + product) / denominator;
    return 0.25 * ((d_minus - (pair.dot + product)) / std::sqrt(product) + pair.km + pair.kn);
  }

  // The same kernels in the compact form derived from deep-water potential theory, rearranged
  // to avoid cancellation:
  //   B+ = (k_m k_n - k_m.k_n) / (4 sqrt(k_m k_n)) (|k_m + k_n| + (sqrt k_m + sqrt k_n)^2)
  //        / (|k_m + k_n| - (sqrt k_m + sqrt k_n)^2) + (k_m + k_n) / 4
  //   B- = (k_m k_n + k_m.k_n) / (4 sqrt(k_m k_n)) ((sqrt k_m - sqrt k_n)^2 + |k_m - k_n|)
  //        / ((sqrt k_m - sqrt k_n)^2 - |k_m - k_n|) + (k_m + k_n) / 4
  inline double derived_sum_kernel(double kmx, double kmy, double knx, double kny) {
    const PairGeometry pair = pair_geometry(kmx, kmy, knx, kny);
    if (pair.km == 0.0 || pair.kn == 0.0) {
      return 0.0;
    }
    const double product = pair.km * pair.kn;
    // k_m k_n - k_m.k_n = cross^2 / (k_m k_n + k_m.k_n) when the dot product is positive.
    const double misalignment =
        pair.dot > 0.0 ? pair.cross * pair.cross / (product + pair.dot) : product - pair.dot;
    const double root_sum = std::sqrt(pair.km) + std::sqrt(pair.kn);
    const double root_sum_squared = root_sum * root_sum;
    return 0.25 * misalignment / std::sqrt(product) * (pair.sum_norm + root_sum_squared) /
               (pair.sum_norm - root_sum_squared) +
           0.25 * (pair.km + pair.kn);
  }

  inline double derived_difference_kernel(double kmx, double kmy, double knx, double kny) {
    const PairGeometry pair = pair_geometry(kmx, kmy, knx, kny);
    if (pair.km == 0.0 || pair.kn == 0.0) {
      return 0.0;
    }
    const double product = pair.km * pair.kn;
    const double alignment =
        pair.dot < 0.0 ? pair.cross * pair.cross / (product - pair.dot) : product + pair.dot;
    const double root_difference = (pair.km - pair.kn) / (std::sqrt(pair.km) + std::sqrt(pair.kn));
    const double root_difference_squared = root_difference * root_difference;
    const double denominator = root_difference_squared - pair.difference_norm;
    if (denominator == 0.0) {
      return 0.0;  // identical wavevectors: no deep-water set-down
    }
    return 0.25 * alignment / std::sqrt(product) *
               (root_difference_squared + pair.difference_norm) / denominator +
           0.25 * (pair.km + pair.kn);
  }

  // ---- Free modes of a tile ----

  struct FreeMode {
    int i;
    int j;
    double kx_rad_m;
    double ky_rad_m;
    Complex amplitude_m;    // A_m(0) = 2 h0(k_m)
    std::size_t fft_index;  // jy * N + ix
  };

  // Every nonzero bin of an FFT-order h0, in FFT order.
  inline std::vector<FreeMode> free_modes(const Spectrum& h0, int n, double size_m) {
    const double bin_rad_m = bin_spacing_rad_m(size_m);
    std::vector<FreeMode> modes;
    for (int position_j = 0; position_j < n; ++position_j) {
      for (int position_i = 0; position_i < n; ++position_i) {
        const std::size_t index =
            static_cast<std::size_t>(position_j) * static_cast<std::size_t>(n) + position_i;
        if (h0[index] == Complex{}) {
          continue;
        }
        const int i = signed_index(position_i, n);
        const int j = signed_index(position_j, n);
        modes.push_back({i, j, i * bin_rad_m, j * bin_rad_m, 2.0 * h0[index], index});
      }
    }
    return modes;
  }

  inline double mode_power(const FreeMode& mode) { return std::norm(mode.amplitude_m); }

  // Mode variance |A|^2 / 2 = 2 |h0|^2.
  inline double mode_variance(const FreeMode& mode) { return 0.5 * std::norm(mode.amplitude_m); }

  // A_m(t) = A_m(0) e^(-i Omega t), Omega = sqrt(g |k|) + k.U, Omega t reduced mod 2 pi in FP64.
  inline Complex amplitude_at(const FreeMode& mode, const double current_mps[2], double t_s) {
    return mode.amplitude_m *
           rotation(doppler_frequency_rad_s(mode.kx_rad_m, mode.ky_rad_m, current_mps), t_s);
  }

  // ---- Sums over a spectrum on tile nodes ----

  struct SpectralEntry {
    int i;
    int j;
    Complex coefficient;
  };

  // Re sum c e^(2 pi i (i ix + j jy) / n) at every node (ix, jy), [jy][ix], by two separable
  // direct DFT passes (exact in FP64; no FFT needed).
  inline std::vector<double> real_sum_on_nodes(const std::vector<SpectralEntry>& entries, int n) {
    std::vector<Complex> twiddle(static_cast<std::size_t>(n));
    for (int index = 0; index < n; ++index) {
      twiddle[index] = std::polar(1.0, kTwoPi * index / n);
    }
    std::vector<int> columns;
    for (const SpectralEntry& entry : entries) {
      columns.push_back(entry.i);
    }
    std::sort(columns.begin(), columns.end());
    columns.erase(std::unique(columns.begin(), columns.end()), columns.end());

    // Stage 1: per column i, T_i(jy) = sum_j c e^(2 pi i j jy / n).
    std::vector<Complex> partial(columns.size() * static_cast<std::size_t>(n));
    for (const SpectralEntry& entry : entries) {
      const std::size_t column = static_cast<std::size_t>(
          std::lower_bound(columns.begin(), columns.end(), entry.i) - columns.begin());
      const int j_mod = ((entry.j % n) + n) % n;
      for (int jy = 0; jy < n; ++jy) {
        partial[column * n + jy] +=
            entry.coefficient * twiddle[static_cast<std::size_t>((j_mod * jy) % n)];
      }
    }

    // Stage 2: value(ix, jy) = Re sum_i T_i(jy) e^(2 pi i i ix / n).
    std::vector<double> values(static_cast<std::size_t>(n) * n, 0.0);
    for (std::size_t column = 0; column < columns.size(); ++column) {
      const int i_mod = ((columns[column] % n) + n) % n;
      for (int jy = 0; jy < n; ++jy) {
        const Complex row = partial[column * n + jy];
        double* out = values.data() + static_cast<std::size_t>(jy) * n;
        for (int ix = 0; ix < n; ++ix) {
          out[ix] += (row * twiddle[static_cast<std::size_t>((i_mod * ix) % n)]).real();
        }
      }
    }
    return values;
  }

  // The free field and its derivatives at the nodes of a tile at time t (unfiltered modes).
  // multiplier: 0 elevation, 1 d/dx, 2 d/dy.
  inline std::vector<double> free_field_on_nodes(const std::vector<FreeMode>& modes,
                                                 const double current_mps[2],
                                                 double t_s,
                                                 int n,
                                                 int multiplier) {
    std::vector<SpectralEntry> entries;
    for (const FreeMode& mode : modes) {
      Complex coefficient = amplitude_at(mode, current_mps, t_s);
      if (multiplier == 1) {
        coefficient *= Complex{0.0, mode.kx_rad_m};
      } else if (multiplier == 2) {
        coefficient *= Complex{0.0, mode.ky_rad_m};
      }
      entries.push_back({mode.i, mode.j, coefficient});
    }
    return real_sum_on_nodes(entries, n);
  }

  // ---- The choppy compensation D.grad eta1 as a quadratic field ----
  //
  // C_P = D_P . grad eta1_P with D = Re sum (i k^) A e^(ik.x) and grad eta = Re sum (i k) A
  // e^(ik.x) is, in the same ordered-pair form as eta2 and symmetrized,
  //   C+(m, n) = -(k^_m . k_n + k^_n . k_m) / 4,  C-(m, n) = +(k^_m . k_n + k^_n . k_m) / 4.
  // One wave: C+ = -k/2, C- = k/2, so C = k a^2 sin^2 psi and eta2 + C = k a^2 / 2 (constant).
  inline double compensation_alignment(double kmx, double kmy, double knx, double kny) {
    const double km = std::hypot(kmx, kmy);
    const double kn = std::hypot(knx, kny);
    if (km == 0.0 || kn == 0.0) {
      return 0.0;
    }
    const double dot = kmx * knx + kmy * kny;
    return 0.25 * (dot / km + dot / kn);
  }

  inline double compensation_sum_kernel(double kmx, double kmy, double knx, double kny) {
    return -compensation_alignment(kmx, kmy, knx, kny);
  }

  inline double compensation_difference_kernel(double kmx, double kmy, double knx, double kny) {
    return compensation_alignment(kmx, kmy, knx, kny);
  }

  // ---- The bound spectrum on the target grid (FP64 oracle) ----

  class BoundSpectrum {
   public:
    using Kernel = double (*)(double, double, double, double);

    // S(q) over ordered pairs at time t: S(k_m + k_n) += B+ A_m A_n, S(k_m - k_n) += B- A_m
    // conj(A_n). Targets with |q| > drop_radius_rad_m are kept apart.
    // The kernels default to the bound-wave ones; any symmetric pair of kernels gives the
    // matching quadratic field (the choppy compensation below).
    void build(const std::vector<FreeMode>& modes,
               const double current_mps[2],
               double t_s,
               double bin_rad_m,
               double drop_radius_rad_m,
               Kernel sum_kernel_of = &derived_sum_kernel,
               Kernel difference_kernel_of = &derived_difference_kernel) {
      bin_rad_m_ = bin_rad_m;
      int largest = 0;
      for (const FreeMode& mode : modes) {
        largest = std::max({largest, std::abs(mode.i), std::abs(mode.j)});
      }
      half_width_ = 2 * largest;
      const std::size_t side = static_cast<std::size_t>(2 * half_width_ + 1);
      kept_.assign(side * side, Complex{});
      dropped_.assign(side * side, Complex{});
      pair_l1_ = 0.0;

      std::vector<Complex> amplitudes;
      for (const FreeMode& mode : modes) {
        amplitudes.push_back(amplitude_at(mode, current_mps, t_s));
      }
      const double drop_radius_squared = drop_radius_rad_m * drop_radius_rad_m;
      auto add = [&](int i, int j, Complex value) {
        const double qx = i * bin_rad_m_;
        const double qy = j * bin_rad_m_;
        std::vector<Complex>& target = qx * qx + qy * qy > drop_radius_squared ? dropped_ : kept_;
        target[offset(i, j)] += value;
      };
      // Symmetric loop: (m, n) and (n, m) share B+ and B- (both kernels are symmetric).
      for (std::size_t m = 0; m < modes.size(); ++m) {
        for (std::size_t n = m; n < modes.size(); ++n) {
          const FreeMode& first = modes[m];
          const FreeMode& second = modes[n];
          const double sum_kernel =
              sum_kernel_of(first.kx_rad_m, first.ky_rad_m, second.kx_rad_m, second.ky_rad_m);
          const double difference_kernel = difference_kernel_of(first.kx_rad_m,
                                                                first.ky_rad_m,
                                                                second.kx_rad_m,
                                                                second.ky_rad_m);
          const double magnitude = std::abs(amplitudes[m]) * std::abs(amplitudes[n]);
          if (m == n) {
            add(2 * first.i, 2 * first.j, sum_kernel * amplitudes[m] * amplitudes[m]);
            pair_l1_ += magnitude * std::abs(sum_kernel);
            continue;
          }
          add(first.i + second.i,
              first.j + second.j,
              2.0 * sum_kernel * amplitudes[m] * amplitudes[n]);
          add(first.i - second.i,
              first.j - second.j,
              difference_kernel * amplitudes[m] * std::conj(amplitudes[n]));
          add(second.i - first.i,
              second.j - first.j,
              difference_kernel * amplitudes[n] * std::conj(amplitudes[m]));
          pair_l1_ += 2.0 * magnitude * (std::abs(sum_kernel) + std::abs(difference_kernel));
        }
      }

      targets_.clear();
      for (int j = -half_width_; j <= half_width_; ++j) {
        for (int i = -half_width_; i <= half_width_; ++i) {
          const Complex value = kept_[offset(i, j)];
          if (value != Complex{}) {
            targets_.push_back({i, j, value});
          }
        }
      }
    }

    // eta2 and its gradient at a scene position (direct sum over the kept targets).
    double value(double x_m, double y_m) const {
      double total = 0.0;
      for (const SpectralEntry& target : targets_) {
        total += (target.coefficient * phase(target, x_m, y_m)).real();
      }
      return total;
    }

    std::array<double, 2> gradient(double x_m, double y_m) const {
      std::array<double, 2> total{0.0, 0.0};
      for (const SpectralEntry& target : targets_) {
        // d/dx Re(S e^(i q.x)) = Re(i q_x S e^(i q.x)) = -q_x Im(S e^(i q.x)).
        const double imaginary = (target.coefficient * phase(target, x_m, y_m)).imag();
        total[0] -= target.i * bin_rad_m_ * imaginary;
        total[1] -= target.j * bin_rad_m_ * imaginary;
      }
      return total;
    }

    // Second derivatives' L1 bound: sum |S| |q|^2.
    double hessian_l1() const {
      double total = 0.0;
      for (const SpectralEntry& target : targets_) {
        const double q_squared =
            (target.i * target.i + target.j * target.j) * bin_rad_m_ * bin_rad_m_;
        total += std::abs(target.coefficient) * q_squared;
      }
      return total;
    }

    // eta2 (multiplier 0) or its x / y derivative (1, 2) at the nodes of an n-point tile.
    std::vector<double> on_nodes(int n, int multiplier) const {
      std::vector<SpectralEntry> entries;
      for (const SpectralEntry& target : targets_) {
        Complex coefficient = target.coefficient;
        if (multiplier == 1) {
          coefficient *= Complex{0.0, target.i * bin_rad_m_};
        } else if (multiplier == 2) {
          coefficient *= Complex{0.0, target.j * bin_rad_m_};
        }
        entries.push_back({target.i, target.j, coefficient});
      }
      return real_sum_on_nodes(entries, n);
    }

    // Spatial variance of the dropped part: sum over dropped q of |c_q|^2 with
    // c_q = (S(q) + conj(S(-q))) / 2, the coefficient of e^(i q.x) in Re sum S e^(i q.x).
    double dropped_variance() const {
      double total = 0.0;
      for (int j = -half_width_; j <= half_width_; ++j) {
        for (int i = -half_width_; i <= half_width_; ++i) {
          const Complex coefficient =
              0.5 * (dropped_[offset(i, j)] + std::conj(dropped_[offset(-i, -j)]));
          total += std::norm(coefficient);
        }
      }
      return total;
    }

    bool has_dropped() const {
      return std::any_of(dropped_.begin(), dropped_.end(), [](const Complex& value) {
        return value != Complex{};
      });
    }

    // Weighted L1 norm over the kept targets: sum |S(q)| weight(i, j).
    template <typename Weight>
    double weighted_l1(Weight weight) const {
      double total = 0.0;
      for (const SpectralEntry& target : targets_) {
        total += std::abs(target.coefficient) * weight(target.i, target.j);
      }
      return total;
    }

    // sum over ordered pairs of |A_m||A_n|(|B+| + |B-|), an upper bound of |eta2|.
    double pair_l1() const { return pair_l1_; }

    // Spatial mean over the tile period of |grad(f + weight g)|^2, f this kept spectrum and g
    // another built from the same modes (Parseval: sum |q|^2 |c_q|^2, c_q = (S(q) + conj
    // S(-q)) / 2).
    double combined_gradient_power(const BoundSpectrum& other, double weight) const {
      double total = 0.0;
      for (int j = -half_width_; j <= half_width_; ++j) {
        for (int i = -half_width_; i <= half_width_; ++i) {
          const Complex forward = kept_[offset(i, j)] + weight * other.kept_[offset(i, j)];
          const Complex backward = kept_[offset(-i, -j)] + weight * other.kept_[offset(-i, -j)];
          const double q_squared = (i * i + j * j) * bin_rad_m_ * bin_rad_m_;
          total += q_squared * std::norm(0.5 * (forward + std::conj(backward)));
        }
      }
      return total;
    }
    const std::vector<SpectralEntry>& targets() const { return targets_; }
    int half_width() const { return half_width_; }

   private:
    std::size_t offset(int i, int j) const {
      const std::size_t side = static_cast<std::size_t>(2 * half_width_ + 1);
      return static_cast<std::size_t>(j + half_width_) * side +
             static_cast<std::size_t>(i + half_width_);
    }

    Complex phase(const SpectralEntry& target, double x_m, double y_m) const {
      return std::polar(1.0, bin_rad_m_ * (target.i * x_m + target.j * y_m));
    }

    double bin_rad_m_ = 0.0;
    int half_width_ = 0;
    std::vector<Complex> kept_;
    std::vector<Complex> dropped_;
    std::vector<SpectralEntry> targets_;
    double pair_l1_ = 0.0;
  };

  // ---- The first-order fields at a label (exact modal sums) ----

  struct LinearValues {
    double eta = 0.0;
    double eta_x = 0.0;
    double eta_y = 0.0;
    double eta_xx = 0.0;
    double eta_yy = 0.0;
    double eta_xy = 0.0;
    double d_x = 0.0;  // displacement before the choppiness factor
    double d_y = 0.0;
    double d_xx = 0.0;  // dDx/dx
    double d_yy = 0.0;
    double d_xy = 0.0;  // dDx/dy = dDy/dx
  };

  // eta1 = Re sum A_m(t) e^(i k.a); slopes i k; Hessian -k k; D +i k/|k|; dD -k k/|k|.
  class LinearSea {
   public:
    void set(const std::vector<FreeMode>& modes, const double current_mps[2], double t_s) {
      modes_ = &modes;
      amplitudes_.clear();
      for (const FreeMode& mode : modes) {
        amplitudes_.push_back(amplitude_at(mode, current_mps, t_s));
      }
    }

    LinearValues at(double ax_m, double ay_m) const {
      LinearValues values;
      for (std::size_t index = 0; index < amplitudes_.size(); ++index) {
        const FreeMode& mode = (*modes_)[index];
        const double kx = mode.kx_rad_m;
        const double ky = mode.ky_rad_m;
        const double k = std::hypot(kx, ky);
        const Complex term = amplitudes_[index] * std::polar(1.0, kx * ax_m + ky * ay_m);
        const double real = term.real();
        const double imaginary = term.imag();
        values.eta += real;
        values.eta_x -= kx * imaginary;
        values.eta_y -= ky * imaginary;
        values.eta_xx -= kx * kx * real;
        values.eta_yy -= ky * ky * real;
        values.eta_xy -= kx * ky * real;
        values.d_x -= kx / k * imaginary;
        values.d_y -= ky / k * imaginary;
        values.d_xx -= kx * kx / k * real;
        values.d_yy -= ky * ky / k * real;
        values.d_xy -= kx * ky / k * real;
      }
      return values;
    }

    // L1 bounds of the fields: sum |A| |k|^power.
    double amplitude_l1(int power) const {
      double total = 0.0;
      for (std::size_t index = 0; index < amplitudes_.size(); ++index) {
        const FreeMode& mode = (*modes_)[index];
        total += std::abs(amplitudes_[index]) *
                 std::pow(std::hypot(mode.kx_rad_m, mode.ky_rad_m), power);
      }
      return total;
    }

   private:
    const std::vector<FreeMode>* modes_ = nullptr;
    std::vector<Complex> amplitudes_;
  };

  // ---- The Eulerian surface of the composed model ----

  struct EulerianValues {
    double z = 0.0;        // mean + c mu1_rest + eta1 + eta2 + c D_P.grad eta1_P at the label
    double slope_x = 0.0;  // dz/dx of the displaced surface
    double slope_y = 0.0;
    double label_x = 0.0;
    double label_y = 0.0;
    double residual_m = 0.0;
    double label_gradient_norm = 0.0;  // |grad_a z|
    double jacobian = 1.0;
    double displacement_gradient_norm = 0.0;  // Frobenius norm of c dD/da
    LinearValues linear;
    LinearValues pair_linear;  // the pair-set modes alone (zero without a pair set)
    double eta2 = 0.0;
  };

  // Newton on a + c D(a) = x (D of every mode) from a0 = x in FP64 until the residual is below
  // 1e-12 m (at most 60 steps), then
  //   z(a) = mean + c mu1_rest + eta1 + eta2 + c D_P.grad eta1_P,
  //   grad_x z = (I + c dD)^-1 [grad eta1 + grad eta2 + c (dD_P grad eta1_P + H_P D_P)].
  // pair_sea holds the compensated modes; with pair_sea = sea, rest_mu1_m = 0 and bound the full
  // eta2 of every mode this is the exact second-order Eulerian composition
  // (eta1 + eta_c with Delta = B - c C over every ordered pair). Null pair_sea and bound give
  // the first-order surface.
  inline EulerianValues eulerian_exact(const LinearSea& sea,
                                       const LinearSea* pair_sea,
                                       const BoundSpectrum* bound,
                                       double choppiness,
                                       double mean_level_m,
                                       double rest_mu1_m,
                                       double x_m,
                                       double y_m) {
    EulerianValues result;
    double ax = x_m;
    double ay = y_m;
    LinearValues linear = sea.at(ax, ay);
    for (int step = 0; step < 60 && choppiness != 0.0; ++step) {
      const double fx = ax + choppiness * linear.d_x - x_m;
      const double fy = ay + choppiness * linear.d_y - y_m;
      if (std::hypot(fx, fy) <= 1e-12) {
        break;
      }
      const double a11 = 1.0 + choppiness * linear.d_xx;
      const double a22 = 1.0 + choppiness * linear.d_yy;
      const double a12 = choppiness * linear.d_xy;
      const double determinant = a11 * a22 - a12 * a12;
      ax -= (a22 * fx - a12 * fy) / determinant;
      ay -= (a11 * fy - a12 * fx) / determinant;
      linear = sea.at(ax, ay);
    }
    result.label_x = ax;
    result.label_y = ay;
    result.linear = linear;
    result.residual_m =
        std::hypot(ax + choppiness * linear.d_x - x_m, ay + choppiness * linear.d_y - y_m);

    double eta2 = 0.0;
    std::array<double, 2> eta2_gradient{0.0, 0.0};
    if (bound != nullptr) {
      eta2 = bound->value(ax, ay);
      eta2_gradient = bound->gradient(ax, ay);
    }
    result.eta2 = eta2;

    double correction = 0.0;
    double correction_x = 0.0;
    double correction_y = 0.0;
    double offset_m = 0.0;
    if (pair_sea != nullptr) {
      const LinearValues pair = pair_sea->at(ax, ay);
      result.pair_linear = pair;
      correction = pair.d_x * pair.eta_x + pair.d_y * pair.eta_y;
      // grad_a (D_P.grad eta1_P) = dD_P grad eta1_P + H_P D_P (dD and H symmetric).
      correction_x = pair.d_xx * pair.eta_x + pair.d_xy * pair.eta_y + pair.eta_xx * pair.d_x +
                     pair.eta_xy * pair.d_y;
      correction_y = pair.d_xy * pair.eta_x + pair.d_yy * pair.eta_y + pair.eta_xy * pair.d_x +
                     pair.eta_yy * pair.d_y;
      offset_m = rest_mu1_m;
    }
    result.z = mean_level_m + choppiness * offset_m + linear.eta + eta2 + choppiness * correction;
    const double gradient_x = linear.eta_x + eta2_gradient[0] + choppiness * correction_x;
    const double gradient_y = linear.eta_y + eta2_gradient[1] + choppiness * correction_y;
    result.label_gradient_norm = std::hypot(gradient_x, gradient_y);

    const double a11 = 1.0 + choppiness * linear.d_xx;
    const double a22 = 1.0 + choppiness * linear.d_yy;
    const double a12 = choppiness * linear.d_xy;
    result.jacobian = a11 * a22 - a12 * a12;
    result.slope_x = (a22 * gradient_x - a12 * gradient_y) / result.jacobian;
    result.slope_y = (a11 * gradient_y - a12 * gradient_x) / result.jacobian;
    result.displacement_gradient_norm =
        choppiness * std::sqrt(linear.d_xx * linear.d_xx + linear.d_yy * linear.d_yy +
                               2.0 * linear.d_xy * linear.d_xy);
    return result;
  }

  // ---- Prefiltered cubic B-spline error factors ----

  // Centered uniform cubic B-spline.
  inline double cubic_bspline(double offset) {
    const double distance = std::abs(offset);
    if (distance <= 1.0) {
      return 2.0 / 3.0 - distance * distance + 0.5 * distance * distance * distance;
    }
    if (distance < 2.0) {
      const double remainder = 2.0 - distance;
      return remainder * remainder * remainder / 6.0;
    }
    return 0.0;
  }

  // beta(u) = 2/3 + cos(u)/3: the spline's response at the nodes.
  inline double spline_node_response(double phase_rad) {
    return 2.0 / 3.0 + std::cos(phase_rad) / 3.0;
  }

  // g(u) = max over t in [0, 1] of |G(t) - e^(i u t)|, G(t) = sum_{d=-1}^{2} B(t - d) e^(i u d) /
  // beta(u): the worst error of reading the prefiltered coefficients of e^(i u x / h) between
  // nodes, per unit amplitude. Sampled at 1024 points and raised by 1% for the sampling.
  inline double spline_error_factor(double phase_rad) {
    const double response = spline_node_response(phase_rad);
    double worst = 0.0;
    for (int sample = 0; sample <= 1024; ++sample) {
      const double fraction = sample / 1024.0;
      Complex spline{};
      for (int tap = -1; tap <= 2; ++tap) {
        spline += cubic_bspline(fraction - tap) * std::polar(1.0, phase_rad * tap);
      }
      spline /= response;
      worst = std::max(worst, std::abs(spline - std::polar(1.0, phase_rad * fraction)));
    }
    return 1.01 * worst;
  }

  // Averaged transfer H(u) = sinc^4(u / 2 pi) / beta(u).
  inline double spline_transfer(double phase_rad) {
    const double half = 0.5 * phase_rad;
    const double sinc = half == 0.0 ? 1.0 : std::sin(half) / half;
    return sinc * sinc * sinc * sinc / spline_node_response(phase_rad);
  }

  // g per |index| on an n-point tile: u = 2 pi index / n.
  class SplineErrorTable {
   public:
    explicit SplineErrorTable(int n) : n_(n), factors_(static_cast<std::size_t>(n / 2 + 1)) {
      for (int index = 0; index <= n / 2; ++index) {
        factors_[index] = spline_error_factor(kTwoPi * index / n);
      }
    }

    // |G_x G_y - E_x E_y| <= g_x (1 + g_y) + g_y.
    double mode_factor(int i, int j) const {
      const double gx = factors_[static_cast<std::size_t>(std::abs(i))];
      const double gy = factors_[static_cast<std::size_t>(std::abs(j))];
      return gx * (1.0 + gy) + gy;
    }

    // 1 - H(u_x) H(u_y): the mean amplitude loss of a mode read between nodes.
    double transfer_loss(int i, int j) const {
      return 1.0 - spline_transfer(kTwoPi * i / n_) * spline_transfer(kTwoPi * j / n_);
    }

   private:
    int n_;
    std::vector<double> factors_;
  };

  // Node values of a periodic B-spline coefficient array: weights (1, 4, 1)/6 per axis.
  inline std::vector<double> nodes_from_coefficients(const std::vector<float>& coefficients,
                                                     int n) {
    constexpr double kWeights[3] = {1.0 / 6.0, 4.0 / 6.0, 1.0 / 6.0};
    std::vector<double> values(static_cast<std::size_t>(n) * n, 0.0);
    for (int jy = 0; jy < n; ++jy) {
      for (int ix = 0; ix < n; ++ix) {
        double total = 0.0;
        for (int b = -1; b <= 1; ++b) {
          const int row = (jy + b + n) % n;
          for (int a = -1; a <= 1; ++a) {
            const int column = (ix + a + n) % n;
            total += kWeights[a + 1] * kWeights[b + 1] *
                     static_cast<double>(coefficients[static_cast<std::size_t>(row) * n + column]);
          }
        }
        values[static_cast<std::size_t>(jy) * n + ix] = total;
      }
    }
    return values;
  }

  // ---- Moments of a sample ----

  struct Moments {
    double mean = 0.0;
    double variance = 0.0;
    double third = 0.0;  // third central moment
  };

  template <typename Value>
  Moments moments_of(const std::vector<Value>& values) {
    Moments moments;
    moments.mean = mean_of(values);
    CompensatedSum second;
    CompensatedSum third;
    for (const Value value : values) {
      const double deviation = static_cast<double>(value) - moments.mean;
      second.add(deviation * deviation);
      third.add(deviation * deviation * deviation);
    }
    moments.variance = second.value() / static_cast<double>(values.size());
    moments.third = third.value() / static_cast<double>(values.size());
    return moments;
  }

  struct SampleSummary {
    double mean = 0.0;
    double standard_error = 0.0;  // sample standard deviation / sqrt(count)
  };

  inline SampleSummary summarize(const std::vector<double>& samples) {
    SampleSummary summary;
    summary.mean = mean_of(samples);
    CompensatedSum squares;
    for (const double sample : samples) {
      squares.add((sample - summary.mean) * (sample - summary.mean));
    }
    const double count = static_cast<double>(samples.size());
    summary.standard_error = std::sqrt(squares.value() / (count - 1.0) / count);
    return summary;
  }

  // ---- Cumulant double sums ----
  //
  // For mode variances v_m (columns: one realization or the expected spectrum), over ordered
  // pairs (m, n):
  //   kernel_sum   = sum v_m v_n W,  W = B+ + B-
  //   coupling_sum = sum v_m v_n U,  U = B+ (k_m + k_n).(k^_m + k^_n) + B- (k_m - k_n).(k^_m -
  //   k^_n) setup_sum    = sum v_m v_n W (k_m x k_n)^2 / (|k_m| |k_n|)
  struct PairSums {
    std::vector<double> kernel_sum;
    std::vector<double> coupling_sum;
    std::vector<double> setup_sum;
  };

  // variances is [mode][column], columns per mode.
  inline PairSums pair_sums(const std::vector<FreeMode>& modes,
                            const std::vector<double>& variances,
                            int columns) {
    PairSums sums;
    sums.kernel_sum.assign(static_cast<std::size_t>(columns), 0.0);
    sums.coupling_sum.assign(static_cast<std::size_t>(columns), 0.0);
    sums.setup_sum.assign(static_cast<std::size_t>(columns), 0.0);
    std::vector<double> inner_kernel(static_cast<std::size_t>(columns));
    std::vector<double> inner_coupling(static_cast<std::size_t>(columns));
    std::vector<double> inner_setup(static_cast<std::size_t>(columns));
    for (std::size_t m = 0; m < modes.size(); ++m) {
      std::fill(inner_kernel.begin(), inner_kernel.end(), 0.0);
      std::fill(inner_coupling.begin(), inner_coupling.end(), 0.0);
      std::fill(inner_setup.begin(), inner_setup.end(), 0.0);
      const double kmx = modes[m].kx_rad_m;
      const double kmy = modes[m].ky_rad_m;
      const double km = std::hypot(kmx, kmy);
      for (std::size_t n = m; n < modes.size(); ++n) {
        const double knx = modes[n].kx_rad_m;
        const double kny = modes[n].ky_rad_m;
        const double kn = std::hypot(knx, kny);
        const double sum_kernel = derived_sum_kernel(kmx, kmy, knx, kny);
        const double difference_kernel = derived_difference_kernel(kmx, kmy, knx, kny);
        const double kernel = sum_kernel + difference_kernel;
        const double coupling =
            sum_kernel *
                ((kmx + knx) * (kmx / km + knx / kn) + (kmy + kny) * (kmy / km + kny / kn)) +
            difference_kernel *
                ((kmx - knx) * (kmx / km - knx / kn) + (kmy - kny) * (kmy / km - kny / kn));
        const double cross = kmx * kny - kmy * knx;
        const double setup = kernel * cross * cross / (km * kn);
        const double multiplicity = m == n ? 1.0 : 2.0;
        const double* row = variances.data() + n * static_cast<std::size_t>(columns);
        for (int column = 0; column < columns; ++column) {
          const double weight = multiplicity * row[column];
          inner_kernel[column] += weight * kernel;
          inner_coupling[column] += weight * coupling;
          inner_setup[column] += weight * setup;
        }
      }
      const double* row = variances.data() + m * static_cast<std::size_t>(columns);
      for (int column = 0; column < columns; ++column) {
        sums.kernel_sum[column] += row[column] * inner_kernel[column];
        sums.coupling_sum[column] += row[column] * inner_coupling[column];
        sums.setup_sum[column] += row[column] * inner_setup[column];
      }
    }
    return sums;
  }

  // P:Q = sum_ij (sum_m v_m k_i k_j)(sum_n v_n k_i k_j / k^2): the c^2 coefficient of the
  // Eulerian variance change.
  inline double displacement_hessian_product(const std::vector<FreeMode>& modes,
                                             const std::vector<double>& variances) {
    double q[3] = {0.0, 0.0, 0.0};
    double p[3] = {0.0, 0.0, 0.0};
    for (std::size_t m = 0; m < modes.size(); ++m) {
      const double kx = modes[m].kx_rad_m;
      const double ky = modes[m].ky_rad_m;
      const double k_squared = kx * kx + ky * ky;
      q[0] += variances[m] * kx * kx;
      q[1] += variances[m] * ky * ky;
      q[2] += variances[m] * kx * ky;
      p[0] += variances[m] * kx * kx / k_squared;
      p[1] += variances[m] * ky * ky / k_squared;
      p[2] += variances[m] * kx * ky / k_squared;
    }
    return p[0] * q[0] + p[1] * q[1] + 2.0 * p[2] * q[2];
  }

  // M_ij = sum_m v_m k_i k_j / |k| as (xx, yy, xy), so E[eta1 dD_ij] = -M_ij and tr M = mu1.
  inline std::array<double, 3> displacement_moment(const std::vector<FreeMode>& modes,
                                                   const std::vector<double>& variances) {
    std::array<double, 3> moment{0.0, 0.0, 0.0};
    for (std::size_t m = 0; m < modes.size(); ++m) {
      const double kx = modes[m].kx_rad_m;
      const double ky = modes[m].ky_rad_m;
      const double k = std::hypot(kx, ky);
      moment[0] += variances[m] * kx * kx / k;
      moment[1] += variances[m] * ky * ky / k;
      moment[2] += variances[m] * kx * ky / k;
    }
    return moment;
  }

  // M : N = M_xx N_xx + M_yy N_yy + 2 M_xy N_xy.
  inline double moment_product(const std::array<double, 3>& first,
                               const std::array<double, 3>& second) {
    return first[0] * second[0] + first[1] * second[1] + 2.0 * first[2] * second[2];
  }

  // The realized first-order mean drop of a set of modes at t: -mean(eta1 div D) over the
  // period = sum_q |q| |c_q|^2 with c_q = (A_q + conj A_-q) / 2. It equals sum |k| v plus the
  // interference of opposing bins.
  inline double realized_drop_m(const std::vector<FreeMode>& modes,
                                const double current_mps[2],
                                double t_s,
                                double bin_rad_m) {
    int largest = 0;
    for (const FreeMode& mode : modes) {
      largest = std::max({largest, std::abs(mode.i), std::abs(mode.j)});
    }
    const int side = 2 * largest + 1;
    std::vector<Complex> evolved(static_cast<std::size_t>(side) * side);
    auto offset = [largest, side](int i, int j) {
      return static_cast<std::size_t>(j + largest) * static_cast<std::size_t>(side) +
             static_cast<std::size_t>(i + largest);
    };
    for (const FreeMode& mode : modes) {
      evolved[offset(mode.i, mode.j)] = amplitude_at(mode, current_mps, t_s);
    }
    double total = 0.0;
    for (int j = -largest; j <= largest; ++j) {
      for (int i = -largest; i <= largest; ++i) {
        const Complex coefficient =
            0.5 * (evolved[offset(i, j)] + std::conj(evolved[offset(-i, -j)]));
        total += bin_rad_m * std::hypot(static_cast<double>(i), static_cast<double>(j)) *
                 std::norm(coefficient);
      }
    }
    return total;
  }

  // ---- Seas with one explicit tile ----

  struct SingleTileCase {
    int sea_state = 5;
    double direction_deg = 30.0;
    std::uint64_t seed = 1;
    double choppiness = 0.0;
    bool second_order = true;
    int rank = 8;  // second_order.rank
    int n = 512;
    double k_max_over_peak = 3.0;  // k_max / k_p with k_p = omega_p^2 / g
    // When positive, k_max = k_max_over_edge * 0.6 pi N / L instead (the tile's band ceiling).
    double k_max_over_edge = 0.0;
    double current_mps[2] = {0.0, 0.0};
    double mean_level_m = 0.0;
  };

  struct SingleTileSea {
    SeaParameters parameters{};
    TileBand tile{};
    double peak_rad_m = 0.0;
  };

  // One tile of size L0 = ceil(1.02 * 4 * 2 pi / k_min) m (the smallest the cascade rules
  // allow) and N points, with k_max = k_max_over_peak * k_p (or k_max_over_edge of the tile's
  // 0.6 Nyquist ceiling): the band is [k_min, k_max) and the region is one tile.
  inline bool single_tile_sea(CheckLog& log, const SingleTileCase& sea_case, SingleTileSea& sea) {
    curf::ocean_surface::SeaInputs inputs;
    inputs.sea_state = sea_case.sea_state;
    inputs.direction_deg = sea_case.direction_deg;
    inputs.seed = sea_case.seed;
    inputs.choppiness = sea_case.choppiness;
    inputs.mean_level_m = sea_case.mean_level_m;
    inputs.current_mps[0] = sea_case.current_mps[0];
    inputs.current_mps[1] = sea_case.current_mps[1];
    inputs.second_order.enabled = sea_case.second_order;
    inputs.second_order.rank = sea_case.rank;
    inputs.region.extent_m[0] = 100.0;
    inputs.region.extent_m[1] = 100.0;
    inputs.region.spacing_m = 1.0;
    SeaParameters parameters{};
    if (!quiet_status_ok(log,
                         "resolve_sea_parameters",
                         curf::ocean_surface::resolve_sea_parameters(inputs, parameters))) {
      return false;
    }
    curf::ocean_surface::BandLimits limits{};
    if (!quiet_status_ok(log,
                         "band_limits",
                         curf::ocean_surface::band_limits(parameters, limits))) {
      return false;
    }
    const double peak_rad_m = parameters.peak_angular_frequency_rad_s *
                              parameters.peak_angular_frequency_rad_s / curf::kStandardGravity;
    const double size_m = std::ceil(1.02 * 4.0 * kTwoPi / limits.k_min_rad_m);
    inputs.region.extent_m[0] = size_m;
    inputs.region.extent_m[1] = size_m;
    const double k_max_rad_m = sea_case.k_max_over_edge > 0.0
                                   ? sea_case.k_max_over_edge * 0.6 * kPi * sea_case.n / size_m
                                   : sea_case.k_max_over_peak * peak_rad_m;
    inputs.region.spacing_m = kPi / k_max_rad_m;
    inputs.cascade = {{size_m, sea_case.n}};
    if (!quiet_status_ok(log,
                         "resolve_sea_parameters (one tile)",
                         curf::ocean_surface::resolve_sea_parameters(inputs, parameters))) {
      return false;
    }
    CascadePlan plan;
    if (!quiet_status_ok(log,
                         "plan_cascade (one tile)",
                         curf::ocean_surface::plan_cascade(parameters, plan))) {
      return false;
    }
    if (plan.tiles.size() != 1) {
      log.is_true("one-tile plan", false, std::to_string(plan.tiles.size()) + " tiles");
      return false;
    }
    sea.parameters = parameters;
    sea.tile = plan.tiles[0];
    sea.peak_rad_m = peak_rad_m;
    return true;
  }

  inline double coarse_drop_radius_rad_m(const TileBand& tile) {
    return 0.6 * kPi * tile.n / tile.size_m;
  }

  inline bool realize_tile(CheckLog& log, const SingleTileSea& sea, Spectrum& h0) {
    return quiet_status_ok(log,
                           "initial_spectrum",
                           curf::ocean_surface::initial_spectrum(sea.parameters, sea.tile, 0, h0));
  }

  // ---- Device helpers ----

  inline bool download(CheckLog& log, const DeviceArray<float>& device, std::vector<float>& host) {
    host.resize(device.count());
    return cuda_ok(log,
                   "copy to host",
                   cudaMemcpy(host.data(),
                              device.data(),
                              device.count() * sizeof(float),
                              cudaMemcpyDeviceToHost));
  }

  inline bool same_bits(const std::vector<float>& first, const std::vector<float>& second) {
    return first.size() == second.size() &&
           std::memcmp(first.data(), second.data(), first.size() * sizeof(float)) == 0;
  }

  // FNV-1a over the bytes of a float array, printed so runs can be compared.
  inline std::uint64_t fingerprint(const std::vector<float>& values) {
    std::uint64_t hash = 1469598103934665603ULL;
    const auto* bytes = reinterpret_cast<const unsigned char*>(values.data());
    for (std::size_t index = 0; index < values.size() * sizeof(float); ++index) {
      hash ^= bytes[index];
      hash *= 1099511628211ULL;
    }
    return hash;
  }

}  // namespace ocean_surface_test::bound
