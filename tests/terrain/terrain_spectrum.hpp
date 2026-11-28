// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// The terrain height-field statistics and an FP64 host synthesis of the elevation recipe
// (its random-phase variant is the negative control of the amplitude statistic). The
// estimators are generic over the PSD: any S(k) (per unit area of wavenumber, isotropic) can
// be passed; the recipe's form S(k) = [1 + (k/k_c)^2]^(-beta/2) is `rolloff_power_law`.

#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <functional>
#include <map>
#include <string>
#include <vector>

#include "host_numerics.hpp"

namespace terrain_test {

  using Psd = std::function<double(double k_rad_m)>;

  // The recipe's PSD: S(k) = S0 [1 + (k/k_c)^2]^(-beta/2), k_c = 2 pi / L_c (S0 = 1: the field is
  // scaled afterwards).
  inline Psd rolloff_power_law(double beta, double rolloff_length_m) {
    const double k_c = kTwoPi / rolloff_length_m;
    return [beta, k_c](double k) {
      const double ratio = k / k_c;
      return std::pow(1.0 + ratio * ratio, -0.5 * beta);
    };
  }

  struct HeightGrid {
    int nx = 0;
    int ny = 0;
    double spacing_m = 1.0;
  };

  // |k| of DFT bin (i, j) and whether the bin carries power in the recipe: 0 < |k| <= k_N,
  // k_N = pi / L (the corners beyond the Nyquist circle are zero).
  inline double bin_wavenumber(const HeightGrid& grid, int i, int j) {
    const double kx = kTwoPi * signed_frequency(i, grid.nx) / (grid.nx * grid.spacing_m);
    const double ky = kTwoPi * signed_frequency(j, grid.ny) / (grid.ny * grid.spacing_m);
    return std::hypot(kx, ky);
  }

  inline double nyquist_wavenumber(const HeightGrid& grid) { return kPi / grid.spacing_m; }

  // Position of bin (i, j) against the Nyquist circle |k| = k_N, in exact integer arithmetic:
  // (fx/nx)^2 + (fy/ny)^2 against 1/4. Returns -1 inside, 0 on the circle, +1 outside. (Lattice
  // points on the circle round either way in floating point; the integer rule is deterministic.)
  inline int nyquist_side(const HeightGrid& grid, int i, int j) {
    const long long fx = signed_frequency(i, grid.nx);
    const long long fy = signed_frequency(j, grid.ny);
    const long long nx = grid.nx;
    const long long ny = grid.ny;
    const long long left = 4 * (fx * fx * ny * ny + fy * fy * nx * nx);
    const long long right = nx * nx * ny * ny;
    return left < right ? -1 : (left == right ? 0 : 1);
  }

  // The DFT partner of bin (i, j) under Hermitian symmetry.
  inline std::size_t partner_bin(const HeightGrid& grid, int i, int j) {
    const int pi = (grid.nx - i) % grid.nx;
    const int pj = (grid.ny - j) % grid.ny;
    return static_cast<std::size_t>(pj) * grid.nx + static_cast<std::size_t>(pi);
  }

  // ---- The FP64 host synthesis of the elevation recipe ----

  // h = s IDFT[sqrt(S(k) dkx dky) xi], xi complex standard normal with Hermitian symmetry (a
  // self-conjugate bin takes a real normal), zero mode 0, bins with |k| > k_N zero; then scaled
  // so max - min = range_m (and shifted so min = 0, which no statistic sees).
  inline std::vector<double> synthesize_height(const HeightGrid& grid,
                                               const Psd& psd,
                                               double range_m,
                                               std::uint64_t seed,
                                               bool random_phase_only = false) {
    const std::size_t cells = static_cast<std::size_t>(grid.nx) * grid.ny;
    std::vector<Complex> spectrum(cells, Complex(0.0, 0.0));
    const double dkx = kTwoPi / (grid.nx * grid.spacing_m);
    const double dky = kTwoPi / (grid.ny * grid.spacing_m);
    SplitMix64 numbers(seed);
    for (int j = 0; j < grid.ny; ++j) {
      for (int i = 0; i < grid.nx; ++i) {
        const std::size_t index =
            static_cast<std::size_t>(j) * grid.nx + static_cast<std::size_t>(i);
        const std::size_t partner = partner_bin(grid, i, j);
        if (partner < index) {
          continue;
        }
        const double k = bin_wavenumber(grid, i, j);
        if (!(k > 0.0) || nyquist_side(grid, i, j) > 0) {
          continue;
        }
        const double amplitude = std::sqrt(psd(k) * dkx * dky);
        if (partner == index) {
          spectrum[index] = amplitude * (random_phase_only ? 1.0 : numbers.normal());
          continue;
        }
        Complex xi;
        if (random_phase_only) {
          const double phase = kTwoPi * numbers.uniform();
          xi = {std::cos(phase), std::sin(phase)};
        } else {
          xi = Complex(numbers.normal(), numbers.normal()) / std::sqrt(2.0);
        }
        spectrum[index] = amplitude * xi;
        spectrum[partner] = std::conj(amplitude * xi);
      }
    }
    fft_2d(spectrum, grid.nx, grid.ny, +1);
    std::vector<double> height(cells);
    double low = std::numeric_limits<double>::infinity();
    double high = -std::numeric_limits<double>::infinity();
    for (std::size_t cell = 0; cell < cells; ++cell) {
      height[cell] = spectrum[cell].real();
      low = std::min(low, height[cell]);
      high = std::max(high, height[cell]);
    }
    const double scale = range_m / (high - low);
    for (double& value : height) {
      value = (value - low) * scale;
    }
    return height;
  }

  // ---- The elevation range ----

  inline double height_range(const std::vector<double>& height) {
    const auto [low, high] = std::minmax_element(height.begin(), height.end());
    return *high - *low;
  }

  // ---- The normalized periodogram over the independent modes ----

  struct ModeSample {
    double k = 0.0;
    double periodogram = 0.0;  // |DFT h|^2
    double psd = 0.0;          // S(k)
  };

  struct Periodogram {
    std::vector<ModeSample> modes;    // one per Hermitian pair, 0 < k < k_N, not self-conjugate
    std::int64_t excluded_noise = 0;  // modes dropped by the FP32 noise guard
  };

  // With fp32_guard (layers made in FP32 on the GPU), a mode is kept only when its expected
  // signal c S(k), c = sum I / sum S over all modes, is at least 1e3 times the expected
  // periodogram of FP32 noise of SD 64 * 2^-24 * max|h| per cell (storage and an FP32 FFT).
  // Without it (FP64 host fields) every independent mode is kept, as in terrain_spectra.py.
  inline Periodogram periodogram(const HeightGrid& grid,
                                 const std::vector<double>& height,
                                 const Psd& psd,
                                 bool fp32_guard) {
    const std::size_t cells = height.size();
    std::vector<Complex> spectrum(cells);
    double largest = 0.0;
    double mean = 0.0;
    for (std::size_t cell = 0; cell < cells; ++cell) {
      mean += height[cell];
    }
    mean /= static_cast<double>(cells);
    for (std::size_t cell = 0; cell < cells; ++cell) {
      spectrum[cell] = height[cell] - mean;
      largest = std::max(largest, std::abs(height[cell]));
    }
    fft_2d(spectrum, grid.nx, grid.ny, -1);
    Periodogram all;
    double periodogram_sum = 0.0;
    double psd_sum = 0.0;
    for (int j = 0; j < grid.ny; ++j) {
      for (int i = 0; i < grid.nx; ++i) {
        const std::size_t index =
            static_cast<std::size_t>(j) * grid.nx + static_cast<std::size_t>(i);
        const std::size_t partner = partner_bin(grid, i, j);
        if (partner <= index) {
          continue;  // keeps one of each pair and drops self-conjugate bins
        }
        const double k = bin_wavenumber(grid, i, j);
        if (!(k > 0.0) || nyquist_side(grid, i, j) >= 0) {
          continue;
        }
        ModeSample mode{k, std::norm(spectrum[index]), psd(k)};
        periodogram_sum += mode.periodogram;
        psd_sum += mode.psd;
        all.modes.push_back(mode);
      }
    }
    if (!fp32_guard) {
      return all;
    }
    const double signal_scale = periodogram_sum / psd_sum;  // E[I] = c S
    const double noise_sd = 64.0 * 0x1p-24 * largest;
    const double noise_periodogram = static_cast<double>(cells) * noise_sd * noise_sd;
    Periodogram kept;
    for (const ModeSample& mode : all.modes) {
      if (signal_scale * mode.psd >= 1e3 * noise_periodogram) {
        kept.modes.push_back(mode);
      } else {
        ++kept.excluded_noise;
      }
    }
    return kept;
  }

  // ---- Gaussian amplitudes, c = m2 / m1^2 - 1 of X = I / S (1 for exponential X) ----

  struct AmplitudeStatistic {
    double c = kNaN;
    double standard_error = kNaN;  // 2 / sqrt(N) (delta method, exponential X)
    std::int64_t modes = 0;
  };

  inline AmplitudeStatistic amplitude_statistic(const Periodogram& periodogram) {
    CompensatedSum first;
    CompensatedSum second;
    for (const ModeSample& mode : periodogram.modes) {
      const double x = mode.periodogram / mode.psd;
      first.add(x);
      second.add(x * x);
    }
    AmplitudeStatistic result;
    result.modes = static_cast<std::int64_t>(periodogram.modes.size());
    const double n = static_cast<double>(result.modes);
    const double m1 = first.value() / n;
    const double m2 = second.value() / n;
    result.c = m2 / (m1 * m1) - 1.0;
    result.standard_error = 2.0 / std::sqrt(n);
    return result;
  }

  // ---- Spectral shape: WLS slope of the bias-corrected log-periodogram residual vs ln k ----

  struct ShapeStatistic {
    double slope = kNaN;           // b
    double standard_error = kNaN;  // SE_b = [sum w (x - xbar_w)^2]^(-1/2)
    int bins = 0;
  };

  // Annular bins of 10 per decade on decade-aligned edges 10^(m/10) rad/m (as
  // terrain_spectra.py e3_bins); r_j = ln Ibar_j - ln Sbar_j - [psi(n_j) - ln n_j],
  // x_j = ln kbar_j, w_j = 1 / psi'(n_eff,j), n_eff = (sum S)^2 / sum S^2.
  inline ShapeStatistic shape_statistic(const Periodogram& periodogram) {
    ShapeStatistic result;
    if (periodogram.modes.empty()) {
      return result;
    }
    struct Bin {
      double count = 0.0;
      double periodogram = 0.0;
      double psd = 0.0;
      double psd_squared = 0.0;
      double k = 0.0;
    };
    std::map<int, Bin> bins;
    for (const ModeSample& mode : periodogram.modes) {
      Bin& bin = bins[static_cast<int>(std::floor(10.0 * std::log10(mode.k)))];
      bin.count += 1.0;
      bin.periodogram += mode.periodogram;
      bin.psd += mode.psd;
      bin.psd_squared += mode.psd * mode.psd;
      bin.k += mode.k;
    }
    std::vector<double> x;
    std::vector<double> r;
    std::vector<double> w;
    for (const auto& [index, bin] : bins) {
      const double n = bin.count;
      const double effective = bin.psd * bin.psd / bin.psd_squared;
      x.push_back(std::log(bin.k / n));
      r.push_back(std::log(bin.periodogram / n) - std::log(bin.psd / n) -
                  (digamma(n) - std::log(n)));
      w.push_back(1.0 / trigamma(effective));
    }
    double weight = 0.0;
    double x_mean = 0.0;
    double r_mean = 0.0;
    for (std::size_t j = 0; j < x.size(); ++j) {
      weight += w[j];
      x_mean += w[j] * x[j];
      r_mean += w[j] * r[j];
    }
    x_mean /= weight;
    r_mean /= weight;
    double sxx = 0.0;
    double sxr = 0.0;
    for (std::size_t j = 0; j < x.size(); ++j) {
      sxx += w[j] * (x[j] - x_mean) * (x[j] - x_mean);
      sxr += w[j] * (x[j] - x_mean) * (r[j] - r_mean);
    }
    result.slope = sxr / sxx;
    result.standard_error = 1.0 / std::sqrt(sxx);
    result.bins = static_cast<int>(x.size());
    return result;
  }

  // ---- Slope statistics and sigma_h (periodic central differences at L, every cell; as
  // terrain_spectra.py e4_statistics) ----

  struct SlopeStatistics {
    double rms_slope = kNaN;      // sqrt(mean |grad h|^2), rise over run
    double angle_p50_deg = kNaN;  // median of atan |grad h|
    double angle_p90_deg = kNaN;
    double sigma_h_m = kNaN;  // population SD of h over every cell
  };

  inline constexpr std::array<const char*, 4> kSlopeStatisticNames{"rms_slope",
                                                                   "slope_p50_deg",
                                                                   "slope_p90_deg",
                                                                   "sigma_h_m"};

  inline std::array<double, 4> slope_values(const SlopeStatistics& statistics) {
    return {statistics.rms_slope,
            statistics.angle_p50_deg,
            statistics.angle_p90_deg,
            statistics.sigma_h_m};
  }

  inline SlopeStatistics slope_statistics(const HeightGrid& grid,
                                          const std::vector<double>& height) {
    SlopeStatistics result;
    const auto h = [&](int i, int j) {
      const int a = (i + grid.nx) % grid.nx;
      const int b = (j + grid.ny) % grid.ny;
      return height[static_cast<std::size_t>(b) * grid.nx + static_cast<std::size_t>(a)];
    };
    std::vector<double> angles;
    angles.reserve(height.size());
    CompensatedSum squared;
    for (int j = 0; j < grid.ny; ++j) {
      for (int i = 0; i < grid.nx; ++i) {
        const double gx = (h(i + 1, j) - h(i - 1, j)) / (2.0 * grid.spacing_m);
        const double gy = (h(i, j + 1) - h(i, j - 1)) / (2.0 * grid.spacing_m);
        const double magnitude2 = gx * gx + gy * gy;
        squared.add(magnitude2);
        angles.push_back(std::atan(std::sqrt(magnitude2)) * 180.0 / kPi);
      }
    }
    result.rms_slope = std::sqrt(squared.value() / static_cast<double>(angles.size()));
    result.angle_p50_deg = quantile_of(angles, 0.5);
    result.angle_p90_deg = quantile_of(std::move(angles), 0.9);
    result.sigma_h_m =
        std::sqrt(static_cast<double>(height.size() - 1) / static_cast<double>(height.size())) *
        sd_of(height);
    return result;
  }

  // ---- Style metrics (as terrain_spectra.py quadrant_block_slopes) ----
  // Four quadrants of nx/2 x ny/2 cells; per quadrant, block means of 30 m blocks aligned at the
  // quadrant origin (floor(quadrant / block) blocks per axis: 33 x 33 at L = 1 m, the last 10 m
  // strip unused); relief = max - min of the block means; |grad| of the block means by
  // numpy.gradient at 30 m (central inside, one-sided first differences on the quadrant edge);
  // gentle = share of blocks with |grad| < 0.08. Per field: the mean over the four quadrants of
  // the relief and of the gentle share.

  struct StyleMetrics {
    double relief_m = kNaN;         // mean over quadrants
    double gentle_fraction = kNaN;  // mean over quadrants
    std::array<double, 4> quadrant_relief_m{kNaN, kNaN, kNaN, kNaN};
    std::array<double, 4> quadrant_gentle{kNaN, kNaN, kNaN, kNaN};
  };

  inline constexpr std::array<const char*, 2> kStyleMetricNames{"relief_1km_m",
                                                                "gentle_fraction_30m"};
  inline constexpr double kBlock_m = 30.0;
  inline constexpr double kGentleSlope = 0.08;

  inline StyleMetrics style_metrics(const HeightGrid& grid, const std::vector<double>& height) {
    StyleMetrics result;
    const int cells = static_cast<int>(std::lround(kBlock_m / grid.spacing_m));
    const int quadrant_x = grid.nx / 2;
    const int quadrant_y = grid.ny / 2;
    const int bx = quadrant_x / cells;
    const int by = quadrant_y / cells;
    // numpy.gradient along one axis of a [by, bx] array at spacing kBlock_m.
    const auto gradient =
        [](const std::vector<double>& f, int n, int stride, int offset, int index) {
          const auto at = [&](int k) { return f[static_cast<std::size_t>(offset + k * stride)]; };
          if (n < 2) {
            return 0.0;
          }
          if (index == 0) {
            return (at(1) - at(0)) / kBlock_m;
          }
          if (index == n - 1) {
            return (at(n - 1) - at(n - 2)) / kBlock_m;
          }
          return (at(index + 1) - at(index - 1)) / (2.0 * kBlock_m);
        };
    for (int quadrant = 0; quadrant < 4; ++quadrant) {
      const int i0 = (quadrant % 2) * quadrant_x;
      const int j0 = (quadrant / 2) * quadrant_y;
      std::vector<double> means(static_cast<std::size_t>(bx) * by, 0.0);
      for (int b = 0; b < by; ++b) {
        for (int a = 0; a < bx; ++a) {
          double sum = 0.0;
          for (int j = j0 + b * cells; j < j0 + (b + 1) * cells; ++j) {
            for (int i = i0 + a * cells; i < i0 + (a + 1) * cells; ++i) {
              sum += height[static_cast<std::size_t>(j) * grid.nx + static_cast<std::size_t>(i)];
            }
          }
          means[static_cast<std::size_t>(b) * bx + a] = sum / (static_cast<double>(cells) * cells);
        }
      }
      const auto [low, high] = std::minmax_element(means.begin(), means.end());
      std::int64_t gentle = 0;
      for (int b = 0; b < by; ++b) {
        for (int a = 0; a < bx; ++a) {
          const double gx = gradient(means, bx, 1, b * bx, a);
          const double gy = gradient(means, by, bx, a, b);
          gentle += std::hypot(gx, gy) < kGentleSlope ? 1 : 0;
        }
      }
      result.quadrant_relief_m[static_cast<std::size_t>(quadrant)] = *high - *low;
      result.quadrant_gentle[static_cast<std::size_t>(quadrant)] =
          static_cast<double>(gentle) / (static_cast<double>(bx) * by);
    }
    result.relief_m = 0.25 * (result.quadrant_relief_m[0] + result.quadrant_relief_m[1] +
                              result.quadrant_relief_m[2] + result.quadrant_relief_m[3]);
    result.gentle_fraction = 0.25 * (result.quadrant_gentle[0] + result.quadrant_gentle[1] +
                                     result.quadrant_gentle[2] + result.quadrant_gentle[3]);
    return result;
  }

  // The MoRAP class of (gently sloping, relief) by R7 (terrain_style_morap.csv).
  inline std::string morap_class(double gentle_fraction, double relief_m) {
    const bool gentle = gentle_fraction > 0.5;
    if (gentle) {
      if (relief_m <= 15.0) {
        return "flat plains";
      }
      if (relief_m <= 30.0) {
        return "smooth plains";
      }
      if (relief_m <= 90.0) {
        return "irregular plains";
      }
      return "escarpments";
    }
    if (relief_m <= 30.0) {
      return "low hills";
    }
    if (relief_m <= 90.0) {
      return "hills";
    }
    if (relief_m <= 150.0) {
      return "breaks/foothills";
    }
    return "low mountains";
  }

}  // namespace terrain_test
