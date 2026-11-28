// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Independent FP64 references for the receiver hardware tests.
 *
 * The filter response is formed here from textbook pole formulas (Butterworth,
 * Chebyshev type I) and from the Bessel polynomial itself (no root finding),
 * and pinned to scipy.signal values in the scipy check. Nothing here is
 * shared with the plug-in.
 */
#pragma once

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdint>
#include <curf/core/constants.hpp>
#include <string>
#include <vector>

namespace receiver_hw_test {
  using complex = std::complex<double>;
  using curf::kPi;

  // scipy.signal (1.15.3) analog responses at f (fs = 1, cutoff 0.3), normalized by H(0), and
  // the DC group delay a1/a0 in seconds (rows with f = -1), from
  //   butter(n, 2 pi 0.3, analog=True), cheby1(n, 0.5, 2 pi 0.3, analog=True),
  //   bessel(n, 2 pi 0.3, norm='mag', analog=True); freqs(b, a, [2 pi f]) / (b[-1] / a[-1]).
  struct ScipyRow {
    const char* family;
    int order;
    double f, re, im;
  };
  inline constexpr ScipyRow kScipyRows[] = {
      {"butterworth", 1, 0.05, 0.9729729729729728, -0.16216216216216214},
      {"butterworth", 1, 0.2, 0.69230769230769229, -0.46153846153846156},
      {"butterworth", 1, 0.3, 0.49999999999999994, -0.49999999999999994},
      {"butterworth", 1, 0.45, 0.30769230769230771, -0.46153846153846156},
      {"butterworth", 1, -1, 0.53051647697298443, 0},
      {"butterworth", 5, 0.05, 0.85705061914964364, -0.5152321997672904},
      {"butterworth", 5, 0.2, -0.67619181848662324, -0.72506461584939008},
      {"butterworth", 5, 0.3, -0.50000000000000022, 0.50000000000000011},
      {"butterworth", 5, 0.45, 0.095481760111853844, 0.089045836179308419},
      {"butterworth", 5, -1, 1.7167873826682798, 0},
      {"butterworth", 10, 0.05, 0.48113704002428037, -0.87664539508097195},
      {"butterworth", 10, 0.2, -0.18068820945212902, 0.98338758011056182},
      {"butterworth", 10, 0.3, 2.4995872866588824e-14, -0.70710678118653503},
      {"butterworth", 10, 0.45, 0.0031334099896525684, 0.017053445139345428},
      {"butterworth", 10, -1, 3.3913017622846064, 0},
      {"chebyshev1", 1, 0.05, 0.99662204772813767, -0.058021907158515379},
      {"chebyshev1", 1, 0.2, 0.94855923060772696, -0.22089503533715751},
      {"chebyshev1", 1, 0.3, 0.89125093813374556, -0.3113241131192121},
      {"chebyshev1", 1, 0.45, 0.78459585866613268, -0.41110241695967509},
      {"chebyshev1", 1, -1, 0.18531545339474098, 0},
      {"chebyshev1", 5, 0.05, 0.75117378272645574, -0.6104595919745085},
      {"chebyshev1", 5, 0.2, -0.93173908377573178, -0.32232673099045644},
      {"chebyshev1", 5, 0.3, 0.20841100336680871, 0.92076913056932208},
      {"chebyshev1", 5, 0.45, 0.038284060313979497, -0.026390770955898632},
      {"chebyshev1", 5, -1, 2.2312517568951518, 0},
      {"chebyshev1", 10, 0.05, 0.082971813132683467, -1.0553054058672582},
      {"chebyshev1", 10, 0.2, 1.0373269610011997, -0.094902082084208736},
      {"chebyshev1", 10, 0.3, 0.84986024820406869, 0.52700811997835839},
      {"chebyshev1", 10, 0.45, -0.00024227403612421013, -0.00031944495597493116},
      {"chebyshev1", 10, -1, 4.4146940712866227, 0},
      {"bessel", 1, 0.05, 0.97297297297297303, -0.16216216216216231},
      {"bessel", 1, 0.2, 0.69230769230769196, -0.46153846153846168},
      {"bessel", 1, 0.3, 0.49999999999999967, -0.5},
      {"bessel", 1, 0.45, 0.30769230769230738, -0.46153846153846145},
      {"bessel", 1, -1, 0.53051647697298487, 0},
      {"bessel", 5, 0.05, 0.91094040032500179, -0.39005443810111046},
      {"bessel", 5, 0.2, -0.04088432167921717, -0.86077068182469241},
      {"bessel", 5, 0.3, -0.53385372280564691, -0.46368114329412979},
      {"bessel", 5, 0.45, -0.38137442618681805, 0.18962087329918309},
      {"bessel", 5, -1, 1.2877813738725312, 0},
      {"bessel", 10, 0.05, 0.81842794606292602, -0.55811241981955462},
      {"bessel", 10, 0.2, -0.62978893932203095, -0.58389871031985396},
      {"bessel", 10, 0.3, -0.63690039040098301, 0.30717729848912062},
      {"bessel", 10, 0.45, 0.27932785801082938, 0.34967440296679786},
      {"bessel", 10, -1, 1.9050743739091867, 0},
  };

  // H_a(j omega) / H_a(0) and the DC group delay of one prototype.
  class Prototype {
   public:
    Prototype(const std::string& family, int order, double cutoff_hz, double ripple_db)
        : family_(family), order_(order), wn_(2 * kPi * cutoff_hz) {
      if (family == "butterworth") {
        for (int k = 0; k < order; ++k)
          poles_.push_back(wn_ * std::polar(1.0, kPi * (2.0 * k + order + 1) / (2.0 * order)));
      } else if (family == "chebyshev1") {
        const double eps = std::sqrt(std::pow(10.0, ripple_db / 10) - 1);
        const double v0 = std::asinh(1 / eps) / order;
        for (int k = 0; k < order; ++k) {
          const double theta = kPi * (2.0 * k + 1) / (2.0 * order);
          poles_.push_back(
              wn_ * complex(-std::sinh(v0) * std::sin(theta), std::cosh(v0) * std::cos(theta)));
        }
      } else {
        // theta_N(s) = sum_k (2N - k)! / (2^(N-k) k! (N-k)!) s^k.
        for (int k = 0; k <= order; ++k) {
          double value =
              std::tgamma(2.0 * order - k + 1) /
              (std::pow(2.0, order - k) * std::tgamma(k + 1.0) * std::tgamma(order - k + 1.0));
          theta_.push_back(value);
        }
        double low = 0, high = 1;
        while (bessel_magnitude(high) > std::sqrt(0.5)) high *= 2;
        for (int i = 0; i < 300; ++i) {
          const double middle = 0.5 * (low + high);
          (bessel_magnitude(middle) > std::sqrt(0.5) ? low : high) = middle;
        }
        scale_ = 0.5 * (low + high) / wn_;
      }
    }

    complex operator()(double omega) const {
      if (!theta_.empty()) return theta_[0] / polynomial(complex(0, omega * scale_));
      complex value = 1;
      for (const complex& p : poles_) value *= -p / (complex(0, omega) - p);
      return value;
    }

    // a1 / a0 of the denominator: the group delay at DC.
    double group_delay() const {
      if (!theta_.empty()) return scale_ * theta_[1] / theta_[0];
      double value = 0;
      for (const complex& p : poles_) value -= (1.0 / p).real();
      return value;
    }

   private:
    complex polynomial(complex s) const {
      complex value = 0;
      for (std::size_t i = theta_.size(); i-- > 0;) value = value * s + theta_[i];
      return value;
    }
    double bessel_magnitude(double omega) const {
      return theta_[0] / std::abs(polynomial(complex(0, omega)));
    }

    std::string family_;
    int order_;
    double wn_;
    std::vector<complex> poles_;
    std::vector<double> theta_;
    double scale_ = 1;
  };

  // The applied kernel, from the filter's definition rather than the plug-in's steps: the
  // response H(f) = H_a(j 2 pi f) / H_a(0) exp(+j 2 pi f tau0), sampled at f_k = k fs / M for
  // |k| <= (M - 1) / 2, gives the real kernel
  //   g[d] = (1 / M) (H(0) + 2 sum_{k >= 1} Re(H(f_k) exp(+j 2 pi k d / M)))
  // for the lags d = -lead .. M - lead - 1, summed directly. A Tukey taper sin^2(pi i / (2 E))
  // over the outer E = M / 4 taps on each side and a division by the tapered sum (unit DC
  // gain) complete it.
  inline std::vector<double> applied_kernel(const Prototype& prototype,
                                            std::size_t grid,
                                            double fs,
                                            double tau0,
                                            std::int64_t lead) {
    const std::int64_t m = static_cast<std::int64_t>(grid), half = (m - 1) / 2;
    std::vector<complex> response(static_cast<std::size_t>(half) + 1);
    for (std::int64_t k = 0; k <= half; ++k) {
      const double f = static_cast<double>(k) * fs / static_cast<double>(m);
      response[static_cast<std::size_t>(k)] =
          prototype(2 * kPi * f) * std::polar(1.0, 2 * kPi * f * tau0);
    }
    std::vector<complex> twiddle(grid);
    for (std::size_t j = 0; j < grid; ++j)
      twiddle[j] = std::polar(1.0, 2 * kPi * static_cast<double>(j) / static_cast<double>(grid));
    std::vector<double> kernel(grid);
    for (std::size_t i = 0; i < grid; ++i) {
      const std::int64_t d = static_cast<std::int64_t>(i) - lead;
      double sum = response[0].real();
      for (std::int64_t k = 1; k <= half; ++k)
        sum += 2 * (response[static_cast<std::size_t>(k)] *
                    twiddle[static_cast<std::size_t>(((k * d) % m + m) % m)])
                       .real();
      kernel[i] = sum / static_cast<double>(m);
    }
    const std::size_t edge = grid / 4;
    for (std::size_t i = 0; i < edge; ++i) {
      const double s = std::sin(kPi * static_cast<double>(i) / (2.0 * static_cast<double>(edge)));
      kernel[i] *= s * s;
      kernel[grid - 1 - i] *= s * s;
    }
    double dc = 0;
    for (std::size_t i = grid; i-- > 0;) dc += kernel[i];
    for (double& value : kernel) value /= dc;
    return kernel;
  }

  // FP64 linear convolution of one zero-extended window x with a kernel over the lags
  // [-lead, size - lead): y[n] = sum_j kernel[n - j + lead] x[j].
  template <class Sample>
  std::vector<complex> linear_convolution(const std::vector<double>& kernel,
                                          std::int64_t lead,
                                          const Sample* x,
                                          std::int64_t samples) {
    const std::int64_t m = static_cast<std::int64_t>(kernel.size());
    std::vector<complex> y(static_cast<std::size_t>(samples));
    for (std::int64_t n = 0; n < samples; ++n) {
      complex sum = 0;
      const std::int64_t first = std::max<std::int64_t>(0, n - (m - lead - 1)),
                         last = std::min<std::int64_t>(samples - 1, n + lead);
      for (std::int64_t j = first; j <= last; ++j)
        sum += kernel[static_cast<std::size_t>(n - j + lead)] * complex(x[j].real(), x[j].imag());
      y[static_cast<std::size_t>(n)] = sum;
    }
    return y;
  }

  // Upper tail of the standard normal distribution.
  inline double q_function(double x) { return 0.5 * std::erfc(x / std::sqrt(2.0)); }
}  // namespace receiver_hw_test
